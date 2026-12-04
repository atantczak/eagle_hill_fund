"""Local stand-in for the deployed stack, for development and the end-to-end tests.

    .venv311/bin/python apps/love_notes/dev/server.py            # http://127.0.0.1:8787

One process plays every AWS part, with the same paths as CloudFront:

    /*        static files from web/ (extensionless paths get ".html", as the
              CloudFront function does), with the production response headers
    /d/*      ciphertext read straight from the data bucket, GET and HEAD only
    /api/*    the real Lambda handler, called with a Function URL event

S3 and DynamoDB are moto's in-memory server on the next port, which is also where
the browser sends presigned photo uploads. Nothing here touches AWS and nothing
survives a restart. An invite code is created at startup (default DEV-INVITE).
"""

from __future__ import annotations

import argparse
import base64
import contextlib
import importlib.util
import logging
import mimetypes
import os
import sys
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any
from urllib.parse import unquote, urlsplit

APP = Path(__file__).resolve().parents[1]
WEB = APP / "web"
TABLE = "love-notes-dev"
BUCKET = "love-notes-dev-data"
ORIGIN_SECRET = "dev-origin-secret"

mimetypes.add_type("font/woff2", ".woff2")
mimetypes.add_type("text/javascript", ".js")
mimetypes.add_type("application/json", ".json")


def security_headers(upload_origin: str) -> dict[str, str]:
    """The response headers policy from infra/aws/love_notes/terraform/cloudfront.tf."""
    csp = (
        "default-src 'none'; script-src 'self'; style-src 'self'; style-src-attr 'unsafe-inline'; "
        "img-src 'self' blob: data:; font-src 'self'; "
        f"connect-src 'self' {upload_origin}; "
        "base-uri 'none'; form-action 'none'; frame-ancestors 'none'"
    )
    return {
        "Strict-Transport-Security": "max-age=31536000; includeSubDomains",
        "Referrer-Policy": "no-referrer",
        "X-Content-Type-Options": "nosniff",
        "X-Robots-Tag": "noindex, nofollow",
        "Permissions-Policy": "geolocation=(), camera=(), microphone=()",
        "Content-Security-Policy": csp,
    }


def load_handler() -> Any:
    spec = importlib.util.spec_from_file_location("love_notes_handler", APP / "api" / "handler.py")
    assert spec and spec.loader
    module = importlib.util.module_from_spec(spec)
    sys.modules["love_notes_handler"] = module
    spec.loader.exec_module(module)
    return module


def start_backend(moto_port: int, app_origins: list[str], invite: str) -> Any:
    from moto.server import ThreadedMotoServer

    logging.getLogger("werkzeug").setLevel(logging.ERROR)  # moto's per-request access log
    ThreadedMotoServer(ip_address="127.0.0.1", port=moto_port, verbose=False).start()
    os.environ.update(
        {
            "AWS_ENDPOINT_URL": f"http://127.0.0.1:{moto_port}",
            "AWS_ACCESS_KEY_ID": "dev",
            "AWS_SECRET_ACCESS_KEY": "dev",
            "AWS_DEFAULT_REGION": "us-east-1",
            "AWS_REGION": "us-east-1",
            "TABLE_NAME": TABLE,
            "DATA_BUCKET": BUCKET,
            "ORIGIN_VERIFY_SECRET": ORIGIN_SECRET,
            "S3_ADDRESSING": "path",
        }
    )
    for key in ("AWS_PROFILE", "AWS_SESSION_TOKEN", "DISTRIBUTION_ID", "DISTRIBUTION_PARAM"):
        os.environ.pop(key, None)

    import boto3

    s3 = boto3.client("s3")
    s3.create_bucket(Bucket=BUCKET)
    s3.put_bucket_cors(
        Bucket=BUCKET,
        CORSConfiguration={
            "CORSRules": [
                {"AllowedMethods": ["POST"], "AllowedOrigins": app_origins, "AllowedHeaders": ["*"]}
            ]
        },
    )
    ddb = boto3.client("dynamodb")
    ddb.create_table(
        TableName=TABLE,
        BillingMode="PAY_PER_REQUEST",
        AttributeDefinitions=[
            {"AttributeName": "pk", "AttributeType": "S"},
            {"AttributeName": "sk", "AttributeType": "S"},
        ],
        KeySchema=[
            {"AttributeName": "pk", "KeyType": "HASH"},
            {"AttributeName": "sk", "KeyType": "RANGE"},
        ],
    )
    handler = load_handler()
    handler.RL_CREATE = ("create", 100_000, 3600)  # every local request shares one address
    ddb.put_item(
        TableName=TABLE,
        Item={
            "pk": {"S": handler.invite_pk(invite)},
            "sk": {"S": "META"},
            "maxBooks": {"N": "100000"},
            "used": {"N": "0"},
            "note": {"S": "local dev"},
            "createdAt": {"N": "0"},
            "disabled": {"BOOL": False},
        },
    )
    return handler


def make_request_handler(
    handler: Any, upload_origin: str, quiet: bool
) -> type[BaseHTTPRequestHandler]:
    import boto3
    from botocore.exceptions import ClientError

    s3 = boto3.client("s3")
    headers_policy = security_headers(upload_origin)

    class Handler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
            if not quiet:
                super().log_message(format, *args)

        def _send(
            self, status: int, body: bytes, headers: dict[str, str], head: bool = False
        ) -> None:
            self.send_response(status)
            for key, value in {**headers_policy, **headers}.items():
                self.send_header(key, value)
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            if not head:
                self.wfile.write(body)

        # -- /api/* -----------------------------------------------------------

        def _api(self, path: str) -> None:
            length = int(self.headers.get("Content-Length") or 0)
            raw = self.rfile.read(length) if length else b""
            headers = {k.lower(): v for k, v in self.headers.items()}
            headers["x-origin-verify"] = ORIGIN_SECRET  # CloudFront adds this
            headers["x-ln-viewer-ip"] = self.client_address[0]
            event = {
                "rawPath": path,
                "headers": headers,
                "requestContext": {
                    "http": {
                        "method": self.command,
                        "path": path,
                        "sourceIp": self.client_address[0],
                    }
                },
                "body": base64.b64encode(raw).decode(),
                "isBase64Encoded": True,
            }
            res = handler.handler(event)
            self._send(res["statusCode"], res["body"].encode(), res["headers"])

        # -- /d/* -------------------------------------------------------------

        def _data(self, path: str, head: bool) -> None:
            try:
                obj = s3.get_object(Bucket=BUCKET, Key=path.lstrip("/"))
            except ClientError:
                # Behind OAC without s3:ListBucket, a missing object is a 403.
                self._send(
                    403,
                    b"<Error><Code>AccessDenied</Code></Error>",
                    {"Content-Type": "application/xml"},
                    head,
                )
                return
            headers = {
                "Content-Type": obj.get("ContentType", "application/octet-stream"),
                "ETag": obj.get("ETag", ""),
            }
            if obj.get("CacheControl"):
                headers["Cache-Control"] = obj["CacheControl"]
            for key, value in obj.get("Metadata", {}).items():
                headers[f"x-amz-meta-{key}"] = value
            self._send(200, obj["Body"].read(), headers, head)

        # -- static -----------------------------------------------------------

        def _static(self, path: str, head: bool) -> None:
            rel = unquote(path).lstrip("/") or "index.html"
            if "." not in rel.rsplit("/", 1)[-1]:
                rel += ".html"
            target = (WEB / rel).resolve()
            if not target.is_relative_to(WEB) or not target.is_file():
                self._send(403, b"Forbidden", {"Content-Type": "text/plain"}, head)
                return
            ctype = mimetypes.guess_type(target.name)[0] or "application/octet-stream"
            if ctype.startswith("text/") or ctype == "application/json":
                ctype += "; charset=utf-8"
            self._send(
                200, target.read_bytes(), {"Content-Type": ctype, "Cache-Control": "no-cache"}, head
            )

        def _route(self) -> None:
            path = urlsplit(self.path).path
            head = self.command == "HEAD"
            if path.startswith("/api/"):
                self._api(path)
            elif self.command not in ("GET", "HEAD"):
                self._send(HTTPStatus.METHOD_NOT_ALLOWED, b"", {})
            elif path.startswith("/d/"):
                self._data(path, head)
            else:
                self._static(path, head)

        do_GET = do_HEAD = do_POST = do_PUT = do_DELETE = _route  # noqa: N815

    return Handler


def main() -> None:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("--port", type=int, default=8787)
    ap.add_argument("--moto-port", type=int, default=0, help="default: port + 1")
    ap.add_argument("--invite", default="DEV-INVITE")
    ap.add_argument("--quiet", action="store_true")
    args = ap.parse_args()
    moto_port = args.moto_port or args.port + 1
    origins = [f"http://127.0.0.1:{args.port}", f"http://localhost:{args.port}"]
    handler = start_backend(moto_port, origins, args.invite)
    server = ThreadingHTTPServer(
        ("127.0.0.1", args.port),
        make_request_handler(handler, f"http://127.0.0.1:{moto_port}", args.quiet),
    )
    print(
        f"Love Notes dev server: http://127.0.0.1:{args.port}   invite code: {args.invite}",
        flush=True,
    )
    with contextlib.suppress(KeyboardInterrupt):
        server.serve_forever()


if __name__ == "__main__":
    main()
