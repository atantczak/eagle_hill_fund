"""Fixtures for the Love Notes API tests: the handler against moto's S3 + DynamoDB."""

from __future__ import annotations

import base64
import hashlib
import importlib.util
import json
import os
import sys
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import boto3
import pytest
from moto import mock_aws

APP = Path(__file__).resolve().parents[2]
ORIGIN_SECRET = "test-origin-secret"
TABLE = "love-notes-test"
BUCKET = "love-notes-test-data"


def load_handler() -> Any:
    """Import apps/love_notes/api/handler.py by path (it is not a package)."""
    name = "love_notes_handler"
    if name in sys.modules:
        return sys.modules[name]
    spec = importlib.util.spec_from_file_location(name, APP / "api" / "handler.py")
    assert spec and spec.loader
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def create_table(ddb: Any, name: str) -> None:
    ddb.create_table(
        TableName=name,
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


def b64u(data: bytes) -> str:
    return base64.urlsafe_b64encode(data).rstrip(b"=").decode()


def envelope(n: int = 64, fill: bytes = b"\x07") -> bytes:
    return b"LN1" + fill * (n - 3)


class Book:
    """A book's secrets as the browser would hold them (tokens only; no keys needed here)."""

    def __init__(self, seed: str) -> None:
        self.sid = b64u(hashlib.sha256(f"sid:{seed}".encode()).digest()[:16])
        self.edit_token = hashlib.sha256(f"edit:{seed}".encode()).digest()
        self.view_token = hashlib.sha256(f"view:{seed}".encode()).digest()

    @property
    def edit(self) -> str:
        return "Bearer e." + b64u(self.edit_token)

    @property
    def view(self) -> str:
        return "Bearer v." + b64u(self.view_token)

    def create_body(self, invite: str) -> dict[str, str]:
        return {
            "invite": invite,
            "sid": self.sid,
            "editToken": b64u(self.edit_token),
            "viewToken": b64u(self.view_token),
        }


class Client:
    def __init__(self, handler: Any) -> None:
        self.h = handler
        self.ip = "203.0.113.7"

    def call(
        self,
        method: str,
        path: str,
        *,
        auth: str | None = None,
        body: bytes | dict[str, Any] | None = None,
        headers: dict[str, str] | None = None,
        origin: bool = True,
    ) -> tuple[int, dict[str, Any], dict[str, str]]:
        h = {"x-ln-viewer-ip": self.ip}
        if origin:
            h["x-origin-verify"] = ORIGIN_SECRET
        if auth:
            h["authorization"] = auth
        h.update(headers or {})
        event: dict[str, Any] = {
            "rawPath": path,
            "headers": h,
            "requestContext": {"http": {"method": method, "path": path, "sourceIp": "127.0.0.1"}},
        }
        if isinstance(body, dict):
            event["body"] = json.dumps(body)
            event["isBase64Encoded"] = False
        elif body is not None:
            event["body"] = base64.b64encode(body).decode()
            event["isBase64Encoded"] = True
        res = self.h.handler(event)
        return res["statusCode"], json.loads(res["body"]), res["headers"]

    # -- conveniences ---------------------------------------------------------

    def invite(
        self, code: str = "TEST-CODE-0001", max_books: int = 2, disabled: bool = False
    ) -> str:
        boto3.client("dynamodb").put_item(
            TableName=TABLE,
            Item={
                "pk": {"S": self.h.invite_pk(code)},
                "sk": {"S": "META"},
                "maxBooks": {"N": str(max_books)},
                "used": {"N": "0"},
                "note": {"S": "test"},
                "createdAt": {"N": "0"},
                "disabled": {"BOOL": disabled},
            },
        )
        return code

    def book(self, seed: str = "a", invite: str | None = None) -> Book:
        b = Book(seed)
        status, payload, _ = self.call(
            "POST", "/api/books", body=b.create_body(invite or self.invite())
        )
        assert status == 201, payload
        return b

    def item(self, sid: str) -> dict[str, Any] | None:
        return self.h._load_book(sid)  # noqa: SLF001

    def keys(self, prefix: str = "") -> list[str]:
        page = boto3.client("s3").list_objects_v2(Bucket=BUCKET, Prefix=prefix)
        return sorted(o["Key"] for o in page.get("Contents", []))


@pytest.fixture()
def api(monkeypatch: pytest.MonkeyPatch) -> Iterator[Client]:
    for key, value in {
        "AWS_ACCESS_KEY_ID": "testing",
        "AWS_SECRET_ACCESS_KEY": "testing",
        "AWS_SESSION_TOKEN": "testing",
        "AWS_DEFAULT_REGION": "us-east-1",
        "AWS_REGION": "us-east-1",
        "TABLE_NAME": TABLE,
        "DATA_BUCKET": BUCKET,
        "ORIGIN_VERIFY_SECRET": ORIGIN_SECRET,
        "DEFAULT_QUOTA_BYTES": str(10 * 1024 * 1024),
    }.items():
        monkeypatch.setenv(key, value)
    for key in ("AWS_PROFILE", "AWS_ENDPOINT_URL", "DISTRIBUTION_ID", "DISTRIBUTION_PARAM"):
        monkeypatch.delenv(key, raising=False)
    os.environ.pop("AWS_PROFILE", None)
    handler = load_handler()
    with mock_aws():
        handler.reset_clients()
        boto3.client("s3").create_bucket(Bucket=BUCKET)
        create_table(boto3.client("dynamodb"), TABLE)
        client = Client(handler)
        # Record CDN invalidations instead of calling CloudFront.
        client.invalidated = []  # type: ignore[attr-defined]
        monkeypatch.setattr(handler, "_invalidate", lambda paths: client.invalidated.extend(paths))  # type: ignore[attr-defined]
        yield client
    handler.reset_clients()
