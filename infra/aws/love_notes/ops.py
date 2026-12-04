#!/usr/bin/env python3
"""Operational helpers for the Love Notes stack (boto3; reads .env for keys).

    python infra/aws/love_notes/ops.py sync      # upload apps/love_notes/web, then invalidate /*
    python infra/aws/love_notes/ops.py smoke     # check the deployed stack (creates no book)
    python infra/aws/love_notes/ops.py url       # print the app URL

Stack names come from `terraform output` in ./terraform. Invite codes, stats and
takedowns are in apps/love_notes/scripts/.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import mimetypes
import os
import subprocess
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any

import boto3
from dotenv import load_dotenv

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
WEB = ROOT / "apps" / "love_notes" / "web"
load_dotenv(ROOT / ".env")
# boto3 reads AWS_DEFAULT_REGION; the repo .env sets AWS_REGION.
os.environ.setdefault("AWS_DEFAULT_REGION", os.environ.get("AWS_REGION") or "us-east-1")

TYPES = {
    ".html": "text/html; charset=utf-8",
    ".js": "text/javascript; charset=utf-8",
    ".css": "text/css; charset=utf-8",
    ".json": "application/json; charset=utf-8",
    ".txt": "text/plain; charset=utf-8",
    ".woff2": "font/woff2",
    ".svg": "image/svg+xml",
}
# There is no bundler and so no hashed filenames: code is revalidated on every
# load (a cheap 304), fonts never change.
LONG = "public, max-age=31536000, immutable"
SHORT = "no-cache"


def outputs() -> dict[str, str]:
    try:
        raw = subprocess.run(
            ["terraform", "output", "-json"],
            cwd=HERE / "terraform",
            check=True,
            capture_output=True,
            text=True,
        ).stdout
    except (OSError, subprocess.CalledProcessError) as err:
        sys.exit(f"`terraform output` failed in {HERE / 'terraform'}: {err}")
    out = {k: str(v["value"]) for k, v in json.loads(raw).items()}
    if "app_bucket" not in out:
        sys.exit("The stack has no outputs yet. Run `terraform apply` first.")
    return out


def sync(out: dict[str, str]) -> None:
    s3 = boto3.client("s3")
    bucket = out["app_bucket"]
    existing: dict[str, str] = {}
    for page in s3.get_paginator("list_objects_v2").paginate(Bucket=bucket):
        for obj in page.get("Contents", []):
            existing[obj["Key"]] = obj["ETag"].strip('"')

    uploaded = 0
    keep: set[str] = set()
    for path in sorted(WEB.rglob("*")):
        if not path.is_file() or path.name.startswith("."):
            continue
        key = path.relative_to(WEB).as_posix()
        keep.add(key)
        body = path.read_bytes()
        if existing.get(key) == hashlib.md5(body).hexdigest():  # noqa: S324 - S3's ETag, not security
            continue
        ctype = (
            TYPES.get(path.suffix)
            or mimetypes.guess_type(path.name)[0]
            or "application/octet-stream"
        )
        s3.put_object(
            Bucket=bucket,
            Key=key,
            Body=body,
            ContentType=ctype,
            CacheControl=LONG if path.suffix == ".woff2" else SHORT,
        )
        uploaded += 1
    stale = sorted(set(existing) - keep)
    for i in range(0, len(stale), 1000):
        s3.delete_objects(
            Bucket=bucket, Delete={"Objects": [{"Key": k} for k in stale[i : i + 1000]]}
        )
    print(
        f"synced {WEB.relative_to(ROOT)} -> s3://{bucket}: "
        f"{uploaded} uploaded, {len(stale)} removed, {len(keep)} total"
    )

    if uploaded or stale:
        boto3.client("cloudfront").create_invalidation(
            DistributionId=out["distribution_id"],
            InvalidationBatch={
                "Paths": {"Quantity": 1, "Items": ["/*"]},
                "CallerReference": str(time.time()),
            },
        )
        print("invalidated /*")


def fetch(url: str, method: str = "GET") -> tuple[int, dict[str, str], bytes]:
    req = urllib.request.Request(url, method=method, headers={"User-Agent": "love-notes-smoke"})  # noqa: S310
    try:
        with urllib.request.urlopen(req, timeout=20) as res:  # noqa: S310
            return res.status, {k.lower(): v for k, v in res.headers.items()}, res.read()
    except urllib.error.HTTPError as err:
        return err.code, {k.lower(): v for k, v in err.headers.items()}, err.read()


def smoke(out: dict[str, str]) -> None:
    base = out["app_url"]
    checks: list[tuple[str, bool, Any]] = []

    status, headers, body = fetch(base + "/api/health")
    checks.append(
        (
            "GET /api/health through CloudFront is 200",
            status == 200 and b'"ok":true' in body,
            status,
        )
    )
    checks.append(
        (
            "CSP header is present",
            "default-src 'none'" in headers.get("content-security-policy", ""),
            "",
        )
    )
    checks.append(("robots header is present", "noindex" in headers.get("x-robots-tag", ""), ""))

    fn = boto3.client("lambda").get_function_url_config(FunctionName=out["function_name"])[
        "FunctionUrl"
    ]
    status, _, _ = fetch(fn + "api/health")
    checks.append(("Function URL called directly is refused", status == 403, status))

    for path in (
        "/",
        "/read",
        "/edit",
        "/new",
        "/privacy",
        "/js/crypto.js",
        "/assets/fonts.css",
        "/robots.txt",
    ):
        status, headers, _ = fetch(base + path)
        checks.append((f"GET {path} is 200", status == 200, status))

    status, _, _ = fetch(base + "/d/AAAAAAAAAAAAAAAAAAAAAA/index.enc")
    checks.append(("a missing book is 403/404", status in (403, 404), status))
    status, _, _ = fetch(base + "/d/", method="GET")
    checks.append(("the data prefix cannot be listed", status in (403, 404), status))
    status, _, body = fetch(base + "/api/books/AAAAAAAAAAAAAAAAAAAAAA/responses")
    checks.append(("an unknown book is 404 from the API", status == 404, status))

    failed = 0
    for name, ok, detail in checks:
        print(("ok    " if ok else "FAIL  ") + name + ("" if ok else f"  (got {detail})"))
        failed += not ok
    if failed:
        sys.exit(f"{failed} check(s) failed")
    print(f"\n{base} looks healthy.")


def main() -> None:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("cmd", choices=["sync", "smoke", "url"])
    args = ap.parse_args()
    out = outputs()
    if args.cmd == "sync":
        sync(out)
    elif args.cmd == "smoke":
        smoke(out)
    else:
        print(out["app_url"])


if __name__ == "__main__":
    main()
