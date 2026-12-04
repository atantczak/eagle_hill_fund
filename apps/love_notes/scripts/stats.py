#!/usr/bin/env python3
"""Book count and storage, from metadata only. Nothing here can read content.

    python apps/love_notes/scripts/stats.py

Books are identified by the first six characters of their storage id, the same
prefix the Lambda logs. Pass a full sid to takedown.py to delete one.
"""

from __future__ import annotations

import sys
import time
from pathlib import Path

import boto3

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _common import configure  # noqa: E402


def main() -> None:
    cfg = configure()
    ddb = boto3.client("dynamodb")
    books = []
    for page in ddb.get_paginator("scan").paginate(
        TableName=cfg["TABLE_NAME"],
        FilterExpression="begins_with(pk, :p)",
        ExpressionAttributeValues={":p": {"S": "BOOK#"}},
    ):
        books.extend(page["Items"])
    books.sort(key=lambda b: int(b["createdAt"]["N"]))

    # Everything stored (chapters and answers too), measured from the bucket itself.
    sizes: dict[str, int] = {}
    counts: dict[str, int] = {}
    for page in (
        boto3.client("s3")
        .get_paginator("list_objects_v2")
        .paginate(Bucket=cfg["DATA_BUCKET"], Prefix="d/")
    ):
        for obj in page.get("Contents", []):
            sid = obj["Key"].split("/")[1]
            sizes[sid] = sizes.get(sid, 0) + obj["Size"]
            counts[sid] = counts.get(sid, 0) + 1

    def day(ms: str) -> str:
        return time.strftime("%Y-%m-%d", time.gmtime(int(ms) / 1000))

    print(
        f"{'sid':<8}{'created':<12}{'last write':<12}{'photos':>7}{'objects':>9}{'MB':>9}  invite"
    )
    for b in books:
        sid = b["pk"]["S"].split("#", 1)[1]
        print(
            f"{sid[:6]:<8}{day(b['createdAt']['N']):<12}{day(b['lastWriteAt']['N']):<12}"
            f"{b['photoCount']['N']:>7}{counts.get(sid, 0):>9}{sizes.get(sid, 0) / 1e6:>9.2f}"
            f"  {b['inviteId']['S'][:12]}"
        )
    known = {b["pk"]["S"].split("#", 1)[1] for b in books}
    orphans = sorted(set(sizes) - known)
    print(
        f"\n{len(books)} book(s), {sum(sizes.values()) / 1e6:.2f} MB "
        f"in {sum(counts.values())} object(s)."
    )
    if orphans:
        print(
            f"{len(orphans)} storage prefix(es) with no book record: "
            f"{', '.join(s[:6] for s in orphans)}"
        )


if __name__ == "__main__":
    main()
