#!/usr/bin/env python3
"""Invite codes: the only way a book gets created.

    python apps/love_notes/scripts/invite.py create --max-books 2 --note "Mike"
    python apps/love_notes/scripts/invite.py list
    python apps/love_notes/scripts/invite.py disable <code or id>

`create` prints the code once. Only its SHA-256 is stored, so it cannot be shown
again; `list` identifies invites by the first 12 characters of that hash.
"""

from __future__ import annotations

import argparse
import secrets
import sys
import time
from pathlib import Path

import boto3

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _common import configure, load_handler  # noqa: E402

ALPHABET = "ABCDEFGHJKMNPQRSTVWXYZ23456789"  # no 0/O, 1/I/L, U


def new_code() -> str:
    raw = "".join(secrets.choice(ALPHABET) for _ in range(16))  # about 78 bits
    return "-".join(raw[i : i + 4] for i in range(0, 16, 4))


def main() -> None:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    sub = ap.add_subparsers(dest="cmd", required=True)
    c = sub.add_parser("create")
    c.add_argument("--max-books", type=int, default=1)
    c.add_argument("--note", default="", help="who it is for (stored in plain text; keep it short)")
    sub.add_parser("list")
    d = sub.add_parser("disable")
    d.add_argument("invite", help="the code itself, or the id shown by `list`")
    args = ap.parse_args()

    cfg = configure()
    handler = load_handler()
    ddb = boto3.client("dynamodb")
    table = cfg["TABLE_NAME"]

    if args.cmd == "create":
        if args.max_books < 1:
            sys.exit("--max-books must be at least 1")
        code = new_code()
        ddb.put_item(
            TableName=table,
            Item={
                "pk": {"S": handler.invite_pk(code)},
                "sk": {"S": "META"},
                "maxBooks": {"N": str(args.max_books)},
                "used": {"N": "0"},
                "note": {"S": args.note},
                "createdAt": {"N": str(int(time.time() * 1000))},
                "disabled": {"BOOL": False},
            },
            ConditionExpression="attribute_not_exists(pk)",
        )
        print(f"Invite code (shown once): {code}")
        print(
            f"  good for {args.max_books} book(s); id {handler.invite_pk(code).split('#')[1][:12]}"
        )
        return

    if args.cmd == "list":
        items = []
        for page in ddb.get_paginator("scan").paginate(
            TableName=table,
            FilterExpression="begins_with(pk, :p)",
            ExpressionAttributeValues={":p": {"S": "INVITE#"}},
        ):
            items.extend(page["Items"])
        items.sort(key=lambda i: int(i["createdAt"]["N"]))
        print(f"{'id':<14}{'used':>6}{'max':>8}  {'state':<9}{'created':<12}note")
        for i in items:
            created = time.strftime("%Y-%m-%d", time.gmtime(int(i["createdAt"]["N"]) / 1000))
            state = "disabled" if i.get("disabled", {}).get("BOOL") else "active"
            print(
                f"{i['pk']['S'].split('#')[1][:12]:<14}{i['used']['N']:>6}{i['maxBooks']['N']:>8}  "
                f"{state:<9}{created:<12}{i.get('note', {}).get('S', '')}"
            )
        return

    # disable: accept the code or a hash prefix from `list`
    pk = handler.invite_pk(args.invite)
    if "Item" not in ddb.get_item(TableName=table, Key={"pk": {"S": pk}, "sk": {"S": "META"}}):
        prefix = args.invite.lower()
        matches = [
            i["pk"]["S"]
            for page in ddb.get_paginator("scan").paginate(
                TableName=table,
                FilterExpression="begins_with(pk, :p)",
                ExpressionAttributeValues={":p": {"S": f"INVITE#{prefix}"}},
            )
            for i in page["Items"]
        ]
        if len(matches) != 1:
            sys.exit(f"{len(matches)} invites match {args.invite!r}; nothing changed.")
        pk = matches[0]
    ddb.update_item(
        TableName=table,
        Key={"pk": {"S": pk}, "sk": {"S": "META"}},
        UpdateExpression="SET disabled = :t",
        ExpressionAttributeValues={":t": {"BOOL": True}},
    )
    print(f"Disabled invite {pk.split('#')[1][:12]}. Books already created with it are unaffected.")


if __name__ == "__main__":
    main()
