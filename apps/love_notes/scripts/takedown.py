#!/usr/bin/env python3
"""Delete a book by storage id: every object, the CDN cache, and its record.

    python apps/love_notes/scripts/takedown.py <sid>          # asks first
    python apps/love_notes/scripts/takedown.py <sid> --yes

For abuse reports, or for someone who lost their link and wants the data gone.
The sid is the 22-character id in the book's storage path (d/<sid>/...); a user
can read theirs from the reader page's network requests. This cannot be undone,
and nobody (including the operator) can read what is being deleted.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import boto3

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _common import configure, load_handler  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("sid")
    ap.add_argument("--yes", action="store_true", help="do not ask for confirmation")
    args = ap.parse_args()

    cfg = configure()
    handler = load_handler()
    if not handler.SID_RE.match(args.sid):
        sys.exit("That is not a storage id (22 characters of A-Z a-z 0-9 _ -).")

    listing = boto3.client("s3").list_objects_v2(Bucket=cfg["DATA_BUCKET"], Prefix=f"d/{args.sid}/")
    has_record = handler._load_book(args.sid) is not None  # noqa: SLF001
    if not has_record and not listing.get("KeyCount"):
        sys.exit("No book with that storage id.")
    more = "+" if listing.get("IsTruncated") else ""
    print(
        f"Book {args.sid[:6]}…: {listing.get('KeyCount', 0)}{more} object(s), "
        f"record {'present' if has_record else 'absent'}."
    )
    if (
        not args.yes
        and input("Type the first six characters of the sid to delete it: ").strip() != args.sid[:6]
    ):
        sys.exit("Not deleted.")

    deleted = handler.purge_book(args.sid)
    print(
        f"Deleted {deleted} object(s) and the book record; "
        f"invalidated /d/{args.sid[:6]}…/* at the CDN."
    )


if __name__ == "__main__":
    main()
