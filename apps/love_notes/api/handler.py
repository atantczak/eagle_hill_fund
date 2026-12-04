"""Love Notes write API: one Lambda behind a Function URL, fronted by CloudFront at /api/*.

Reads never come here: the browser fetches ciphertext straight from CloudFront
(/d/<sid>/...). This function only creates books, stores envelopes the browser
has already encrypted, hands out presigned photo uploads, and deletes.

It never sees a content key. It stores SHA-256 hashes of the two auth tokens,
and metadata (sizes, counters, timestamps) in one DynamoDB table.

Only boto3 and the standard library, so the deployment package is this file.
"""

from __future__ import annotations

import base64
import binascii
import hashlib
import hmac
import json
import os
import re
import time
import uuid
from collections.abc import Callable
from functools import lru_cache
from typing import Any

import boto3
from botocore.config import Config
from botocore.exceptions import ClientError

# ---- limits (SPEC sections 7 and 9) -----------------------------------------

MAX_INDEX_BYTES = 256 * 1024
MAX_CHAPTER_BYTES = 512 * 1024
MAX_PHOTO_BYTES = 3 * 1024 * 1024
MAX_RESPONSE_BYTES = 64 * 1024
MAX_PHOTOS = 500
MAX_READER_PHOTOS = 60  # photos a reader link may add to one book (photo requests)
MAX_CHAPTERS = 200
PRESIGN_SECONDS = 300
PHOTO_CACHE_CONTROL = "public, max-age=2592000, immutable"

RL_CREATE = ("create", 5, 3600)  # per IP hash
RL_WRITE = ("write", 300, 3600)  # author writes, per sid
RL_RESPONSE = ("resp", 120, 3600)  # reader responses, per sid
RL_PHOTO = ("photo", 400, 86400)  # photo upload URLs, per sid
RL_READER_PHOTO = ("rphoto", 30, 86400)  # reader photo upload URLs, per sid
RL_LIST = ("list", 600, 3600)  # author listing responses, per sid

SID_RE = re.compile(r"^[A-Za-z0-9_-]{22}$")
ID_RE = re.compile(r"^[A-Za-z0-9_-]{8,32}$")  # chapterId, photoId
ENTRY_RE = re.compile(r"^[A-Za-z0-9_-]{1,32}$")
TOKEN_RE = re.compile(r"^[A-Za-z0-9_-]{43}$")
BEARER_RE = re.compile(r"^Bearer ([ev])\.([A-Za-z0-9_-]{43})$")
MAGIC = b"LN1"
MIN_ENVELOPE = len(MAGIC) + 12 + 16

JSON_HEADERS = {"content-type": "application/json", "cache-control": "no-store"}
_DUMMY_HASH = hashlib.sha256(b"love-notes/no-such-book").hexdigest()


class ApiError(Exception):
    def __init__(
        self,
        status: int,
        code: str,
        message: str,
        *,
        headers: dict[str, str] | None = None,
        extra: dict[str, Any] | None = None,
    ) -> None:
        super().__init__(message)
        self.status = status
        self.code = code
        self.message = message
        self.headers = headers or {}
        self.extra = extra or {}


def _not_found() -> ApiError:
    # Unknown book, wrong token, wrong kind of token, unknown route: one answer,
    # so the API cannot be used to probe for books.
    return ApiError(404, "not_found", "Not found.")


# ---- configuration and clients ----------------------------------------------


def _env(name: str, default: str | None = None) -> str:
    value = os.environ.get(name, default)
    if value is None:
        raise RuntimeError(f"missing environment variable {name}")
    return value


@lru_cache(maxsize=1)
def _ddb() -> Any:
    return boto3.client("dynamodb")


@lru_cache(maxsize=1)
def _s3() -> Any:
    # SigV4 and (in AWS) virtual-hosted addressing, so the presigned upload goes to
    # https://<bucket>.s3.<region>.amazonaws.com, the one foreign host the CSP allows.
    style = os.environ.get("S3_ADDRESSING", "virtual")
    return boto3.client(
        "s3", config=Config(signature_version="s3v4", s3={"addressing_style": style})
    )


@lru_cache(maxsize=1)
def _distribution_id() -> str:
    """The CloudFront distribution to invalidate; '' when there is none (local dev)."""
    direct = os.environ.get("DISTRIBUTION_ID", "")
    if direct:
        return direct
    param = os.environ.get("DISTRIBUTION_PARAM", "")
    if not param:
        return ""
    # Terraform cannot put the distribution id in this function's environment
    # (the distribution's origin is this function's URL), so it writes a parameter.
    return str(boto3.client("ssm").get_parameter(Name=param)["Parameter"]["Value"])


def reset_clients() -> None:
    """Drop cached clients (tests swap the AWS mock between cases)."""
    _ddb.cache_clear()
    _s3.cache_clear()
    _distribution_id.cache_clear()


def _now() -> float:
    return time.time()


def _now_ms() -> int:
    return int(_now() * 1000)


def _table() -> str:
    return _env("TABLE_NAME")


def _bucket() -> str:
    return _env("DATA_BUCKET")


# ---- small helpers ----------------------------------------------------------


def _sha256_hex(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _is_conditional_failure(err: ClientError) -> bool:
    return err.response.get("Error", {}).get("Code") == "ConditionalCheckFailedException"


def normalize_invite(code: str) -> str:
    """Invite codes are compared without case, spaces or hyphens."""
    return re.sub(r"[\s-]", "", code).upper()


def invite_pk(code: str) -> str:
    return "INVITE#" + _sha256_hex(normalize_invite(code).encode())


def _book_key(sid: str) -> dict[str, Any]:
    return {"pk": {"S": f"BOOK#{sid}"}, "sk": {"S": "META"}}


def _object_key(sid: str, rel: str) -> str:
    return f"d/{sid}/{rel}.enc"


def _headers(event: dict[str, Any]) -> dict[str, str]:
    return {str(k).lower(): str(v) for k, v in (event.get("headers") or {}).items()}


def _body(event: dict[str, Any], max_bytes: int) -> bytes:
    raw = event.get("body") or ""
    if event.get("isBase64Encoded"):
        if len(raw) > (max_bytes * 4) // 3 + 8:
            raise ApiError(413, "too_large", "That is larger than this endpoint accepts.")
        try:
            data = base64.b64decode(raw, validate=True)
        except (binascii.Error, ValueError):
            raise ApiError(400, "bad_request", "Malformed body.") from None
    else:
        data = raw.encode("utf-8")
    if len(data) > max_bytes:
        raise ApiError(413, "too_large", "That is larger than this endpoint accepts.")
    return data


def _envelope(event: dict[str, Any], max_bytes: int) -> bytes:
    data = _body(event, max_bytes)
    if len(data) < MIN_ENVELOPE or not data.startswith(MAGIC):
        raise ApiError(400, "bad_envelope", "Body is not an encrypted envelope.")
    return data


def _json_body(event: dict[str, Any]) -> dict[str, Any]:
    try:
        value = json.loads(_body(event, 4096).decode("utf-8"))
    except (ValueError, UnicodeDecodeError):
        raise ApiError(400, "bad_request", "Body is not valid JSON.") from None
    if not isinstance(value, dict):
        raise ApiError(400, "bad_request", "Body must be a JSON object.")
    return value


def _client_ip(event: dict[str, Any]) -> str:
    h = _headers(event)
    if h.get("x-ln-viewer-ip"):  # set (and overwritten) by the CloudFront function on /api/*
        return h["x-ln-viewer-ip"]
    if h.get("cloudfront-viewer-address"):  # "ip:port"
        return h["cloudfront-viewer-address"].rsplit(":", 1)[0]
    return str(event.get("requestContext", {}).get("http", {}).get("sourceIp", "unknown"))


def _ip_hash(ip: str) -> str:
    """SHA-256(ip + daily salt): enough to rate-limit, useless a day later."""
    day = time.strftime("%Y-%m-%d", time.gmtime(_now()))
    salt = hmac.new(_env("ORIGIN_VERIFY_SECRET").encode(), f"ip-salt:{day}".encode(), "sha256")
    return _sha256_hex((ip + salt.hexdigest()).encode())[:32]


def _rate_limit(rule: tuple[str, int, int], subject: str) -> None:
    scope, limit, window = rule
    now = int(_now())
    bucket = now // window
    try:
        _ddb().update_item(
            TableName=_table(),
            Key={"pk": {"S": f"RL#{scope}:{subject}#{bucket}"}, "sk": {"S": "META"}},
            UpdateExpression="SET #t = if_not_exists(#t, :ttl) ADD #c :one",
            ConditionExpression="attribute_not_exists(#c) OR #c < :limit",
            ExpressionAttributeNames={"#c": "count", "#t": "ttl"},
            ExpressionAttributeValues={
                ":one": {"N": "1"},
                ":limit": {"N": str(limit)},
                ":ttl": {"N": str((bucket + 1) * window + 3600)},
            },
        )
    except ClientError as err:
        if not _is_conditional_failure(err):
            raise
        retry = max(1, (bucket + 1) * window - now)
        raise ApiError(
            429,
            "rate_limited",
            "Too many requests. Try again later.",
            headers={"retry-after": str(retry)},
        ) from None


# ---- books and auth ---------------------------------------------------------


def _load_book(sid: str) -> dict[str, Any] | None:
    item = _ddb().get_item(TableName=_table(), Key=_book_key(sid), ConsistentRead=True).get("Item")
    if not item:
        return None
    return {
        "editHash": item["editHash"]["S"],
        "viewHash": item["viewHash"]["S"],
        "bytesUsed": int(item["bytesUsed"]["N"]),
        "photoCount": int(item["photoCount"]["N"]),
        "quotaBytes": int(item["quotaBytes"]["N"]),
        "rev": {k: int(v["N"]) for k, v in item.get("rev", {}).get("M", {}).items()},
        "ph": {k: int(v["N"]) for k, v in item.get("ph", {}).get("M", {}).items()},
        "rp": set(item.get("rp", {}).get("SS", [])),  # photo ids uploaded with the reader link
    }


def _authorize(
    event: dict[str, Any], sid: str, *, allow_view: bool = False
) -> tuple[dict[str, Any], str]:
    """Return (book, role) or raise the one 404."""
    book = _load_book(sid)
    m = BEARER_RE.match(_headers(event).get("authorization", ""))
    role = "edit" if (m and m.group(1) == "e") else "view"
    presented = _DUMMY_HASH
    if m:
        try:
            presented = _sha256_hex(base64.urlsafe_b64decode(m.group(2) + "="))
        except (binascii.Error, ValueError):
            m = None
    # Always compare, against a dummy when the book does not exist, so an unknown
    # sid and a wrong token cost the same.
    stored = book[f"{role}Hash"] if book else _DUMMY_HASH
    ok = hmac.compare_digest(stored, presented)
    if not (ok and book and m) or (role == "view" and not allow_view):
        raise _not_found()
    return book, role


def _decode_token(value: Any) -> bytes:
    if not isinstance(value, str) or not TOKEN_RE.match(value):
        raise ApiError(400, "bad_request", "Malformed token.")
    try:
        raw = base64.urlsafe_b64decode(value + "=")
    except (binascii.Error, ValueError):
        raise ApiError(400, "bad_request", "Malformed token.") from None
    if len(raw) != 32:
        raise ApiError(400, "bad_request", "Malformed token.")
    return raw


# ---- routes -----------------------------------------------------------------


def health(event: dict[str, Any]) -> dict[str, Any]:
    return {"ok": True, "time": _now_ms()}


def create_book(event: dict[str, Any]) -> tuple[int, dict[str, Any]]:
    _rate_limit(RL_CREATE, _ip_hash(_client_ip(event)))
    body = _json_body(event)
    invite, sid = body.get("invite"), body.get("sid")
    if not isinstance(invite, str) or not (4 <= len(normalize_invite(invite)) <= 128):
        raise ApiError(400, "bad_request", "Missing invite code.")
    if not isinstance(sid, str) or not SID_RE.match(sid):
        raise ApiError(400, "bad_request", "Malformed storage id.")
    edit_hash = _sha256_hex(_decode_token(body.get("editToken")))
    view_hash = _sha256_hex(_decode_token(body.get("viewToken")))
    pk = invite_pk(invite)
    now = _now_ms()
    try:
        _ddb().transact_write_items(
            TransactItems=[
                {
                    "Update": {
                        "TableName": _table(),
                        "Key": {"pk": {"S": pk}, "sk": {"S": "META"}},
                        "UpdateExpression": "ADD #used :one",
                        "ConditionExpression": (
                            "attribute_exists(pk) AND #used < maxBooks AND disabled <> :true"
                        ),
                        "ExpressionAttributeNames": {"#used": "used"},
                        "ExpressionAttributeValues": {":one": {"N": "1"}, ":true": {"BOOL": True}},
                    }
                },
                {
                    "Put": {
                        "TableName": _table(),
                        "Item": {
                            **_book_key(sid),
                            "editHash": {"S": edit_hash},
                            "viewHash": {"S": view_hash},
                            "createdAt": {"N": str(now)},
                            "lastWriteAt": {"N": str(now)},
                            "bytesUsed": {"N": "0"},
                            "photoCount": {"N": "0"},
                            "quotaBytes": {"N": _env("DEFAULT_QUOTA_BYTES", "314572800")},
                            "rev": {"M": {}},
                            "ph": {"M": {}},
                            "inviteId": {"S": pk.split("#", 1)[1][:16]},
                        },
                        "ConditionExpression": "attribute_not_exists(pk)",
                    }
                },
            ]
        )
    except ClientError as err:
        if err.response.get("Error", {}).get("Code") != "TransactionCanceledException":
            raise
        reasons = [r.get("Code") for r in err.response.get("CancellationReasons", [])]
        if reasons and reasons[0] == "ConditionalCheckFailed":
            # Unknown, used up and disabled look the same from outside.
            raise ApiError(
                403, "invite_invalid", "That invite code is not valid or has been used up."
            ) from None
        if len(reasons) > 1 and reasons[1] == "ConditionalCheckFailed":
            raise ApiError(409, "sid_taken", "That book already exists.") from None
        raise
    return 201, {"ok": True, "sid": sid}


def _put_versioned(event: dict[str, Any], sid: str, rel: str, max_bytes: int) -> dict[str, Any]:
    """Store index or a chapter with optimistic concurrency on `If-Rev`."""
    _authorize(event, sid)
    _rate_limit(RL_WRITE, sid)
    body = _envelope(event, max_bytes)
    raw_rev = _headers(event).get("if-rev", "")
    if not re.fullmatch(r"\d{1,9}", raw_rev):
        raise ApiError(
            400, "bad_rev", "If-Rev header must be the revision you last read (0 for new)."
        )
    n = int(raw_rev)
    names = {"#rev": "rev", "#k": rel}
    values: dict[str, Any] = {":next": {"N": str(n + 1)}, ":now": {"N": str(_now_ms())}}
    if n == 0:
        condition = "attribute_not_exists(#rev.#k) AND size(#rev) <= :max"
        values[":max"] = {"N": str(MAX_CHAPTERS)}  # the map holds the index plus the chapters
    else:
        condition = "#rev.#k = :n"
        values[":n"] = {"N": str(n)}
    try:
        _ddb().update_item(
            TableName=_table(),
            Key=_book_key(sid),
            UpdateExpression="SET #rev.#k = :next, lastWriteAt = :now",
            ConditionExpression=condition,
            ExpressionAttributeNames=names,
            ExpressionAttributeValues=values,
        )
    except ClientError as err:
        if not _is_conditional_failure(err):
            raise
        fresh = _load_book(sid)
        current = (fresh or {}).get("rev", {}).get(rel, 0)
        if n == 0 and current == 0 and fresh and len(fresh["rev"]) > MAX_CHAPTERS:
            raise ApiError(
                409, "chapter_limit", f"A book holds at most {MAX_CHAPTERS} chapters."
            ) from None
        raise ApiError(
            409,
            "rev_conflict",
            "This was changed somewhere else. Reload before saving again.",
            extra={"rev": current},
        ) from None
    _s3().put_object(
        Bucket=_bucket(),
        Key=_object_key(sid, rel),
        Body=body,
        ContentType="application/octet-stream",
        CacheControl="no-cache",
        Metadata={"rev": str(n + 1)},
    )
    return {"ok": True, "rev": n + 1}


def put_index(event: dict[str, Any], sid: str) -> dict[str, Any]:
    return _put_versioned(event, sid, "index", MAX_INDEX_BYTES)


def put_chapter(event: dict[str, Any], sid: str, chapter_id: str) -> dict[str, Any]:
    return _put_versioned(event, sid, f"c/{chapter_id}", MAX_CHAPTER_BYTES)


def _delete_prefix(prefix: str) -> int:
    """Delete every object under a prefix; returns how many."""
    s3 = _s3()
    deleted = 0
    token: str | None = None
    while True:
        kwargs: dict[str, Any] = {"Bucket": _bucket(), "Prefix": prefix}
        if token:
            kwargs["ContinuationToken"] = token
        page = s3.list_objects_v2(**kwargs)
        keys = [{"Key": o["Key"]} for o in page.get("Contents", [])]
        if keys:
            s3.delete_objects(Bucket=_bucket(), Delete={"Objects": keys, "Quiet": True})
            deleted += len(keys)
        if not page.get("IsTruncated"):
            return deleted
        token = page.get("NextContinuationToken")


def delete_chapter(event: dict[str, Any], sid: str, chapter_id: str) -> dict[str, Any]:
    _authorize(event, sid)
    _rate_limit(RL_WRITE, sid)
    _ddb().update_item(
        TableName=_table(),
        Key=_book_key(sid),
        UpdateExpression="REMOVE #rev.#k SET lastWriteAt = :now",
        ExpressionAttributeNames={"#rev": "rev", "#k": f"c/{chapter_id}"},
        ExpressionAttributeValues={":now": {"N": str(_now_ms())}},
    )
    _s3().delete_object(Bucket=_bucket(), Key=_object_key(sid, f"c/{chapter_id}"))
    # Chapter ids cannot contain ".", so this prefix is exactly this chapter's responses.
    _delete_prefix(f"d/{sid}/r/{chapter_id}.")
    return {"ok": True}


def create_photo_upload(event: dict[str, Any], sid: str) -> dict[str, Any]:
    book, _ = _authorize(event, sid)
    _rate_limit(RL_PHOTO, sid)
    return _photo_upload(event, sid, book, reader=False)


def create_reader_photo_upload(event: dict[str, Any], sid: str, chapter_id: str) -> dict[str, Any]:
    """A photo sent back by the reader in answer to a photo request.

    It is stored like any other photo (encrypted, counted against the book's quota),
    but a reader link can only add new photos, never replace one it did not upload,
    and only up to MAX_READER_PHOTOS per book.
    """
    book, _ = _authorize(event, sid, allow_view=True)
    _rate_limit(RL_READER_PHOTO, sid)
    if f"c/{chapter_id}" not in book["rev"]:
        raise _not_found()
    return _photo_upload(event, sid, book, reader=True)


def _photo_upload(
    event: dict[str, Any], sid: str, book: dict[str, Any], *, reader: bool
) -> dict[str, Any]:
    body = _json_body(event)
    photo_id, size = body.get("photoId"), body.get("size")
    if not isinstance(photo_id, str) or not ID_RE.match(photo_id):
        raise ApiError(400, "bad_request", "Malformed photo id.")
    if (
        isinstance(size, bool)
        or not isinstance(size, int)
        or not (MIN_ENVELOPE < size <= MAX_PHOTO_BYTES)
    ):
        raise ApiError(
            400, "bad_request", f"Photo size must be between 1 and {MAX_PHOTO_BYTES} bytes."
        )

    reserved = book["ph"].get(photo_id)
    if reserved is not None and (reserved != size or (reader and photo_id not in book["rp"])):
        raise ApiError(409, "photo_exists", "That photo id is already in use.")
    if reserved is None:
        update = "SET #ph.#id = :size, lastWriteAt = :now ADD bytesUsed :size, photoCount :one"
        condition = (
            "attribute_not_exists(#ph.#id) AND bytesUsed <= :room "
            "AND photoCount < :maxPhotos AND quotaBytes = :quota"
        )
        values: dict[str, Any] = {
            ":size": {"N": str(size)},
            ":one": {"N": "1"},
            ":now": {"N": str(_now_ms())},
            ":room": {"N": str(book["quotaBytes"] - size)},
            ":maxPhotos": {"N": str(MAX_PHOTOS)},
            ":quota": {"N": str(book["quotaBytes"])},
        }
        if reader:
            update += ", rp :ids"
            condition += " AND (attribute_not_exists(rp) OR size(rp) < :maxReader)"
            values[":ids"] = {"SS": [photo_id]}
            values[":maxReader"] = {"N": str(MAX_READER_PHOTOS)}
        # Reserve quota atomically. The reservation is remembered per photo id, so a
        # retried upload is not counted twice and a delete gives back exactly this much.
        try:
            _ddb().update_item(
                TableName=_table(),
                Key=_book_key(sid),
                UpdateExpression=update,
                ConditionExpression=condition,
                ExpressionAttributeNames={"#ph": "ph", "#id": photo_id},
                ExpressionAttributeValues=values,
            )
        except ClientError as err:
            if not _is_conditional_failure(err):
                raise
            if reader and len(book["rp"]) >= MAX_READER_PHOTOS:
                raise ApiError(
                    413, "photo_limit", "This book cannot take any more photos from its reader."
                ) from None
            if book["photoCount"] >= MAX_PHOTOS:
                raise ApiError(
                    413, "photo_limit", f"A book holds at most {MAX_PHOTOS} photos."
                ) from None
            raise ApiError(413, "quota_exceeded", "This book is out of photo storage.") from None

    fields = {"Content-Type": "application/octet-stream", "Cache-Control": PHOTO_CACHE_CONTROL}
    post = _s3().generate_presigned_post(
        Bucket=_bucket(),
        Key=_object_key(sid, f"p/{photo_id}"),
        Fields=fields,
        # The upload must be exactly the object key, type, cache header and size reserved.
        Conditions=[
            {"Content-Type": fields["Content-Type"]},
            {"Cache-Control": fields["Cache-Control"]},
            ["content-length-range", size, size],
        ],
        ExpiresIn=PRESIGN_SECONDS,
    )
    return {"ok": True, "url": post["url"], "fields": post["fields"]}


def _invalidate(paths: list[str]) -> None:
    dist = _distribution_id()
    if not dist:
        return
    boto3.client("cloudfront").create_invalidation(
        DistributionId=dist,
        InvalidationBatch={
            "Paths": {"Quantity": len(paths), "Items": paths},
            "CallerReference": uuid.uuid4().hex,
        },
    )


def delete_photo(event: dict[str, Any], sid: str, photo_id: str) -> dict[str, Any]:
    book, _ = _authorize(event, sid)
    _rate_limit(RL_WRITE, sid)
    size = book["ph"].get(photo_id)
    if size is not None:
        try:
            _ddb().update_item(
                TableName=_table(),
                Key=_book_key(sid),
                UpdateExpression=(
                    "REMOVE #ph.#id SET lastWriteAt = :now ADD bytesUsed :neg, photoCount :minus"
                    + (" DELETE rp :ids" if photo_id in book["rp"] else "")
                ),
                ConditionExpression="attribute_exists(#ph.#id)",
                ExpressionAttributeNames={"#ph": "ph", "#id": photo_id},
                ExpressionAttributeValues={
                    ":neg": {"N": str(-size)},
                    ":minus": {"N": "-1"},
                    ":now": {"N": str(_now_ms())},
                    **({":ids": {"SS": [photo_id]}} if photo_id in book["rp"] else {}),
                },
            )
        except ClientError as err:
            if not _is_conditional_failure(err):  # already released by a concurrent delete
                raise
    _s3().delete_object(Bucket=_bucket(), Key=_object_key(sid, f"p/{photo_id}"))
    # Photos are cached for 30 days at the edge; a delete must really delete.
    _invalidate([f"/{_object_key(sid, f'p/{photo_id}')}"])
    return {"ok": True}


def put_response(event: dict[str, Any], sid: str, chapter_id: str, entry_id: str) -> dict[str, Any]:
    book, role = _authorize(event, sid, allow_view=True)
    _rate_limit(RL_WRITE if role == "edit" else RL_RESPONSE, sid)
    if f"c/{chapter_id}" not in book["rev"]:
        raise _not_found()
    body = _envelope(event, MAX_RESPONSE_BYTES)
    _s3().put_object(
        Bucket=_bucket(),
        Key=_object_key(sid, f"r/{chapter_id}.{entry_id}"),
        Body=body,
        ContentType="application/octet-stream",
        CacheControl="no-cache",
    )
    return {"ok": True}


def list_responses(event: dict[str, Any], sid: str) -> dict[str, Any]:
    _authorize(event, sid)
    _rate_limit(RL_LIST, sid)
    prefix = f"d/{sid}/"
    items: list[dict[str, Any]] = []
    token: str | None = None
    while True:
        kwargs: dict[str, Any] = {"Bucket": _bucket(), "Prefix": prefix + "r/"}
        if token:
            kwargs["ContinuationToken"] = token
        page = _s3().list_objects_v2(**kwargs)
        for obj in page.get("Contents", []):
            rel = obj["Key"][len(prefix) :]
            if rel.endswith(".enc"):
                items.append(
                    {
                        "key": rel[: -len(".enc")],
                        "size": obj["Size"],
                        "lastModified": int(obj["LastModified"].timestamp() * 1000),
                    }
                )
        if not page.get("IsTruncated") or len(items) >= 5000:
            break
        token = page.get("NextContinuationToken")
    return {"ok": True, "items": items}


def purge_book(sid: str) -> int:
    """Remove a book completely: objects, CDN cache, then metadata. Idempotent.

    The metadata goes last so a failure part-way can be retried with the same
    credentials. Also used by scripts/takedown.py.
    """
    if not SID_RE.match(sid):
        raise ValueError("malformed sid")
    deleted = _delete_prefix(f"d/{sid}/")
    _invalidate([f"/d/{sid}/*"])
    _ddb().delete_item(TableName=_table(), Key=_book_key(sid))
    return deleted


def delete_book(event: dict[str, Any], sid: str) -> dict[str, Any]:
    _authorize(event, sid)
    _rate_limit(RL_WRITE, sid)
    purge_book(sid)
    return {"ok": True}


# ---- router -----------------------------------------------------------------

Route = tuple[str, tuple[str, ...], Callable[..., Any]]

_PARAM_RULES = {"sid": SID_RE, "chapterId": ID_RE, "photoId": ID_RE, "entryId": ENTRY_RE}

ROUTES: list[Route] = [
    ("GET", ("api", "health"), health),
    ("POST", ("api", "books"), create_book),
    ("DELETE", ("api", "books", "{sid}"), delete_book),
    ("PUT", ("api", "books", "{sid}", "index"), put_index),
    ("PUT", ("api", "books", "{sid}", "chapters", "{chapterId}"), put_chapter),
    ("DELETE", ("api", "books", "{sid}", "chapters", "{chapterId}"), delete_chapter),
    ("POST", ("api", "books", "{sid}", "photos"), create_photo_upload),
    ("DELETE", ("api", "books", "{sid}", "photos", "{photoId}"), delete_photo),
    ("GET", ("api", "books", "{sid}", "responses"), list_responses),
    (
        "POST",
        ("api", "books", "{sid}", "responses", "{chapterId}", "photos"),
        create_reader_photo_upload,
    ),
    ("PUT", ("api", "books", "{sid}", "responses", "{chapterId}", "{entryId}"), put_response),
]


def _match(method: str, path: str) -> tuple[Callable[..., Any], list[str], str]:
    parts = tuple(p for p in path.split("/") if p)
    path_matched = False
    for route_method, template, fn in ROUTES:
        if len(template) != len(parts):
            continue
        params: list[tuple[str, str]] = []
        for want, got in zip(template, parts, strict=True):
            if want.startswith("{"):
                params.append((want[1:-1], got))
            elif want != got:
                break
        else:
            path_matched = True
            if route_method != method:
                continue
            for name, value in params:
                if not _PARAM_RULES[name].match(value):
                    raise ApiError(400, "bad_request", f"Malformed {name}.")
            return fn, [v for _, v in params], "/" + "/".join(template)
    if path_matched:
        raise ApiError(405, "method_not_allowed", "Method not allowed.")
    raise _not_found()


def _respond(
    status: int, payload: dict[str, Any], headers: dict[str, str] | None = None
) -> dict[str, Any]:
    return {
        "statusCode": status,
        "headers": {**JSON_HEADERS, **(headers or {})},
        "body": json.dumps(payload, separators=(",", ":")),
    }


def _log(method: str, route: str, status: int, started: float, sid: str) -> None:
    # Never bodies, never Authorization, never a whole sid.
    print(
        json.dumps(
            {
                "method": method,
                "route": route,
                "status": status,
                "ms": round((time.perf_counter() - started) * 1000, 1),
                "sid": sid[:6],
            }
        )
    )


def handler(event: dict[str, Any], context: Any = None) -> dict[str, Any]:
    started = time.perf_counter()
    http = event.get("requestContext", {}).get("http", {})
    method = str(http.get("method", "")).upper()
    path = str(event.get("rawPath") or http.get("path") or "")
    route, sid = "(unmatched)", ""
    try:
        # CloudFront adds this header on the /api/* origin; without it the request
        # came straight to the Function URL.
        presented = _headers(event).get("x-origin-verify", "")
        if not hmac.compare_digest(presented.encode(), _env("ORIGIN_VERIFY_SECRET").encode()):
            raise ApiError(403, "forbidden", "Forbidden.")
        fn, args, route = _match(method, path)
        if args:
            sid = args[0]
        result = fn(event, *args)
        status, payload = result if isinstance(result, tuple) else (200, result)
        response = _respond(status, payload)
    except ApiError as err:
        status = err.status
        response = _respond(
            err.status, {"error": err.code, "message": err.message, **err.extra}, err.headers
        )
    except Exception as err:  # noqa: BLE001 - last line of defence; details stay in the log
        status = 500
        print(json.dumps({"error": type(err).__name__, "detail": str(err)[:300], "route": route}))
        response = _respond(500, {"error": "internal", "message": "Something went wrong."})
    _log(method, route, status, started, sid)
    return response
