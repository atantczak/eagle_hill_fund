"""The Love Notes write API (SPEC section 15, "API")."""

from __future__ import annotations

import io
import json
from typing import Any

import boto3
import pytest

from .conftest import BUCKET, TABLE, Book, Client, b64u, envelope

CH = "chapter0001"
PHOTO = "photo0000001"


def put_index(
    api: Client, b: Book, rev: int = 0, **kw: Any
) -> tuple[int, dict[str, Any], dict[str, str]]:
    return api.call(
        "PUT",
        f"/api/books/{b.sid}/index",
        auth=kw.pop("auth", b.edit),
        body=kw.pop("body", envelope()),
        headers=kw.pop("headers", {"if-rev": str(rev)}),
        **kw,
    )


def put_chapter(
    api: Client, b: Book, chapter: str = CH, rev: int = 0, body: bytes | None = None
) -> int:
    status, _, _ = api.call(
        "PUT",
        f"/api/books/{b.sid}/chapters/{chapter}",
        auth=b.edit,
        body=body or envelope(),
        headers={"if-rev": str(rev)},
    )
    return status


# ---- origin protection and routing -------------------------------------------


def test_health(api: Client) -> None:
    status, payload, headers = api.call("GET", "/api/health")
    assert status == 200 and payload["ok"] is True and payload["time"] > 1_700_000_000_000
    assert headers["cache-control"] == "no-store"


def test_requests_without_the_origin_header_are_rejected(api: Client) -> None:
    b = api.book()
    assert api.call("GET", "/api/health", origin=False)[0] == 403
    assert api.call("GET", "/api/health", headers={"x-origin-verify": "wrong"})[0] == 403
    assert put_index(api, b, origin=False)[0] == 403
    assert api.keys() == []


def test_unknown_routes_and_methods(api: Client) -> None:
    assert api.call("GET", "/api/nope")[0] == 404
    assert api.call("GET", "/")[0] == 404
    assert api.call("POST", "/api/health")[0] == 405


@pytest.mark.parametrize(
    "path",
    [
        "/api/books/short/index",
        "/api/books/" + "a" * 21 + "!/index",
        "/api/books/{sid}/chapters/short",
        "/api/books/{sid}/chapters/has.dot.inside",
        "/api/books/{sid}/responses/chapter0001/" + "e" * 33,
    ],
)
def test_malformed_path_parameters_are_400(api: Client, path: str) -> None:
    b = api.book()
    status, payload, _ = api.call("PUT", path.format(sid=b.sid), auth=b.edit, body=envelope())
    assert status == 400 and payload["error"] == "bad_request"


# ---- create ------------------------------------------------------------------


def test_create_with_a_valid_invite(api: Client) -> None:
    code = api.invite(max_books=2)
    b = Book("a")
    status, payload, _ = api.call("POST", "/api/books", body=b.create_body(code))
    assert status == 201 and payload["sid"] == b.sid
    item = api.item(b.sid)
    assert item and item["bytesUsed"] == 0 and item["photoCount"] == 0 and item["rev"] == {}
    # Only hashes of the tokens are stored.
    raw = boto3.client("dynamodb").get_item(TableName=TABLE, Key=api.h._book_key(b.sid))["Item"]  # noqa: SLF001
    blob = json.dumps(raw)
    assert b64u(b.edit_token) not in blob and b64u(b.view_token) not in blob
    assert len(raw["editHash"]["S"]) == 64 and raw["editHash"]["S"] != raw["viewHash"]["S"]


def test_invite_codes_ignore_case_spaces_and_hyphens(api: Client) -> None:
    api.invite("ABCD-EFGH-JKLM")
    assert api.call("POST", "/api/books", body=Book("a").create_body(" abcd efgh-jklm "))[0] == 201


def test_create_with_an_invalid_invite(api: Client) -> None:
    api.invite("REAL-CODE")
    b = Book("a")
    status, payload, _ = api.call("POST", "/api/books", body=b.create_body("WRONG-CODE"))
    assert status == 403 and payload["error"] == "invite_invalid"
    assert api.item(b.sid) is None


def test_create_with_an_exhausted_invite(api: Client) -> None:
    code = api.invite(max_books=1)
    assert api.call("POST", "/api/books", body=Book("a").create_body(code))[0] == 201
    b = Book("b")
    status, payload, _ = api.call("POST", "/api/books", body=b.create_body(code))
    assert status == 403 and payload["error"] == "invite_invalid"
    assert api.item(b.sid) is None


def test_create_with_a_disabled_invite(api: Client) -> None:
    code = api.invite(disabled=True)
    status, payload, _ = api.call("POST", "/api/books", body=Book("a").create_body(code))
    assert status == 403 and payload["error"] == "invite_invalid"


def test_duplicate_sid_is_rejected_and_does_not_spend_the_invite(api: Client) -> None:
    code = api.invite(max_books=3)
    b = Book("a")
    assert api.call("POST", "/api/books", body=b.create_body(code))[0] == 201
    status, payload, _ = api.call("POST", "/api/books", body=b.create_body(code))
    assert status == 409 and payload["error"] == "sid_taken"
    used = boto3.client("dynamodb").get_item(
        TableName=TABLE, Key={"pk": {"S": api.h.invite_pk(code)}, "sk": {"S": "META"}}
    )["Item"]["used"]["N"]
    assert used == "1"


@pytest.mark.parametrize(
    "patch",
    [{"sid": "tooshort"}, {"editToken": "abc"}, {"viewToken": None}, {"invite": ""}, {"invite": 7}],
)
def test_create_validates_its_body(api: Client, patch: dict[str, Any]) -> None:
    body = {**Book("a").create_body(api.invite()), **patch}
    assert api.call("POST", "/api/books", body=body)[0] == 400


def test_create_is_rate_limited_per_ip(api: Client) -> None:
    code = api.invite(max_books=50)
    for i in range(5):
        assert api.call("POST", "/api/books", body=Book(f"b{i}").create_body(code))[0] == 201
    status, payload, headers = api.call("POST", "/api/books", body=Book("b6").create_body(code))
    assert status == 429 and payload["error"] == "rate_limited"
    assert 1 <= int(headers["retry-after"]) <= 3600
    # A different address is not affected, and nothing identifies the first one.
    api.ip = "198.51.100.9"
    assert api.call("POST", "/api/books", body=Book("b7").create_body(code))[0] == 201
    scan = json.dumps(boto3.client("dynamodb").scan(TableName=TABLE)["Items"])
    assert "203.0.113.7" not in scan and "198.51.100.9" not in scan


# ---- auth --------------------------------------------------------------------


def test_edit_token_is_accepted_and_view_token_rejected_on_author_routes(api: Client) -> None:
    b = api.book()
    assert put_index(api, b)[0] == 200
    assert put_chapter(api, b) == 200
    author_routes = [
        ("PUT", f"/api/books/{b.sid}/index", envelope()),
        ("PUT", f"/api/books/{b.sid}/chapters/{CH}", envelope()),
        ("DELETE", f"/api/books/{b.sid}/chapters/{CH}", None),
        ("POST", f"/api/books/{b.sid}/photos", {"photoId": PHOTO, "size": 1000}),
        ("DELETE", f"/api/books/{b.sid}/photos/{PHOTO}", None),
        ("GET", f"/api/books/{b.sid}/responses", None),
        ("DELETE", f"/api/books/{b.sid}", None),
    ]
    for method, path, body in author_routes:
        status, payload, _ = api.call(method, path, auth=b.view, body=body, headers={"if-rev": "1"})
        assert (status, payload["error"]) == (404, "not_found"), (method, path)
    # Nothing was changed by any of that.
    assert api.keys() == [f"d/{b.sid}/c/{CH}.enc", f"d/{b.sid}/index.enc"]
    assert api.item(b.sid) is not None


def test_unknown_sid_and_bad_token_are_indistinguishable(api: Client) -> None:
    b = api.book()
    ghost = Book("nobody")
    wrong = Book("someone-else")
    answers = [
        api.call(
            "PUT",
            f"/api/books/{ghost.sid}/index",
            auth=ghost.edit,
            body=envelope(),
            headers={"if-rev": "0"},
        ),
        api.call(
            "PUT",
            f"/api/books/{b.sid}/index",
            auth=wrong.edit,
            body=envelope(),
            headers={"if-rev": "0"},
        ),
        api.call("PUT", f"/api/books/{b.sid}/index", body=envelope(), headers={"if-rev": "0"}),
        api.call(
            "PUT",
            f"/api/books/{b.sid}/index",
            auth="Bearer nonsense",
            body=envelope(),
            headers={"if-rev": "0"},
        ),
        # The view token dressed up as an edit token.
        api.call(
            "PUT",
            f"/api/books/{b.sid}/index",
            auth="Bearer e." + b64u(b.view_token),
            body=envelope(),
            headers={"if-rev": "0"},
        ),
    ]
    assert {(s, json.dumps(p, sort_keys=True)) for s, p, _ in answers} == {
        (404, json.dumps({"error": "not_found", "message": "Not found."}, sort_keys=True))
    }


def test_one_books_tokens_do_not_open_another_book(api: Client) -> None:
    code = api.invite(max_books=2)
    a, b = api.book("a", code), api.book("b", code)
    assert put_index(api, a)[0] == 200
    assert (
        api.call(
            "PUT",
            f"/api/books/{a.sid}/index",
            auth=b.edit,
            body=envelope(),
            headers={"if-rev": "1"},
        )[0]
        == 404
    )
    assert api.call("DELETE", f"/api/books/{a.sid}", auth=b.edit)[0] == 404


# ---- index and chapters ------------------------------------------------------


def test_put_index_stores_the_envelope_and_counts_revisions(api: Client) -> None:
    b = api.book()
    body = envelope(500, b"\x01")
    status, payload, _ = put_index(api, b, 0, body=body)
    assert (status, payload["rev"]) == (200, 1)
    obj = boto3.client("s3").get_object(Bucket=BUCKET, Key=f"d/{b.sid}/index.enc")
    assert obj["Body"].read() == body
    assert obj["ContentType"] == "application/octet-stream"
    assert obj["CacheControl"] == "no-cache"
    assert obj["Metadata"]["rev"] == "1"
    assert put_index(api, b, 1)[1]["rev"] == 2
    assert api.item(b.sid)["rev"] == {"index": 2}  # type: ignore[index]


def test_rev_conflict_returns_409_and_keeps_the_stored_object(api: Client) -> None:
    b = api.book()
    first = envelope(100, b"\x01")
    assert put_index(api, b, 0, body=first)[0] == 200
    for stale in (0, 2, 7):
        status, payload, _ = put_index(api, b, stale, body=envelope(100, b"\x02"))
        assert (status, payload["error"], payload["rev"]) == (409, "rev_conflict", 1)
    assert (
        boto3.client("s3").get_object(Bucket=BUCKET, Key=f"d/{b.sid}/index.enc")["Body"].read()
        == first
    )
    assert put_chapter(api, b) == 200
    assert put_chapter(api, b, rev=0) == 409
    assert put_chapter(api, b, rev=1) == 200


def test_if_rev_is_required(api: Client) -> None:
    b = api.book()
    status, payload, _ = api.call("PUT", f"/api/books/{b.sid}/index", auth=b.edit, body=envelope())
    assert (status, payload["error"]) == (400, "bad_rev")
    assert put_index(api, b, 0, headers={"if-rev": "-1"})[0] == 400


def test_size_limits_and_envelope_checks(api: Client) -> None:
    b = api.book()
    assert put_index(api, b, 0, body=envelope(256 * 1024))[0] == 200
    assert put_index(api, b, 1, body=envelope(256 * 1024 + 1))[0] == 413
    assert put_chapter(api, b, body=envelope(512 * 1024)) == 200
    assert put_chapter(api, b, rev=1, body=envelope(512 * 1024 + 1)) == 413
    for bad in (
        b"",
        b"LN",
        b"XX1" + b"\x00" * 60,
        b"LN1short",
        b'{"plain":"json, not an envelope......"}',
    ):
        status, payload, _ = put_index(api, b, 1, body=bad)
        assert (status, payload["error"]) == (400, "bad_envelope"), bad
    assert api.item(b.sid)["rev"]["index"] == 1  # type: ignore[index]


def test_chapter_count_is_capped(api: Client, monkeypatch: pytest.MonkeyPatch) -> None:
    b = api.book()
    monkeypatch.setattr(api.h, "MAX_CHAPTERS", 2)
    assert put_index(api, b)[0] == 200
    assert put_chapter(api, b, "chapter0001") == 200
    assert put_chapter(api, b, "chapter0002") == 200
    status, payload, _ = api.call(
        "PUT",
        f"/api/books/{b.sid}/chapters/chapter0003",
        auth=b.edit,
        body=envelope(),
        headers={"if-rev": "0"},
    )
    assert (status, payload["error"]) == (409, "chapter_limit")


def test_delete_chapter_removes_it_and_its_responses_only(api: Client) -> None:
    b = api.book()
    other = "chapter0001x"  # shares a prefix with CH on purpose
    assert put_chapter(api, b) == 200 and put_chapter(api, b, other) == 200
    for chapter in (CH, other):
        for entry in ("D01", "_progress"):
            path = f"/api/books/{b.sid}/responses/{chapter}/{entry}"
            assert api.call("PUT", path, auth=b.view, body=envelope())[0] == 200
    assert api.call("DELETE", f"/api/books/{b.sid}/chapters/{CH}", auth=b.edit)[0] == 200
    assert api.keys() == [
        f"d/{b.sid}/c/{other}.enc",
        f"d/{b.sid}/r/{other}.D01.enc",
        f"d/{b.sid}/r/{other}._progress.enc",
    ]
    assert api.item(b.sid)["rev"] == {f"c/{other}": 1}  # type: ignore[index]
    # The id can be used again from revision 0, and deleting twice is harmless.
    assert api.call("DELETE", f"/api/books/{b.sid}/chapters/{CH}", auth=b.edit)[0] == 200
    assert put_chapter(api, b) == 200


# ---- responses ---------------------------------------------------------------


def test_view_and_edit_tokens_can_write_responses(api: Client) -> None:
    b = api.book()
    assert put_chapter(api, b) == 200
    path = f"/api/books/{b.sid}/responses/{CH}/D06"
    first, second = envelope(200, b"\x01"), envelope(300, b"\x02")
    assert api.call("PUT", path, auth=b.view, body=first)[0] == 200
    assert api.call("PUT", path, auth=b.edit, body=second)[0] == 200  # overwrites
    obj = boto3.client("s3").get_object(Bucket=BUCKET, Key=f"d/{b.sid}/r/{CH}.D06.enc")
    assert obj["Body"].read() == second and obj["CacheControl"] == "no-cache"
    assert (
        api.call("PUT", f"/api/books/{b.sid}/responses/{CH}/_progress", auth=b.view, body=first)[0]
        == 200
    )


def test_responses_need_a_token_an_existing_chapter_and_a_small_envelope(api: Client) -> None:
    b = api.book()
    assert put_chapter(api, b) == 200
    path = f"/api/books/{b.sid}/responses/{CH}/D06"
    assert api.call("PUT", path, body=envelope())[0] == 404
    assert (
        api.call(
            "PUT", f"/api/books/{b.sid}/responses/nochapter000/D06", auth=b.view, body=envelope()
        )[0]
        == 404
    )
    assert api.call("PUT", path, auth=b.view, body=envelope(64 * 1024))[0] == 200
    assert api.call("PUT", path, auth=b.view, body=envelope(64 * 1024 + 1))[0] == 413
    assert (
        api.call("PUT", path, auth=b.view, body=b"not an envelope at all, just some text")[0] == 400
    )


def test_author_lists_responses(api: Client) -> None:
    b = api.book()
    assert put_chapter(api, b) == 200
    for entry in ("D01", "D02", "_progress"):
        api.call(
            "PUT", f"/api/books/{b.sid}/responses/{CH}/{entry}", auth=b.view, body=envelope(100)
        )
    status, payload, _ = api.call("GET", f"/api/books/{b.sid}/responses", auth=b.edit)
    assert status == 200
    assert sorted(i["key"] for i in payload["items"]) == [
        f"r/{CH}.D01",
        f"r/{CH}.D02",
        f"r/{CH}._progress",
    ]
    assert all(i["size"] == 100 and i["lastModified"] > 0 for i in payload["items"])


# ---- photos ------------------------------------------------------------------


def reserve(
    api: Client, b: Book, photo: str = PHOTO, size: int = 1000
) -> tuple[int, dict[str, Any]]:
    status, payload, _ = api.call(
        "POST", f"/api/books/{b.sid}/photos", auth=b.edit, body={"photoId": photo, "size": size}
    )
    return status, payload


def test_photo_upload_is_presigned_for_exactly_one_object(api: Client) -> None:
    b = api.book()
    status, payload = reserve(api, b, size=2048)
    assert status == 200
    fields = payload["fields"]
    assert fields["key"] == f"d/{b.sid}/p/{PHOTO}.enc"
    assert fields["Content-Type"] == "application/octet-stream"
    assert fields["Cache-Control"] == "public, max-age=2592000, immutable"
    import base64

    policy = json.loads(base64.b64decode(fields["policy"]))
    conditions = policy["conditions"]
    assert ["content-length-range", 2048, 2048] in conditions
    assert {"key": f"d/{b.sid}/p/{PHOTO}.enc"} in conditions
    assert {"bucket": BUCKET} in conditions
    assert {"Content-Type": "application/octet-stream"} in conditions
    item = api.item(b.sid)
    assert item and (item["bytesUsed"], item["photoCount"], item["ph"]) == (2048, 1, {PHOTO: 2048})


def test_retrying_a_photo_upload_is_not_counted_twice(api: Client) -> None:
    b = api.book()
    assert reserve(api, b, size=5000)[0] == 200
    assert reserve(api, b, size=5000)[0] == 200
    item = api.item(b.sid)
    assert item and (item["bytesUsed"], item["photoCount"]) == (5000, 1)
    status, payload = reserve(api, b, size=6000)
    assert (status, payload["error"]) == (409, "photo_exists")


def test_storage_quota_is_enforced(api: Client) -> None:
    b = api.book()  # 10 MiB quota in tests
    three = 3 * 1024 * 1024
    for i in range(3):
        assert reserve(api, b, f"photo000000{i}", three)[0] == 200
    status, payload = reserve(api, b, "photo0000009", three)
    assert (status, payload["error"]) == (413, "quota_exceeded")
    assert reserve(api, b, "photo0000008", 1024 * 1024)[0] == 200  # exactly fills it
    assert reserve(api, b, "photo0000007", 100)[0] == 413
    item = api.item(b.sid)
    assert item and item["bytesUsed"] == 10 * 1024 * 1024 and item["photoCount"] == 4


def test_photo_count_is_enforced(api: Client, monkeypatch: pytest.MonkeyPatch) -> None:
    b = api.book()
    monkeypatch.setattr(api.h, "MAX_PHOTOS", 3)
    for i in range(3):
        assert reserve(api, b, f"photo000000{i}")[0] == 200
    status, payload = reserve(api, b, "photo0000009")
    assert (status, payload["error"]) == (413, "photo_limit")


@pytest.mark.parametrize("size", [0, 31, 3 * 1024 * 1024 + 1, "1000", 12.5, True, None])
def test_photo_size_must_be_sane(api: Client, size: Any) -> None:
    b = api.book()
    status, _, _ = api.call(
        "POST", f"/api/books/{b.sid}/photos", auth=b.edit, body={"photoId": PHOTO, "size": size}
    )
    assert status == 400


def test_delete_photo_frees_quota_and_invalidates_the_cdn(api: Client) -> None:
    b = api.book()
    _, payload = reserve(api, b, size=4000)
    boto3.client("s3").upload_fileobj(io.BytesIO(envelope(4000)), BUCKET, payload["fields"]["key"])
    assert reserve(api, b, "photo0000002", 500)[0] == 200
    assert api.call("DELETE", f"/api/books/{b.sid}/photos/{PHOTO}", auth=b.edit)[0] == 200
    item = api.item(b.sid)
    assert item and (item["bytesUsed"], item["photoCount"], item["ph"]) == (
        500,
        1,
        {"photo0000002": 500},
    )
    assert api.keys() == []
    assert api.invalidated == [f"/d/{b.sid}/p/{PHOTO}.enc"]  # type: ignore[attr-defined]
    # Deleting again changes nothing.
    assert api.call("DELETE", f"/api/books/{b.sid}/photos/{PHOTO}", auth=b.edit)[0] == 200
    assert api.item(b.sid)["bytesUsed"] == 500  # type: ignore[index]


# ---- photos sent back by the reader -------------------------------------------


def reader_reserve(
    api: Client, b: Book, photo: str = "reader000001", size: int = 2048, **kw: Any
) -> tuple[int, dict[str, Any]]:
    status, payload, _ = api.call(
        "POST",
        f"/api/books/{b.sid}/responses/{kw.pop('chapter', CH)}/photos",
        auth=kw.pop("auth", b.view),
        body={"photoId": photo, "size": size},
    )
    return status, payload


def test_reader_can_upload_a_photo_reply(api: Client) -> None:
    b = api.book()
    assert put_chapter(api, b) == 200
    status, payload = reader_reserve(api, b)
    assert status == 200
    assert payload["fields"]["key"] == f"d/{b.sid}/p/reader000001.enc"
    item = api.item(b.sid)
    assert item and (item["bytesUsed"], item["photoCount"]) == (2048, 1)
    assert item["rp"] == {"reader000001"}
    # A retry of the same upload is free; a different size is refused.
    assert reader_reserve(api, b)[0] == 200
    assert api.item(b.sid)["bytesUsed"] == 2048  # type: ignore[index]
    assert reader_reserve(api, b, size=4096)[0] == 409


def test_reader_photo_needs_a_valid_token_and_a_real_chapter(api: Client) -> None:
    b, other = api.book("a"), api.book("b")
    assert put_chapter(api, b) == 200
    assert reader_reserve(api, b, chapter="nochapter001")[0] == 404
    assert reader_reserve(api, b, auth=other.view)[0] == 404
    assert reader_reserve(api, b, auth=None)[0] == 404
    assert api.item(b.sid)["photoCount"] == 0  # type: ignore[index]


def test_reader_cannot_replace_a_photo_the_author_uploaded(api: Client) -> None:
    b = api.book()
    assert put_chapter(api, b) == 200
    assert reserve(api, b, size=2048)[0] == 200  # the author's photo
    status, payload = reader_reserve(api, b, photo=PHOTO, size=2048)
    assert (status, payload["error"]) == (409, "photo_exists")
    # ...and still cannot use the author's upload or delete routes.
    assert (
        api.call(
            "POST",
            f"/api/books/{b.sid}/photos",
            auth=b.view,
            body={"photoId": "reader000002", "size": 100},
        )[0]
        == 404
    )
    assert api.call("DELETE", f"/api/books/{b.sid}/photos/{PHOTO}", auth=b.view)[0] == 404


def test_reader_photos_are_capped_and_the_author_can_delete_them(
    api: Client, monkeypatch: pytest.MonkeyPatch
) -> None:
    b = api.book()
    assert put_chapter(api, b) == 200
    monkeypatch.setattr(api.h, "MAX_READER_PHOTOS", 2)
    assert reader_reserve(api, b, "reader000001")[0] == 200
    assert reader_reserve(api, b, "reader000002")[0] == 200
    status, payload = reader_reserve(api, b, "reader000003")
    assert (status, payload["error"]) == (413, "photo_limit")
    assert reserve(api, b, size=500)[0] == 200  # the author is not bound by the reader cap
    assert api.call("DELETE", f"/api/books/{b.sid}/photos/reader000001", auth=b.edit)[0] == 200
    item = api.item(b.sid)
    assert item and item["rp"] == {"reader000002"} and item["photoCount"] == 2
    assert reader_reserve(api, b, "reader000003")[0] == 200


def test_reader_photos_count_against_the_quota(api: Client) -> None:
    b = api.book()  # 10 MiB quota in tests
    assert put_chapter(api, b) == 200
    three = 3 * 1024 * 1024
    for i in range(3):
        assert reader_reserve(api, b, f"reader00000{i}", three)[0] == 200
    status, payload = reader_reserve(api, b, "reader000009", three)
    assert (status, payload["error"]) == (413, "quota_exceeded")


# ---- rate limits -------------------------------------------------------------


def test_rate_limits_return_429_with_retry_after(
    api: Client, monkeypatch: pytest.MonkeyPatch
) -> None:
    b = api.book()
    monkeypatch.setattr(api.h, "RL_WRITE", ("write", 3, 3600))
    monkeypatch.setattr(api.h, "RL_RESPONSE", ("resp", 2, 3600))
    monkeypatch.setattr(api.h, "RL_PHOTO", ("photo", 1, 86400))
    assert put_chapter(api, b) == 200
    assert put_index(api, b, 0)[0] == 200
    assert put_index(api, b, 1)[0] == 200
    status, payload, headers = put_index(api, b, 2)
    assert (status, payload["error"]) == (429, "rate_limited") and int(headers["retry-after"]) >= 1
    # Readers have their own budget, so a busy author cannot lock the reader out.
    path = f"/api/books/{b.sid}/responses/{CH}/D01"
    assert api.call("PUT", path, auth=b.view, body=envelope())[0] == 200
    assert api.call("PUT", path, auth=b.view, body=envelope())[0] == 200
    assert api.call("PUT", path, auth=b.view, body=envelope())[0] == 429
    assert reserve(api, b)[0] == 200
    assert reserve(api, b, "photo0000002")[0] == 429


def test_rate_limit_windows_roll_over(api: Client, monkeypatch: pytest.MonkeyPatch) -> None:
    b = api.book()
    monkeypatch.setattr(api.h, "RL_WRITE", ("write", 1, 3600))
    clock = {"t": 1_800_000_000.0}
    monkeypatch.setattr(api.h, "_now", lambda: clock["t"])
    assert put_index(api, b, 0)[0] == 200
    assert put_index(api, b, 1)[0] == 429
    clock["t"] += 3600
    assert put_index(api, b, 1)[0] == 200


def test_unauthenticated_requests_do_not_spend_a_books_budget(
    api: Client, monkeypatch: pytest.MonkeyPatch
) -> None:
    b = api.book()
    monkeypatch.setattr(api.h, "RL_WRITE", ("write", 1, 3600))
    for _ in range(5):
        assert put_index(api, b, 0, auth=Book("x").edit)[0] == 404
    assert put_index(api, b, 0)[0] == 200


# ---- delete book -------------------------------------------------------------


def test_delete_book_removes_everything(api: Client) -> None:
    code = api.invite(max_books=2)
    a, keep = api.book("a", code), api.book("keep", code)
    for b in (a, keep):
        assert put_index(api, b)[0] == 200
        assert put_chapter(api, b) == 200
        _, payload = reserve(api, b)
        boto3.client("s3").upload_fileobj(
            io.BytesIO(envelope(1000)), BUCKET, payload["fields"]["key"]
        )
        api.call("PUT", f"/api/books/{b.sid}/responses/{CH}/D01", auth=b.view, body=envelope())
    assert len(api.keys(f"d/{a.sid}/")) == 4

    assert api.call("DELETE", f"/api/books/{a.sid}", auth=a.edit)[0] == 200
    assert api.keys(f"d/{a.sid}/") == []
    assert api.item(a.sid) is None
    assert api.invalidated == [f"/d/{a.sid}/*"]  # type: ignore[attr-defined]
    # The tokens are dead and the other book is untouched.
    assert put_index(api, a, 0)[0] == 404
    assert (
        api.call("PUT", f"/api/books/{a.sid}/responses/{CH}/D01", auth=a.view, body=envelope())[0]
        == 404
    )
    assert len(api.keys(f"d/{keep.sid}/")) == 4 and api.item(keep.sid) is not None


def test_delete_book_handles_more_than_one_page_of_objects(api: Client) -> None:
    b = api.book()
    s3 = boto3.client("s3")
    for i in range(1005):
        s3.put_object(Bucket=BUCKET, Key=f"d/{b.sid}/r/{CH}.e{i}.enc", Body=b"LN1")
    assert api.call("DELETE", f"/api/books/{b.sid}", auth=b.edit)[0] == 200
    assert api.keys(f"d/{b.sid}/") == []


# ---- logging -----------------------------------------------------------------


def test_logs_carry_no_secrets(api: Client, capsys: pytest.CaptureFixture[str]) -> None:
    b = api.book()
    capsys.readouterr()
    marker = b"LN1" + b"SECRET-BODY-MARKER" * 4
    assert put_index(api, b, 0, body=marker)[0] == 200
    assert put_index(api, b, 0, auth=Book("x").edit)[0] == 404
    out = capsys.readouterr().out
    lines = [json.loads(line) for line in out.strip().splitlines()]
    assert lines[0] == {
        **lines[0],
        "method": "PUT",
        "route": "/api/books/{sid}/index",
        "status": 200,
        "sid": b.sid[:6],
    }
    assert lines[1]["status"] == 404
    assert b.sid not in out and "SECRET-BODY-MARKER" not in out
    assert b64u(b.edit_token) not in out and "Bearer" not in out
