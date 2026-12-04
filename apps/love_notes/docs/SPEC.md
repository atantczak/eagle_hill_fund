# Love Notes: build spec for Claude Code

Working name is `love-notes`. Rename freely; nothing depends on it.

## 0. How to use this document

You are building a small multi-tenant web app inside the Eagle Hill Fund (EHF) codebase and AWS account. Read this whole file before writing code.

1. **Recon first.** Inspect the repo for existing conventions: IaC tool (CDK, SAM, Terraform), Python version, lint and test setup, CI, directory layout, naming and tagging rules. Follow what exists. Where nothing exists, use the defaults in this spec.
2. **Propose a plan** (directory placement, IaC tool, stack name) and wait for Andrew's approval before creating AWS resources.
3. **Build in the milestone order in section 16.** Each milestone ends with passing tests.
4. **Do not touch existing infrastructure.** In particular, leave the existing static site alone (CloudFront distribution `E3AK46HKLNQGW3` and its bucket). This app is a separate stack with its own buckets and distribution.
5. **Never commit** real user content, invite codes, secrets, or anything from Andrew's personal chapters. The `reference-engine/` folder shipped with this spec is already sanitized and contains only generic demo content.
6. Where this spec says MUST, treat it as a requirement. Where it says SHOULD, deviate only with a stated reason.

## 1. What we are building

A private, link-based app where one person (the **author**) builds a set of timed letters, small interactive games, and photo memories for their partner (the **reader**).

- An author with an invite code creates a **book**. They receive two links: an edit link (keep private) and a reader link (send to partner).
- A book contains **chapters** (for example "Anniversary weekend", "Aruba trip"). A chapter contains **entries** that unlock at scheduled times, plus optional **memories** (photos with captions, dates, places).
- The reader opens their link on a phone and sees letters arrive on schedule. Some entries are interactive: quizzes, press-and-hold reveals, forms, timed challenges, countdowns.
- The reader's answers are sent back so the author can read them.
- A built-in **idea library** helps authors who do not know what to write.
- Everything a couple writes or uploads is **end-to-end encrypted in the browser**. The operator (Andrew) stores only ciphertext.
- Each book is fully isolated. No book can see, list, or discover another.

A working single-tenant version of the reader already exists as static files. It is provided in `reference-engine/` and is the starting point for the reader UI. See section 11.3.

## 2. Non-goals for v1

No accounts, passwords, email, or password reset. No server-side rendering. No analytics or third-party scripts. No push notifications. No AI generation (the idea library is static; see section 17 for the upgrade path). No admin web UI (operator tooling is CLI scripts). No migration of Andrew's existing static site.

## 3. Constraints

| Constraint | Requirement |
|---|---|
| Idle cost | MUST be approximately zero. No ECS, Fargate, App Runner, RDS, NAT gateways, API Gateway, or anything billed per hour. |
| Compute | One Lambda function behind a Function URL. |
| Privacy | Content keys MUST never reach the server. No third-party network requests of any kind from the app (self-host fonts). |
| Frontend | Vanilla JS, ES modules, no framework, no bundler required. The reference engine is vanilla and must stay easy to read. |
| Scale target | Comfortable at 1 to 500 books with no changes. Section 17 lists what to revisit beyond that. |
| Devices | Reader is mobile-first (iPhone Safari is the primary target). Builder must work on phone and desktop. |

## 4. Architecture

```
Browser
  |  https://<dist>.cloudfront.net        (optional custom domain)
  v
CloudFront distribution
  |-- default  /*        -> S3 app bucket   (static HTML, JS, CSS, fonts)
  |-- /d/*               -> S3 data bucket  (ciphertext, GET and HEAD only)
  |-- /api/*             -> Lambda Function URL (writes, no caching)
                               |-- DynamoDB table (metadata, invites, counters)
                               |-- S3 data bucket (put, delete, presign)
Browser --(presigned POST, photos only)--> S3 data bucket
```

Reads never touch Lambda. The browser derives the storage path from the secret in the URL fragment and fetches ciphertext straight from CloudFront. Lambda is only on the write path. This keeps cost and latency down and lets the CDN cache photos.

## 5. Secrets, key derivation, URLs

All derivation is HKDF-SHA-256 via WebCrypto. Salt is the UTF-8 bytes of `love-notes/v1`. Encodings are base64url without padding.

```
E         = 32 random bytes                 edit secret, author only
V         = HKDF(E, info="view", 32)        view secret, shared with reader

from V:
  K_enc   = HKDF(V, info="enc", 32)         AES-256-GCM content key
  sid     = b64url(HKDF(V, info="sid", 16)) storage id, 22 chars
  T_view  = HKDF(V, info="auth-view", 32)   reader auth token

from E:
  T_edit  = HKDF(E, info="auth-edit", 32)   author auth token
```

Properties this gives us:

- The author link derives everything. The reader link cannot derive `E` or `T_edit`, so a reader can never edit.
- The server receives `sid`, `T_view`, `T_edit` and stores only `SHA-256(T_view)` and `SHA-256(T_edit)`. None of these reveal `K_enc`.
- `sid` is a read capability for ciphertext only. If it leaks through logs, the content is still unreadable.

**Link formats**

```
Author:  https://<host>/edit#e.<b64url(E)>
Reader:  https://<host>/read#v.<b64url(V)>
```

The secret MUST be in the URL fragment, never in the path or query string. Fragments are not sent to servers, not logged by CloudFront, and not sent in Referer headers.

On first load, also store the secret in `localStorage` (key `ln:secret:<role>`) so a returning visit to `/read` or `/edit` without a fragment still works (this matters for iOS "Add to Home Screen"). Never send it anywhere.

**API auth header**

```
Authorization: Bearer e.<b64url(T_edit)>     author
Authorization: Bearer v.<b64url(T_view)>     reader
```

Lambda hashes the presented token with SHA-256 and compares to the stored hash using `hmac.compare_digest`.

## 6. Encryption envelope

Every stored object is one envelope:

```
bytes 0..2    magic "LN1"
bytes 3..14   12-byte random IV (fresh per encryption)
bytes 15..    AES-256-GCM ciphertext with 16-byte tag appended
AAD           UTF-8 of the object key relative to the book root,
              for example "index", "c/<chapterId>", "p/<photoId>", "r/<chapterId>.<entryId>"
```

Binding the relative key as AAD means the server cannot swap one object for another within a book without decryption failing. Plaintext for JSON objects is UTF-8 JSON. Plaintext for photos is the JPEG bytes.

Put all of this in one module, `web/js/crypto.js`, with no DOM dependencies so it can be unit tested under Node.

## 7. S3 data layout

Data bucket, all keys under `d/`:

```
d/<sid>/index.enc                     book index (title, chapter list)
d/<sid>/c/<chapterId>.enc             one chapter (entries, memories metadata)
d/<sid>/p/<photoId>.enc               one photo
d/<sid>/r/<chapterId>.<entryId>.enc   reader's latest answers for one entry
d/<sid>/r/<chapterId>._progress.enc   reader's progress (which entries opened)
```

| Object | Written by | Max size | Cache-Control |
|---|---|---|---|
| index.enc | Lambda (author) | 256 KB | `no-cache` |
| c/*.enc | Lambda (author) | 512 KB | `no-cache` |
| p/*.enc | Browser via presigned POST | 3 MB | `public, max-age=2592000, immutable` |
| r/*.enc | Lambda (reader or author) | 64 KB | `no-cache` |

All objects use `Content-Type: application/octet-stream`. Photo ids are random and never reused, so replacing a photo means a new id.

Bucket settings: block all public access, SSE-S3, versioning off (a delete must really delete), lifecycle rule to abort incomplete multipart uploads after 1 day, CORS allowing `POST` from the app origin only. Access for CloudFront via OAC, read-only, restricted to the `d/*` prefix.

## 8. DynamoDB

One table, on-demand billing, keys `pk` (S) and `sk` (S), TTL attribute `ttl`, point-in-time recovery on.

| Item | pk | sk | Attributes |
|---|---|---|---|
| Book | `BOOK#<sid>` | `META` | `editHash`, `viewHash`, `createdAt`, `lastWriteAt`, `bytesUsed`, `photoCount`, `quotaBytes`, `rev` (map of object key to integer), `inviteId` |
| Invite | `INVITE#<sha256(code)>` | `META` | `maxBooks`, `used`, `note`, `createdAt`, `disabled` |
| Rate limit | `RL#<scope>#<window>` | `META` | `count`, `ttl` |

DynamoDB holds metadata only. It never holds content or keys. It exists because invite caps, storage quotas, and rate limits need atomic counters.

## 9. Lambda API

Python 3.13 (or the repo's standard), arm64, 256 MB, 10 s timeout, boto3 only, single handler with a small internal router. Function URL behind CloudFront at `/api/*`. JSON errors as `{"error": "<code>", "message": "..."}`.

| Method and path | Auth | Purpose |
|---|---|---|
| `POST /api/books` | invite code | Create a book. Body: `{invite, sid, editToken, viewToken}`. Transaction: conditional invite increment (`used < maxBooks`, not disabled) plus conditional book put (`attribute_not_exists(pk)`). Returns 201. |
| `PUT /api/books/{sid}/index` | edit | Body is the raw envelope. Header `If-Rev: <n>`. Conditional rev increment, then S3 put. 409 on rev mismatch. |
| `PUT /api/books/{sid}/chapters/{chapterId}` | edit | Same pattern as index. |
| `DELETE /api/books/{sid}/chapters/{chapterId}` | edit | Delete object and its `r/` responses. |
| `POST /api/books/{sid}/photos` | edit | Body: `{photoId, size}`. Atomically reserve quota (`bytesUsed + size <= quotaBytes`, `photoCount < 500`). Return a presigned POST (5 minute expiry) with exact key, `content-length-range` of 1 to 3145728, fixed Content-Type and Cache-Control. |
| `DELETE /api/books/{sid}/photos/{photoId}` | edit | Head object for size, delete, decrement counters, invalidate `/d/<sid>/p/<photoId>.enc`. |
| `PUT /api/books/{sid}/responses/{chapterId}/{entryId}` | view or edit | Body is the raw envelope, max 64 KB. `entryId` may be `_progress`. Overwrites. |
| `GET /api/books/{sid}/responses` | edit | List `r/` keys with last-modified times. Client fetches bodies via `/d/`. |
| `DELETE /api/books/{sid}` | edit | Delete every object under `d/<sid>/`, delete the book item, create invalidation for `/d/<sid>/*`. |
| `GET /api/health` | none | Returns `{ok: true, time: <epoch ms>}`. |

**Validation.** `sid`: `^[A-Za-z0-9_-]{22}$`. `chapterId`, `photoId`: `^[A-Za-z0-9_-]{8,32}$`. `entryId`: `^[A-Za-z0-9_-]{1,32}$`. Envelope bodies must start with `LN1` and be within size limits. Reject everything else with 400. Unknown `sid` and bad token both return 404 with identical bodies and timing-insensitive behavior so the API cannot be used to probe for books.

**Rate limits** (DynamoDB counters with TTL, fixed windows). Create: 5 per hour per IP hash. Author writes: 300 per hour per sid. Reader responses: 120 per hour per sid. Photo upload URLs: 400 per day per sid. Return 429 with `Retry-After`. Derive the client IP from the `CloudFront-Viewer-Address` header and store only `SHA-256(ip + daily salt)`.

**Origin protection.** CloudFront adds a secret header (`x-origin-verify`, value from a stack parameter or Secrets Manager) on the `/api/*` origin. Lambda rejects requests without it, so the Function URL cannot be called directly. (CloudFront OAC for Lambda is an acceptable alternative, but note it requires the browser to send `x-amz-content-sha256` on PUT and POST.)

**Logging.** MUST NOT log request bodies, Authorization headers, or full sids. Log method, route template, status, duration, and the first 6 characters of sid.

## 10. Infrastructure

Use the repo's IaC convention. Default if none: AWS SAM, one `template.yaml`, stack name `love-notes`, region `us-east-1`.

**Parameters:** `Stage`, `CustomDomain` (optional), `AcmCertArn` (optional), `DefaultQuotaBytes` (default 314572800), `OriginVerifySecret`.

**CloudFront behaviors**

| Path | Origin | Methods | Cache |
|---|---|---|---|
| `/api/*` | Lambda Function URL | all | disabled; forward all viewer headers except Host |
| `/d/*` | data bucket (OAC) | GET, HEAD | honor origin Cache-Control, min TTL 0 |
| default | app bucket (OAC) | GET, HEAD | short TTL for HTML, long for hashed assets |

Add a CloudFront Function on the default behavior that rewrites extensionless paths (`/read`, `/edit`, `/new`) to `.html`.

**Response headers policy** on all behaviors:

```
Strict-Transport-Security: max-age=31536000; includeSubDomains
Referrer-Policy: no-referrer
X-Content-Type-Options: nosniff
X-Robots-Tag: noindex, nofollow
Permissions-Policy: geolocation=(), camera=(), microphone=()
Content-Security-Policy:
  default-src 'none'; script-src 'self'; style-src 'self'; style-src-attr 'unsafe-inline';
  img-src 'self' blob: data:; font-src 'self';
  connect-src 'self' https://<data-bucket>.s3.<region>.amazonaws.com;
  base-uri 'none'; form-action 'none'; frame-ancestors 'none'
```

The CSP matters more than usual here: the content key lives in the page, so any script injection is a key theft. No inline scripts anywhere.

**Cost guardrails.** Lambda reserved concurrency 20. AWS Budgets alert at 5 USD per month to Andrew's email. CloudFront standard logging off. No WAF in v1.

**Deploy.** One script (`deploy.sh` or a Make target) that deploys the stack, syncs `web/` to the app bucket, and invalidates `/*`. Also serve `robots.txt` with `Disallow: /`.

## 11. Frontend

### 11.1 Layout

```
web/
  index.html        landing: "Open your link" or "I have an invite code"
  new.html          create flow
  edit.html         builder
  read.html         reader
  js/
    crypto.js       HKDF, envelope encrypt and decrypt (no DOM)
    api.js          fetch wrappers, auth header, rev handling
    store.js        load and save index, chapters, photos, responses
    photos.js       resize, encrypt, upload, decrypt to blob URL, LRU cache
    reader/         ported reference engine, split into modules
    builder/        builder UI
    ideas.js        idea library UI
  assets/
    engine.css, fonts/, geo.json, art.json, ideas.json
```

Self-host Space Grotesk and Inter as woff2 (both are OFL licensed; the `@fontsource` packages are a convenient source). Remove every Google Fonts reference.

### 11.2 Create flow (`/new`)

1. Author enters the invite code and confirms a checkbox: they are 18 or older and making this for their adult partner.
2. Browser generates `E`, derives everything, calls `POST /api/books`.
3. Show both links with copy buttons and this warning, which must be acknowledged before continuing: "These links are the only keys. There is no password reset. If you lose the edit link, the book cannot be recovered by anyone, including the person who runs this site."
4. Offer "Email these to myself" as a `mailto:` link (no server involvement) and continue to the builder.

### 11.3 Reader (`/read`): porting the reference engine

`reference-engine/` is a working static reader. Open `chapter.html?c=demo` over a local HTTP server to see every module. `SCHEMA.md` documents the chapter JSON. Keep its look, feel, and behavior. Required changes:

1. **Data source.** Replace the `fetch('chapters/<id>/chapter.json')` loader with: derive keys from the fragment, fetch and decrypt `index.enc`, then fetch and decrypt the selected chapter.
2. **Photos.** Chapter JSON now references `photo: "<photoId>"` instead of `img: "<path>"`. Render `<img data-photo="...">` and resolve lazily: fetch `/d/<sid>/p/<id>.enc`, decrypt, `URL.createObjectURL`. Use an IntersectionObserver, keep an LRU of about 30 object URLs, revoke on eviction. This applies to memory cards, the lightbox, chapter covers, and the photo-reveal module.
3. **Hub.** `index.html` in the reference becomes the reader home: list chapters from the decrypted index, hide any whose `live` time is in the future.
4. **Local state keys.** Namespace `localStorage` by `sid` and chapter id (the reference namespaces by chapter id only). Remove the `window.storage` branch; it is a leftover from an earlier host.
5. **Clock.** Unlock times currently trust the device clock. Compute a skew from the `Date` header of the `index.enc` response and use `Date.now() + skew` everywhere.
6. **Personalization.** The monogram (`markSVG`) hard-codes two letter A shapes. Make it render two initials from the index (`initials: ["M","S"]`), or a neutral mark when unset. Who-said-it names already come from `vows.names`.
7. **Answers.** The share block (copy and SMS) stays. Add a primary "Send" button that encrypts the compiled answers plus raw state and calls `PUT .../responses/{chapterId}/{entryId}`. Send automatically when a quiz, challenge, reveal, or who-said-it completes. Debounce form sends by 2 seconds.
8. **Progress.** When an entry is opened, upload `_progress` (list of opened entry ids with timestamps), debounced by 5 seconds.
9. **Preview mode.** `?preview=1` (unlock everything, show reset) MUST only be honored when the page was opened with an edit secret. For readers it is ignored.
10. **CSP.** Move all inline `<script>` blocks into files. Inline `style=""` attributes are allowed by the policy.
11. **Map.** Load `geo.json` only when the map is first opened.
12. Drop the unused `song` field.

Rendering rule, non-negotiable: all author and reader text goes through `escapeHtml`. Never render user-supplied HTML or SVG. Drawings come only from the built-in `art.json` library.

Known behavior to preserve (each was a real bug fixed in the reference): the background re-render pauses while an overlay is open or a hold is in progress; hold buttons use pointer capture so finger drift does not cancel; the memory carousel keeps its scroll position across renders; unlock checks re-run on `visibilitychange`, `focus`, and `pageshow`.

### 11.4 Builder (`/edit`)

Mobile-friendly, single page, sections as tabs:

- **Book.** Title, subtitle, initials, reader link (copy button), danger zone (delete book, typed confirmation).
- **Chapters.** Create, rename, reorder, delete. Each has title, blurb, optional cover photo, optional `live` time.
- **Entries** (within a chapter). List grouped by day tab. Add and edit with a form per module type; an entry can combine modules exactly as in `SCHEMA.md`. Day labels are editable.
- **Scheduling.** Every time is picked as date, time, and an explicit IANA time zone (default: the author's zone, with a "reader will be in a different time zone" selector). Store epoch milliseconds. Show the result in both zones before saving. Time zone mistakes were the most common error in the original project, so make this unmissable.
- **Memories.** Multi-file upload, then per-photo title, date, caption, optional place name with latitude and longitude, optional "about this place" text. Choose first-batch size for timed release.
- **Preview.** Opens the reader with the edit secret and `?preview=1`.
- **Answers.** Per chapter: progress ("opened 4 of 10, last at 9:14 PM") and each entry's decrypted answers.
- **Ideas.** See 11.6.

Autosave with a 1.5 second debounce and a visible saved or saving state. On 409 (edited in another tab), refetch, show a notice, and do not overwrite silently.

### 11.5 Photo pipeline (author side)

1. Decode with `createImageBitmap` (respect EXIF orientation). If decode fails (some HEIC files outside Safari), show "convert this photo to JPEG and try again".
2. Before discarding metadata, read EXIF GPS and capture date if present and prefill the memory's date and coordinates inside the encrypted chapter. The uploaded image itself carries no metadata.
3. Resize to a maximum of 1600 px on the long edge and encode as JPEG at quality 0.85 via canvas (do not rely on WebP encoding; Safari support is inconsistent).
4. Encrypt, request a presigned POST, upload, then save the chapter.
5. Upload at most 3 at a time with per-file progress and retry.

### 11.6 Idea library

Static `assets/ideas.json`, rendered as filterable cards (by module type and by tone: sweet, funny, flirty). Each card has a title, the module it uses, a one-line pitch, two or three writing prompts, and an "Add to chapter" button that inserts a pre-filled entry with placeholder copy for the author to rewrite. Seed content is in Appendix A; expand it to about 40 cards in the same voice.

Content rule: the app and its idea library stay at suggestive-at-most. Authors write their own words, which the operator cannot see. Ship no explicit example copy.

## 12. Plaintext data model (before encryption)

**Index**

```json
{ "v": 1, "title": "For Sam", "subtitle": "a growing collection",
  "initials": ["M", "S"],
  "chapters": [
    { "id": "k3J9aQ2m", "title": "Aruba Trip", "blurb": "Thursday through Sunday.",
      "date": "December 2026", "coverPhoto": null, "live": 1796301000000 } ],
  "updatedAt": 1796214600000 }
```

**Chapter.** Exactly the structure in `reference-engine/SCHEMA.md`, with these changes: `memories[].img` becomes `memories[].photo` (a photo id); `reveal.img` becomes `reveal.photo`; add `"v": 1`; `vows.names` is required when `vows` is used.

**Response** (per entry): `{ "v": 1, "entryId": "...", "at": <epoch ms>, "text": "<compiled answers>", "state": { ...raw module state... } }`

**Progress:** `{ "v": 1, "opened": { "<entryId>": <epoch ms> } }`

## 13. Operator tooling

Python scripts under `scripts/`, run with the operator's AWS credentials:

- `invite.py create --max-books 2 --note "Mike"` prints a new random code once (store only its hash). Also `list` and `disable`.
- `stats.py` prints book count, total bytes, and per-book size by sid prefix. No content, since none is readable.
- `takedown.py <sid>` deletes a book by storage id, for abuse reports or a user who lost their link and wants the data gone.

## 14. Security checklist

- [ ] Secrets only ever in URL fragment and `localStorage`; never in path, query, cookies, or logs.
- [ ] No third-party requests. Verify with a Playwright test that fails on any request to a foreign origin (S3 upload host excepted).
- [ ] CSP as specified, no inline scripts, no `eval`.
- [ ] All user text escaped on render; no user HTML or SVG.
- [ ] Fresh random IV per encryption; AAD bound to object key.
- [ ] Token hashes compared in constant time; unknown sid and bad token indistinguishable.
- [ ] Presigned POST pins key, size range, and content type; 5 minute expiry.
- [ ] Function URL unreachable without the origin header.
- [ ] Data bucket has no public access and CloudFront can only read `d/*`.
- [ ] Lambda IAM role scoped to this table, this bucket's `d/*`, and invalidations on this distribution only.
- [ ] Delete paths remove objects, metadata, and CDN cache.

## 15. Tests and acceptance criteria

**Unit (Node, `node --test`):** HKDF vectors are stable; edit secret derives the same `sid` and `K_enc` as its view secret; encrypt then decrypt round-trips; decrypt fails on wrong key, wrong AAD, flipped byte, and bad magic.

**API (pytest with moto):** create with valid, invalid, exhausted, and disabled invites; duplicate sid rejected; edit token accepted and view token rejected on author routes; view token accepted on responses; rev conflict returns 409; quota and photo count enforced; size limits enforced; rate limit returns 429; delete removes everything; requests without the origin header rejected.

**End to end (Playwright, mobile viewport, against a local stack or a dev stage):**

1. Create a book, build a chapter with one entry of every module type and three photos, open the reader link in a fresh browser context, and verify every module renders and works.
2. Reader context cannot call any author route successfully.
3. A second book's reader cannot fetch or decrypt the first book's objects.
4. Sealed entries stay sealed until their time; advancing the clock unlocks them without reload.
5. Reader submits form answers; author sees them decrypted in the Answers tab.
6. Raw bytes fetched from `/d/...` contain none of the plaintext strings entered in the test.
7. No request leaves the app origin except the S3 photo upload.
8. Deleting the book makes every `/d/<sid>/...` URL return 403 or 404.

**Definition of done:** all tests pass, deployed to the EHF account, a README covering deploy, invite creation, and takedown, and a demo book created end to end on a real iPhone.

## 16. Milestones

| # | Deliverable |
|---|---|
| M0 | Repo recon, written plan, approval |
| M1 | `crypto.js` with unit tests |
| M2 | IaC stack: buckets, table, Lambda skeleton, CloudFront, headers; `/api/health` live |
| M3 | Full Lambda API with pytest suite |
| M4 | Reader port from `reference-engine/` running on encrypted data (seed a demo book with a script) |
| M5 | Create flow and builder (book, chapters, entries, scheduling, preview) |
| M6 | Photo pipeline and memories |
| M7 | Answers and progress, both directions |
| M8 | Idea library, operator scripts, end-to-end tests, README, deploy |

## 17. Known limitations and upgrade paths

Be accurate about these in the README and the UI. Do not overclaim.

- **The operator serves the code.** End-to-end encryption here means the operator cannot read content from storage, logs, or backups. A malicious operator could ship altered JavaScript that leaks keys. This is the standard limitation of web-delivered encryption.
- **Metadata is visible to the operator:** number of books, object counts and sizes, timestamps, hashed IPs.
- **Lost link means lost book.** By design there is no recovery.
- **Time locks are enforced in the browser.** A technical reader could decrypt a sealed entry early by reading the chapter object directly. Acceptable for a gift. Upgrade path: store each sealed entry as its own object under a non-CDN prefix and have Lambda release it only after its unlock time (unlock times would then be visible to the server).
- **Anyone holding a link has access.** Optional upgrade: a PIN mixed into key derivation (PBKDF2 or Argon2 over the PIN, combined with `V`).
- **AI idea generation** (later, optional): a `/api/ideas` route calling Amazon Bedrock with a small model, rate limited per book, sending only the author's typed prompt and never book content.
- **Scale.** Everything is pay-per-use, so cost tracks usage. Rough guide: 100 active books is well under 1 USD per month; 10,000 books at about 100 MB each is roughly 1 TB of S3, about 23 USD per month before transfer. Revisit at that point: S3 Intelligent-Tiering, inactivity expiry, per-invite quotas, and WAF rate rules. The single Lambda and single table need no redesign at that size.

## Appendix A: idea library seed cards

Format: **Title** (module, tone). Pitch. Prompts.

1. **The opening letter** (text, sweet). Tell them why you made this. Prompts: What made you want to do this now? What do you hope they feel by the end?
2. **The serialized letter** (text across several entries, sweet). One long letter split into parts that arrive over the trip. Prompts: How you met; a moment you knew; what you want next.
3. **How well do you know me** (quiz, funny). Multiple choice about you, with a custom reaction to each wrong answer. Prompts: Your favorite memory of them; your go-to order; the thing you would never admit.
4. **Settle it with math** (timed challenge, funny). A trick question decides an old argument, and you win either way. Prompts: Which argument? What do you say if they are right? What do you say if they are wrong?
5. **Who said it** (who-said-it, sweet). Lines from your vows, texts, or cards; they guess the author. Prompts: Six lines, mixed between you.
6. **Hold it** (hold to reveal, flirty). They hold a button for a number of seconds that means something. Prompts: Why that number? What appears when it opens?
7. **The mirror moment** (text plus hold, flirty). Send them to a mirror first, then reveal what you see when you look at them. Prompts: What should they notice? What do you notice?
8. **Guess what I said** (guess then reveal, flirty or sweet). Questions about how you see them; they guess, then see your answer. Prompts: What do you notice first? When did they last stop you mid-sentence?
9. **The intake form** (form, funny). A mock official form for something unofficial. Prompts: What is the form for? What are the absurd options? What happens when it is complete?
10. **Open before midnight** (expiring entry, flirty). A note that disappears if not opened in time. Prompts: What is worth staying up for? What does the expired message say?
11. **Countdown home** (countdown, sweet). A live clock to the moment you see each other. Prompts: What happens at zero? What changes as it gets close?
12. **Name that day** (photo reveal, funny). A photo zooms out slowly while a clock runs; faster guesses get better grades. Prompts: Which photo is hard at first and obvious at the end? What words must the right answer contain?
13. **Then and now** (memories, sweet). Two photos from the same place years apart. Prompts: What changed? What did not?
14. **The map of us** (memories with places, sweet). Pin every photo so the map fills in over the trip. Prompts: Which place surprises them? Which pin has the best story?
15. **Caption contest** (memories, funny). Captions written as if you were annoyed, proud, or reporting for the news. Prompts: Which photo deserves a headline?
16. **The one-liner** (text, any tone). A single sentence timed for a specific moment in their day. Prompts: Where will they be at that minute? What would make them laugh there?
17. **A small dare** (text, flirty). One tiny thing to do that takes under a minute and needs no reply. Prompts: Order something; wear something; notice something.
18. **Picture this** (text, flirty). Describe a scene set exactly where they are right now. Prompts: What can they see from there? Where are you in the scene?
19. **The past-me roast** (bullets, funny). A list of reasons the earlier version of you did not deserve them. Prompts: What were you bad at? What have you fixed?
20. **What is coming** (bullets, sweet). The trips and plans ahead, for the last day. Prompts: What is booked? What is still a dream?
21. **Thank you for** (bullets, sweet). Specific, unglamorous things they do. Prompts: What do they do that nobody sees?
22. **The schedule tease** (any, flirty). Tell them when the next one arrives and nothing else. Prompts: How much can you hint without giving it away?
23. **Sass lines** (settings, funny). The messages shown when they tap something still sealed. Prompts: What would you say if you caught them peeking?
24. **The last entry** (text plus countdown, sweet). End by pointing forward, not back. Prompts: What is the first thing you will do together? What do you want them to remember from this?

## Appendix B: trust copy for the UI

Use this wording (or close to it) on the create page and in an "About privacy" link:

> Everything you write and every photo you add is encrypted on your device before it is uploaded. The key is part of your link and is never sent to the server. The person who runs this site stores scrambled data and cannot read it. Two things to know: your links are the only keys, so if you lose them your book is gone for good; and anyone you give a link to can open it, so share it only with your partner.
