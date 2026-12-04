# Love Notes

A small, private web app. An author writes a "book" of time-locked letters, games and
photos for their partner; the partner opens it from a link on their phone. Each entry
stays sealed until its moment arrives.

It lives in this repository because it shares the Eagle Hill Fund AWS account. It shares
nothing else: its own stack, its own buckets, its own CloudFront distribution, and no
code in common with the research library.

The full specification is [`docs/SPEC.md`](docs/SPEC.md). The design it was ported
from, with all personal content removed, is in [`reference-engine/`](reference-engine/).

## How privacy works

Everything an author writes and every photo they add is encrypted in their browser
before it is uploaded (AES-256-GCM). The key is derived from a random secret that
exists only in the link, after the `#`. Browsers never send that part of a link to a
server, so the key never reaches AWS. What is stored is ciphertext, and the person who
runs the site cannot read it.

There are two links per book:

| Link | Looks like | Can do |
|---|---|---|
| Edit | `/edit#e.<secret>` | Everything: write, add photos, read answers, delete the book |
| Reader | `/read#v.<secret>` | Read the book and send answers back |

The reader secret is derived from the edit secret by a one-way function, so the edit
link can always produce the reader link and never the reverse. The server holds only
hashes of two access tokens, which decide who may write; they cannot decrypt anything.

There are no accounts, no passwords and no email. **The links are the only keys.** A
lost edit link cannot be recovered by anyone.

## Layout

```
apps/love_notes/
  web/                 the static site (plain ES modules, no build step)
    js/crypto.js         key derivation and the encrypted envelope
    js/reader/           the reader (ported from reference-engine/)
    js/builder/          the author's builder
    assets/ideas.json    the idea library (43 cards)
  api/handler.py       the write API: one Lambda, boto3 only
  dev/server.py        the whole stack on your laptop (the real handler over moto)
  scripts/             operator tools: invite.py, stats.py, takedown.py, seed_demo.mjs
  tests/               unit (node), api (pytest + moto), e2e (Playwright)
infra/aws/love_notes/
  terraform/           the stack
  deploy.sh, ops.py    apply, upload the site, smoke-test
```

## Run it locally

```bash
.venv311/bin/python apps/love_notes/dev/server.py        # http://127.0.0.1:8787
```

Open `http://127.0.0.1:8787/new` and use the invite code `DEV-INVITE`. Nothing touches
AWS: S3 and DynamoDB are in-memory mocks, and everything is gone when the server stops.
`node apps/love_notes/scripts/seed_demo.mjs` creates a demo book with one entry of
every kind and prints its links.

## Tests

```bash
node --test 'apps/love_notes/tests/unit/*.test.mjs'                          # crypto, model, time zones
.venv311/bin/python -m pytest apps/love_notes/tests/api -q                   # the API against moto
cd apps/love_notes && npm install && npx playwright install chromium webkit  # once
cd apps/love_notes && npx playwright test                                    # end to end
```

The end-to-end suite runs on iPhone-sized WebKit and Android-sized Chromium. It builds
a book through the UI, reads it in a separate browser, and then checks from outside
that stored bytes contain no plaintext, that a reader link cannot use any author
route, that a second book cannot read or change the first, that no request leaves the
app's origin other than the encrypted photo upload, and that deleting a book removes
every object.

## Deploy

Needs Terraform 1.10 or newer and AWS credentials for the account (the repo `.env` is
read if present).

```bash
infra/aws/love_notes/deploy.sh          # terraform apply (asks first), upload web/, invalidate, smoke test
infra/aws/love_notes/deploy.sh --web    # after changing only apps/love_notes/web
```

The app is then at the `app_url` Terraform prints (a `*.cloudfront.net` address).

**What gets created** (28 resources, all tagged `Project=love-notes`): two private S3
buckets (site, ciphertext), one DynamoDB on-demand table, one Lambda with a Function
URL, one CloudFront distribution with its policies and two edge functions, an IAM role,
a log group, one SSM parameter, and a $5 monthly budget alert. Nothing bills by the
hour; with no traffic the cost is a few cents a month.

**Custom domain (optional).** Request an ACM certificate in us-east-1 for the hostname,
then set `custom_domain` and `acm_cert_arn` in `terraform/terraform.tfvars`, apply, and
point a CNAME at the `cloudfront_domain` output.

**Budget alert.** The alert filters on the `Project` tag. For it to see any cost,
activate `Project` once under Billing → Cost allocation tags (it appears there a day or
so after the first resources exist).

**If apply fails on Lambda concurrency.** New accounts can have a concurrency limit too
low to reserve from. Set `lambda_reserved_concurrency = -1` in `terraform.tfvars` and
apply again; the per-book and per-address rate limits still hold.

## Operating it

All three scripts read the stack's names from `terraform output` (or from `TABLE_NAME`,
`DATA_BUCKET` and `DISTRIBUTION_ID` in the environment).

```bash
PY=.venv311/bin/python
$PY apps/love_notes/scripts/invite.py create --max-books 2 --note "for Mike"
$PY apps/love_notes/scripts/invite.py list
$PY apps/love_notes/scripts/invite.py disable <code or id>
$PY apps/love_notes/scripts/stats.py
$PY apps/love_notes/scripts/takedown.py <sid>
```

- **Invite codes** are the only way to create a book. `create` prints the code once;
  only its hash is stored. `--max-books` is how many books that code can create.
- **Stats** shows the count of books and how much each stores. It reads metadata only.
- **Takedown** deletes a book by its storage id (`sid`): every object, the CDN cache and
  the record. It is for abuse reports and for people who lost their link and want the
  data gone. The `sid` is the 22-character id in the book's storage path; `stats.py`
  shows the first six characters, and a user can read the whole of theirs from the
  address of any `/d/<sid>/…` request the reader page makes.

Authors can delete their own book from the builder's Book tab.

## What the operator can and cannot see

Cannot see: titles, letters, captions, photos, answers, names, or either link.

Can see: how many books exist, when each was created and last written, how many
objects and bytes each holds, which invite created it, and CloudFront/Lambda request
metadata (times and sizes). The rate-limit counters hold a salted hash of the
caller's address that expires within a day, never the address itself. Lambda
logs record the route, the status and the first six characters of the `sid`; never
request bodies, tokens or full ids. CloudFront access logging is off.

## Limitations

- **Time locks are enforced in the browser.** A sealed entry's ciphertext is already
  downloadable by anyone holding the reader link, and a determined reader with developer
  tools could decrypt it early. The locks are part of the fun, not a security boundary.
  The clock follows the server's time, so changing the phone's clock does not help.
- **A link is the key.** Anyone the reader link is forwarded to can read the book, and
  it cannot be revoked short of deleting the book. A lost edit link means the book can
  no longer be edited or deleted by its author (the operator can still take it down by
  `sid`).
- **Trust in the code served.** As with any web app that encrypts in the browser, the
  guarantee depends on the site serving honest JavaScript. The Content-Security-Policy
  forbids inline scripts and every third-party origin, and there is no build step, so
  what is in `web/` is what runs.
- **One author at a time.** Two tabs editing the same thing do not merge; the second
  save is refused and that tab reloads the newer copy.
- **Photos** are resized to 1600 px on the long side and re-encoded as JPEG with all
  metadata removed (date and place are read first to prefill the encrypted caption
  fields). Formats the browser cannot decode (HEIC outside Safari, for instance) are
  rejected with a request to convert to JPEG. 300 MB and 500 photos per book.
- **Photo requests.** An entry can ask the reader to send a photo back. It is resized,
  stripped and encrypted on the reader's phone exactly like the author's photos, counts
  against the book's storage, and shows up in the author's Answers tab, where the author
  can delete it. A reader link can add at most 60 photos to a book and can never replace
  or delete a photo it did not upload.
- **Answers and progress** can be overwritten by anyone holding the reader link. They
  are for fun, not evidence.
- **Not for children.** Authors confirm they and their reader are adults. The idea
  library is suggestive at most; what people write themselves is theirs and unreadable
  by the operator.
