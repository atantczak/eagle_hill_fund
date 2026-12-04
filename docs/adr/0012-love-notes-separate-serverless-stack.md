# ADR-0012 — Love Notes is a separate, serverless, end-to-end-encrypted stack

- **Status:** Accepted
- **Date:** 2026-12-04

## Context

Love Notes (a private app for writing time-locked letters to a partner) is unrelated
to the fund's research, but is hosted in the same AWS account and kept in this
repository so there is one place to deploy from. It stores intimate content for people
other than Andrew, so two things matter more than anything else: the operator must not
be able to read it, and it must cost almost nothing while idle.

## Decision

- **Its own everything.** Code under `apps/love_notes/`, infrastructure under
  `infra/aws/love_notes/terraform` with its own state key
  (`terraform/love-notes.tfstate`). It references no resource of the research site or
  the daily report, and can be destroyed without touching them.
- **Encrypt in the browser; keys only in the link fragment.** AES-256-GCM, keys derived
  with HKDF from a random secret that lives after the `#` of the link. The server
  stores ciphertext and the hashes of two access tokens. No accounts.
- **Reads skip the API.** CloudFront serves ciphertext straight from S3; one Lambda
  behind a Function URL handles writes; a DynamoDB on-demand table holds metadata
  (token hashes, invite caps, storage counters, rate limits). Nothing bills per hour.
- **No build step, no third parties.** Plain ES modules, self-hosted fonts, and a
  Content-Security-Policy that forbids inline script and every foreign origin except
  the data bucket (for presigned uploads of encrypted photos).
- **Invite codes gate creation**, issued from a CLI; takedown by storage id is a CLI
  too.

## Consequences

- A lost edit link is unrecoverable, by design; the UI says so before continuing.
- Time locks are enforced by the client. They are a feature of the experience, not a
  security boundary, and the README says so.
- The repository gains its first JavaScript test tooling (Playwright, in
  `apps/love_notes/` only). Python tooling and the `var/` convention are unaffected:
  the app writes nothing under `var/`.
