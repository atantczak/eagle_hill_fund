#!/usr/bin/env bash
# Deploy Love Notes: the stack, then the static site, then a smoke test.
#
#   infra/aws/love_notes/deploy.sh            # terraform apply (asks), sync web/, invalidate, smoke
#   infra/aws/love_notes/deploy.sh --web      # only re-upload apps/love_notes/web and invalidate
#
# Credentials: the standard AWS chain; the repo .env is loaded if present.
set -euo pipefail

HERE="$(cd "$(dirname "$0")" && pwd)"
ROOT="$(cd "$HERE/../../.." && pwd)"
PY="${PYTHON:-$ROOT/.venv311/bin/python}"

if [ -f "$ROOT/.env" ]; then
  set -a
  # shellcheck disable=SC1091
  . "$ROOT/.env"
  set +a
fi

if [ "${1:-}" != "--web" ]; then
  ( cd "$HERE/terraform" && terraform init -input=false && terraform apply )
fi
"$PY" "$HERE/ops.py" sync
"$PY" "$HERE/ops.py" smoke
echo "App: $("$PY" "$HERE/ops.py" url)"
