"""Shared plumbing for the operator scripts: find the deployed stack, load the handler.

Configuration comes from the environment (TABLE_NAME, DATA_BUCKET, DISTRIBUTION_ID)
or, when those are unset, from `terraform output` in infra/aws/love_notes/terraform.
Credentials are the operator's own, through the standard AWS chain (the repo's
.env is loaded first, as infra/aws/ops.py does).
"""

from __future__ import annotations

import importlib.util
import json
import os
import subprocess
import sys
from pathlib import Path
from typing import Any

APP = Path(__file__).resolve().parents[1]
REPO = APP.parents[1]
TERRAFORM_DIR = REPO / "infra" / "aws" / "love_notes" / "terraform"

_OUTPUTS = {
    "TABLE_NAME": "table_name",
    "DATA_BUCKET": "data_bucket",
    "DISTRIBUTION_ID": "distribution_id",
}


def configure() -> dict[str, str]:
    """Fill TABLE_NAME / DATA_BUCKET / DISTRIBUTION_ID in os.environ; return them."""
    try:  # same convention as infra/aws/ops.py: the repo .env may hold the AWS keys
        from dotenv import load_dotenv

        load_dotenv(REPO / ".env")
    except ImportError:
        pass
    missing = [k for k in _OUTPUTS if not os.environ.get(k)]
    if missing:
        try:
            raw = subprocess.run(
                ["terraform", "output", "-json"],
                cwd=TERRAFORM_DIR,
                check=True,
                capture_output=True,
                text=True,
            ).stdout
            outputs = json.loads(raw)
        except (OSError, subprocess.CalledProcessError, ValueError) as err:
            sys.exit(
                f"Set {', '.join(missing)} or run from a checkout where "
                f"`terraform output` works in {TERRAFORM_DIR} ({err})."
            )
        for key in missing:
            value = outputs.get(_OUTPUTS[key], {}).get("value")
            if not value:
                sys.exit(f"terraform has no output {_OUTPUTS[key]!r}; is the stack applied?")
            os.environ[key] = str(value)
    os.environ.setdefault("AWS_DEFAULT_REGION", "us-east-1")
    # The handler insists on this one; the scripts never serve requests.
    os.environ.setdefault("ORIGIN_VERIFY_SECRET", "unused-by-operator-scripts")
    return {k: os.environ[k] for k in _OUTPUTS}


def load_handler() -> Any:
    spec = importlib.util.spec_from_file_location("love_notes_handler", APP / "api" / "handler.py")
    assert spec and spec.loader
    module = importlib.util.module_from_spec(spec)
    sys.modules["love_notes_handler"] = module
    spec.loader.exec_module(module)
    return module
