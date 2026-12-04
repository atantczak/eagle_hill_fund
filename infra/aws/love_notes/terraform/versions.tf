terraform {
  required_version = ">= 1.10"

  required_providers {
    aws = {
      source  = "hashicorp/aws"
      version = "~> 6.0"
    }
    archive = {
      source  = "hashicorp/archive"
      version = "~> 2.4"
    }
    random = {
      source  = "hashicorp/random"
      version = "~> 3.6"
    }
  }

  # Same state bucket as the other EHF stacks, its own key: Love Notes can be
  # changed or destroyed without touching the daily report or the site.
  backend "s3" {
    bucket       = "ehf-results-286016340145"
    key          = "terraform/love-notes.tfstate"
    region       = "us-east-1"
    use_lockfile = true
  }
}

provider "aws" {
  region = var.region

  default_tags {
    tags = {
      Project   = "love-notes"
      ManagedBy = "terraform"
      Repo      = "eagle_hill_fund/infra/aws/love_notes/terraform"
    }
  }
}

data "aws_caller_identity" "current" {}

locals {
  account_id = data.aws_caller_identity.current.account_id
  # "love-notes" in prod, "love-notes-dev" for any other stage.
  name        = var.stage == "prod" ? var.name : "${var.name}-${var.stage}"
  app_bucket  = "${local.name}-app-${local.account_id}"
  data_bucket = "${local.name}-data-${local.account_id}"
  app_dir     = "${path.module}/../../../../apps/love_notes"
  use_domain  = var.custom_domain != ""
  # Where the browser sends presigned photo uploads: the one foreign host in the CSP.
  upload_hosts = [
    "https://${local.data_bucket}.s3.${var.region}.amazonaws.com",
    "https://${local.data_bucket}.s3.amazonaws.com",
  ]
}
