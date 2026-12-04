variable "region" {
  description = "AWS region (the EHF account's resources live in us-east-1)."
  type        = string
  default     = "us-east-1"
}

variable "name" {
  description = "Base name for every resource."
  type        = string
  default     = "love-notes"
}

variable "stage" {
  description = "prod, or a name for a separate copy of the stack (use a separate Terraform workspace too)."
  type        = string
  default     = "prod"
}

variable "custom_domain" {
  description = "Optional hostname for the app (for example notes.example.com). Empty: the plain CloudFront URL."
  type        = string
  default     = ""
}

variable "acm_cert_arn" {
  description = "ACM certificate (us-east-1) covering custom_domain. Required when custom_domain is set."
  type        = string
  default     = ""
}

variable "default_quota_bytes" {
  description = "Photo storage allowed per book (300 MiB)."
  type        = number
  default     = 314572800
}

variable "lambda_runtime" {
  type    = string
  default = "python3.13"
}

variable "lambda_reserved_concurrency" {
  description = "Cap on concurrent API executions (a cost guardrail). -1 removes the cap, for accounts whose limit is too low to reserve from."
  type        = number
  default     = 20
}

variable "log_retention_days" {
  type    = number
  default = 30
}

variable "alert_email" {
  description = "Where the monthly budget alert goes. Empty: no budget is created."
  type        = string
  default     = ""
}

variable "budget_usd" {
  description = "Monthly cost, for resources tagged Project=love-notes, above which alert_email is notified."
  type        = number
  default     = 5
}
