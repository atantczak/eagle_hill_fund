# Cost guardrail: an email when this stack's month-to-date cost passes budget_usd.
# The filter is the Project tag every resource here carries. For it to match,
# "Project" must be an activated cost allocation tag in Billing (a one-time
# account setting; see the README). Until it is, the budget simply reads zero.
resource "aws_budgets_budget" "monthly" {
  count        = var.alert_email == "" ? 0 : 1
  name         = "${local.name}-monthly"
  budget_type  = "COST"
  limit_amount = tostring(var.budget_usd)
  limit_unit   = "USD"
  time_unit    = "MONTHLY"

  cost_filter {
    name   = "TagKeyValue"
    values = ["user:Project$love-notes"]
  }

  notification {
    comparison_operator        = "GREATER_THAN"
    threshold                  = 100
    threshold_type             = "PERCENTAGE"
    notification_type          = "ACTUAL"
    subscriber_email_addresses = [var.alert_email]
  }
}
