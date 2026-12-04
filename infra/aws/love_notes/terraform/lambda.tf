# The write API: one function, boto3 only, so the package is the one source file.

data "archive_file" "api" {
  type        = "zip"
  source_file = "${local.app_dir}/api/handler.py"
  output_path = "${path.module}/.build/api.zip"
}

# CloudFront adds this header on the /api/* origin and the function rejects
# requests without it, so the Function URL cannot be called directly.
resource "random_password" "origin_verify" {
  length  = 48
  special = false
}

resource "aws_cloudwatch_log_group" "api" {
  name              = "/aws/lambda/${local.name}-api"
  retention_in_days = var.log_retention_days
}

data "aws_iam_policy_document" "assume_lambda" {
  statement {
    actions = ["sts:AssumeRole"]
    principals {
      type        = "Service"
      identifiers = ["lambda.amazonaws.com"]
    }
  }
}

resource "aws_iam_role" "api" {
  name               = "${local.name}-api"
  assume_role_policy = data.aws_iam_policy_document.assume_lambda.json
}

# Least privilege: this table, this bucket's d/* prefix, invalidations on this
# distribution, and its own log group.
data "aws_iam_policy_document" "api" {
  statement {
    sid       = "Logs"
    actions   = ["logs:CreateLogStream", "logs:PutLogEvents"]
    resources = ["${aws_cloudwatch_log_group.api.arn}:*"]
  }
  statement {
    sid = "Metadata"
    actions = [
      "dynamodb:GetItem",
      "dynamodb:PutItem",
      "dynamodb:UpdateItem",
      "dynamodb:DeleteItem",
    ]
    resources = [aws_dynamodb_table.meta.arn]
  }
  statement {
    sid       = "Ciphertext"
    actions   = ["s3:PutObject", "s3:GetObject", "s3:DeleteObject"]
    resources = ["${aws_s3_bucket.data.arn}/d/*"]
  }
  statement {
    sid       = "ListCiphertext"
    actions   = ["s3:ListBucket"]
    resources = [aws_s3_bucket.data.arn]
    condition {
      test     = "StringLike"
      variable = "s3:prefix"
      values   = ["d/*"]
    }
  }
  statement {
    sid       = "InvalidateDeleted"
    actions   = ["cloudfront:CreateInvalidation"]
    resources = [aws_cloudfront_distribution.app.arn]
  }
  statement {
    sid       = "ReadDistributionId"
    actions   = ["ssm:GetParameter"]
    resources = [aws_ssm_parameter.distribution_id.arn]
  }
}

resource "aws_iam_role_policy" "api" {
  name   = "${local.name}-api"
  role   = aws_iam_role.api.id
  policy = data.aws_iam_policy_document.api.json
}

resource "aws_lambda_function" "api" {
  function_name    = "${local.name}-api"
  role             = aws_iam_role.api.arn
  runtime          = var.lambda_runtime
  architectures    = ["arm64"]
  handler          = "handler.handler"
  filename         = data.archive_file.api.output_path
  source_code_hash = data.archive_file.api.output_base64sha256
  memory_size      = 256
  timeout          = 10

  reserved_concurrent_executions = var.lambda_reserved_concurrency

  environment {
    variables = {
      TABLE_NAME           = aws_dynamodb_table.meta.name
      DATA_BUCKET          = aws_s3_bucket.data.bucket
      ORIGIN_VERIFY_SECRET = random_password.origin_verify.result
      DEFAULT_QUOTA_BYTES  = tostring(var.default_quota_bytes)
      # The distribution's origin is this function's URL, so its id cannot be an
      # environment variable here without a cycle; the function reads a parameter.
      DISTRIBUTION_PARAM = "/${local.name}/distribution-id"
    }
  }

  depends_on = [aws_cloudwatch_log_group.api]
}

resource "aws_lambda_function_url" "api" {
  function_name      = aws_lambda_function.api.function_name
  authorization_type = "NONE"
}

# A public Function URL needs both permissions. The URL is unguessable but not
# secret; what protects it is the origin header check in the handler.
resource "aws_lambda_permission" "url" {
  statement_id           = "FunctionURLAllowPublicAccess"
  action                 = "lambda:InvokeFunctionUrl"
  function_name          = aws_lambda_function.api.function_name
  principal              = "*"
  function_url_auth_type = "NONE"
}

resource "aws_lambda_permission" "url_invoke" {
  statement_id             = "FunctionURLAllowInvoke"
  action                   = "lambda:InvokeFunction"
  function_name            = aws_lambda_function.api.function_name
  principal                = "*"
  invoked_via_function_url = true
}

resource "aws_ssm_parameter" "distribution_id" {
  name  = "/${local.name}/distribution-id"
  type  = "String"
  value = aws_cloudfront_distribution.app.id
}
