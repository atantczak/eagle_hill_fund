output "app_url" {
  description = "Where the app lives."
  value       = local.use_domain ? "https://${var.custom_domain}" : "https://${aws_cloudfront_distribution.app.domain_name}"
}

output "cloudfront_domain" {
  description = "Point a CNAME for custom_domain here."
  value       = aws_cloudfront_distribution.app.domain_name
}

output "distribution_id" {
  value = aws_cloudfront_distribution.app.id
}

output "app_bucket" {
  value = aws_s3_bucket.app.bucket
}

output "data_bucket" {
  value = aws_s3_bucket.data.bucket
}

output "table_name" {
  value = aws_dynamodb_table.meta.name
}

output "function_name" {
  value = aws_lambda_function.api.function_name
}
