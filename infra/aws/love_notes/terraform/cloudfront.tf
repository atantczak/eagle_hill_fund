# One distribution, three behaviours:
#   /api/*   -> Lambda Function URL (writes; never cached)
#   /d/*     -> data bucket (ciphertext; GET and HEAD only)
#   default  -> app bucket (static HTML, JS, CSS, fonts)
# This is a new distribution. The existing static site (E3AK46HKLNQGW3) and the
# eaglehillfund.com stack are not referenced anywhere in this stack.

resource "aws_cloudfront_origin_access_control" "s3" {
  name                              = "${local.name}-s3"
  origin_access_control_origin_type = "s3"
  signing_behavior                  = "always"
  signing_protocol                  = "sigv4"
}

data "aws_cloudfront_cache_policy" "disabled" {
  name = "Managed-CachingDisabled"
}

# Everything the viewer sent (including Authorization) except Host, which must be
# the Function URL's own hostname.
data "aws_cloudfront_origin_request_policy" "all_viewer_except_host" {
  name = "Managed-AllViewerExceptHostHeader"
}

# Honour each object's own Cache-Control: index, chapters and answers are
# "no-cache" (always revalidated), photos are immutable for 30 days.
resource "aws_cloudfront_cache_policy" "data" {
  name        = "${local.name}-data"
  min_ttl     = 0
  default_ttl = 0
  max_ttl     = 31536000
  parameters_in_cache_key_and_forwarded_to_origin {
    cookies_config {
      cookie_behavior = "none"
    }
    headers_config {
      header_behavior = "none"
    }
    query_strings_config {
      query_string_behavior = "none"
    }
    enable_accept_encoding_gzip   = false # ciphertext does not compress
    enable_accept_encoding_brotli = false
  }
}

resource "aws_cloudfront_cache_policy" "app" {
  name        = "${local.name}-app"
  min_ttl     = 0
  default_ttl = 300
  max_ttl     = 31536000
  parameters_in_cache_key_and_forwarded_to_origin {
    cookies_config {
      cookie_behavior = "none"
    }
    headers_config {
      header_behavior = "none"
    }
    query_strings_config {
      query_string_behavior = "none"
    }
    enable_accept_encoding_gzip   = true
    enable_accept_encoding_brotli = true
  }
}

# /read, /edit, /new, /privacy -> the .html object. The secret is in the URL
# fragment, which never reaches CloudFront.
resource "aws_cloudfront_function" "rewrite" {
  name    = "${local.name}-rewrite"
  runtime = "cloudfront-js-2.0"
  comment = "Extensionless paths to .html"
  publish = true
  code    = <<-JS
    function handler(event) {
      var request = event.request;
      var uri = request.uri;
      if (uri === '/' || uri === '') {
        request.uri = '/index.html';
      } else if (uri.lastIndexOf('.') <= uri.lastIndexOf('/')) {
        request.uri = (uri.charAt(uri.length - 1) === '/' ? uri.slice(0, -1) : uri) + '.html';
      }
      return request;
    }
  JS
}

# The API rate-limits book creation per address. CloudFront's own viewer-address
# header cannot be forwarded without also forwarding Host, so set one here; a
# value sent by the client is overwritten.
resource "aws_cloudfront_function" "viewer_ip" {
  name    = "${local.name}-viewer-ip"
  runtime = "cloudfront-js-2.0"
  comment = "Pass the viewer address to the API"
  publish = true
  code    = <<-JS
    function handler(event) {
      var request = event.request;
      request.headers['x-ln-viewer-ip'] = { value: event.viewer.ip };
      delete request.headers['x-origin-verify'];
      return request;
    }
  JS
}

resource "aws_cloudfront_response_headers_policy" "security" {
  name = "${local.name}-security"

  security_headers_config {
    strict_transport_security {
      access_control_max_age_sec = 31536000
      include_subdomains         = true
      override                   = true
    }
    referrer_policy {
      referrer_policy = "no-referrer"
      override        = true
    }
    content_type_options {
      override = true
    }
    # The content key lives in the page, so any script injection is a key theft:
    # no inline scripts, no eval, no third-party origins. The only foreign host is
    # the data bucket, for presigned photo uploads.
    content_security_policy {
      override = true
      content_security_policy = join("; ", [
        "default-src 'none'",
        "script-src 'self'",
        "style-src 'self'",
        "style-src-attr 'unsafe-inline'",
        "img-src 'self' blob: data:",
        "font-src 'self'",
        "connect-src 'self' ${join(" ", local.upload_hosts)}",
        "base-uri 'none'",
        "form-action 'none'",
        "frame-ancestors 'none'",
      ])
    }
  }

  custom_headers_config {
    items {
      header   = "X-Robots-Tag"
      value    = "noindex, nofollow"
      override = true
    }
    items {
      header   = "Permissions-Policy"
      value    = "geolocation=(), camera=(), microphone=()"
      override = true
    }
  }
}

resource "aws_cloudfront_distribution" "app" {
  enabled             = true
  comment             = local.name
  is_ipv6_enabled     = true
  http_version        = "http2and3"
  price_class         = "PriceClass_100"
  default_root_object = "index.html"
  aliases             = local.use_domain ? [var.custom_domain] : []

  origin {
    origin_id                = "app"
    domain_name              = aws_s3_bucket.app.bucket_regional_domain_name
    origin_access_control_id = aws_cloudfront_origin_access_control.s3.id
  }

  origin {
    origin_id                = "data"
    domain_name              = aws_s3_bucket.data.bucket_regional_domain_name
    origin_access_control_id = aws_cloudfront_origin_access_control.s3.id
  }

  origin {
    origin_id   = "api"
    domain_name = trimsuffix(trimprefix(aws_lambda_function_url.api.function_url, "https://"), "/")
    custom_origin_config {
      http_port              = 80
      https_port             = 443
      origin_protocol_policy = "https-only"
      origin_ssl_protocols   = ["TLSv1.2"]
    }
    custom_header {
      name  = "x-origin-verify"
      value = random_password.origin_verify.result
    }
  }

  default_cache_behavior {
    target_origin_id           = "app"
    viewer_protocol_policy     = "redirect-to-https"
    allowed_methods            = ["GET", "HEAD"]
    cached_methods             = ["GET", "HEAD"]
    compress                   = true
    cache_policy_id            = aws_cloudfront_cache_policy.app.id
    response_headers_policy_id = aws_cloudfront_response_headers_policy.security.id
    function_association {
      event_type   = "viewer-request"
      function_arn = aws_cloudfront_function.rewrite.arn
    }
  }

  ordered_cache_behavior {
    path_pattern               = "/api/*"
    target_origin_id           = "api"
    viewer_protocol_policy     = "https-only"
    allowed_methods            = ["GET", "HEAD", "OPTIONS", "PUT", "POST", "PATCH", "DELETE"]
    cached_methods             = ["GET", "HEAD"]
    compress                   = false
    cache_policy_id            = data.aws_cloudfront_cache_policy.disabled.id
    origin_request_policy_id   = data.aws_cloudfront_origin_request_policy.all_viewer_except_host.id
    response_headers_policy_id = aws_cloudfront_response_headers_policy.security.id
    function_association {
      event_type   = "viewer-request"
      function_arn = aws_cloudfront_function.viewer_ip.arn
    }
  }

  ordered_cache_behavior {
    path_pattern               = "/d/*"
    target_origin_id           = "data"
    viewer_protocol_policy     = "https-only"
    allowed_methods            = ["GET", "HEAD"]
    cached_methods             = ["GET", "HEAD"]
    compress                   = false
    cache_policy_id            = aws_cloudfront_cache_policy.data.id
    response_headers_policy_id = aws_cloudfront_response_headers_policy.security.id
  }

  # Do not hold on to "not there" answers: an object written a moment after a
  # miss (or deleted a moment ago) must be seen as it is now.
  custom_error_response {
    error_code            = 403
    error_caching_min_ttl = 0
  }
  custom_error_response {
    error_code            = 404
    error_caching_min_ttl = 0
  }

  restrictions {
    geo_restriction {
      restriction_type = "none"
    }
  }

  viewer_certificate {
    cloudfront_default_certificate = local.use_domain ? null : true
    acm_certificate_arn            = local.use_domain ? var.acm_cert_arn : null
    ssl_support_method             = local.use_domain ? "sni-only" : null
    minimum_protocol_version       = local.use_domain ? "TLSv1.2_2021" : "TLSv1"
  }

  # Standard logging stays off (no logging_config): nothing about who reads what
  # is kept at the edge.
}
