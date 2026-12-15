locals {
  ingest_function_name = "snowpack-ingest"
}

resource "aws_cloudwatch_log_group" "ingest" {
  name              = "/aws/lambda/${local.ingest_function_name}"
  retention_in_days = 14
}

data "aws_iam_policy_document" "ingest_assume_role" {
  statement {
    actions = ["sts:AssumeRole"]

    principals {
      type        = "Service"
      identifiers = ["lambda.amazonaws.com"]
    }
  }
}

resource "aws_iam_role" "ingest" {
  name               = "snowpack-ingest-role"
  assume_role_policy = data.aws_iam_policy_document.ingest_assume_role.json
}

data "aws_iam_policy_document" "ingest_permissions" {
  statement {
    actions   = ["dynamodb:PutItem"]
    resources = [aws_dynamodb_table.readings.arn]
  }
  statement {
    actions   = ["sqs:ReceiveMessage", "sqs:DeleteMessage", "sqs:GetQueueAttributes"]
    resources = [aws_sqs_queue.readings.arn]
  }
  statement {
    actions   = ["logs:CreateLogStream", "logs:PutLogEvents"]
    resources = ["${aws_cloudwatch_log_group.ingest.arn}:*"]
  }
}

resource "aws_iam_role_policy" "ingest" {
  policy = data.aws_iam_policy_document.ingest_permissions.json
  role   = aws_iam_role.ingest.name
}

resource "aws_lambda_function" "ingest" {
  function_name = local.ingest_function_name
  role          = aws_iam_role.ingest.arn
  handler       = "handler.handler"
  runtime       = "python3.13"
  architectures = ["arm64"]
  timeout       = 30

  filename         = "${path.module}/../build/ingest.zip"
  source_code_hash = filebase64sha256("${path.module}/../build/ingest.zip")

  environment {
    variables = {
      TABLE_NAME = aws_dynamodb_table.readings.name
    }
  }

  depends_on = [aws_cloudwatch_log_group.ingest, aws_iam_role_policy.ingest]
}

resource "aws_lambda_event_source_mapping" "ingest" {
  event_source_arn        = aws_sqs_queue.readings.arn
  function_name           = aws_lambda_function.ingest.function_name
  batch_size              = 10
  function_response_types = ["ReportBatchItemFailures"]

  depends_on = [aws_iam_role_policy.ingest]
}
