resource "aws_sqs_queue" "readings_dlq" {
  name                      = "snowpack-readings-dlq"
  message_retention_seconds = 1209600
}

resource "aws_sqs_queue" "readings" {
  name                       = "snowpack-readings"
  visibility_timeout_seconds = 180
  redrive_policy = jsonencode({
    deadLetterTargetArn = aws_sqs_queue.readings_dlq.arn
    maxReceiveCount     = 5
  })
  message_retention_seconds = 345600
}
