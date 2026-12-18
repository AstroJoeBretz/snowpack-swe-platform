data "aws_iam_policy_document" "iot_assume_role" {
  statement {
    actions = ["sts:AssumeRole"]

    principals {
      type        = "Service"
      identifiers = ["iot.amazonaws.com"]
    }
  }
}

data "aws_iam_policy_document" "iot_permissions" {
  statement {
    actions   = ["sqs:SendMessage"]
    resources = [aws_sqs_queue.readings.arn]
  }
  statement {
    actions   = ["s3:PutObject"]
    resources = ["${aws_s3_bucket.raw.arn}/*"]
  }
}

resource "aws_iam_role" "iot" {
  name               = "snowpack-iot-rule-role"
  assume_role_policy = data.aws_iam_policy_document.iot_assume_role.json
}

resource "aws_iam_role_policy" "iot" {
  policy = data.aws_iam_policy_document.iot_permissions.json
  role   = aws_iam_role.iot.name
}

resource "aws_iot_topic_rule" "iot" {
  name        = "snowpack_readings_to_sqs"
  enabled     = true
  sql         = "SELECT *, topic(3) AS topic_sensor_id FROM 'snowpack/sensors/+/readings'"
  sql_version = "2016-03-23"
  sqs {
    queue_url  = aws_sqs_queue.readings.url
    role_arn   = aws_iam_role.iot.arn
    use_base64 = false
  }

  depends_on = [aws_iam_role_policy.iot]
}

resource "aws_iot_topic_rule" "iot_s3_copy" {
  name        = "snowpack_readings_to_s3"
  enabled     = true
  sql         = "SELECT * FROM 'snowpack/sensors/+/readings'"
  sql_version = "2016-03-23"
  s3 {
    bucket_name = aws_s3_bucket.raw.bucket
    key         = "raw/$${topic(3)}/$${parse_time(\"yyyy/MM/dd\", timestamp())}/$${newuuid()}.json"
    role_arn    = aws_iam_role.iot.arn
  }

  depends_on = [aws_iam_role_policy.iot]
}
