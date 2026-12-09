resource "aws_dynamodb_table" "readings" {
  name         = "snowpack-readings"
  billing_mode = "PAY_PER_REQUEST"
  hash_key     = "sensor_id"
  range_key    = "observed_at"

  deletion_protection_enabled = true

  attribute {
    name = "sensor_id"
    type = "S"
  }

  attribute {
    name = "observed_at"
    type = "S"
  }
}
