output "dvc_bucket_name" {
  description = "The name of the DVC S3 bucket"
  value       = aws_s3_bucket.dvc.bucket
}

output "readings_dynamodb_table_name" {
  description = "The name of the DynamoDB table for sensor readings"
  value       = aws_dynamodb_table.readings.name
}
