output "dvc_bucket_name" {
  description = "The name of the DVC S3 bucket"
  value       = aws_s3_bucket.dvc.bucket
}

output "readings_dynamodb_table_name" {
  description = "The name of the DynamoDB table for sensor readings"
  value       = aws_dynamodb_table.readings.name
}

output "readings_queue_url" {
  description = "The URL of the sensor readings queue"
  value       = aws_sqs_queue.readings.url
}

output "readings_dlq_url" {
  description = "The URL of the sensor readings dead-letter queue"
  value       = aws_sqs_queue.readings_dlq.url
}

output "certificates" {
  description = "Certificates for each sensor id"
  value       = { for id, cert in aws_iot_certificate.device : id => cert.certificate_pem }
  sensitive   = true
}

output "endpoint_address" {
  description = "The Endpoint address for iot devices"
  value       = data.aws_iot_endpoint.device.endpoint_address
}
