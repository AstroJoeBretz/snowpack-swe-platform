output "tfstate_bucket_name" {
  description = "The name of the tfstate S3 bucket"
  value       = aws_s3_bucket.tfstate.bucket
}
