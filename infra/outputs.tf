output "dvc_bucket_name" {
  description = "The name of the DVC S3 bucket"
  value       = aws_s3_bucket.dvc.bucket
}
