provider "aws" {
  region = "us-east-2"
  default_tags {
    tags = {
      Project   = "snowpack-swe-platform"
      ManagedBy = "terraform"
    }
  }
}
