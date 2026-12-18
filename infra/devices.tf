data "aws_region" "current" {}

data "aws_caller_identity" "current" {}

locals {
  sensor_ids = toset([for row in csvdecode(file("${path.module}/../simulator/stations.csv")) : row.sensor_id])
  region     = data.aws_region.current.region
  account_id = data.aws_caller_identity.current.account_id
  arn_prefix = "arn:aws:iot:${local.region}:${local.account_id}"
}

resource "aws_iot_thing" "device" {
  for_each = local.sensor_ids
  name     = each.key
}

resource "aws_iot_certificate" "device" {
  for_each = local.sensor_ids
  csr      = file("${path.module}/csr/${each.key}.csr")
  active   = true
}

data "aws_iam_policy_document" "device_permissions" {
  statement {
    actions   = ["iot:Connect"]
    resources = ["${local.arn_prefix}:client/$${iot:Connection.Thing.ThingName}"]
    condition {
      test     = "Bool"
      variable = "iot:Connection.Thing.IsAttached"
      values   = ["true"]
    }
  }
  statement {
    actions   = ["iot:Publish"]
    resources = ["${local.arn_prefix}:topic/snowpack/sensors/$${iot:Connection.Thing.ThingName}/readings"]
  }
}

resource "aws_iot_policy" "device" {
  name   = "snowpack-device-policy"
  policy = data.aws_iam_policy_document.device_permissions.json
}

resource "aws_iot_policy_attachment" "device" {
  for_each = local.sensor_ids
  policy   = aws_iot_policy.device.name
  target   = aws_iot_certificate.device[each.key].arn
}

resource "aws_iot_thing_principal_attachment" "device" {
  for_each  = local.sensor_ids
  thing     = aws_iot_thing.device[each.key].name
  principal = aws_iot_certificate.device[each.key].arn
}

data "aws_iot_endpoint" "device" {
  endpoint_type = "iot:Data-ATS"
}
