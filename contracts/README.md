# Sensor reading contract

The message every sensor sends, once per reading, as JSON. The simulator
produces it, IoT Core forwards it, and the ingest Lambda checks it.
A complete example is in [sensor_reading.example.json](sensor_reading.example.json).

## Fields

All fields are required.

| Field | Type | Unit / format | Rule |
|---|---|---|---|
| `schema_version` | integer | | Must be `1`. Any other value is rejected. |
| `sensor_id` | string | | 1 to 64 characters: letters, digits and hyphens. Example: `sim-001`. |
| `observed_at` | string | UTC, `YYYY-MM-DDTHH:MM:SSZ` | When the reading was **measured**, not when it was sent. Exactly this format, always ending in `Z`, no fractions of a second, no other time zones. |
| `depth_cm` | number | centimetres | 0 to 1500. |
| `air_temp_c` | number | degrees Celsius | -60 to 50. |
| `battery_v` | number | volts | 0 to 6. |
| `rssi_dbm` | integer | dBm (signal strength) | -140 to 0. |

The ranges are a first proposal. Anything outside them is flagged as bad data
instead of being used for a prediction. Adjust them when real values show they
are too tight or too loose.

## Identity of a reading

A reading is identified by `sensor_id` together with `observed_at`. A sensor
cannot take two readings at the same moment, so a message with the same pair
is a repeat (for example a retry after a dropped connection) and is dropped.
The same pair is the key of the DynamoDB table.

`observed_at` must be in one fixed format because it is stored as text and
sorted as text. In that format, text order is time order.

## Topic and sender check

A sensor publishes to `snowpack/sensors/{sensor_id}/readings`, and its policy
allows only its own topic. The IoT rule adds one field to each message:

| Field | Added by | Rule |
|---|---|---|
| `topic_sensor_id` | IoT rule, from the topic | Must equal `sensor_id`, or the message is rejected. |

Sensors do not send this field, and the example file does not contain it. A
message without it (for example one sent straight to the queue) is rejected.
Rejected messages end up in the dead-letter queue. The field is not stored.

## Unknown fields

Fields not listed above are ignored, so a newer sensor can add a field without
breaking the ingest. Changing the meaning or unit of an existing field, or
removing one, needs a new `schema_version`.

## Not in the message

True SWE. It stays hidden from the model and is used only to grade predictions
afterwards.
