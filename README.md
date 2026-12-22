# Snow-water equivalent prediction platform

Snow-water equivalent (SWE) is the depth of water you would get by melting the snow. It is hard to measure, while snow depth is easy. This project estimates SWE from snow depth sensors and will show the results on a dashboard.

**Status:** in progress. Sensor messages reach the database on AWS, with an older formula standing in for the model. Unchecked items are not finished.

- [x] Project layout and automatic tests
- [x] Older formulas scored on SNOTEL data
- [x] Data path on AWS: from a sensor message to the database
- [ ] Simulated sensors sending data to AWS
- [ ] Machine learning model with error ranges
- [ ] API and customer dashboard
- [ ] Automatic retraining and monitoring

## How data flows today

```
sensor (MQTT) -> AWS IoT Core -> SQS queue -> ingest Lambda -> DynamoDB
                      |               |
                      v               v
              raw copy in S3    dead-letter queue (messages that keep failing)
```

- Each sensor has its own certificate and may publish only to its own topic.
- The Lambda checks every reading, flags values out of range and rejects a sensor ID that does not match the topic.
- A reading is identified by its sensor and time, so a repeat is dropped. The raw copy in S3 keeps every message.
- SWE comes from the Pistocchi formula until the trained model replaces it.

The message format is described in [contracts](contracts/README.md). Ten devices are set up, each mapped to a [SNOTEL station](simulator/stations.csv) that model training will leave out. For now the simulator publishes a small made-up sample for one sensor, and is run by hand.

## Results so far

Three published formulas, and a guess of the average density, tested on 181 SNOTEL stations that were held out by station, including the 10 used as demo sensors. Scores cover the 548,573 test rows (94.3%) where every method gives an answer. RMSE is the typical error; lower is better.

| Method | Density RMSE (g/cm³) | Paper | SWE RMSE (cm) | Paper | SWE within 10% |
|---|---|---|---|---|---|
| Average density | 0.088 | 0.089 | 11.0 | 10.0 | 22% |
| Pistocchi (2016) | 0.097 | 0.096 | 9.8 | 9.6 | 19% |
| Sturm et al. (2010) | 0.078 | 0.080 | 8.8 | 9.6 | 32% |
| Jonas et al. (2009) | 0.066 | 0.066 | 6.9 | 6.2 | 40% |

The paper's station lists are not published, so the test stations differ and the scores are close rather than identical. To reproduce:

```powershell
uv run python -m ml.score_formulas
```

## Layout

| Folder | Contents |
|---|---|
| `ml/` | Data preparation, formulas, training, scoring |
| `services/` | Data intake, API, daily job |
| `simulator/` | Publishes sensor messages (live SNOTEL data is not connected yet) |
| `contracts/` | The sensor message format |
| `infra/` | Terraform |
| `scripts/` | Build, certificate and policy-check scripts |
| `web/` | Dashboard |
| `tests/` | Tests |
| `docs/` | Design notes and references |

## Setup

Install [uv](https://docs.astral.sh/uv/), then:

```powershell
uv sync
```

```powershell
uv run pytest
```

## Credit

The modeling approach follows Alabi et al. (2026), with [code and data](https://github.com/cryogars/density-models) released under the MIT license. See [docs/references](docs/references/README.md).

## License

[MIT](LICENSE). Third-party code and data keep their own licenses.
