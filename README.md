# Snow-water equivalent prediction platform

Snow-water equivalent (SWE) is the depth of water you would get by melting the snow. It is hard to measure, while snow depth is easy. This project estimates SWE from snow depth sensors and shows the results on a dashboard.

**Status:** early setup. Nothing below is built yet unless marked done.

- [x] Project layout and automatic tests
- [x] Older formulas scored on SNOTEL data
- [ ] Simulated sensors sending data to AWS
- [ ] Machine learning model with error ranges
- [ ] API and customer dashboard
- [ ] Automatic retraining and monitoring

## Results so far

Three published formulas, and a guess of the average density, tested on 173 SNOTEL stations that were held out by station. Scores cover the 518,547 test rows (94.6%) where every method gives an answer. RMSE is the typical error; lower is better.

| Method | Density RMSE (g/cm³) | Paper | SWE RMSE (cm) | Paper | SWE within 10% |
|---|---|---|---|---|---|
| Average density | 0.089 | 0.089 | 11.0 | 10.0 | 22% |
| Pistocchi (2016) | 0.098 | 0.096 | 9.6 | 9.6 | 20% |
| Sturm et al. (2010) | 0.079 | 0.080 | 9.3 | 9.6 | 32% |
| Jonas et al. (2009) | 0.067 | 0.066 | 7.0 | 6.2 | 40% |

The paper's station lists are not published, so the test stations differ and the scores are close rather than identical. To reproduce:

```powershell
uv run python -m ml.score_formulas
```

## Layout

| Folder | Contents |
|---|---|
| `ml/` | Data preparation, formulas, training, scoring |
| `services/` | Data intake, API, daily job |
| `simulator/` | Replays SNOTEL data as sensor messages |
| `contracts/` | The sensor message format |
| `infra/` | Terraform |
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
