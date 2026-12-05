# Snow-water equivalent prediction platform

Snow-water equivalent (SWE) is the depth of water you would get by melting the snow. It is hard to measure, while snow depth is easy. This project estimates SWE from snow depth sensors and shows the results on a dashboard.

**Status:** early setup. Nothing below is built yet unless marked done.

- [x] Project layout and automatic tests
- [ ] Older formulas scored on SNOTEL data
- [ ] Simulated sensors sending data to AWS
- [ ] Machine learning model with error ranges
- [ ] API and customer dashboard
- [ ] Automatic retraining and monitoring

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
