"""The tuned LightGBM settings, saved as JSON so training and later retraining use the same ones."""

import json
from pathlib import Path

PARAMS_PATH = Path(__file__).resolve().parent / "best_params.json"


def save_params(params: dict, path: Path = PARAMS_PATH) -> None:
    """Write the settings as JSON, so retraining later can reuse them."""
    path.write_text(json.dumps(params, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def load_params(path: Path = PARAMS_PATH) -> dict:
    """Read saved settings; return an empty dict (meaning: use the defaults) if there is no file."""
    if not path.exists():
        return {}
    return json.loads(path.read_text(encoding="utf-8"))
