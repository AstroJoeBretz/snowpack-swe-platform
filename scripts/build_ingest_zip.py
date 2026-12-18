"""Build build/ingest.zip, the deployment package for the ingest Lambda.

Layout inside the zip (the Lambda handler setting is "handler.handler"):
    handler.py          <- services/ingest/handler.py
    ml/__init__.py      <- only the ml modules the handler imports
    ml/features.py
    ml/formulas.py

boto3 and botocore are already in the Lambda Python runtime, so they are not bundled.
The zip is deterministic (fixed timestamps, sorted order): the same source always gives
the same bytes, so Terraform only redeploys the function when the code really changed.

Run from anywhere:  uv run python scripts/build_ingest_zip.py
"""

import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
OUTPUT = ROOT / "build" / "ingest.zip"

# (source file, path inside the zip). Add a line here when the handler imports something new.
FILES = [
    (ROOT / "services" / "ingest" / "handler.py", "handler.py"),
    (ROOT / "ml" / "__init__.py", "ml/__init__.py"),
    (ROOT / "ml" / "features.py", "ml/features.py"),
    (ROOT / "ml" / "formulas.py", "ml/formulas.py"),
]

FIXED_TIME = (1980, 1, 1, 0, 0, 0)  # the earliest time a zip can store
FILE_MODE = 0o644 << 16  # rw-r--r--, stored in the zip's "external attributes"


def build() -> Path:
    OUTPUT.parent.mkdir(exist_ok=True)
    with zipfile.ZipFile(OUTPUT, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for source, name in sorted(FILES, key=lambda pair: pair[1]):
            # Read bytes ourselves so CRLF/LF line endings are kept exactly as on disk.
            info = zipfile.ZipInfo(name, date_time=FIXED_TIME)
            info.compress_type = zipfile.ZIP_DEFLATED
            info.external_attr = FILE_MODE
            zf.writestr(info, source.read_bytes())
    return OUTPUT


if __name__ == "__main__":
    path = build()
    print(f"Built {path} ({path.stat().st_size} bytes)")
