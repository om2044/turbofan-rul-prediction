"""Extract only the three FD001 files from the NASA PCoE archive."""

import argparse
import hashlib
import io
import json
from datetime import datetime, timezone
from pathlib import Path, PurePosixPath
from urllib.error import HTTPError
from urllib.request import urlopen
from zipfile import ZipFile


URL = "https://phm-datasets.s3.amazonaws.com/NASA/6.+Turbofan+Engine+Degradation+Simulation+Data+Set.zip"
CATALOG_URL = "https://data.nasa.gov/docs/legacy/CMAPSSData.zip"
FILES = ("train_FD001.txt", "test_FD001.txt", "RUL_FD001.txt")
SHA256 = {
    "train_FD001.txt": "963b5e22825b34d8b21c69e1aeb4af3e647050eb672ee8834ba4b5d91d2de0f8",
    "test_FD001.txt": "3cda7109ce17bafb5443f2ac926cfcf88154b941b8c4cf95eb55d1ddd6f52851",
    "RUL_FD001.txt": "a19c8ec94931949d0485bdc35118206e9c81c4547b422efb9cf86f4ceddbceca",
}


def fingerprint(payload):
    return {"bytes": len(payload), "sha256": hashlib.sha256(payload).hexdigest()}


def extract(payload):
    with ZipFile(io.BytesIO(payload)) as archive:
        nested = [name for name in archive.namelist() if PurePosixPath(name).name == "CMAPSSData.zip"]
        if len(nested) > 1:
            raise ValueError("Multiple CMAPSSData.zip members")
        if nested:
            return extract(archive.read(nested[0]))
        members = {}
        for name in FILES:
            matches = [item for item in archive.namelist() if PurePosixPath(item).name == name]
            if len(matches) != 1:
                raise ValueError(f"Expected one archive member named {name}")
            members[name] = archive.read(matches[0])
        return members


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, help="Existing copy of the official NASA archive")
    parser.add_argument("--source", choices=(URL, CATALOG_URL), default=None)
    parser.add_argument("--output", type=Path, default=Path("data/raw"))
    args = parser.parse_args()
    if args.archive:
        payload = args.archive.read_bytes()
        source = args.source
    else:
        source = args.source or URL
        try:
            with urlopen(source, timeout=60) as response:
                payload = response.read()
        except HTTPError as error:
            if source != URL or error.code not in (403, 404):
                raise
            source = CATALOG_URL
            with urlopen(source, timeout=60) as response:
                payload = response.read()
    files = extract(payload)
    observed = {name: fingerprint(content) for name, content in files.items()}
    for name, digest in SHA256.items():
        if observed[name]["sha256"] != digest:
            raise ValueError(f"{name}: unexpected NASA FD001 fingerprint")
    args.output.mkdir(parents=True, exist_ok=True)
    for name, content in files.items():
        destination = args.output / name
        if destination.exists() and destination.read_bytes() != content:
            raise FileExistsError(f"Refusing to replace different data at {destination}")
    for name, content in files.items():
        (args.output / name).write_bytes(content)
    record = {
        "source": source,
        "reference_checksums": "https://github.com/Rakibul-cyber/industrial-ai-predictive-maintenance/blob/main/docs/04_DATASET_SPECIFICATION.md",
        "recorded_at_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "archive": fingerprint(payload),
        "files": observed,
    }
    (args.output / "provenance.json").write_text(json.dumps(record, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
