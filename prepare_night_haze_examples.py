"""Retrieve the frozen Night-haze v1 RGB examples and verify the publisher hashes."""

import argparse
import csv
import hashlib
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from tempfile import NamedTemporaryFile, gettempdir
from time import sleep
from urllib.request import Request, urlopen

from PIL import Image


DEFAULT_ROOT = Path(gettempdir()) / "retinex-external-scenes"
MANIFEST = Path(__file__).resolve().parent / "results/external-scenes/night-haze.csv"
PUBLISHER_PREFIX = "https://data.mendeley.com/public-files/datasets/jjpcj7fy6t/files/"


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def retrieve(root, row):
    relative = Path(row["low"])
    target = (root / relative).resolve()
    url = row["low_source"]
    if (
        relative.parts[:1] != ("night-haze",)
        or target.suffix != ".jpg"
        or not target.is_relative_to(root / "night-haze")
        or not url.startswith(PUBLISHER_PREFIX)
    ):
        raise ValueError(f"Unexpected Night-haze source or path for {relative}")
    if target.is_file() and digest(target) == row["low_sha256"]:
        return relative

    target.parent.mkdir(parents=True, exist_ok=True)
    for attempt in range(3):
        downloaded = None
        try:
            # Preserve the file UUID and retry the release-qualified URL after CDN errors.
            source = url if attempt == 0 else f"{url}?version=1"
            request = Request(source, headers={"User-Agent": "retinex-course-project/1.0"})
            with NamedTemporaryFile(dir=target.parent, delete=False) as stream:
                downloaded = Path(stream.name)
                with urlopen(request, timeout=45) as response:
                    while chunk := response.read(128 * 1024):
                        stream.write(chunk)
            if digest(downloaded) != row["low_sha256"]:
                raise ValueError(f"Publisher hash mismatch for {relative}")
            with Image.open(downloaded) as image:
                if image.format != "JPEG" or image.mode != "RGB":
                    raise ValueError(f"Expected an RGB JPEG for {relative}")
                image.verify()
            downloaded.replace(target)
            return relative
        except OSError as exc:
            if attempt == 2:
                raise RuntimeError(f"Could not retrieve {relative}") from exc
            sleep(2 ** attempt)
        finally:
            if downloaded is not None:
                downloaded.unlink(missing_ok=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, default=DEFAULT_ROOT)
    args = parser.parse_args()
    with MANIFEST.open(encoding="utf-8", newline="") as stream:
        rows = list(csv.DictReader(stream))
    root = args.data_root.resolve()
    with ThreadPoolExecutor(max_workers=4) as pool:
        for path in pool.map(lambda row: retrieve(root, row), rows):
            print(f"Verified {path}")


if __name__ == "__main__":
    main()
