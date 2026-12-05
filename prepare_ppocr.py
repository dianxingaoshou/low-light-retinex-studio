"""Download and verify the pinned PP-OCR assets before offline use."""

import argparse
import hashlib
from pathlib import Path
from urllib.request import urlopen

from ppocr_recognition import MODEL_FILES, MODEL_SOURCE, PPOCR, model_directory
from prepare_exposure_data import atomic_write


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-dir", type=Path, default=model_directory())
    parser.add_argument("--verify-runtime", type=Path, metavar="IMAGE",
                        help="Run a local smoke test on the specified text crop")
    args = parser.parse_args()

    for filename, expected in MODEL_FILES.items():
        target = args.model_dir / filename
        if not target.is_file() or hashlib.sha256(target.read_bytes()).hexdigest() != expected:
            with urlopen(f"{MODEL_SOURCE}/{filename}?download=true", timeout=60) as response:
                data = response.read()
            if hashlib.sha256(data).hexdigest() != expected:
                raise SystemExit(f"SHA-256 mismatch for {filename}; existing files were preserved.")
            atomic_write(target, data)
        print(f"Verified {filename} ({target.stat().st_size} bytes)")
    if args.verify_runtime is not None:
        from PIL import Image

        with Image.open(args.verify_runtime) as image:
            text, confidence = PPOCR(args.model_dir)(image)
        print(f"{text!r} ({confidence:.2f})")
    print(args.model_dir)


if __name__ == "__main__":
    main()
