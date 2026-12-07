"""Build the Lambda layer (Linux x86_64, Python 3.12) from layer/requirements.txt.

Works on any host OS: pip downloads Linux wheels regardless of the local platform.
Output: build/layer/python, which template.yaml references as the layer content.
"""
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
LAYER_DIR = ROOT / "build" / "layer"
TARGET = LAYER_DIR / "python"


def main():
    shutil.rmtree(LAYER_DIR, ignore_errors=True)
    TARGET.mkdir(parents=True)

    subprocess.run(
        [
            sys.executable, "-m", "pip", "install",
            "--platform", "manylinux2014_x86_64",
            "--platform", "manylinux_2_28_x86_64",
            "--implementation", "cp",
            "--python-version", "3.12",
            "--only-binary=:all:",
            "--target", str(TARGET),
            "-r", str(ROOT / "layer" / "requirements.txt"),
        ],
        check=True,
    )

    # Trim files Lambda does not need
    shutil.rmtree(TARGET / "bin", ignore_errors=True)
    unneeded = [p for p in TARGET.rglob("*") if p.is_dir() and p.name in {"__pycache__", "tests", "test"}]
    for path in unneeded:
        shutil.rmtree(path, ignore_errors=True)
    for stub in TARGET.rglob("*.pyi"):
        stub.unlink()

    size_mb = sum(f.stat().st_size for f in LAYER_DIR.rglob("*") if f.is_file()) / 2**20
    print(f"Layer built: {size_mb:.0f} MB unzipped (Lambda limit: 250 MB including function code)")


if __name__ == "__main__":
    main()