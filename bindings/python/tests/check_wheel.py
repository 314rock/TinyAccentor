"""Validate a built wheel in a fresh venv from outside the checkout."""
import hashlib
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import venv
from zipfile import ZipFile

ROOT = Path(__file__).resolve().parents[3]
SMOKE = Path(__file__).with_name("test_smoke.py").resolve()


def main():
    if len(sys.argv) > 2:
        raise SystemExit("usage: check_wheel.py [path/to/tinyaccent.whl]")
    wheels = [Path(sys.argv[1]).resolve()] if len(sys.argv) == 2 else sorted(
        (ROOT / "dist").glob("*.whl")
    )
    if len(wheels) != 1:
        raise SystemExit(f"expected exactly one wheel, found {len(wheels)}")
    wheel = wheels[0]
    with ZipFile(wheel) as archive:
        if archive.testzip() is not None:
            raise SystemExit("wheel ZIP integrity check failed")
        if any(name.lower().endswith((".tacc", ".tacc2")) for name in archive.namelist()):
            raise SystemExit("model weights must not be bundled")
        info = next(name for name in archive.namelist() if name.endswith(".dist-info/WHEEL"))
        tags = {
            line.removeprefix("Tag: ")
            for line in archive.read(info).decode("utf-8").splitlines()
            if line.startswith("Tag: ")
        }
        if not tags or not all(tag.startswith("cp311-abi3-") for tag in tags):
            raise SystemExit(f"expected a CPython 3.11 stable-ABI wheel, got {tags}")
        expected_platform = os.environ.get("TINYACCENT_EXPECTED_PLATFORM")
        if expected_platform and all(
            tag.removeprefix("cp311-abi3-") != expected_platform for tag in tags
        ):
            raise SystemExit(f"expected platform {expected_platform}, got {tags}")

    model_dir = ROOT / "models"
    for line in (model_dir / "SHA256SUMS.txt").read_text(encoding="utf-8").splitlines():
        expected, name = line.split(maxsplit=1)
        with (model_dir / name).open("rb") as model:
            if hashlib.file_digest(model, "sha256").hexdigest() != expected:
                raise SystemExit(f"model checksum mismatch: {name}")

    cli = ROOT / "target" / "release" / ("tinyaccent-cli.exe" if os.name == "nt" else "tinyaccent-cli")
    if not cli.is_file():
        raise SystemExit("build the reference with cargo build --release --locked --bin tinyaccent-cli")
    env = {**os.environ, "TINYACCENT_CLI": str(cli), "PYTHONUTF8": "1"}
    env.pop("PYTHONPATH", None)
    with tempfile.TemporaryDirectory() as work:
        location = Path(work) / "venv"
        venv.EnvBuilder(with_pip=True).create(location)
        python = location / ("Scripts/python.exe" if os.name == "nt" else "bin/python")
        subprocess.run(
            [python, "-m", "pip", "install", "--no-index", "--no-deps", wheel],
            cwd=work, env=env, check=True,
        )
        subprocess.run([python, "-m", "pip", "check"], cwd=work, env=env, check=True)
        subprocess.run([python, str(SMOKE), "-v"], cwd=work, env=env, check=True)


if __name__ == "__main__":
    main()
