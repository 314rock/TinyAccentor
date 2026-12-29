# tinyAccent for Python

Context-aware Ukrainian lexical stress using the same Rust engine as the CLI.
The Python crate is separate and enables the `simd` (`K5`) acceleration feature
(runtime AVX2+FMA on x86-64 and ARM64 NEON on Linux ARM64, Apple Silicon, and
Windows ARM64, with automatic fallback to portable safe Rust). Rust, C, and
WebAssembly consumers do not need Python or PyO3. The wheel has no Python
runtime dependencies. It does not include model weights or download anything.

## Install

The PyPI command below applies once 0.6.1 is published. Until then, use a [release wheel](https://github.com/314rock/TinyAccentor/releases/tag/v0.6.0) or build from source.

```sh
python -m pip install tinyaccent==0.6.1
```

Use a wheel for CPython 3.11+ on Linux x64/ARM64, Windows x64/ARM64 or macOS ARM64.
Download [Extended v5](https://huggingface.co/314rock/TinyAccentor/resolve/main/tinyaccent-extended-v5.tacc)
or [Standard v5](https://huggingface.co/314rock/TinyAccentor/resolve/main/tinyaccent-standard-v5.tacc)
into a local `models/` directory for the example below.

## Build and install

Use a regular GIL-enabled CPython 3.11 or newer, Rust, and a native linker.
From the repository root, in a virtual environment:

```sh
python -m pip install "maturin==1.16.0"
maturin build --release --locked --manifest-path bindings/python/Cargo.toml --interpreter python --out dist
```

Install the concrete wheel filename printed by Maturin:
`python -m pip install --no-deps path/to/tinyaccent-….whl`.
The stable Python ABI lets one wheel cover supported Python 3.x versions,
but the OS and architecture still need to match. A native Linux wheel can
require a newer glibc than the CI-built manylinux wheel.

## Use

```python
from pathlib import Path
from tinyaccent import Accentuator

acc = Accentuator(Path("models/tinyaccent-extended-v5.tacc"))
print(acc.accentuate("Високі гори вкриті білим снігом."))
print(acc.accentuate("З вершини гори видно все місто.", format="plus-after"))
```

To use Standard v5, pass `Path("models/tinyaccent-standard-v5.tacc")` to `Accentuator`. Load the model once and reuse the instance. The method accepts `acute`
(default), `plus-after`, `plus-before`, and `ipa`. To normalize typographic
apostrophes, pass `normalize_apostrophes=True`. The binding does not split
or truncate inputs; it passes them directly to the Rust engine.

Use a separately obtained `.tacc` model, verify its checksum with the
[model checksums](https://github.com/314rock/TinyAccentor/blob/v0.6.0/models/SHA256SUMS.txt), and consult the
[model notices](https://github.com/314rock/TinyAccentor/blob/v0.6.0/THIRD_PARTY_NOTICES.md) separately from the binding's
Apache-2.0 license.

## Test

After installing the wheel, from the repository root:

```sh
python -X utf8 bindings/python/tests/test_smoke.py
```

To test an actual built wheel in an isolated virtual environment, build the
reference CLI and run the wheel check:

```sh
cargo build --release --locked --bin tinyaccent-cli
python bindings/python/tests/check_wheel.py path/to/tinyaccent-….whl
```

The Python wheels workflow verifies the wheel format and model checksums,
then tests the same wheel on CPython 3.11 and 3.13 for each OS. It saves
artifacts for review. Registry publication is a separate manual workflow option.
