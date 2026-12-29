# tinyAccent v0.6.0

**tinyAccent Extended v5** and **tinyAccent Standard v5** improve contextual Ukrainian stress accuracy and retain `.tacc` v1 compatibility with v0.5.0. Each v5 model is **9.6 MiB INT8**, peaks at **26.3 MiB RAM** and has a median UNLP CPU latency of about **7.8 ms** with SIMD. Standard v3 was 8.4 MiB and peaked at 23.9 MiB.

- **Extended v5** *(CLI default)* reaches **91.55%** on **UK-StressBench v1.0.2** (`+20.60 pp` over Extended v4; ahead of 22.6M FP32 `LilStressor v17` at `90.15%`), **78.48% / 58.79%** on cross-sentence discourse (`target / pair`), **84.79%** UNLP Clean macro-F1 (`+12.41 pp`), **79.27%** UNLP Official macro-F1 (`+13.21 pp`), and **80.51%** UNLP Official sentence exact match (`+7.90 pp`).
- **Standard v5** *(Stage 3 trained without `uk-stress-dataset`)* reaches **83.69%** on **UK-StressBench v1.0.2** (`+17.26 pp` over Standard v3), **80.03%** UNLP Clean macro-F1 (`+14.44 pp`), **73.24%** UNLP Official macro-F1 (`+15.97 pp`), and **78.17%** UNLP Official sentence exact match (`+15.99 pp`), outperforming the previous v0.5.0 Extended v4 model across UNLP 2025 and UK-StressBench.

## v0.5.0 → v0.6.0 at a glance

| Metric | tinyAccent Extended v4 | **tinyAccent Extended v5** | Δ (Ext) | tinyAccent Standard v3 | **tinyAccent Standard v5** | Δ (Std) |
|---|---:|---:|---:|---:|---:|---:|
| Model size | 9.6 MiB | **9.6 MiB** | `0` | 8.4 MiB | **9.6 MiB** | `+1.2 MiB` |
| **UK-StressBench v1.0.2** | 70.95% | **91.55%** | **`+20.60 pp`** | 66.43% | **83.69%** | **`+17.26 pp`** |
| — Discourse *(target / pair)* | 54.55 / 12.12% | **78.48 / 58.79%** | **`+23.93 / +46.67`** | 53.33 / 10.30% | **64.85 / 36.36%** | **`+11.52 / +26.06`** |
| **UNLP Clean word** | 96.55% | **97.58%** | `+1.03 pp` | 94.83% | **97.27%** | `+2.44 pp` |
| **UNLP Clean heteronym** | 86.07% | **92.47%** | `+6.40 pp` | 81.21% | **90.36%** | `+9.15 pp` |
| **UNLP Clean macro-F1** | 72.38% | **84.79%** | **`+12.41 pp`** | 65.59% | **80.03%** | **`+14.44 pp`** |
| **UNLP Official macro-F1** | 66.06% | **79.27%** | **`+13.21 pp`** | 57.27% | **73.24%** | **`+15.97 pp`** |
| **UNLP Official sentence EM** | 72.61% | **80.51%** | **`+7.90 pp`** | 62.18% | **78.17%** | **`+15.99 pp`** |
| **UNLP Custom heteronyms** *(word)* | 90.86% | **95.78%** | `+4.92 pp` | 88.76% | **94.03%** | `+5.27 pp` |
| Blind audiobook word | **96.31%** | 95.87% | `−0.44 pp` | 95.66% | **95.89%** | `+0.23 pp` |
| Blind audiobook heteronym | **95.16%** | 92.47% | `−2.69 pp` | **93.55%** | 93.01% | `−0.54 pp` |
| Mykyta dev word | **97.86%** | 97.35% | `−0.51 pp` | 96.61% | **97.40%** | `+0.79 pp` |
| Mykyta dev heteronym | 93.51% | **95.68%** | `+2.17 pp` | 90.27% | **95.14%** | `+4.87 pp` |
| Peak RAM / CPU p50 (K5) | 26.3 MiB / 7.65 ms | **26.3 MiB / 7.84 ms** | `0 / +0.19 ms` | 23.9 MiB / 5.89 ms | **26.3 MiB / 7.77 ms** | `+2.4 MiB / +1.88 ms` |

*Trade-off note:* The largest gains are on contextual heteronyms, rare readings, and cross-sentence discourse. Extended v4 retains slightly higher headline accuracy on both audiobook sets (`Blind` and `Mykyta` word), while Extended v5 leads Mykyta heteronyms (`95.68%`) and Standard v5 improves word accuracy on both audiobook sets.

## Competitive snapshot

| System | Size | CPU p50 | UK-StressBench v1.0.2 | Discourse (tgt/pair) | UNLP Clean mF1 | UNLP Off mF1 | UNLP Off EM |
|---|---:|---:|---:|---:|---:|---:|---:|
| **tinyAccent Extended v5** | **9.6 MiB** | **7.84 ms** | **91.55%** | **78.48 / 58.79%** | **84.79%** | 79.27% | **80.51%** |
| LilStressor v17 *(22.6M FP32)* | 86.7 MiB | 10.69 ms | 90.15% | 76.36 / 53.33% | 83.55% | **80.39%** | 77.49% |
| **tinyAccent Standard v5** | **9.6 MiB** | **7.77 ms** | 83.69% | 64.85 / 36.36% | 80.03% | 73.24% | 78.17% |
| AccentUK Light | 483.7 MiB | 106.5 ms | 67.68% | 57.58 / 16.97% | 69.99% | 61.53% | 69.98% |

See the eight-system UK-StressBench comparison, UNLP scores, confidence intervals and paired tests in [BENCHMARKS.md](BENCHMARKS.md).

## What's new & provenance note

- Both v5 models share the Extended v4 lexicons (`76.3K` fast-path, `44.6K` homographs) and Stage 2 Character CNN with newly trained weights for the `6.45M`-parameter Stage 3 context Transformer.
- **Provenance change for Standard v5:** Standard v5 moves to the shared v5 generation and now uses ULIF-derived lexicon resources and UberText during training; only Extended v5 includes `skypro1111/uk-stress-dataset` v1.1 in Stage 3 training. Users requiring the previous open-lexicon edition without ULIF or UberText can keep [`tinyaccent-standard-v3.tacc` from v0.5.0](https://github.com/314rock/TinyAccentor/releases/tag/v0.5.0). Details: [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md).

## Upgrade from v0.5.0

The v0.5.0 and v0.6.0 engines can load both generations through the same Rust and Python APIs. Update the path when switching models. With the v0.5.0 CLI, pass the v5 file explicitly with `-m`.

| Edition | Previous path (v0.5.0) | New path (v0.6.0) |
|---|---|---|
| Extended *(default)* | `models/tinyaccent-extended-v4.tacc` | [`models/tinyaccent-extended-v5.tacc`](models/tinyaccent-extended-v5.tacc) |
| Standard | `models/tinyaccent-standard-v3.tacc` | [`models/tinyaccent-standard-v5.tacc`](models/tinyaccent-standard-v5.tacc) |

```bash
cargo build --release --locked --features simd
./target/release/tinyaccent-cli "З вершини гори видно все місто."
./target/release/tinyaccent-cli -m models/tinyaccent-standard-v5.tacc "Високі гори вкриті білим снігом."
```

The wheel workflow targets Linux x64/ARM64, Windows x64/ARM64 and macOS ARM64 for CPython 3.11+ with SIMD `K5`. Build and install instructions are in the [Python guide](bindings/python/README.md).

## Model files and SHA-256

| File | Bytes | SHA-256 |
|---|---:|---|
| `tinyaccent-extended-v5.tacc` | 10,061,086 | `079015a17352cc11bd71bb00a32419ac65008abc6e72d6dda353f909e8d70e4a` |
| `tinyaccent-standard-v5.tacc` | 10,061,086 | `0c6dc94fd2712140c5752f96da51c038f5f7703cb133131aea6d4b972781c118` |

Verify on Linux: `(cd models && sha256sum -c SHA256SUMS.txt)`. macOS/Windows commands: [HANDOFF.md](HANDOFF.md#2-verify).

## Verification

- `10/10` Rust unit and integration tests pass in both portable safe Rust (`K3`) and SIMD (`K5`).
- Both models achieve **100.0000%** parity on `5,000/5,000` Stage 2 words and `2,134/2,134` Stage 3 targets (`max_logit_diff = 0.00005`) in both `K3` and `K5`.
- v0.5.0 and v0.6.0 CLIs produce identical output across all four models and all four output formats on [`fixtures/sample_ukrainian.txt`](fixtures/sample_ukrainian.txt).
- Both models build and pass WebAssembly smoke tests (portable and `+simd128`) via a Rust wrapper on Node.js.
- The local Windows x64 wheel passed all seven tests on CPython 3.11 and 3.13. The [wheel workflow](.github/workflows/python-wheels.yml) defines Rust, parity and Python tests for all five target platforms.
