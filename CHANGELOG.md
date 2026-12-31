# Changelog

## 0.6.1

Registry packaging for the Rust engine and Python bindings. The engine and the Extended v5 and Standard v5 weights are identical to 0.6.0. Download either model separately from [Hugging Face](https://huggingface.co/314rock/TinyAccentor).

## 0.6.0

**Extended v5 and Standard v5** introduce a shared model generation number. Both use the Extended v4 lexicon and Stage 2 CNN with new Stage 3 weights. Each INT8 model is 9.6 MiB. The Rust and Python APIs and the `.tacc` format remain compatible with v0.5.0. See the [release notes](RELEASE_NOTES.md) for upgrade paths and model checksums.

- **Extended v4 → Extended v5** (CLI default). UNLP Clean macro-F1 rose from 72.38% to **84.79%**. Official macro-F1 rose from 66.06% to **79.27%**. Clean word accuracy on the Custom subset rose from 90.86% to **95.78%**. UK-StressBench v1 composite reached **91.55%**.
- **Standard v3 → Standard v5**. UNLP Clean macro-F1 rose from 65.59% to **80.03%**. Official macro-F1 rose from 57.27% to **73.24%**. UK-StressBench v1 composite reached **83.69%**. Model size grew from 8.4 to 9.6 MiB.
- **Data sources.** Standard v5 now uses ULIF-derived resources and UberText. Only Extended v5 uses `uk-stress-dataset` in Stage 3 training. [Model sources](THIRD_PARTY_NOTICES.md)
- **Audiobooks.** Blind heteronym accuracy fell from 95.16% to 92.47% for Extended and from 93.55% to 93.01% for Standard. Mykyta dev heteronym accuracy rose from 93.51% to 95.68% for Extended and from 90.27% to 95.14% for Standard. [Full comparisons](BENCHMARKS.md#changes-since-v050)
- **Verification.** Added a Stage 3 reference fixture for each model and extended the Python wheel workflow to check Stage 2 and Stage 3 for both editions.

## 0.5.0

**Runtime memory & speed overhaul — zero changes to models, weights, `.tacc` format, or public APIs.** Both `tinyaccent-extended-v4.tacc` and `tinyaccent-standard-v3.tacc` from v0.4.0 remain identical (same SHA-256 checksums) and load directly with half the RAM and up to 3× faster inference.

- **Compact INT8 weights in RAM (`~2×` lower Peak RAM, `~3×` lower Working Set):**
  - Replaced permanent FP32 weight expansion across all Transformer linears, Stage 2 `QConv1d` layers, and `sub_emb` / `aff_emb` tables with compact `i8 + f32 scale` storage and on-the-fly L1 block dequantization.
  - **Extended v4:** Peak RAM `52.1 → 26.3 MiB`; steady-state Working Set after dropping the input `.tacc` buffer is **`16.7–17.2 MiB`** idle (`13.3 MiB` private heap) and **`18.1–19.1 MiB`** after 1,026 UNLP sentences; cold `from_bytes` load `~28 → 6.5 ms`.
  - **Standard v3:** Peak RAM `47.0 → 23.9 MiB`; steady-state Working Set **`15.5 MiB`** idle / **`17.3–17.5 MiB`** under load; cold load `5.6 ms`.
  - **WebAssembly linear memory:** **`21.9 MiB`** (Extended v4) / **`19.3 MiB`** (Standard v3) in Node.js V8 after freeing the input `.tacc` buffer.
- **Three-tier inference engine (zero external dependencies):**
  - **Default (`default = []`, `#![forbid(unsafe_code)]`) — Safe `K3`:** batched `8×4` L1 block-dequant tiled GEMM + Conv1d, lazy Stage 3 execution on confident OOVs, and masked pointer head (`1.2–1.9×` faster, `0 / 5,884` sentence diffs vs v0.4.0).
  - **`--features simd` (primary accelerated mode for CLI & Python wheels) — `K5` (`W8A32`):** exact FP32-parity block-dequant kernels for **x86-64 AVX2+FMA** (`8×8`, runtime-dispatched), **ARM64 NEON** (`8×8` `vfmaq_n_f32`), and **WASM SIMD128** (`8×4` `f32x4`), with automatic fallback to safe `K3`.
    - Native x86-64 Extended v4 p50: UNLP `17.76 → 7.65 ms` (`2.32×`), Blind `18.39 → 6.71 ms` (`2.74×`), Mykyta `15.08 → 6.48 ms` (`2.33×`), Stage 2 OOV `8.53 → 3.29 ms` (`2.59×`); **`0 / 5,884`** sentence diffs vs v0.4.0.
    - WASM `+simd128` Extended v4 (Node.js V8, 278 KiB `.wasm`): UNLP p50 **`13.36 ms`** (`2.50×` faster than scalar WASM), **`0 / 1,026`** diffs.
  - **`--features simd-w8a7` (experimental opt-in) — `K6`:** x86-64 AVX2 group-32 `W8A7` integer GEMM on Stage 3 layers (`k ≥ 256`), pushing UNLP p50 to `6.65 ms` (Extended v4) / `4.32 ms` (Standard v3) with `2,134/2,134 (100.0000%)` Stage 3 parity.
- **CLI & Python wheels:**
  - `tinyaccent-cli` and `tinyaccent-bench` drop the raw `.tacc` byte buffer immediately after `from_bytes`.
  - Python wheels (`0.5.0`) enable `simd` (`K5`) out of the box across all 5 platforms (**Linux x64/ARM64, Windows x64/ARM64, macOS ARM64**); CI verifies both safe `K3` and SIMD `K5` (including real ARM64 NEON `parity` / `parity3` on Linux ARM64, macOS ARM64, and Windows ARM64) plus WASM SIMD128 compilation.

## 0.4.0

**New models: `tinyaccent-extended-v4.tacc` (default, 9.6 MiB) and `tinyaccent-standard-v3.tacc` (8.4 MiB).** Same architecture, binary `.tacc` format, Rust/C/WASM API, and Python API as 0.3.0 — drop-in replacement (existing `v0.3.0` Python wheels load both new models without reinstalling).

- Expanded training corpora and added a custom specialized dataset of 37,607 sentences covering 1,924 Ukrainian heteronym wordforms, with zero benchmark leakage.
- **`tinyaccent-extended-v4.tacc`** (default everywhere, including Python quick start):
  - UNLP 2025: word accuracy 95.92% → **96.55%** (`+60` net words, `p < 10⁻⁶`), heteronym accuracy 81.13% → **86.07%** (`+61` net heteronyms, `p < 10⁻⁶`), heteronym macro-F1 59.46% → **72.38%** (`+12.92 pp`), Custom hard heteronyms 58.42% → **71.53%** (`+13.11 pp`), sentence EM 67.06% → **72.81%**.
  - Surpasses AccentUK Light across UNLP 2025 all words (`p = 0.012`), UNLP 2025 heteronyms (`p = 0.021`), macro-F1, sentence EM, and all three UNLP subsets (Wikipedia, PLUG, Custom), while remaining significantly ahead on both audiobook benchmarks (`96.31%` blind, `97.86%` Mykyta dev).
  - Blind audiobook heteronym accuracy improves 94.09% → **95.16%**; sentence EM 83.73% → **83.95%**.
- **`tinyaccent-standard-v3.tacc`** (open-lexicon edition without ULIF/UberText):
  - Rebuilt open multi-domain fast-path lexicon (`61,439` entries) and trained with the expanded data and custom synthetic heteronym dataset.
  - UNLP 2025: word accuracy 94.34% → **94.83%** (`p = 0.0002`), heteronym accuracy 77.81% → **81.21%** (`p = 0.00001`), heteronym macro-F1 56.99% → **65.59%**, Custom heteronyms 58.42% → **67.82%**, sentence EM 57.99% → **62.38%**.
  - Blind audiobook: word accuracy 95.25% → **95.66%** (`p = 0.033`), heteronyms 91.40% → **93.55%**.
- Includes the optional Python bindings and cross-platform wheel CI (Linux x64, Windows x64/ARM64, macOS ARM64) bumped to `0.4.0`.
- Removed `tinyaccent-extended-v3.tacc` and `tinyaccent-standard-v2.tacc` from `main`. They remain available at tag `v0.3.0`.

## 0.3.0

**New default model: `tinyaccent-extended-v3.tacc`** (9.6 MiB). Same architecture, file format, runtime and API as 0.2.0, so it is a drop-in replacement.

- Training data grows from 326K to 441K sentences, adding 115K sentences of Ukrainian fiction chosen to cover heteronym readings rarely seen in encyclopedic text.
- Training examples added for 1,839 heteronym readings that were previously missing or rare. Minority-reading tokens up 40%.
- Weights are an average of the three best EMA checkpoints.
- UNLP 2025: word accuracy 95.78% → **95.92%**, heteronym accuracy 80.40% → **81.13%**, heteronym macro-F1 57.99% → **59.46%**, sentence EM 66.47% → **67.06%**.
- Audiobook benchmarks unchanged within noise: 96.31% blind, 97.86% Mykyta dev.
- Overall word accuracy shows no statistically significant difference vs AccentUK Light on UNLP 2025 (p = 0.37) and is significantly better on both audiobook sets.
- Removed `tinyaccent-extended-v2.tacc`. It remains available at tag `v0.2.0`.
- Documentation rewritten.

## 0.2.0

- First public release: `tinyaccent-extended-v2.tacc` and the open-data `tinyaccent-standard-v2.tacc`.
- Pure safe Rust engine, CLI, benchmark tool, bit-exact INT8 parity fixtures.
