# Changelog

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
