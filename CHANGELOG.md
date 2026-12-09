# Changelog

## Unreleased

- Add optional Python bindings for the existing Rust engine. Wheels use separately supplied models and do not bundle weights.

## 0.3.0

**New default model: `tinyaccent-extended-v3.tacc`** (9.6 MB). Same architecture, file format, runtime and API as 0.2.0, so it is a drop-in replacement.

- Training data grows from 326K to 441K sentences, adding 115K sentences of Ukrainian fiction chosen to cover heteronym readings rarely seen in encyclopedic text.
- Training examples added for 1,839 heteronym readings that were previously missing or rare. Minority-reading tokens up 40%.
- Weights are an average of the three best EMA checkpoints.
- UNLP 2025: word accuracy 95.78% → **95.92%**, heteronym accuracy 80.40% → **81.13%**, heteronym macro-F1 57.99% → **59.46%**, sentence EM 66.47% → **67.06%**.
- Audiobook benchmarks unchanged within noise: 96.31% blind, 97.86% Mykyta dev.
- Overall word accuracy now ties AccentUK Light on UNLP 2025 (p = 0.37) and is significantly better on both audiobook sets.
- Removed `tinyaccent-extended-v2.tacc`. It remains available at tag `v0.2.0`.
- Documentation rewritten.

## 0.2.0

- First public release: `tinyaccent-extended-v2.tacc` and the open-data `tinyaccent-standard-v2.tacc`.
- Pure safe Rust engine, CLI, benchmark tool, bit-exact INT8 parity fixtures.
