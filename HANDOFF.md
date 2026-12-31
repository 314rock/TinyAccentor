# Developer Guide

Build and verify the Rust engine offline from a local checkout with Rust installed.

## 1. Get the repository

Run the commands below from the root of your v0.6.1 checkout. For a published release, select its matching Git tag.

For registry installation examples and model downloads, see the [quick start](README.md#quick-start). Version 0.6.1 is a packaging update for the same Extended v5 and Standard v5 weights. The engine is Apache-2.0; model provenance is documented in [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md).

Keep package and model versions separate. For a new pair of models, use one generation number for both `tinyaccent-extended-vN.tacc` and `tinyaccent-standard-vN.tacc`. Update the matching Stage 3 fixtures, checksums, CLI default, examples, tests, workflow and documentation together. A runtime-only release keeps the current model filenames.

## 2. Verify

```bash
# Model checksums
(cd models && sha256sum -c SHA256SUMS.txt)  # Linux
# (cd models && shasum -a 256 -c SHA256SUMS.txt)  # macOS
# Get-FileHash models\*.tacc -Algorithm SHA256  (Windows PowerShell)

# Build (no crates are downloaded) and test
cargo build --release --locked                  # portable pure safe Rust (K3)
cargo build --release --locked --features simd  # recommended accelerated build (K5: AVX2+FMA / ARM64 NEON)
cargo test --locked                             # 10 tests (safe)
cargo test --locked --features simd             # 10 tests (SIMD)

# Exact INT8 prediction parity against the reference implementation
./target/release/tinyaccent-bench parity  models/tinyaccent-extended-v5.tacc fixtures/stage2_ext_parity_5000.jsonl
./target/release/tinyaccent-bench parity3 models/tinyaccent-extended-v5.tacc fixtures/stage3_extended_v5_parity_500.jsonl
./target/release/tinyaccent-bench parity  models/tinyaccent-standard-v5.tacc fixtures/stage2_ext_parity_5000.jsonl
./target/release/tinyaccent-bench parity3 models/tinyaccent-standard-v5.tacc fixtures/stage3_standard_v5_parity_500.jsonl

# Smoke test
./target/release/tinyaccent-cli -i fixtures/sample_ukrainian.txt
cargo run --release --example basic
```

Expected parity output: `5000/5000 (100.0000%)` and `2134/2134 (100.0000%) max_logit_diff=0.00005`.

## 3. Integrate

1. Add the dependency:
   ```toml
   [dependencies]
   tinyaccent = { path = "../TinyAccentor" }
   ```
2. Load the model **once** at startup, drop the raw file bytes, and share `Accentuator` (`Send + Sync`):
   ```rust
   let acc = {
       let bytes = std::fs::read("models/tinyaccent-extended-v5.tacc")?;
       tinyaccent::Accentuator::from_bytes(&bytes)?
   }; // raw 9.6 MiB buffer dropped -> ~18–19 MiB steady working set
   ```
3. Typical TTS settings:
   ```rust
   let opts = tinyaccent::Options {
       format: tinyaccent::StressFormat::AcuteAfterVowel, // or PlusAfterVowel
       normalize_apostrophes: true,                       // ’ ʼ ` ‘  →  '
       ..Default::default()
   };
   let stressed = acc.accentuate(sentence, &opts);
   ```
4. Pass one sentence or a short pair of related sentences to `accentuate()`. Keep each window within the 64-token Stage 3 limit.
5. Text that already carries stress (`за́мок`, `за+мок`) is never changed.
6. For quality control, `acc.analyze()` returns the decision source and confidence for each word.

## 4. WebAssembly

Use tinyAccent as a Rust dependency in your WebAssembly project. The following commands build the core library for the portable and SIMD128 targets. The [historical WASM measurements](BENCHMARKS.md#historical-measurements-from-v050) cover the previous generation.

```bash
rustup target add wasm32-unknown-unknown

# Portable pure safe WASM (K3)
cargo build --release --locked --target wasm32-unknown-unknown --lib

# Accelerated WASM SIMD128 (K5, exact W8A32 parity)
RUSTFLAGS="-C target-feature=+simd128" \
  cargo build --release --locked --features simd --target wasm32-unknown-unknown --lib
```

The standalone `.wasm` exports memory only. For JavaScript, expose an entry point in your Rust wrapper that loads `.tacc` bytes with `Accentuator::from_bytes` and calls `accentuate`. Reuse the loaded instance across calls. A Web Worker can keep inference off the UI thread.

Native C integration also requires an application wrapper. The `c-api` feature currently defines no exported functions.

## 5. Which model?

- **[`models/tinyaccent-extended-v5.tacc`](models/tinyaccent-extended-v5.tacc)** (9.6 MiB): **Extended v5** is the CLI default. It leads on UNLP 2025, UK-StressBench v1 and Mykyta dev heteronyms. Trained with our corpora plus `skypro1111/uk-stress-dataset` (`v1.1`). Read [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md) before redistributing.
- **[`models/tinyaccent-standard-v5.tacc`](models/tinyaccent-standard-v5.tacc)** (9.6 MiB): **Standard v5** is trained without `uk-stress-dataset`. Both v5 editions use the same ULIF-derived lexicon and include UberText among the training sources.

Both v5 models use the same `.tacc` format as v0.5.0. For the previous model paths and migration details, see the [release notes](RELEASE_NOTES.md).
