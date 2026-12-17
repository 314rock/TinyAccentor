# Developer Guide

Everything needed to receive, verify, build and integrate tinyAccent. All steps work offline.

## 1. Get the repository

```bash
git clone https://github.com/314rock/TinyAccentor.git
cd TinyAccentor
git checkout v0.5.0
```

## 2. Verify

```bash
# Model checksums
sha256sum -c models/SHA256SUMS.txt            # Linux / macOS
# Get-FileHash models\*.tacc -Algorithm SHA256  (Windows PowerShell)

# Build (no crates are downloaded) and test
cargo build --release --locked                  # portable pure safe Rust (K3)
cargo build --release --locked --features simd  # recommended accelerated build (K5: AVX2+FMA / ARM64 NEON)
cargo test --release --locked                   # 10 tests (safe)
cargo test --release --locked --features simd   # 10 tests (SIMD)

# Exact INT8 prediction parity against the reference implementation
./target/release/tinyaccent-bench parity  models/tinyaccent-extended-v4.tacc fixtures/stage2_ext_parity_5000.jsonl
./target/release/tinyaccent-bench parity3 models/tinyaccent-extended-v4.tacc fixtures/stage3_extended_v4_parity_500.jsonl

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
       let bytes = std::fs::read("models/tinyaccent-extended-v4.tacc")?;
       tinyaccent::Accentuator::from_bytes(&bytes)?
   }; // raw 9.6 MiB buffer dropped -> ~17 MiB idle Working Set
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
4. **Split text into sentences** before calling `accentuate()`. Stage 3 attends over at most 64 tokens.
5. Text that already carries stress (`за́мок`, `за+мок`) is never changed.
6. For quality control, `acc.analyze()` returns the decision source and confidence for each word.

## 4. WebAssembly

The default library uses only `std` and `#![forbid(unsafe_code)]`, so it builds for `wasm32-unknown-unknown` as is. For 2.5× faster browser/Node inference (~13.4 ms p50, 21.9 MiB linear memory, 0 diffs), enable `+simd128` with `--features simd`:

```bash
rustup target add wasm32-unknown-unknown

# Portable pure safe WASM (K3)
cargo build --release --locked --target wasm32-unknown-unknown --lib

# Accelerated WASM SIMD128 (K5, exact W8A32 parity)
RUSTFLAGS="-C target-feature=+simd128" \
  cargo build --release --locked --features simd --target wasm32-unknown-unknown --lib
```

Fetch the `.tacc` file as bytes in the browser, pass them to `Accentuator::from_bytes`, and free the temporary `.tacc` buffer inside a Web Worker.

## 5. Which model?

- **[`models/tinyaccent-extended-v4.tacc`](models/tinyaccent-extended-v4.tacc)** (9.6 MiB): **default** and highest accuracy across all benchmarks. Read the lexicon notice in [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md) before redistributing.
- **[`models/tinyaccent-standard-v3.tacc`](models/tinyaccent-standard-v3.tacc)** (8.4 MiB): open-lexicon edition built without ULIF or UberText resources.

Both models are unchanged from v0.4.0 and use the same binary format and API, so you can swap them (or upgrade from v0.3.0 / v0.4.0) with zero code or model changes.
