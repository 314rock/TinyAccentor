# Developer Guide

Everything needed to receive, verify, build and integrate tinyAccent. All steps work offline.

## 1. Get the repository

```bash
git clone https://github.com/314rock/TinyAccentor.git
cd TinyAccentor
git checkout v0.4.0
```

## 2. Verify

```bash
# Model checksums
sha256sum -c models/SHA256SUMS.txt            # Linux / macOS
# Get-FileHash models\*.tacc -Algorithm SHA256  (Windows PowerShell)

# Build (no crates are downloaded) and test
cargo build --release --locked
cargo test --release --locked                 # 9 tests

# Bit-exact INT8 parity against the reference implementation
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
2. Load the model **once** at startup and share it: `Accentuator` is immutable and `Send + Sync`.
   ```rust
   let acc = tinyaccent::Accentuator::from_bytes(&std::fs::read("models/tinyaccent-extended-v4.tacc")?)?;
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

The library uses only `std` and no `unsafe`, so it builds for `wasm32-unknown-unknown` as is:

```bash
rustup target add wasm32-unknown-unknown
cargo build --release --target wasm32-unknown-unknown --lib
```

Fetch the `.tacc` file as bytes in the browser and pass them to `Accentuator::from_bytes` through your `wasm-bindgen` wrapper, ideally inside a Web Worker.

## 5. Which model?

- **[`models/tinyaccent-extended-v4.tacc`](models/tinyaccent-extended-v4.tacc)** (9.6 MiB): **default** and highest accuracy across all benchmarks. Read the lexicon notice in [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md) before redistributing.
- **[`models/tinyaccent-standard-v3.tacc`](models/tinyaccent-standard-v3.tacc)** (8.4 MiB): open-lexicon edition built without ULIF or UberText resources.

Both models use the same binary format and API, so you can swap them (or upgrade from v0.3.0) by changing the model file path alone.
