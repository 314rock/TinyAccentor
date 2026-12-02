# Developer Handoff Guide

This guide covers everything needed to transfer, verify, build, and integrate `tinyaccent` locally without any external network access or third-party dependencies.

---

## 1. Local Git Transfer Options

### Option A: Single-File Portable Git Bundle (Recommended)
A self-contained `tinyaccent-release.bundle` file contains the full Git commit history, Rust code, tests, docs, fixtures, and both `.tacc` models (~19 MB total):

```bash
# Recipient clones directly from the single bundle file:
git clone tinyaccent-release.bundle tinyaccent
cd tinyaccent
git log -n 1 --stat
```

### Option B: Direct Local Clone / Directory Transfer
```bash
git clone /path/to/tinyaccent-release tinyaccent
cd tinyaccent
```

---

## 2. Verification Checklist (Offline, Zero Network Needed)

```bash
# 1. Verify model checksums
sha256sum -c models/SHA256SUMS.txt
# (Windows PowerShell: Get-FileHash models\*.tacc -Algorithm SHA256)

# 2. Build optimized release library + CLI + benchmark binary (0 crates downloaded!)
cargo build --release

# 3. Run unit + integration tests (both Extended v2 and Standard v2)
cargo test --release

# 4. Run bit-exact Python <-> Rust INT8 parity verification
./target/release/tinyaccent-bench parity \
  models/tinyaccent-extended-v2.tacc \
  fixtures/stage2_ext_parity_5000.jsonl

./target/release/tinyaccent-bench parity3 \
  models/tinyaccent-extended-v2.tacc \
  fixtures/stage3_ext_v2_parity_500.jsonl

# 5. Smoke-test CLI and examples
./target/release/tinyaccent-cli -i fixtures/sample_ukrainian.txt
cargo run --release --example basic
cargo run --release --example analyze
```

---

## 3. Integrating into a Rust / TTS / Backend Application

1. Add `tinyaccent` via path or Git dependency:
   ```toml
   [dependencies]
   tinyaccent = { path = "../tinyaccent" }
   ```
2. Load the `.tacc` bundle **once** at startup (`Accentuator::from_bytes(&bytes)` — thread-safe `Send + Sync` immutable inference, ~51 MB RSS total) and reuse it across requests.
3. For TTS pipelines expecting ASCII apostrophes and combining acute marks (`U+0301`):
   ```rust
   let opts = tinyaccent::Options {
       format: tinyaccent::StressFormat::AcuteAfterVowel,
       mark_monosyllables: false,
       normalize_apostrophes: true,
       compound_secondary_stress: false,
       ..Default::default()
   };
   let stressed = acc.accentuate(sentence, &opts);
   ```
4. For long multi-sentence text, split into individual sentences (`<= 64` tokens each) before calling `acc.accentuate()` so Stage 3 has full contextual attention over every sentence.

---

## 4. WebAssembly (`wasm32-unknown-unknown`) Notes

Because `tinyaccent` uses `#![forbid(unsafe_code)]` and has **zero external runtime dependencies** (only Rust `std`), the core library (`src/lib.rs`) compiles cleanly for WebAssembly:

```bash
rustup target add wasm32-unknown-unknown
cargo check --target wasm32-unknown-unknown --lib
```

Pass the fetched `models/tinyaccent-extended-v2.tacc` `Uint8Array` directly into `Accentuator::from_bytes(&bytes)` inside your `wasm-bindgen` wrapper or browser Web Worker.

---

## 5. Model Selection Policy

- Use **`models/tinyaccent-extended-v2.tacc`** (`9.595 MB`) for maximum accuracy (`95.78%` UNLP 2025, `96.28%` blind audio, `97.91%` mykyta dev). Review [`THIRD_PARTY_NOTICES.md`](THIRD_PARTY_NOTICES.md) regarding the upstream Lang-UK / ULIF extended lexicon notice.
- Use **`models/tinyaccent-standard-v2.tacc`** (`8.365 MB`) if you require strict open-lexicon provenance (zero Lang-UK / ULIF dictionary data).
