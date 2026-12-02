# tinyAccent

**Ultra-compact, offline Ukrainian contextual lexical stress engine in pure safe Rust (`#![forbid(unsafe_code)]`) with zero runtime dependencies.**

`tinyaccent` marks primary (and optional compound secondary) Ukrainian word stress in context — including heteronyms (`го́ри` vs `гори́`, `ві́кна` vs `вікна́`, `ро́ки` vs `роки́`, `те́пла` vs `тепла́`, `сло́ва` vs `слова́`) and out-of-vocabulary words — from a single **`9.595 MB`** INT8 binary bundle using **`51 MB` Peak RSS** and **`12–14 ms` p50 CPU latency**, with **zero Python, PyTorch, ONNX Runtime, CTranslate2, or external Rust crate dependencies**.

---

## Highlights

- **Single `9.595 MB` binary bundle** (`tinyaccent-extended-v2.tacc`) — **50× smaller** on disk than AccentUK Light (`483.65 MB`) and **75× smaller** than `ukrainian-word-stress` (`717.59 MB`).
- **51 MB Peak RSS & ~12–14 ms p50 CPU** — **37× less RAM** (`51 MB` vs `1,903 MB`) and **7–8× faster p50** (`12.8–14.4 ms` vs `106.5 ms`) than AccentUK Light on CPU.
- **Zero runtime dependencies & `#![forbid(unsafe_code)]`** — compiles cleanly to native desktop/server binaries, C FFI (`cdylib`), and WebAssembly (`wasm32-unknown-unknown`).
- **Bit-exact Python ↔ Rust INT8 verification** — `5,000 / 5,000` (`100.0000%`) Stage 2 CNN parity and `2,134 / 2,134` (`100.0000%`, `max_logit_diff = 0.00005`) Stage 3 Transformer parity verified by `tinyaccent-bench`.
- **Non-destructive TTS-ready Stage 0 frontend** — preserves formatting, punctuation, and user manual stress locks (`за́мок` / `за+мок`), handles hyphenated compounds, and emits 4 output formats (`U+0301`, `+` after/before vowel, IPA `ˈ`).

---

## Benchmark Summary

All `tinyAccent` results below are measured end-to-end in **pure Rust INT8 release mode** on CPU.

| System | Disk | Peak RSS | UNLP p50 | **UNLP 2025** Word / Het / EM | **Blind Audio** Word / Het / EM | **Mykyta Dev** Word / Het / EM |
|---|---:|---:|---:|---|---|---|
| **`tinyAccent Extended v2`** *(this release, flagship)* | **9.595 MB** | **51.0 MB** | **14.4 ms** | **95.78%** / **80.40%** / **66.47%** | **96.28%** / **94.62%** / **83.52%** | **97.91%** / **94.05%** / **90.90%** |
| **`tinyAccent Standard v2`** *(open-lexicon edition)* | **8.365 MB** | **46.0 MB** | **12.5 ms** | 94.34% / 77.81% / 57.99% | 95.25% / 91.40% / 80.02% | 97.03% / 91.89% / 87.30% |
| `AccentUK Light` (Python + CT2 INT8 + spaCy) | 483.65 MB | 1,903.0 MB | 106.5 ms | 96.09% / 83.81% / 70.57% | 95.20% / 96.24% / 79.26% | 96.14% / 92.43% / 84.30% |
| `ukrainian-word-stress` (Stanza) | 717.59 MB | 1,445.0 MB | 85.2 ms | 88.70% / 65.75% / 41.62% | — | 87.66% / 89.73% / 57.70% |
| `stressifier` (ByT5 CT2 fixed) | 1,143.07 MB | 1,752.3 MB | 456.8 ms | 85.42% / 57.98% / 26.32% | — | 85.06% / 80.54% / 48.60% |
| `theodotus` Transformer | 40.50 MB | 224.8 MB | 24.3 ms | 83.51% / 45.91% / 27.10% | — | 87.55% / 88.65% / 57.60% |

**Statistical significance (`tinyAccent Extended v2` vs `AccentUK Light`, exact paired McNemar):**
- **Mykyta Dev 1000:** **+76 net words** (`+104/-28`, **`p < 1e-5`**) — significantly outperforms AccentUK Light.
- **Blind Multi-Speaker Audio (`oleksa_tetiana`):** **+47 net words** (`+109/-62`, **`p = 0.00040`**) — significantly outperforms AccentUK Light.
- **UNLP 2025 (frozen):** `-29 net words` (`+130/-159`, **`p = 0.0994`**) — statistically indistinguishable at `p < 0.05` despite being **50× smaller** and **37× lighter in RAM**.

See [`BENCHMARKS.md`](BENCHMARKS.md) for 95% confidence intervals, OOV accuracy, source breakdowns, and full McNemar tables.

---

## Shipped Models

| Model File | Size | SHA-256 (prefix) | Purpose & Provenance |
|---|---:|---|---|
| `models/tinyaccent-extended-v2.tacc` | **9.595 MB** | `d750e5e1...` | **Flagship model (`Exp D`, `ema@ep13`).** Highest accuracy across all benchmarks; distilled from clean 5-teacher ensemble (`E8_CLEAN_PROPOSED`, `combiner-v1` physically excluded) with Extended Lexicon. Research / Extended Lexicon edition — see [`THIRD_PARTY_NOTICES.md`](THIRD_PARTY_NOTICES.md). |
| `models/tinyaccent-standard-v2.tacc` | **8.365 MB** | `4fb128b1...` | **Open-lexicon edition.** Zero Lang-UK / ULIF dictionary data; built strictly on Wiktionary, Wikipedia, Apache-2.0 / MIT audio, and Apache-2.0 teachers. |

Full checksums are in [`models/SHA256SUMS.txt`](models/SHA256SUMS.txt).

---

## Quickstart

### 1. Build & Test

```bash
cargo build --release
cargo test --release
```

### 2. CLI Usage

```bash
# Accentuate text directly (uses models/tinyaccent-extended-v2.tacc by default)
./target/release/tinyaccent-cli "Високі гори вкриті білим снігом."
# -> Висо́кі го́ри вкри́ті бі́лим сні́гом.

./target/release/tinyaccent-cli "З вершини гори видно все місто."
# -> З верши́ни гори́ ви́дно все мі́сто.

# Inspect per-token decision sources and confidence
./target/release/tinyaccent-cli --analyze "Усі вікна виходять на південь, а біля вікна стоїть стіл."

# Output with '+' after stressed vowel
./target/release/tinyaccent-cli --format plus-after -i fixtures/sample_ukrainian.txt

# Switch to the open-lexicon Standard v2 model
./target/release/tinyaccent-cli --model models/tinyaccent-standard-v2.tacc "Минули довгі роки праці."
```

### 3. Rust Library API

Add `tinyaccent` as a local path or Git dependency in your `Cargo.toml`:

```toml
[dependencies]
tinyaccent = { path = "../tinyaccent-release" }
```

Basic usage:

```rust
use std::fs;
use tinyaccent::{Accentuator, Options, StressFormat};

fn main() -> Result<(), String> {
    let bytes = fs::read("models/tinyaccent-extended-v2.tacc").map_err(|e| e.to_string())?;
    let acc = Accentuator::from_bytes(&bytes)?;

    let stressed = acc.accentuate("Високі гори вкриті білим снігом.", &Options::default());
    println!("{stressed}"); // Висо́кі го́ри вкри́ті бі́лим сні́гом.

    // Token-level inspection (source, vowel indices, homograph mask, confidence)
    let analysis = acc.analyze("З вершини гори видно все місто.", &Options::default());
    for tok in &analysis.tokens {
        println!("{} -> {} ({:?}, conf={:.2})", tok.clean_raw, tok.output, tok.source, tok.confidence);
    }

    // Alternate output format (e.g., '+' after vowel)
    let plus_opts = Options {
        format: StressFormat::PlusAfterVowel,
        normalize_apostrophes: true,
        ..Options::default()
    };
    println!("{}", acc.accentuate("У сім’ї все добре.", &plus_opts));
    Ok(())
}
```

Run the bundled examples:

```bash
cargo run --release --example basic
cargo run --release --example analyze
```

### 4. Verify Bit-Exact INT8 Parity Locally

```bash
./target/release/tinyaccent-bench parity \
  models/tinyaccent-extended-v2.tacc \
  fixtures/stage2_ext_parity_5000.jsonl

./target/release/tinyaccent-bench parity3 \
  models/tinyaccent-extended-v2.tacc \
  fixtures/stage3_ext_v2_parity_500.jsonl
```

Expected output:
- `PARITY: total=5000 cnn_int8_match=5000/5000 (100.0000%) final_unambig_match=5000/5000 (100.0000%)`
- `PARITY3: sents=500 tokens=2134 exact_match=2134/2134 (100.0000%) max_logit_diff=0.00005`

---

## Architecture Overview

`tinyaccent` executes a deterministic 4-stage pipeline packed into a single self-contained `TACCST3\0` binary bundle:

```text
Input UTF-8 text
  └─▶ Stage 0: Non-destructive Ukrainian normalizer & tokenizer (src/normalize.rs)
        • Preserves punctuation, casing, whitespace, and pre-stressed manual locks
        • Handles hyphenated compounds and apostrophe variants
  └─▶ Stage 1: Compact Front-Coded Lexicons (src/dict.rs)
        • FCD1 (76,356 unambiguous exceptions + high-frequency fast-path, 608 KB)
        • FCH1 (44,557 homographs with vowel candidate bitmasks + priors, 415 KB)
  └─▶ Stage 2: Character CNN-XL INT8 (src/char_cnn.rs, ~2.1 MB)
        • Predicts stress for all out-of-vocabulary and non-fast-path words
        • Multi-scale dilated character convolutions + calibrated softmax margin
  └─▶ Stage 3: 8-Layer Contextual Transformer INT8 (src/context.rs, 6.37 MB / 6.45M params)
        • Runs ONLY when a sentence contains a homograph or routing trigger
        • Subword + affix + orthographic shape + vowel-centered char window features
        • Trained with 5 auxiliary UD morphosyntactic heads (discarded at export = 0 runtime cost)
        • Distilled via calibrated CE + sparse KL from a 5-teacher ensemble (E8_CLEAN_PROPOSED)
```

---

## Documentation

- [`MODEL_CARD.md`](MODEL_CARD.md) — Architecture, training recipe, E8 teacher ensemble, dataset cleaning diff, calibration, and known limitations.
- [`BENCHMARKS.md`](BENCHMARKS.md) — Complete benchmark tables, 95% CIs, paired McNemar significance tests, latency percentiles, and Peak RSS measurements.
- [`HANDOFF.md`](HANDOFF.md) — Developer integration, local Git / bundle transfer instructions, WASM build notes, and verification checklist.
- [`THIRD_PARTY_NOTICES.md`](THIRD_PARTY_NOTICES.md) — Full licensing and dataset provenance breakdown for code, Standard v2, and Extended v2.

---

## License

- **Source code (`src/`, `examples/`, `tests/`):** Apache License 2.0 ([`LICENSE`](LICENSE)).
- **Model weight bundles (`models/*.tacc`):** See [`THIRD_PARTY_NOTICES.md`](THIRD_PARTY_NOTICES.md) for the exact provenance and licensing distinctions between `tinyaccent-standard-v2.tacc` and `tinyaccent-extended-v2.tacc`.
