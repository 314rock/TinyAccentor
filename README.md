<div align="center">

# tinyAccent

**A Ukrainian neural stress prediction model trained from scratch, with state-of-the-art competitive accuracy in just 9.6 MiB. Powered by pure safe Rust (optional SIMD).**

`9.6 MiB model` · `~18 MiB working set (26.3 MiB peak)` · `~6–8 ms per sentence on CPU (SIMD)` · `0 runtime dependencies` · `Native · Python · C FFI · WebAssembly`

</div>

---

tinyAccent places lexical stress in Ukrainian text, including **heteronyms**: words whose stress depends on meaning or grammar.

```text
Високі гори вкриті білим снігом.          →  Висо́кі го́ри вкри́ті бі́лим сні́гом.
З вершини гори видно все місто.           →  З верши́ни гори́ ви́дно все мі́сто.
Усі вікна виходять на південь,            →  Усі́ ві́кна вихо́дять на пі́вдень,
а біля вікна стоїть стіл.                 →  а бі́ля вікна́ стої́ть стіл.
```

The whole model ships as one INT8 file. The default engine runs in pure safe Rust (`#![forbid(unsafe_code)]`) using only the Rust standard library; optional `--features simd` enables hardware SIMD intrinsics (AVX2+FMA, ARM64 NEON, WASM SIMD128) with automatic safe fallback. It is built for TTS front-ends, edge devices, browsers and servers where a multi-hundred-megabyte NLP stack is not an option.

## Why tinyAccent

| | **tinyAccent v0.5** | AccentUK Light |
|---|---:|---:|
| Model size | **9.6 MiB** | 483.7 MiB |
| Peak RAM (incl. model load) | **26.3 MiB** | 1,903 MiB |
| Working Set (after dropping `.tacc` buffer) | **18.1–19.1 MiB** | — |
| WASM linear memory (`+simd128`) | **21.9 MiB** | — |
| p50 latency (CPU, per sentence) | **6.5–7.6 ms** *(SIMD)* · **12.1–14.8 ms** *(safe)* | 106 ms |
| Cold model load | **6.5 ms** | — |
| Runtime | Rust `std` only | Python + CTranslate2 + spaCy |
| UNLP 2025 word accuracy | **96.55%** *(p = 0.012)* | 96.09% |
| UNLP 2025 heteronym accuracy | **86.07%** *(p = 0.021)* | 83.81% |
| UNLP 2025 heteronym macro-F1 | **72.38%** | 69.99% |
| UNLP 2025 Custom heteronyms | **71.53%** | 70.05% |
| UNLP 2025 sentence exact match | **72.81%** | 70.57% |
| Audiobook word accuracy (2 test sets) | **96.31% / 97.86%** *(p < 0.001)* | 95.20% / 96.14% |

tinyAccent v0.5 outperforms AccentUK Light across **UNLP 2025** (all words, heteronyms, macro-F1, Custom heteronyms, and sentence exact match) and both held-out audiobook benchmarks, with a model **50× smaller**, **~72× less peak RAM** (`~18–19 MiB` steady-state working set), and **~14× faster** CPU inference (with `--features simd`).

## Quick start

```bash
git clone https://github.com/314rock/TinyAccentor.git
cd TinyAccentor

# Default: portable pure safe Rust (#![forbid(unsafe_code)], K3 block-dequant)
cargo build --release --locked
cargo test --release --locked

# Recommended for CLI / native servers: SIMD K5 (AVX2+FMA / ARM64 NEON, exact parity)
cargo build --release --locked --features simd
```

### Command line

```bash
./target/release/tinyaccent-cli "З вершини гори видно все місто."
# З верши́ни гори́ ви́дно все мі́сто.

# '+' after the stressed vowel (UNLP / TTS-friendly)
./target/release/tinyaccent-cli --format plus-after "Нам не вистачає душевного тепла."

# Process a file, one sentence per line
./target/release/tinyaccent-cli -i input.txt -o output.txt

# Inspect how each word was decided
./target/release/tinyaccent-cli --analyze "Біля вікна стоїть стіл."
#   вікна  -> вікна́  | ContextHomograph | vowels=[1] | mask=0x0003 | conf=0.986
```

Output formats: `acute` (`го́ри`, default, U+0301), `plus-after` (`го+ри`), `plus-before` (`г+ори`), `ipa` (`гˈори`).

### Rust library

```toml
[dependencies]
tinyaccent = { path = "../TinyAccentor" }
```

```rust
use tinyaccent::{Accentuator, Options, StressFormat};

fn main() -> Result<(), String> {
    let bytes = std::fs::read("models/tinyaccent-extended-v4.tacc").map_err(|e| e.to_string())?;
    let acc = Accentuator::from_bytes(&bytes)?; // load once, reuse (Send + Sync)
    drop(bytes); // release the raw 9.6 MiB .tacc buffer (~18 MiB steady-state working set)

    println!("{}", acc.accentuate("Високі гори вкриті білим снігом.", &Options::default()));

    let tts = Options {
        format: StressFormat::PlusAfterVowel,
        normalize_apostrophes: true,
        ..Options::default()
    };
    println!("{}", acc.accentuate("У сім’ї все добре.", &tts));
    Ok(())
}
```

More in [`examples/`](examples/): `cargo run --release --example basic` and `--example analyze`.

### Python

Download the wheel for Linux (x64 or ARM64), Windows (x64 or ARM64), or macOS ARM64 from the [Releases](https://github.com/314rock/TinyAccentor/releases) page (`v0.5.0` wheels include SIMD `K5` acceleration with automatic safe fallback and load the exact same `.tacc` models without re-downloading weights).

For Windows ARM64 (Snapdragon), use ARM64 CPython 3.11+. The `win_arm64` wheel is available on the Releases page and as the `tinyaccent-windows-arm64` artifact from successful [Python wheels CI runs](https://github.com/314rock/TinyAccentor/actions/workflows/python-wheels.yml).

Put the wheel and the default [`models/tinyaccent-extended-v4.tacc`](models/tinyaccent-extended-v4.tacc) model in the same directory (or pass the path to `models/tinyaccent-extended-v4.tacc`) and run:

```bash
python -m pip install ./tinyaccent-0.5.0-cp311-abi3-win_amd64.whl
```

```python
from tinyaccent import Accentuator

acc = Accentuator("tinyaccent-extended-v4.tacc")
print(acc.accentuate("З вершини гори видно все місто."))
# З верши́ни гори́ ви́дно все мі́сто.
```

To swap models (for example, to [`tinyaccent-standard-v3.tacc`](models/tinyaccent-standard-v3.tacc)), pass the new filename to `Accentuator` without reinstalling the wheel.

See the [Python build guide](bindings/python/README.md#build-and-install) to build a wheel from source.

## Results

All numbers come from the **release binary in this repository** running the shipped INT8 model (`tinyaccent-extended-v4.tacc`) on CPU. Both safe Rust (`K3`) and SIMD (`K5`) produce identical predictions (`0 / 2,942` sentence differences vs v0.4.0). No benchmark text was used for training, model selection or threshold tuning.

| Benchmark | Words | Word acc. [95% CI] | Heteronym acc. | Sentence EM |
|---|---:|---|---:|---:|
| **UNLP 2025** (shared-task test set) | 9,455 | **96.55%** [96.15, 96.93] | 86.07% | 72.81% |
| **Blind audiobook test** (2 unseen narrators) | 4,358 | **96.31%** [95.73, 96.86] | 95.16% | 83.95% |
| **Mykyta dev** (audiobook) | 4,304 | **97.86%** [97.43, 98.27] | 93.51% | 90.60% |

Head-to-head with AccentUK Light (exact paired McNemar test, words won / lost):

| Benchmark | All words | Heteronyms |
|---|---|---|
| UNLP 2025 | **+170 / −126, p = 0.012** | **+83 / −55, p = 0.021** |
| Blind audiobook | **+108 / −60, p = 0.0003** | +4 / −6, p = 0.754 (not statistically significant) |
| Mykyta dev | **+100 / −26, p < 10⁻⁶** | +3 / −1, p = 0.625 (not statistically significant) |

Full tables, `Standard v3`, other systems, per-source breakdowns, latency percentiles and reproduction steps: **[BENCHMARKS.md](BENCHMARKS.md)**.

## How it works

```text
text ─▶ Stage 0  Tokenizer & normalizer      keeps punctuation, case, manual stress (за́мок / за+мок)
     ─▶ Stage 1  Compressed lexicons         76.3K fast-path words · 44.6K homographs with candidate masks
     ─▶ Stage 2  Character CNN (INT8)        stress for out-of-vocabulary words
     ─▶ Stage 3  8-layer Transformer (INT8)  6.45M params, picks the reading of each homograph in context
```

Stage 3 runs only when a sentence contains a homograph or a low-confidence OOV word. INT8 weights stay compact in RAM (`i8 + scale`) and are dequantized on the fly in small L1 tiles (`K3` safe default, `--features simd` `K5` for AVX2+FMA / ARM64 NEON / WASM SIMD128, and experimental `--features simd-w8a7` `K6` on x86-64 AVX2). Training combines natural Ukrainian corpora with a custom specialized dataset of 37,607 sentences covering 1,924 heteronym wordforms, strictly filtered against all evaluation benchmarks. Details: **[MODEL_CARD.md](MODEL_CARD.md)**.

## Models

| File | Size | Use it when |
|---|---:|---|
| [`models/tinyaccent-extended-v4.tacc`](models/tinyaccent-extended-v4.tacc) | 9.6 MiB | **Default.** Highest accuracy (UNLP 2025: **96.55%** word / **86.07%** heteronym / **72.38%** macro-F1). Check [the notice](THIRD_PARTY_NOTICES.md) before redistributing. |
| [`models/tinyaccent-standard-v3.tacc`](models/tinyaccent-standard-v3.tacc) | 8.4 MiB | Open-lexicon edition built without ULIF or UberText resources (UNLP 2025: **94.83%** word / **81.21%** heteronym / **65.59%** macro-F1). |

Both models are unchanged from v0.4.0 and drop-in compatible with the v0.3.0 / v0.4.0 / v0.5.0 Rust library, CLI, C FFI, WASM, and Python bindings. Previous `v3`/`v2` models remain archived at tag [`v0.3.0`](https://github.com/314rock/TinyAccentor/releases/tag/v0.3.0).

SHA-256 checksums: [`models/SHA256SUMS.txt`](models/SHA256SUMS.txt).

## Limitations

- **Unseen rare heteronyms.** v0.4 substantially improves rare context-dependent readings (UNLP heteronym macro-F1 rose from 59.46% to 72.38%), but highly specialized, archaic, or domain-specific heteronym senses absent from training can still fail.
- **Context window.** Stage 3 attends over up to 64 tokens. Split long paragraphs into sentences.
- **Monosyllables** are left unmarked by default (`--mark-monosyllables` to change).

## Documentation

- [MODEL_CARD.md](MODEL_CARD.md): architecture, training overview, intended use
- [BENCHMARKS.md](BENCHMARKS.md): complete evaluation and reproduction
- [HANDOFF.md](HANDOFF.md): integration guide, verification checklist, WebAssembly
- [CHANGELOG.md](CHANGELOG.md): release history
- [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md): data and model provenance

## License

Source code: [Apache-2.0](LICENSE). Model files: see [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md).
