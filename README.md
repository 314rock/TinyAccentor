<div align="center">

# tinyAccent

**Context-aware Ukrainian word stress in under 10 MB, written in pure safe Rust.**

`9.6 MB model` · `~52 MB RAM` · `~14–17 ms per sentence on CPU` · `0 runtime dependencies` · `Native · C FFI · WebAssembly`

</div>

---

tinyAccent places lexical stress in Ukrainian text, including **heteronyms**: words whose stress depends on meaning or grammar.

```text
Високі гори вкриті білим снігом.          →  Висо́кі го́ри вкри́ті бі́лим сні́гом.
З вершини гори видно все місто.           →  З верши́ни гори́ ви́дно все мі́сто.
Усі вікна виходять на південь,            →  Усі́ ві́кна вихо́дять на пі́вдень,
а біля вікна стоїть стіл.                 →  а бі́ля вікна́ стої́ть стіл.
```

The whole model ships as one INT8 file and runs in pure safe Rust (`#![forbid(unsafe_code)]`). The core engine uses only the Rust standard library. It is built for TTS front-ends, edge devices, browsers and servers where a multi-hundred-megabyte NLP stack is not an option.

## Why tinyAccent

| | **tinyAccent v0.3** | AccentUK Light |
|---|---:|---:|
| Model size | **9.6 MB** | 483.7 MB |
| Peak RAM | **52 MB** | 1,903 MB |
| p50 latency (CPU, per sentence) | **14–17 ms** | 106 ms |
| Runtime | Rust `std` only | Python + CTranslate2 + spaCy |
| UNLP 2025 word accuracy | 95.92% | 96.09% *(difference not significant, p = 0.37)* |
| Audiobook word accuracy (2 test sets) | **96.31% / 97.86%** *(significantly better, p < 0.001)* | 95.20% / 96.14% |

tinyAccent reaches the same word accuracy as AccentUK Light on UNLP 2025 and is better on held-out audiobook text, with a model **50× smaller** and **37× less memory**. The remaining gap is on rare heteronyms; see [Limitations](#limitations).

## Quick start

```bash
git clone https://github.com/314rock/TinyAccentor.git
cd TinyAccentor
cargo build --release
cargo test --locked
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
#   вікна  -> вікна́  | ContextHomograph | vowels=[1] | mask=0x0003 | conf=0.861
```

Output formats: `acute` (`го́ри`, default, U+0301), `plus-after` (`го+ри`), `plus-before` (`г+ори`), `ipa` (`гˈори`).

### Rust library

```toml
[dependencies]
tinyaccent = { path = "../tinyaccent" }
```

```rust
use tinyaccent::{Accentuator, Options, StressFormat};

fn main() -> Result<(), String> {
    let bytes = std::fs::read("models/tinyaccent-extended-v3.tacc").map_err(|e| e.to_string())?;
    let acc = Accentuator::from_bytes(&bytes)?; // load once, reuse (Send + Sync)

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

Download the wheel for Linux (x64 or ARM64), Windows x64, or macOS ARM64 from the [v0.3.0 release](https://github.com/314rock/TinyAccentor/releases/tag/v0.3.0).

For Windows ARM64 (Snapdragon), use ARM64 CPython 3.11+. The `win_arm64` wheel is available as the `tinyaccent-windows-arm64` artifact from successful [Python wheels CI runs](https://github.com/314rock/TinyAccentor/actions/workflows/python-wheels.yml).

Use CPython 3.11+ on Windows x64 for the example below. Put the wheel and the [Standard v2 model](https://raw.githubusercontent.com/314rock/TinyAccentor/fb205b6b27d07c2c9ef7069a9d08b8fd57d23e2f/models/tinyaccent-standard-v2.tacc) in the same directory and run the commands below from there.

```bash
python -m pip install ./tinyaccent-0.3.0-cp311-abi3-win_amd64.whl
```

```python
from tinyaccent import Accentuator

acc = Accentuator("tinyaccent-standard-v2.tacc")
print(acc.accentuate("З вершини гори видно все місто."))
# З верши́ни гори́ ви́дно все мі́сто.
```

To use a newer compatible model, pass its filename to `Accentuator` without reinstalling the wheel.

See the [Python build guide](bindings/python/README.md#build-and-install) to build a wheel.

## Results

All numbers come from the **release binary in this repository** running the shipped INT8 model on CPU. No benchmark text was used for training, model selection or threshold tuning.

| Benchmark | Words | Word acc. [95% CI] | Heteronym acc. | Sentence EM |
|---|---:|---|---:|---:|
| **UNLP 2025** (shared-task test set) | 9,455 | **95.92%** [95.49, 96.33] | 81.13% | 67.06% |
| **Blind audiobook test** (2 unseen narrators) | 4,358 | **96.31%** [95.73, 96.86] | 94.09% | 83.73% |
| **Mykyta dev** (audiobook) | 4,304 | **97.86%** [97.43, 98.28] | 94.05% | 90.70% |

Head-to-head with AccentUK Light (exact paired McNemar test, words won / lost):

| Benchmark | All words | Heteronyms |
|---|---|---|
| UNLP 2025 | +134 / −150, p = 0.37 (tie) | +48 / −81, p = 0.005 (AccentUK better) |
| Blind audiobook | **+105 / −57, p = 0.0002** | +2 / −6, p = 0.29 (tie) |
| Mykyta dev | **+101 / −27, p < 10⁻⁶** | +4 / −1, p = 0.38 (tie) |

Full tables, other systems, per-source breakdowns, latency percentiles and reproduction steps: **[BENCHMARKS.md](BENCHMARKS.md)**.

## How it works

```text
text ─▶ Stage 0  Tokenizer & normalizer      keeps punctuation, case, manual stress (за́мок / за+мок)
     ─▶ Stage 1  Compressed lexicons         76K fast-path words · 44.5K homographs with candidate masks
     ─▶ Stage 2  Character CNN (INT8)        stress for out-of-vocabulary words
     ─▶ Stage 3  8-layer Transformer (INT8)  6.45M params, picks the reading of each homograph in context
```

Stage 3 runs only for sentences that contain a homograph. It was distilled from a five-teacher ensemble (morphology, cross-encoder, word-sense and tagger models) over about 440K leakage-filtered sentences of encyclopedic, literary and audiobook text. Details: **[MODEL_CARD.md](MODEL_CARD.md)**.

## Models

| File | Size | Use it when |
|---|---:|---|
| `models/tinyaccent-extended-v3.tacc` | 9.6 MB | **Default.** Highest accuracy. Uses an extended lexicon; check [the notice](THIRD_PARTY_NOTICES.md) before redistributing. |
| `models/tinyaccent-standard-v2.tacc` | 8.4 MB | You need fully open data provenance (Wiktionary, Wikipedia, open audio, Apache-2.0 teachers). UNLP 2025: 94.34% word acc. |

SHA-256 checksums: [`models/SHA256SUMS.txt`](models/SHA256SUMS.txt).

## Limitations

- **Rare heteronyms.** Common heteronyms are reliable. Readings seen rarely or never in training are weaker: heteronym macro-F1 on UNLP 2025 is 59.5% vs 70.0% for AccentUK Light, mostly on its hand-built "custom" subset.
- **Context window.** Stage 3 sees up to 64 tokens. Split long paragraphs into sentences.
- **Monosyllables** are left unmarked by default (`--mark-monosyllables` to change).

## Documentation

- [MODEL_CARD.md](MODEL_CARD.md): architecture, training data, distillation, intended use
- [BENCHMARKS.md](BENCHMARKS.md): complete evaluation and reproduction
- [HANDOFF.md](HANDOFF.md): integration guide, verification checklist, WebAssembly
- [CHANGELOG.md](CHANGELOG.md): release history
- [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md): data and model provenance

## License

Source code: [Apache-2.0](LICENSE). Model files: see [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md).
