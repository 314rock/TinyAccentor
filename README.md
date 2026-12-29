<div align="center">

# tinyAccent

**A Ukrainian neural stress prediction model trained from scratch, with state-of-the-art competitive accuracy in just 9.6 MiB. Powered by a portable safe Rust engine with optional SIMD acceleration.**
<br>
*Offline inference · Zero engine dependencies*

`9.6 MiB model` · `26.3 MiB peak RAM (~18 MiB working set)` · `7.8 ms UNLP CPU p50 (SIMD)` · `Native · Python · WebAssembly`

</div>

---

**tinyAccent** places lexical stress in Ukrainian text offline, using sentence and cross-sentence context to resolve **heteronyms** — words whose stress depends on grammar or meaning.

```text
Високі гори вкриті білим снігом.                              →  Висо́кі го́ри вкри́ті бі́лим сні́гом.
З вершини гори видно все місто.                               →  З верши́ни гори́ ви́дно все мі́сто.
Усі вікна виходять на південь, а біля вікна стоїть стіл.      →  Усі́ ві́кна вихо́дять на пі́вдень, а бі́ля вікна́ стої́ть стіл.

# Cross-sentence context (identical second sentence)
Лицарі довго штурмували фортецю. Старий замок не витримав.    →  Ли́царі до́вго штурмува́ли форте́цю. Стари́й за́мок не ви́тримав.
Ключ застряг у дверях. Старий замок не витримав.              →  Ключ застря́г у две́рях. Стари́й замо́к не ви́тримав.
```

Built for TTS front-ends, edge devices, browsers, and servers where shipping a 500 MiB – 1.1 GiB Python NLP stack is not an option.

## Benchmarks at a glance

Parameter counts cover neural weights. Each tinyAccent v5 file contains 8,529,450 parameters (2,075,009 CNN + 6,454,441 Transformer), plus the lexicons. For AccentUK Light, the two counts cover the stress model and token encoder only. A dash means the count for the evaluated configuration is unverified.

### UK-StressBench v1.0.2 *(2,921 items · 7,371 targets)*

```text
Composite score                                          Model size   Runtime
────────────────────────────────────────────────────────────────────────────────────────────
tinyAccent Extended v5    ██████████████████▎  91.55%       9.6 MiB   Rust std (0 deps)
LilStressor v17           ██████████████████   90.15%      86.7 MiB   Python + ONNX Runtime
tinyAccent Standard v5    ████████████████▋    83.69%       9.6 MiB   Rust std (0 deps)
AccentUK Light 0.3.3      █████████████▌       67.68%     483.7 MiB   Python + CTranslate2 + spaCy
Naholos Hybrid 0.1.0      █████████▉           49.61%     792.1 MiB   Python + PyTorch (GPU)
Ukrainian Accentor 0.1.1  ███████              35.04%       1.2 MiB   Python + PyTorch
```

| System | Parameters | Size | Composite | Head mF1 | Long-tail mF1 | Discourse *(tgt / pair)* | OOV |
|---|---:|---:|---:|---:|---:|---:|---:|
| **tinyAccent Extended v5** | 8.53M | **9.6 MiB** | **91.55%** | **97.46%** | **97.08%** | **78.48% / 58.79%** | **97.95%** |
| LilStressor v17 *(FP32)* | 22.6M | 86.7 MiB | 90.15% | 97.31% | 95.57% | 76.36% / 53.33% | 95.23% |
| **tinyAccent Standard v5** | 8.53M | **9.6 MiB** | 83.69% | 90.73% | 91.85% | 64.85% / 36.36% | 97.50% |
| AccentUK Light 0.3.3 | 278M + 110M | 483.7 MiB | 67.68% | 70.33% | 68.54% | 57.58% / 16.97% | 97.27% |
| Naholos Hybrid 0.1.0 | 415.3M (tagger) | 792.1 MiB | 49.61% | 42.60% | 43.28% | 50.30% / 0.61% | 93.64% |
| Ukrainian Accentor 0.1.1 | 302K | 1.2 MiB | 35.04% | 33.11% | 31.51% | 49.09% / 0.00% | 79.32% |

### UNLP 2025 Shared Task *(1,026 sentences · 9,455 words)*

```text
Clean macro-F1 (word acc.)                                    Model size    CPU p50
────────────────────────────────────────────────────────────────────────────────────────────
tinyAccent Extended v5    █████████████████    84.79% (97.58%)     9.6 MiB     7.8 ms
LilStressor v17           ████████████████▋    83.55% (97.10%)    86.7 MiB    10.7 ms
tinyAccent Standard v5    ████████████████     80.03% (97.27%)     9.6 MiB     7.8 ms
AccentUK Light            ██████████████       69.99% (96.09%)   483.7 MiB   106.5 ms
ukrainian-word-stress     ██████████▍          52.11% (88.70%)   717.6 MiB    85.2 ms
stressifier (ByT5)        ████████             40.27% (85.42%) 1,143.1 MiB   456.8 ms
theodotus Transformer     ███████              35.22% (83.51%)    40.5 MiB    24.3 ms
Ukrainian Accentor 0.1.1  ██████▋              33.70% (73.91%)     1.2 MiB     5.3 ms
```

| System | Parameters | Size | Peak RAM¹ | CPU p50 | Clean Word | Clean mF1 | Off mF1 | Off EM |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **tinyAccent Extended v5** | 8.53M | **9.6 MiB** | **26.3 MiB** | **7.8 ms** | **97.58%** | **84.79%** | 79.27% | **80.51%** |
| LilStressor v17 *(FP32)* | 22.6M | 86.7 MiB | 260.7 MiB | 10.7 ms | 97.10% | 83.55% | **80.39%** | 77.49% |
| **tinyAccent Standard v5** | 8.53M | **9.6 MiB** | **26.3 MiB** | **7.8 ms** | 97.27% | 80.03% | 73.24% | 78.17% |
| AccentUK Light | 278M + 110M | 483.7 MiB | 1,903 MiB | 106.5 ms | 96.09% | 69.99% | 61.53% | 69.98% |
| ukrainian-word-stress *(Stanza)* | — | 717.6 MiB | 1,445 MiB | 85.2 ms | 88.70% | 52.11% | 47.36% | 41.52% |
| stressifier *(ByT5)* | — | 1,143.1 MiB | 1,752 MiB | 456.8 ms | 85.42% | 40.27% | 36.84% | 25.05% |
| theodotus Transformer | — | 40.5 MiB | 225 MiB | 24.3 ms | 83.51% | 35.22% | 32.20% | 26.90% |
| Ukrainian Accentor 0.1.1 | 302K | 1.2 MiB | 618.7 MiB | 5.3 ms | 73.91% | 33.70% | 28.32% | 17.15% |

¹ *Peak RAM for tinyAccent is the process peak during model loading (`~18–19 MiB` steady working set after dropping the input buffer). LilStressor v17 peak RAM includes the Python evaluation process and its datasets. On UNLP Official macro-F1, Extended v5 vs LilStressor v17 (`79.27%` vs `80.39%`, `11W/12L`, `p = 0.526`) is not statistically significant. On held-out audiobooks, Standard v5 reaches `95.89% / 97.40%` word accuracy (Blind / Mykyta) and Extended v5 reaches `95.87% / 97.35%` (`95.68%` Mykyta heteronyms).*

<details>
<summary><b>v0.5.0 → v0.6.0 jump</b> (+20.6 pp UK-StressBench, +13.2 pp UNLP Official macro-F1)</summary>

| Metric | tinyAccent Extended v4 → **v5** | tinyAccent Standard v3 → **v5** |
|---|---:|---:|
| UK-StressBench v1.0.2 | `70.95% →` **91.55%** *(+20.60 pp)* | `66.43% →` **83.69%** *(+17.26 pp)* |
| Discourse *(target / pair)* | `54.55 / 12.12% →` **78.48 / 58.79%** | `53.33 / 10.30% →` **64.85 / 36.36%** |
| UNLP Clean macro-F1 | `72.38% →` **84.79%** *(+12.41 pp)* | `65.59% →` **80.03%** *(+14.44 pp)* |
| UNLP Official macro-F1 | `66.06% →` **79.27%** *(+13.21 pp)* | `57.27% →` **73.24%** *(+15.97 pp)* |
| UNLP Official sentence EM | `72.61% →` **80.51%** *(+7.90 pp)* | `62.18% →` **78.17%** *(+15.99 pp)* |
| UNLP Custom heteronyms *(word)* | `90.86% →` **95.78%** *(+4.92 pp)* | `88.76% →` **94.03%** *(+5.27 pp)* |
| Mykyta dev heteronyms | `93.51% →` **95.68%** *(+2.17 pp)* | `90.27% →` **95.14%** *(+4.87 pp)* |
| Blind audiobook *(word / het)* | `96.31 / 95.16% →` 95.87 / 92.47% | `95.66 / 93.55% →` **95.89** / 93.01% |

</details>

All tinyAccent numbers come from the release binary in this repository (`100.0000%` Stage 2 & Stage 3 INT8 parity; zero benchmark text used in training, selection, or tuning). Full tables, confidence intervals, and reproduction commands: **[BENCHMARKS.md](BENCHMARKS.md)** · **[RELEASE_NOTES.md](RELEASE_NOTES.md)**.

## Quick start

### CLI (Rust)

Run from the root of your v0.6.1 checkout with the v5 model files in `models/`.

```bash
# Default: portable pure safe Rust (#![forbid(unsafe_code)], K3)
cargo build --release --locked

# Recommended: SIMD K5 (AVX2+FMA / ARM64 NEON, exact parity)
cargo build --release --locked --features simd
```

```bash
./target/release/tinyaccent-cli "З вершини гори видно все місто."
# З верши́ни гори́ ви́дно все мі́сто.

# Use Standard v5 (Stage 3 trained without uk-stress-dataset)
./target/release/tinyaccent-cli -m models/tinyaccent-standard-v5.tacc "Високі гори вкриті білим снігом."

# TTS-friendly '+' after the stressed vowel
./target/release/tinyaccent-cli --format plus-after "Нам не вистачає душевного тепла."

# Batch file processing & per-word decision analysis
./target/release/tinyaccent-cli -i input.txt -o output.txt
./target/release/tinyaccent-cli --analyze "Біля вікна стоїть стіл."
#   вікна  -> вікна́  | ContextHomograph | vowels=[1] | mask=0x0003 | conf=0.995
```

Formats: `acute` (`го́ри`, default, U+0301), `plus-after` (`го+ри`), `plus-before` (`г+ори`), `ipa` (`гˈори`).

### Python

The [wheel workflow](.github/workflows/python-wheels.yml) targets **Linux x64/ARM64, Windows x64/ARM64, and macOS ARM64**. Wheels require CPython 3.11+ and include SIMD `K5`. Use an available wheel from [Releases](https://github.com/314rock/TinyAccentor/releases) or [build from source](bindings/python/README.md#build-and-install). The command below uses the locally built Windows x64 wheel.

```bash
python -m pip install ./dist/tinyaccent-0.6.1-cp311-abi3-win_amd64.whl
```

```python
from tinyaccent import Accentuator

acc = Accentuator("models/tinyaccent-extended-v5.tacc")  # or models/tinyaccent-standard-v5.tacc
print(acc.accentuate("З вершини гори видно все місто."))
# З верши́ни гори́ ви́дно все мі́сто.
```

### Rust library & WebAssembly

[Add tinyAccent as a local Rust dependency](HANDOFF.md#3-integrate) before using this example in your project.

```rust
use tinyaccent::{Accentuator, Options, StressFormat};

fn main() -> Result<(), String> {
    let bytes = std::fs::read("models/tinyaccent-extended-v5.tacc").map_err(|e| e.to_string())?;
    let acc = Accentuator::from_bytes(&bytes)?; // load once, reuse (Send + Sync)
    drop(bytes); // release the raw 9.6 MiB buffer (~18 MiB steady-state working set)

    let tts = Options { format: StressFormat::PlusAfterVowel, normalize_apostrophes: true, ..Default::default() };
    println!("{}", acc.accentuate("У сім’ї все добре.", &tts));
    Ok(())
}
```

More examples in [`examples/`](examples/) (`basic`, `analyze`). For **WebAssembly** (`wasm32-unknown-unknown`, portable or `+simd128`), see [HANDOFF.md](HANDOFF.md#4-webassembly).

## Models

| Edition | File | Size | UKSB / UNLP Off mF1 | Best for |
|---|---|---:|---:|---|
| **tinyAccent Extended v5** *(default)* | [`tinyaccent-extended-v5.tacc`](models/tinyaccent-extended-v5.tacc) | 9.6 MiB | **91.55% / 79.27%** | Maximum accuracy on general text, rare heteronyms, and cross-sentence discourse. Stage 3 includes `uk-stress-dataset` v1.1. |
| **tinyAccent Standard v5** | [`tinyaccent-standard-v5.tacc`](models/tinyaccent-standard-v5.tacc) | 9.6 MiB | **83.69% / 73.24%** | Stage 3 trained **without** `uk-stress-dataset`. Slightly higher audiobook word accuracy (`95.89% / 97.40%`). |

Both files are drop-in compatible with the v0.5.0 and v0.6.0 engines. **Provenance note:** `Standard v5` uses the shared Extended v4 lexicon (ULIF-derived) and UberText; if you need the earlier open-lexicon `Standard v3` (`8.4 MiB`, without ULIF or UberText) or `Extended v4`, download them from [`v0.5.0`](https://github.com/314rock/TinyAccentor/releases/tag/v0.5.0).

[SHA-256 checksums](models/SHA256SUMS.txt) · [Third-party notices](THIRD_PARTY_NOTICES.md)

## How it works

```text
text ─▶ Stage 0  Tokenizer & normalizer      keeps punctuation, case, manual stress (за́мок / за+мок)
     ─▶ Stage 1  Compressed lexicons         76.3K fast-path words · 44.6K homographs with candidate masks
     ─▶ Stage 2  Character CNN (INT8)        stress for out-of-vocabulary words
     ─▶ Stage 3  8-layer Transformer (INT8)  6.45M params, picks the reading of each homograph in context
```

Stage 3 runs only when a sentence contains a homograph or a low-confidence out-of-vocabulary word. INT8 weights stay compact in RAM (`i8 + scale`) and dequantize on the fly in L1 tiles (`K3` safe default, `K5` SIMD for AVX2+FMA / ARM64 NEON / WASM SIMD128). Details: **[MODEL_CARD.md](MODEL_CARD.md)**.

## Limitations

- **Audiobooks.** Extended v5 delivers major gains on rare heteronyms and discourse (`+20.6 pp` UKSB, `+13.2 pp` UNLP Official mF1), while Blind audiobook heteronym accuracy shifted from `95.16%` to `92.47%` (`93.01%` on Standard v5).
- **Rare senses.** Archaic, dialectal, or niche readings absent from training may still be mis-stressed; manually marked stress is always preserved.
- **Context window.** Stage 3 attends over up to 64 tokens. Split long paragraphs into sentences or short pairs of related sentences.
- **Monosyllables** are left unmarked by default (`--mark-monosyllables` to change).

## Documentation

- [RELEASE_NOTES.md](RELEASE_NOTES.md) — v0.6.0 summary, upgrade guide, and SHA-256 checksums
- [BENCHMARKS.md](BENCHMARKS.md) — eight-system UK-StressBench results, UNLP scores, historical baselines, and reproduction
- [MODEL_CARD.md](MODEL_CARD.md) — architecture, training overview, edition guide, and limitations
- [HANDOFF.md](HANDOFF.md) — verification checklist, Rust integration, and WebAssembly
- [CHANGELOG.md](CHANGELOG.md) — release history
- [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md) — data and model provenance

## License

Source code: [Apache-2.0](LICENSE). Model files: see [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md).
