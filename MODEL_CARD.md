# Model Card: tinyAccent Extended v4

| | |
|---|---|
| **Model** | [`models/tinyaccent-extended-v4.tacc`](models/tinyaccent-extended-v4.tacc) |
| **Version** | 0.5.0 *(model weights unchanged from 0.4.0)* |
| **Task** | Ukrainian lexical stress placement, including context-dependent heteronyms |
| **Size** | 10,061,086 bytes (9.6 MiB), single file, INT8 |
| **Runtime** | Pure safe Rust default (optional SIMD intrinsics), no dependencies; native, Python, C FFI, WebAssembly |
| **SHA-256** | `349f57498e9027f7180985289b1dea33f953d8a95b97349b99de3ee8e892b783` |

## Intended use

- Stress marking for Ukrainian **text-to-speech** front-ends, both U+0301 and `+` formats.
- Reading aids, language learning tools, corpus annotation.
- On-device, browser, and low-resource server deployments where Python ML stacks are impractical.

**Out of scope:** languages other than Ukrainian, and text that is not in Cyrillic script.

The model gives one deterministic answer per word. Use `analyze()` to get per-word confidence and decision source, for example to flag uncertain heteronyms for human review.

## Architecture

Unchanged from v0.3.0 / v0.4.0 — drop-in compatible with existing Rust, C FFI, WebAssembly, and Python integrations. In v0.5.0, INT8 weights remain compact in RAM (`i8 + scale`) and are dequantized on the fly in L1 tiles instead of expanding to permanent FP32 copies.

| Stage | Component | Size |
|---|---|---:|
| 0 | Non-destructive tokenizer and normalizer. Preserves punctuation, case and user-supplied stress marks; handles apostrophes and hyphenated compounds | code |
| 1 | Front-coded lexicons: 76,309 unambiguous and fast-path entries; 44,557 homographs with candidate-vowel masks and frequency priors | 1.0 MiB |
| 2 | Character CNN (INT8) for out-of-vocabulary words | 2.0 MiB |
| 3 | `ctx_tx_8l_mt`: 8-layer Transformer encoder, 6.45M parameters, INT8. Inputs: subword, affix, orthographic shape and vowel-centred character windows. A pointer head scores every vowel | 6.6 MiB |

**Routing.** Words with manual stress are never changed. Monosyllables are skipped. Unambiguous words come from the lexicon. Homographs are resolved by Stage 3, restricted to their valid candidate vowels. Remaining words go to Stage 2.

## Training overview

- **Natural corpora.** Multi-domain Ukrainian text covering Wikipedia, fiction, news/social/legal prose, official parliamentary text, and human-narrated audiobooks (gold aligned stress), rebuilt with cleaned dictionaries and labels.
- **Custom synthetic heteronym dataset.** To address rare and low-frequency contextual heteronym readings that appear seldom in natural corpora, v0.4 adds a custom specialized dataset of 37,607 sentences covering 1,924 verified Ukrainian heteronym wordforms.
- **Leakage control.** Every training sentence (natural and synthetic) was filtered against UNLP 2025, the blind audiobook test, and Mykyta dev, with zero exact sentence matches and zero shared word 6-grams allowed. Model checkpoints were selected solely on held-out internal validation splits, never on test benchmarks.

## Evaluation

Measured with this repository's release binary. Full details and comparisons (including `tinyaccent-standard-v3.tacc`) are in [BENCHMARKS.md](BENCHMARKS.md).

| Benchmark | Word acc. [95% CI] | Heteronym acc. | Sentence EM |
|---|---|---:|---:|
| UNLP 2025 | **96.55%** [96.15, 96.93] | 86.07% *(macro-F1: 72.38%)* | 72.81% |
| Blind audiobook (2 unseen narrators) | **96.31%** [95.73, 96.86] | 95.16% | 83.95% |
| Mykyta dev | **97.86%** [97.43, 98.27] | 93.51% | 90.60% |

On v0.5.0, Peak RAM (during `from_bytes`) is **26.3 MiB**, steady-state Working Set after dropping the input `.tacc` buffer is **18.1–19.1 MiB** (`16.7 MiB` idle, `13.3 MiB` private heap), and WASM linear memory is **21.9 MiB**. Cold model load is **6.5 ms**. Single-threaded CPU p50 latency is **6.5–7.6 ms** with `--features simd` (`K5`, exact `W8A32`) or **12.1–14.8 ms** in portable safe Rust (`K3`, `#![forbid(unsafe_code)]`). Both modes achieve 100.0000% parity against the reference implementation (5,000/5,000 Stage 2 words; 2,134/2,134 Stage 3 tokens; `0 / 2,942` sentence diffs vs v0.4.0).

## Limitations

- **Unseen rare readings.** Although v0.4 raises UNLP heteronym macro-F1 from 59.46% to 72.38% and Custom heteronym accuracy from 58.42% to 71.53%, rare archaic, dialectal, or specialized senses absent from training may still be mis-stressed.
- **Context.** Stage 3 attends over at most 64 tokens. Feed sentences, not paragraphs.
- **Case.** Lexicon lookup is case-insensitive apart from protected case-sensitive entries; other proper-noun and common-noun pairs rely on context.

## Provenance and license

Source code is Apache-2.0. The extended lexicon and training corpora carry their own terms; see [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md). For an edition built without ULIF or UberText resources, use [`models/tinyaccent-standard-v3.tacc`](models/tinyaccent-standard-v3.tacc) (`8.4 MiB`, SHA-256 `50e81abe39520f07dca764b7ecad6d4a61bbd8e74b371d6c73d40a459eeb23f7`).
