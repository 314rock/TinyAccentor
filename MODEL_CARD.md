# Model Card: tinyAccent v0.6.0 (`Extended v5` & `Standard v5`)

| | **tinyAccent Extended v5** *(default)* | **tinyAccent Standard v5** |
|---|---|---|
| **Model** | [`models/tinyaccent-extended-v5.tacc`](models/tinyaccent-extended-v5.tacc) | [`models/tinyaccent-standard-v5.tacc`](models/tinyaccent-standard-v5.tacc) |
| **Package version** | 0.6.0 | 0.6.0 |
| **Task** | Ukrainian lexical stress placement, including context-dependent heteronyms | Same |
| **Size** | 10,061,086 bytes (9.6 MiB), single file, INT8 | 10,061,086 bytes (9.6 MiB), single file, INT8 |
| **Runtime** | Pure safe Rust default (optional SIMD intrinsics), no dependencies; native, Python, WebAssembly via a Rust wrapper | Same |
| **SHA-256** | `079015a17352cc11bd71bb00a32419ac65008abc6e72d6dda353f909e8d70e4a` | `0c6dc94fd2712140c5752f96da51c038f5f7703cb133131aea6d4b972781c118` |

## Choosing an edition

| Component | tinyAccent Extended v5 | tinyAccent Standard v5 |
|---|---|---|
| Previous model in v0.5.0 | tinyAccent Extended v4 | tinyAccent Standard v3 |
| Lexicons and Stage 2 CNN | tinyAccent Extended v4 | tinyAccent Extended v4 |
| ULIF-derived lexicon and UberText training data | Yes | Yes |
| `uk-stress-dataset` v1.1 in Stage 3 training | Yes | No |
| Primary reason to choose | Highest UNLP and UK-StressBench scores of the pair | Excludes `uk-stress-dataset` from Stage 3 training |

Standard v3 used an open lexicon without ULIF or UberText. It remains available in [v0.5.0](https://github.com/314rock/TinyAccentor/releases/tag/v0.5.0). See the [source notices](THIRD_PARTY_NOTICES.md) for the changes in v5.

## Intended use

- Stress marking for Ukrainian **text-to-speech** front-ends, both U+0301 and `+` formats.
- Reading aids, language learning tools, corpus annotation.
- On-device, browser, and low-resource server deployments where Python ML stacks are impractical.

**Out of scope:** languages other than Ukrainian, and text that is not in Cyrillic script.

The model gives one deterministic answer per word. Use `analyze()` to get per-word confidence and decision source, for example to flag uncertain heteronyms for human review.

## Architecture

The v0.5.0 and v0.6.0 engines use the same `.tacc` format. Both can read either generation of models. INT8 weights remain compact in RAM (`i8 + scale`) and are dequantized on the fly in L1 tiles.

| Stage | Component | Size |
|---|---|---:|
| 0 | Non-destructive tokenizer and normalizer. Preserves punctuation, case and user-supplied stress marks; handles apostrophes and hyphenated compounds | code |
| 1 | Front-coded lexicons: 76,309 unambiguous and fast-path entries; 44,557 homographs with candidate-vowel masks and frequency priors | 1.0 MiB |
| 2 | Character CNN (INT8) for out-of-vocabulary words | 2.0 MiB |
| 3 | `ctx_tx_8l_mt`: 8-layer Transformer encoder, 6.45M parameters, INT8. Inputs: subword, affix, orthographic shape and vowel-centred character windows. A pointer head scores every vowel | 6.6 MiB |

**Routing.** Words with manual stress are never changed. Monosyllables are skipped. Unambiguous words come from the lexicon. Homographs are resolved by Stage 3, restricted to their valid candidate vowels. Remaining words go to Stage 2 (with Stage 3 contextual fallback on low-confidence OOVs).

## Training overview

Both v5 editions reuse the lexicons and Stage 2 CNN from Extended v4. The following training descriptions refer to Stage 3.

- **Standard v5 (`tinyaccent-standard-v5.tacc`):** Trained from scratch using our multi-domain Ukrainian natural corpora (Wikipedia, Wikisource, fiction, Rada, Court, YODAS, human-narrated gold audiobooks) plus verified contrastive single-sentence and two-sentence discourse heteronym datasets, with zero `uk-stress-dataset` rows.
- **Extended v5 (`tinyaccent-extended-v5.tacc`):** Combines all Standard v5 corpora with `skypro1111/uk-stress-dataset` (`v1.1`) for expanded rare-heteronym and cross-sentence discourse coverage.
- **Leakage control:** Every training example (natural and contrastive) was strictly filtered against UNLP 2025, UK-StressBench v1, Blind audiobook, and Mykyta dev, with zero exact sentence matches and zero shared word 6-grams allowed. Model checkpoints were selected solely on held-out internal validation splits, never on test benchmarks.

## Evaluation

Word and Het denote word and heteronym accuracy, mF1 denotes heteronym macro-F1 and EM denotes sentence exact match. See the [scoring rules and comparisons](BENCHMARKS.md#unlp-2025).

| Benchmark | **tinyAccent Extended v5** | **tinyAccent Standard v5** |
|---|---:|---:|
| UK-StressBench v1 Composite | **91.55%** *(Disc 78.48%)* | 83.69% *(Disc 64.85%)* |
| UNLP 2025 Clean (Word / Het / mF1) | **97.58% / 92.47% / 84.79%** | 97.27% / 90.36% / 80.03% |
| UNLP 2025 Official (Word / Het / mF1 / EM) | **97.07% / 92.58% / 79.27% / 80.51%** | 96.76% / 90.19% / 73.24% / 78.17% |
| Blind audiobook (Word / Het) | 95.87% / 92.47% | **95.89% / 93.01%** |
| Mykyta dev (Word / Het) | 97.35% / **95.68%** | **97.40%** / 95.14% |

Peak RAM is **26.3 MiB**, steady-state Working Set after dropping the input `.tacc` buffer is **18.1–19.1 MiB**, and WASM linear memory is **21.9 MiB**. Single-threaded CPU p50 latency is **6.5–7.8 ms** with `--features simd` (`K5`). Both models achieve **100.0000%** parity against the reference implementation (5,000/5,000 Stage 2 words; 2,134/2,134 Stage 3 tokens).

## Limitations

- **Audiobooks.** Blind heteronym accuracy fell from 95.16% to 92.47% for Extended and from 93.55% to 93.01% for Standard. Extended v4 also retained higher word accuracy on both audiobook sets.
- **Unseen rare readings.** Highly specialized, archaic, or dialectal heteronym senses absent from training may still be mis-stressed.
- **Context.** Stage 3 attends over at most 64 tokens. Feed sentences or short 2-sentence windows, not long paragraphs.
- **Case.** Lexicon lookup is case-insensitive apart from protected case-sensitive entries; other proper-noun and common-noun pairs rely on context.

## Provenance and license

Source code is Apache-2.0. Model lexicons and training corpora carry their own terms; see [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md).
