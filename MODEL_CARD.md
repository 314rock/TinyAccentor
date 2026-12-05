# Model Card: tinyAccent Extended v3

| | |
|---|---|
| **Model** | `models/tinyaccent-extended-v3.tacc` |
| **Version** | 0.3.0 |
| **Task** | Ukrainian lexical stress placement, including context-dependent heteronyms |
| **Size** | 10,061,359 bytes (9.6 MiB), single file, INT8 |
| **Runtime** | Pure safe Rust, no dependencies; native, C FFI, WebAssembly |
| **SHA-256** | `0912d59949308f10bb39be41f3cbfbfc2785f0c7ed670312055093a22e52fa9b` |

## Intended use

- Stress marking for Ukrainian **text-to-speech** front-ends, both U+0301 and `+` formats.
- Reading aids, language learning tools, corpus annotation.
- On-device, browser, and low-resource server deployments where Python ML stacks are impractical.

**Out of scope:** languages other than Ukrainian, and text that is not in Cyrillic script.

The model gives one deterministic answer per word. Use `analyze()` to get per-word confidence and decision source, for example to flag uncertain heteronyms for human review.

## Architecture

| Stage | Component | Size |
|---|---|---:|
| 0 | Non-destructive tokenizer and normalizer. Preserves punctuation, case and user-supplied stress marks; handles apostrophes and hyphenated compounds | code |
| 1 | Front-coded lexicons: 76,356 unambiguous and fast-path entries; 44,557 homographs with candidate-vowel masks and frequency priors | 1.0 MB |
| 2 | Character CNN (INT8) for out-of-vocabulary words | ~2.1 MB |
| 3 | `ctx_tx_8l_mt`: 8-layer Transformer encoder, 6.45M parameters, INT8. Inputs: subword, affix, orthographic shape and vowel-centred character windows. A pointer head scores every vowel | 6.4 MB |

**Routing.** Words with manual stress are never changed. Monosyllables are skipped. Unambiguous words come from the lexicon. Homographs are resolved by Stage 3, restricted to their valid candidate vowels. Remaining words go to Stage 2.

**Calibration.** Stage 2 temperature 1.2, Stage 3 temperature 0.75, strict candidate masking. Calibrated on the Mykyta dev set only.

## Training

**Data.** About 440,700 sentences after leakage filtering:

| Portion | Sentences | Labels |
|---|---:|---|
| Human-narrated audiobooks (stress from aligned speech) | ~52K | Gold, kept unchanged |
| Ukrainian Wikipedia | ~273K | Distilled from teacher ensemble |
| Ukrainian fiction (UberText 2.0), selected for under-represented heteronym readings | 115K | Distilled from teacher ensemble |

The fiction portion was selected to cover heteronym readings missing from encyclopedic text. Compared with v0.2, it adds training examples for **1,839 heteronym readings** that were previously missing or barely represented. It also raises minority-reading tokens by 40%.

**Teachers.** Labels come from a calibrated five-teacher ensemble, used offline only:

- a morphological analyser (Stanza + stress lexicon);
- a stress cross-encoder;
- a word-sense model over dictionary glosses;
- a ByT5 stress tagger;
- the AccentUK full model, with its combiner component disabled.

Confident predictions become hard labels, and uncertain cases become soft distributions. On 3,633 held-out gold sentences, the ensemble reached 94.2% heteronym accuracy.

**Objective.** Hard-label cross-entropy, plus sparse KL distillation to the soft teacher distributions (λ = 0.85, T = 1.25), plus five auxiliary morphosyntax heads: POS, case, number, gender and verb form. The auxiliary heads reach 97–99% validation accuracy and are dropped at export, so they cost nothing at inference.

**Recipe.** 14 epochs, batch 256, AdamW, learning rate 1.4e-3 with cosine schedule, seed 42. The weights are an average of the three best EMA checkpoints (epochs 6, 7, 8). Checkpoints were chosen on a separate 16.6K-sentence validation set plus the Mykyta dev set, never on a test set.

**Leakage control.** Every training sentence was checked against UNLP 2025, the blind audiobook test and Mykyta dev. Zero exact matches and zero shared word 6-grams were allowed.

## Evaluation

Measured with this repository's release binary. Full detail is in [BENCHMARKS.md](BENCHMARKS.md).

| Benchmark | Word acc. [95% CI] | Heteronym acc. | Het. macro-F1 | Sentence EM |
|---|---|---:|---:|---:|
| UNLP 2025 | 95.92% [95.49, 96.33] | 81.13% | 59.46% | 67.06% |
| Blind audiobook (2 unseen narrators) | 96.31% [95.73, 96.86] | 94.09% | 73.74% | 83.73% |
| Mykyta dev | 97.86% [97.43, 98.28] | 94.05% | 56.17% | 90.70% |

Peak RAM is 52 MB. p50 latency is 13.5–16.6 ms per sentence on a desktop CPU. INT8 Rust output is bit-identical to the reference implementation.

## Limitations

- **Rare heteronym readings.** About half of the remaining UNLP heteronym errors involve readings never seen in training: administrative, technical or dictionary-only senses. Heteronym macro-F1, which weights rare readings equally, is 59.5%, against 70.0% for the much larger AccentUK Light.
- **Domain.** The training text is encyclopedic, literary and audiobook prose. Legal, news-wire and highly technical text is less covered.
- **Context.** Stage 3 attends over at most 64 tokens. Feed sentences, not paragraphs.
- **Case.** Lexicon lookup is case-insensitive apart from 1,252 protected case-sensitive entries. Other proper-noun and common-noun pairs rely on context.

## Provenance and license

Source code is Apache-2.0. The extended lexicon and the training corpora carry their own terms; see [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md). For strictly open data provenance, use `tinyaccent-standard-v2.tacc`.
