# Benchmarks

Every tinyAccent number below comes from `target/release/tinyaccent-bench` in this repository, running the shipped INT8 models on CPU. Its predictions are bit-identical to the reference pipeline: 1,026 / 916 / 1,000 sentences on the three test sets. Stage 2 parity on 5,000 words and Stage 3 parity on 2,134 tokens are both 100%.

## Test sets

| Set | Sentences | Scored words | Heteronyms | Content | Role |
|---|---:|---:|---:|---|---|
| **UNLP 2025** | 1,026 | 9,455 | 1,235 | Wikipedia (4,347) · PLUG (3,685) · hand-built hard heteronyms, "custom" (1,423) | Test only |
| **Blind audiobook** | 916 | 4,358 | 186 | Two unseen narrators (2,223 + 2,135 words) | Test only |
| **Mykyta dev** | 1,000 | 4,304 | 185 | Human-narrated audiobook | Temperature calibration only |

The training data was filtered against all three sets: zero exact sentence matches and zero shared word 6-grams. None of them was used for training, checkpoint selection or tuning. The single exception is Mykyta dev, which was used to calibrate Stage 3 temperature.

**Metrics.** *Word accuracy* is over multi-syllable words. *Heteronym accuracy* is over words whose stress depends on context. *Heteronym macro-F1* averages F1 over every (lemma, reading) class, so rare readings weigh as much as common ones. *Sentence EM* is the share of sentences with every word correct. *OOV* is accuracy on words absent from the lexicon.

## UNLP 2025

| System | Size | Peak RAM | p50 | Word | Unambig. | Heteronym | Het. macro-F1 | OOV | Sent. EM |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **tinyAccent Extended v3** | **9.6 MB** | **52 MB** | **16.6 ms** | **95.92%** | **98.14%** | 81.13% | 59.46% | **91.85%** | 67.06% |
| tinyAccent Extended v2 (v0.2) | 9.6 MB | 51 MB | 14.4 ms | 95.78% | 98.09% | 80.40% | 57.99% | 91.47% | 66.47% |
| tinyAccent Standard v2 | 8.4 MB | 47 MB | 13.7 ms | 94.34% | 96.82% | 77.81% | 56.99% | 86.47% | 57.99% |
| AccentUK Light | 483.7 MB | 1,903 MB | 106.5 ms | 96.09% | 97.93% | **83.81%** | **69.99%** | 91.16% | **70.57%** |
| ukrainian-word-stress (Stanza) | 717.6 MB | 1,445 MB | 85.2 ms | 88.70% | 92.15% | 65.75% | 52.11% | 69.49% | 41.62% |
| stressifier (ByT5) | 1,143.1 MB | 1,752 MB | 456.8 ms | 85.42% | 89.54% | 57.98% | 40.27% | 78.17% | 26.32% |
| theodotus Transformer | 40.5 MB | 225 MB | 24.3 ms | 83.51% | 89.16% | 45.91% | 35.22% | 69.33% | 27.10% |

95% confidence intervals for Extended v3: word [95.49, 96.33], heteronym [78.84, 83.33].

**By source** (word accuracy / heteronym accuracy / heteronym macro-F1):

| Source | tinyAccent Extended v3 | AccentUK Light |
|---|---|---|
| Wikipedia | **97.81%** / **91.82%** / 76.90% | 97.35% / 89.55% / 76.90% |
| PLUG | **97.07%** / **92.58%** / **87.22%** | 96.80% / 91.56% / 80.56% |
| Custom (hard heteronyms) | 87.14% / 58.42% / 65.73% | **90.37%** / **70.05%** / **71.79%** |

tinyAccent is ahead on natural Wikipedia and PLUG text. The whole remaining gap sits in the hand-built "custom" subset, which targets rare meaning-dependent readings.

**Official UNLP scorer** (strict, counts all words, including monosyllables): 95.41% word, 81.03% heteronym, 66.86% sentence EM.

## Blind audiobook test (two unseen narrators)

| System | Word [95% CI] | Unambig. | Heteronym | Het. macro-F1 | OOV | Sent. EM |
|---|---|---:|---:|---:|---:|---:|
| **tinyAccent Extended v3** | **96.31%** [95.73, 96.86] | **96.40%** | 94.09% | 73.74% | **92.07%** | **83.73%** |
| tinyAccent Extended v2 (v0.2) | 96.28% | 96.36% | 94.62% | 73.74% | 91.83% | 83.52% |
| tinyAccent Standard v2 | 95.25% | 95.42% | 91.40% | 82.19% | 90.38% | 80.02% |
| AccentUK Light | 95.20% | 95.16% | **96.24%** | **92.44%** | 89.66% | 79.26% |

## Mykyta dev (audiobook)

| System | Word [95% CI] | Unambig. | Heteronym | OOV | Sent. EM |
|---|---|---:|---:|---:|---:|
| **tinyAccent Extended v3** | **97.86%** [97.43, 98.28] | **98.03%** | **94.05%** | **95.49%** | **90.70%** |
| tinyAccent Extended v2 (v0.2) | 97.91% | 98.08% | 94.05% | 95.77% | 90.90% |
| tinyAccent Standard v2 | 97.03% | 97.26% | 91.89% | 94.95% | 87.30% |
| AccentUK Light | 96.14% | 96.31% | 92.43% | 93.44% | 84.30% |
| ukrainian-word-stress (Stanza) | 87.66% | 87.57% | 89.73% | 54.64% | 57.70% |
| theodotus Transformer | 87.55% | 87.50% | 88.65% | 59.56% | 57.60% |
| stressifier (ByT5) | 85.06% | 85.26% | 80.54% | 72.13% | 48.60% |

## Statistical significance

Exact paired McNemar test on identical words. "+a / −b" means a words tinyAccent Extended v3 got right and the other system got wrong, and b the reverse.

| Extended v3 vs | Benchmark | All words | p | Heteronyms | p |
|---|---|---:|---:|---:|---:|
| AccentUK Light | UNLP 2025 | +134 / −150 | 0.373 | +48 / −81 | **0.005** |
| AccentUK Light | Blind audiobook | **+105 / −57** | **0.0002** | +2 / −6 | 0.289 |
| AccentUK Light | Mykyta dev | **+101 / −27** | **< 10⁻⁶** | +4 / −1 | 0.375 |
| Extended v2 (v0.2) | UNLP 2025 | +26 / −13 | 0.053 | +22 / −13 | 0.175 |
| Extended v2 (v0.2) | Blind audiobook | +13 / −12 | 1.000 | +0 / −1 | 1.000 |
| Extended v2 (v0.2) | Mykyta dev | +9 / −11 | 0.824 | +1 / −1 | 1.000 |
| Standard v2 | UNLP 2025 | **+277 / −128** | **< 10⁻⁶** | **+107 / −66** | **0.002** |
| Standard v2 | Blind audiobook | **+91 / −45** | **0.0001** | +9 / −4 | 0.267 |
| Standard v2 | Mykyta dev | **+76 / −40** | **0.001** | +11 / −7 | 0.481 |

**Summary.** Against AccentUK Light, overall word accuracy is a statistical tie on UNLP 2025 and significantly better on both audiobook sets. AccentUK is significantly better only on UNLP heteronyms. Against v0.2, v3 improves UNLP 2025 (+13 net words, just short of significance) and stays level on the audiobook sets.

## Speed and memory

Single-threaded CPU, one sentence per call, `tinyaccent-extended-v3.tacc`, full model loading included in Peak RAM.

| Benchmark | Mean | p50 | p95 | p99 |
|---|---:|---:|---:|---:|
| Mykyta dev (1,000 sentences) | 14.3 ms | 13.5 ms | 33.5 ms | 42.5 ms |
| Blind audiobook (916 sentences) | 16.5 ms | 16.5 ms | 35.4 ms | 45.1 ms |
| UNLP 2025 (1,026 sentences, longer) | 24.7 ms | 16.6 ms | 74.0 ms | 112.4 ms |

Peak RAM: **52.0 MB** for Extended v3 and 47.1 MB for Standard v2, measured over the full UNLP 2025 run. Model file: 10,061,359 bytes (9.6 MiB). Latency depends on hardware; these figures are from a desktop x86-64 CPU.

## Reproduce

```bash
cargo build --release

# Bit-exact INT8 parity against the reference implementation
./target/release/tinyaccent-bench parity  models/tinyaccent-extended-v3.tacc fixtures/stage2_ext_parity_5000.jsonl
./target/release/tinyaccent-bench parity3 models/tinyaccent-extended-v3.tacc fixtures/stage3_extended_v3_parity_500.jsonl
# PARITY:  total=5000 cnn_int8_match=5000/5000 (100.0000%) ...
# PARITY3: sents=500 tokens=2134 exact_match=2134/2134 (100.0000%) max_logit_diff=0.00005

# Latency on your own text (one sentence per line)
./target/release/tinyaccent-bench run models/tinyaccent-extended-v3.tacc input.txt output.txt
```
