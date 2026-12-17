# Benchmarks

Every tinyAccent number below comes from `target/release/tinyaccent-bench` in this repository, running the shipped INT8 models on CPU. Its predictions are bit-identical to the reference pipeline: 1,026 / 916 / 1,000 sentences on the three test sets. Stage 2 parity on 5,000 words and Stage 3 parity on 2,134 tokens are both 100.0000%.

## Test sets

| Set | Sentences | Scored words | Heteronyms | Content | Role |
|---|---:|---:|---:|---|---|
| **UNLP 2025** | 1,026 | 9,455 | 1,235 | Wikipedia (4,347) · PLUG (3,685) · hand-built hard heteronyms, "custom" (1,423) | Test only |
| **Blind audiobook** | 916 | 4,358 | 186 | Two unseen narrators (2,223 + 2,135 words) | Test only |
| **Mykyta dev** | 1,000 | 4,304 | 185 | Human-narrated audiobook | Held-out dev |

All training data (including synthetic heteronym examples) was filtered against all three sets: zero exact sentence matches and zero shared word 6-grams. None of the three sets was used for v0.4 training, checkpoint selection, or tuning.

**Metrics.** *Word accuracy* is over multi-syllable words. *Heteronym accuracy* is over words whose stress depends on context. *Heteronym macro-F1* averages F1 over every (lemma, reading) class, so rare readings weigh as much as common ones. *Sentence EM* is the share of sentences with every word correct. *OOV* is accuracy on words absent from the lexicon.

## UNLP 2025

| System | Size | Peak RAM | p50 | Word | Unambig. | Heteronym | Het. macro-F1 | OOV | Sent. EM |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **tinyAccent Extended v4** | 9.6 MiB | 52.1 MiB | 17.8 ms | **96.55%** | 98.13% | **86.07%** | **72.38%** | **91.93%** | **72.81%** |
| tinyAccent Extended v3 (v0.3) | 9.6 MiB | 52.2 MiB | 16.6 ms | 95.92% | **98.14%** | 81.13% | 59.46% | 91.85% | 67.06% |
| tinyAccent Extended v2 (v0.2) | 9.6 MiB | 51.0 MiB | 14.4 ms | 95.78% | 98.09% | 80.40% | 57.99% | 91.47% | 66.47% |
| **tinyAccent Standard v3** | **8.4 MiB** | **47.0 MiB** | **13.3 ms** | 94.83% | 96.87% | 81.21% | 65.59% | 85.93% | 62.38% |
| tinyAccent Standard v2 (v0.2) | 8.4 MiB | 47.2 MiB | 13.5 ms | 94.34% | 96.82% | 77.81% | 56.99% | 86.47% | 57.99% |
| AccentUK Light | 483.7 MiB | 1,903 MiB | 106.5 ms | 96.09% | 97.93% | 83.81% | 69.99% | 91.16% | 70.57% |
| ukrainian-word-stress (Stanza) | 717.6 MiB | 1,445 MiB | 85.2 ms | 88.70% | 92.15% | 65.75% | 52.11% | 69.49% | 41.62% |
| stressifier (ByT5) | 1,143.1 MiB | 1,752 MiB | 456.8 ms | 85.42% | 89.54% | 57.98% | 40.27% | 78.17% | 26.32% |
| theodotus Transformer | 40.5 MiB | 225 MiB | 24.3 ms | 83.51% | 89.16% | 45.91% | 35.22% | 69.33% | 27.10% |

95% confidence intervals (10,000 sentence-level bootstrap resamples):
- **Extended v4:** word `[96.15, 96.93]`, heteronym `[84.05, 88.00]`.
- **Standard v3:** word `[94.36, 95.28]`, heteronym `[78.88, 83.50]`.

**By source** (word accuracy / heteronym accuracy / heteronym macro-F1):

| Source | tinyAccent Extended v4 | tinyAccent Extended v3 | tinyAccent Standard v3 | AccentUK Light |
|---|---|---|---|---|
| Wikipedia | **97.95%** / **93.18%** / 87.62% | 97.81% / 91.82% / 76.90% | 95.95% / 86.82% / **92.38%** | 97.35% / 89.55% / 76.90% |
| PLUG | **97.10%** / **93.09%** / 87.22% | 97.07% / 92.58% / 87.22% | 95.85% / 88.75% / **93.44%** | 96.80% / 91.56% / 80.56% |
| Custom (hard heteronyms) | **90.86%** / **71.53%** / **71.79%** | 87.14% / 58.42% / 65.73% | 88.76% / 67.82% / 65.23% | 90.37% / 70.05% / **71.79%** |

Extended v4 leads AccentUK Light across all three UNLP 2025 subsets — Wikipedia, PLUG, and the hand-built Custom heteronym set.

**Official UNLP scorer** (strict tokenization):
- **Extended v4:** **96.04%** word, **86.26%** heteronym, **66.06%** heteronym macro-F1, **72.61%** sentence EM.
- **Standard v3:** 94.31% word, 80.59% heteronym, 57.27% heteronym macro-F1, 62.18% sentence EM.
- *AccentUK Light:* 95.54% word, 83.53% heteronym, 61.53% heteronym macro-F1, 69.98% sentence EM.

## Blind audiobook test (two unseen narrators)

| System | Word [95% CI] | Unambig. | Heteronym | Het. macro-F1 | OOV | Sent. EM |
|---|---|---:|---:|---:|---:|---:|
| **tinyAccent Extended v4** | **96.31%** [95.73, 96.86] | 96.36% | 95.16% | 74.28% | 91.59% | **83.95%** |
| tinyAccent Extended v3 (v0.3) | **96.31%** [95.73, 96.86] | **96.40%** | 94.09% | 73.74% | **92.07%** | 83.73% |
| **tinyAccent Standard v3** | 95.66% [95.04, 96.27] | 95.76% | 93.55% | 84.69% | 91.11% | 81.44% |
| tinyAccent Standard v2 (v0.2) | 95.25% [94.60, 95.87] | 95.42% | 91.40% | 82.19% | 90.38% | 80.02% |
| AccentUK Light | 95.20% [94.56, 95.82] | 95.16% | **96.24%** | **92.44%** | 89.66% | 79.26% |

## Mykyta dev (audiobook)

| System | Word [95% CI] | Unambig. | Heteronym | OOV | Sent. EM |
|---|---|---:|---:|---:|---:|
| **tinyAccent Extended v4** | **97.86%** [97.43, 98.27] | **98.06%** | 93.51% | **96.04%** | 90.60% |
| tinyAccent Extended v3 (v0.3) | **97.86%** [97.43, 98.28] | 98.03% | **94.05%** | 95.49% | **90.70%** |
| **tinyAccent Standard v3** | 96.61% [96.06, 97.13] | 96.89% | 90.27% | 94.67% | 85.70% |
| tinyAccent Standard v2 (v0.2) | 97.03% [96.52, 97.52] | 97.26% | 91.89% | 94.95% | 87.30% |
| AccentUK Light | 96.14% [95.55, 96.70] | 96.31% | 92.43% | 93.44% | 84.30% |
| ukrainian-word-stress (Stanza) | 87.66% | 87.57% | 89.73% | 54.64% | 57.70% |
| theodotus Transformer | 87.55% | 87.50% | 88.65% | 59.56% | 57.60% |
| stressifier (ByT5) | 85.06% | 85.26% | 80.54% | 72.13% | 48.60% |

## Statistical significance

Exact paired McNemar test on identical words. `+a / −b` means `a` words the first model got right and the second got wrong, and `b` the reverse.

| Comparison | Benchmark | All words | p | Heteronyms | p |
|---|---|---:|---:|---:|---:|
| **Extended v4** vs AccentUK Light | UNLP 2025 | **+170 / −126** | **0.012** | **+83 / −55** | **0.021** |
| **Extended v4** vs AccentUK Light | Blind audiobook | **+108 / −60** | **0.0003** | +4 / −6 | 0.754 |
| **Extended v4** vs AccentUK Light | Mykyta dev | **+100 / −26** | **< 10⁻⁶** | +3 / −1 | 0.625 |
| **Extended v4** vs Extended v3 | UNLP 2025 | **+90 / −30** | **< 10⁻⁶** | **+79 / −18** | **< 10⁻⁶** |
| **Extended v4** vs Extended v3 | Blind audiobook | +18 / −18 | 1.000 | +3 / −1 | 0.625 |
| **Extended v4** vs Extended v3 | Mykyta dev | +15 / −15 | 1.000 | +1 / −2 | 1.000 |
| **Extended v4** vs Standard v3 | UNLP 2025 | **+275 / −112** | **< 10⁻⁶** | **+116 / −56** | **< 10⁻⁵** |
| **Extended v4** vs Standard v3 | Blind audiobook | **+71 / −43** | **0.011** | +8 / −5 | 0.581 |
| **Extended v4** vs Standard v3 | Mykyta dev | **+84 / −30** | **< 10⁻⁶** | +13 / −7 | 0.263 |
| **Standard v3** vs Standard v2 | UNLP 2025 | **+96 / −50** | **0.0002** | **+67 / −25** | **0.00001** |
| **Standard v3** vs Standard v2 | Blind audiobook | **+41 / −23** | **0.033** | +6 / −2 | 0.289 |
| **Standard v3** vs Standard v2 | Mykyta dev | +18 / −36 | 0.020 | +1 / −4 | 0.375 |

**Summary.** Against AccentUK Light, Extended v4 is statistically significantly better on UNLP 2025 all words (`p = 0.012`), UNLP 2025 heteronyms (`p = 0.021`), Blind audiobook (`p = 0.0003`), and Mykyta dev (`p < 10⁻⁶`). Against Extended v3, Extended v4 gains `+60` net UNLP words and `+61` net UNLP heteronyms (`p < 10⁻⁶`) while holding both audiobook benchmarks level. Standard v3 gains `+46` net UNLP words (`p = 0.0002`), `+42` net UNLP heteronyms (`p = 0.00001`), and `+18` net Blind words (`p = 0.033`) over Standard v2.

## Speed and memory

Single-threaded CPU, one sentence per call, `tinyaccent-extended-v4.tacc`, full model loading included in Peak RAM.

| Benchmark | Mean | p50 | p95 | p99 |
|---|---:|---:|---:|---:|
| Mykyta dev (1,000 sentences) | 16.8 ms | 15.1 ms | 35.4 ms | 44.9 ms |
| Blind audiobook (916 sentences) | 19.1 ms | 18.4 ms | 40.5 ms | 51.0 ms |
| UNLP 2025 (1,026 sentences, longer) | 25.1 ms | 17.8 ms | 72.9 ms | 111.3 ms |

Peak RAM: **52.1 MiB** for Extended v4 and **47.0 MiB** for Standard v3 (measured over the full UNLP 2025 run). Model file sizes: `10,061,086` bytes (9.6 MiB) for Extended v4 and `8,763,777` bytes (8.4 MiB) for Standard v3. Standard v3 p50 latency: 10.5–13.3 ms per sentence. Latency depends on hardware; these figures are from a desktop x86-64 CPU.

## Reproduce

```bash
cargo build --release --locked

# Bit-exact INT8 parity against the reference implementation
./target/release/tinyaccent-bench parity  models/tinyaccent-extended-v4.tacc fixtures/stage2_ext_parity_5000.jsonl
./target/release/tinyaccent-bench parity3 models/tinyaccent-extended-v4.tacc fixtures/stage3_extended_v4_parity_500.jsonl
# PARITY:  total=5000 cnn_int8_match=5000/5000 (100.0000%) ...
# PARITY3: sents=500 tokens=2134 exact_match=2134/2134 (100.0000%) max_logit_diff=0.00005

# Latency on your own text (one sentence per line)
./target/release/tinyaccent-bench run models/tinyaccent-extended-v4.tacc input.txt output.txt
```
