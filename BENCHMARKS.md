# Benchmarks

[UK-StressBench v1.0.2](#uk-stressbench-v1) · [UNLP 2025](#unlp-2025) · [Audiobooks](#blind-audiobook-test-two-unseen-narrators) · [Speed and memory](#speed-and-memory-v060) · [Run the checks](#reproduce)

## UK-StressBench v1

Full dataset from the [UK-StressBench v1.0.2 release](https://github.com/skypro1111/uk-stressbench/tree/v1.0.2) (`f035740`, 2,921 items and 7,371 scored targets). All models use the upstream single-stress scorer. Discourse target accuracy counts individual readings. Pair accuracy requires both readings of a pair to be correct.

| System | Composite | Head macro-F1 | Long-tail macro-F1 | Discourse target acc. | Discourse pair acc. |
| --- | ---: | ---: | ---: | ---: | ---: |
| tinyAccent Extended v5 | 91.55% | 97.46% | 97.08% | 78.48% | 58.79% |
| LilStressor v17 (ONNX FP32) | 90.15% | 97.31% | 95.57% | 76.36% | 53.33% |
| tinyAccent Standard v5 | 83.69% | 90.73% | 91.85% | 64.85% | 36.36% |
| tinyAccent Extended v4 | 70.95% | 77.40% | 75.47% | 54.55% | 12.12% |
| AccentUK Light 0.3.3 | 67.68% | 70.33% | 68.54% | 57.58% | 16.97% |
| tinyAccent Standard v3 | 66.43% | 73.33% | 64.61% | 53.33% | 10.30% |
| Naholos Hybrid 0.1.0 | 49.61% | 42.60% | 43.28% | 50.30% | 0.61% |
| Ukrainian Accentor 0.1.1 | 35.04% | 33.11% | 31.51% | 49.09% | 0.00% |

Zero multi-stress violations across all eight model configurations.

<details>
<summary>Other metrics and run configuration</summary>

| System | Short phrases | Unambiguous / morphology | OOV and names | Robustness |
| --- | ---: | ---: | ---: | ---: |
| tinyAccent Extended v5 | 97.83% | 99.59% | 97.95% | 99.58% |
| LilStressor v17 (ONNX FP32) | 98.45% | 99.57% | 95.23% | 99.16% |
| tinyAccent Standard v5 | 92.26% | 99.21% | 97.50% | 97.05% |
| tinyAccent Extended v4 | 85.45% | 99.07% | 97.73% | 90.30% |
| AccentUK Light 0.3.3 | 84.21% | 98.34% | 97.27% | 89.87% |
| tinyAccent Standard v3 | 83.28% | 98.07% | 96.36% | 89.03% |
| Naholos Hybrid 0.1.0 | 74.61% | 98.54% | 93.64% | 83.12% |
| Ukrainian Accentor 0.1.1 | 60.68% | 79.68% | 79.32% | 75.53% |

The tinyAccent scores use the v0.6.0 CLI with the named model files. LilStressor v17 used FP32 ONNX inference on one CPU thread. [Checkpoint revision](https://huggingface.co/skypro1111/lilstressor-uk/tree/1ef663b8c2c5cf1998b3a4aecd5a141bdc6c8c66).

Ukrainian Accentor is the `egorsmkv/ukrainian-accentor` package (`accentor-lite.pt`, 1.2 MiB / 1,239,286 bytes). Naholos used hybrid mode on an RTX 4080 SUPER with the [pinned tagger](https://huggingface.co/Mikhailo/naholos-tagger/tree/23b7eb363987dafbb2506893aa9a40205ca8bee7) (`model.safetensors`, 792.1 MiB / 830,610,698 bytes). AccentUK used Light mode with the local cached assets (manifest SHA-256 `3cdaf8e1c542ec198ac5afb91eccfc27aeaf9c6bd39cea112c69d6acd77427b7`). The local AccentUK stack reported spaCy model-version and tokenizer warnings during inference.

To reproduce an individual score, save a JSONL file with one `id` and `pred_text` per input and run the [official evaluator](https://github.com/skypro1111/uk-stressbench/blob/v1.0.2/eval.py).

```bash
python eval.py --bench data/uk_stressbench_v1.jsonl --adapter jsonl --preds predictions.jsonl --out-json results.json
```

</details>

## Changes since v0.5.0

<details>
<summary>Model-by-model changes</summary>

Compare each v5 model with its predecessor. Accuracy changes are in percentage points. For latency and memory, smaller values are better.

**Heteronyms** are words whose stress depends on context. **Macro-F1** gives rare readings as much weight as common ones. **Sentence EM** counts sentences with every stress correct. **p50** is the median time per sentence.

| Metric | tinyAccent Extended v4 | tinyAccent Extended v5 | Change | tinyAccent Standard v3 | tinyAccent Standard v5 | Change |
|---|---:|---:|---:|---:|---:|---:|
| UNLP Clean word | 96.55% | 97.58% | +1.03 | 94.83% | 97.27% | +2.44 |
| UNLP Clean heteronym | 86.07% | 92.47% | +6.40 | 81.21% | 90.36% | +9.15 |
| UNLP Clean macro-F1 | 72.38% | 84.79% | +12.41 | 65.59% | 80.03% | +14.44 |
| UNLP Official macro-F1 | 66.06% | 79.27% | +13.21 | 57.27% | 73.24% | +15.97 |
| UNLP Official sentence EM | 72.61% | 80.51% | +7.90 | 62.18% | 78.17% | +15.99 |
| Blind word | 96.31% | 95.87% | −0.44 | 95.66% | 95.89% | +0.23 |
| Blind heteronym | 95.16% | 92.47% | −2.69 | 93.55% | 93.01% | −0.54 |
| Blind sentence EM | 83.95% | 82.10% | −1.85 | 81.44% | 82.64% | +1.20 |
| Mykyta word | 97.86% | 97.35% | −0.51 | 96.61% | 97.40% | +0.79 |
| Mykyta heteronym | 93.51% | 95.68% | +2.17 | 90.27% | 95.14% | +4.87 |
| Mykyta sentence EM | 90.60% | 88.90% | −1.70 | 85.70% | 88.90% | +3.20 |
| UNLP p50 (K5) | 7.65 ms | 7.84 ms | +0.19 ms | 5.89 ms | 7.77 ms | +1.88 ms |
| Peak RAM | 26.3 MiB | 26.3 MiB | 0 MiB | 23.9 MiB | 26.3 MiB | +2.4 MiB |

Latency and memory are reported per release. Hardware and measurement conditions can affect small differences.

</details>

## Test sets

<details>
<summary>Dataset sizes and evaluation protocol</summary>

| Set | Size | Role | Content |
|---|---:|---|---|
| **UNLP 2025** | 1,026 sents · 9,455 words · 1,235 Clean / 917 Official heteronyms | Test only | Wikipedia (4,347) · PLUG (3,685) · hand-built hard heteronyms, "custom" (1,423) |
| **UK-StressBench v1.0.2** | 2,921 items · 7,371 targets (`f035740`) | Test only | Head & LongTail homographs, Short phrases, Discourse cross-sentence, OOV, Robustness/ALL-CAPS, Unambig |
| **Blind audiobook** | 916 sents · 4,358 words · 186 hets | Test only | Two unseen narrators (2,223 + 2,135 words) |
| **Mykyta dev** | 1,000 sents · 4,304 words · 185 hets | Held-out dev | Human-narrated audiobook |

The training pipeline filtered natural and contrastive data against all four evaluation sets to exclude exact sentence matches and shared word 6-grams. None of the external benchmarks was used for training, checkpoint selection, or threshold calibration.

</details>

## UNLP 2025

Word accuracy covers multisyllabic words. OOV measures accuracy on words outside the lexicon. Compare results within a single scoring method, either [Clean](#clean-scoring) or [Official](#official-scoring).

### Clean scoring

Clean scores use the project's normalized tokenization. OOV uses the project's reference lexicon.

| System | Word | Heteronym | Macro-F1 | OOV | Sentence EM |
| --- | ---: | ---: | ---: | ---: | ---: |
| **tinyAccent Extended v5** | **97.58%** | **92.47%** | **84.79%** | 92.16% | **80.70%** |
| **tinyAccent Standard v5** | 97.27% | 90.36% | 80.03% | 92.16% | 78.36% |
| tinyAccent Extended v4 | 96.55% | 86.07% | 72.38% | 91.93% | 72.81% |
| tinyAccent Standard v3 | 94.83% | 81.21% | 65.59% | 85.93% | 62.38% |
| LilStressor v17 (FP32) | 97.10% | 91.34% | 83.55% | 90.93% | 77.68% |
| AccentUK Light | 96.09% | 83.81% | 69.99% | 91.16% | 70.57% |
| ukrainian-word-stress (Stanza) | 88.70% | 65.75% | 52.11% | 69.49% | 41.62% |
| stressifier (ByT5) | 85.42% | 57.98% | 40.27% | 78.17% | 26.32% |
| theodotus Transformer | 83.51% | 45.91% | 35.22% | 69.33% | 27.10% |
| Ukrainian Accentor 0.1.1 | 73.91% | 45.99% | 33.70% | 80.09% | 17.15% |

<details>
<summary>Confidence intervals and results by source</summary>

| Edition | Word accuracy, 95% CI | Heteronym accuracy, 95% CI |
|---|---:|---:|
| tinyAccent Extended v5 | 97.24–97.90% | 90.92–93.94% |
| tinyAccent Standard v5 | 96.91–97.61% | 88.57–92.03% |
| tinyAccent Extended v4 | 96.15–96.93% | 84.05–88.00% |
| tinyAccent Standard v3 | 94.36–95.28% | 78.88–83.50% |

**Clean word accuracy by source**

| Source | **tinyAccent Extended v5** | **tinyAccent Standard v5** | tinyAccent Extended v4 (v0.5) | tinyAccent Standard v3 (v0.5) | AccentUK Light |
|---|---:|---:|---:|---:|---:|
| Wikipedia (4,347 words) | **98.11%** | **98.11%** | 97.95% | 95.95% | 97.35% |
| PLUG (3,685 words) | **97.64%** | 97.53% | 97.10% | 95.85% | 96.80% |
| Custom hard heteronyms (1,423 words) | **95.78%** | 94.03% | 90.86% | 88.76% | 90.37% |

</details>

### Official scoring

The official scorer applies strict tokenization. Differences in tokenization and the set of scored heteronyms affect all four metrics.

| System | Word | Heteronym | Macro-F1 | Sentence EM |
|---|---:|---:|---:|---:|
| **tinyAccent Extended v5** | **97.07%** | **92.58%** | 79.27% | **80.51%** |
| **tinyAccent Standard v5** | 96.76% | 90.19% | 73.24% | 78.17% |
| tinyAccent Extended v4 | 96.04% | 86.26% | 66.06% | 72.61% |
| tinyAccent Standard v3 | 94.31% | 80.59% | 57.27% | 62.18% |
| LilStressor v17 | 96.59% | 91.82% | **80.39%** | 77.49% |
| AccentUK Light | 95.54% | 83.53% | 61.53% | 69.98% |
| ukrainian-word-stress (Stanza) | 88.22% | 64.23% | 47.36% | 41.52% |
| stressifier (ByT5) | 84.54% | 56.92% | 36.84% | 25.05% |
| theodotus Transformer | 82.97% | 43.08% | 32.20% | 26.90% |
| Ukrainian Accentor 0.1.1 | 73.43% | 40.79% | 28.32% | 17.15% |

## Blind audiobook test (two unseen narrators)

| System | Word [95% CI] | Heteronym | Sent. EM |
|---|---|---:|---:|
| **tinyAccent Standard v5 (v0.6)** | 95.89% [95.27, 96.48] | 93.01% | 82.64% |
| **tinyAccent Extended v5 (v0.6)** | 95.87% [95.25, 96.45] | 92.47% | 82.10% |
| tinyAccent Extended v4 (v0.5) | **96.31%** [95.73, 96.86] | 95.16% | **83.95%** |
| tinyAccent Standard v3 (v0.5) | 95.66% [95.04, 96.27] | 93.55% | 81.44% |
| LilStressor v17 *(22.6M FP32)* | 94.88% [94.20, 95.54] | 93.01% | 78.60% |
| AccentUK Light | 95.20% [94.56, 95.82] | **96.24%** | 79.26% |

## Mykyta dev (audiobook)

| System | Word [95% CI] | Unambig. | Heteronym | OOV | Sent. EM |
|---|---|---:|---:|---:|---:|
| **tinyAccent Extended v5 (v0.6)** | 97.35% [96.85, 97.83] | 97.43% | **95.68%** | **96.04%** | 88.90% |
| **tinyAccent Standard v5 (v0.6)** | 97.40% [96.91, 97.86] | 97.50% | 95.14% | **96.04%** | 88.90% |
| tinyAccent Extended v4 (v0.5) | **97.86%** [97.43, 98.27] | **98.06%** | 93.51% | **96.04%** | **90.60%** |
| tinyAccent Standard v3 (v0.5) | 96.61% [96.06, 97.13] | 96.89% | 90.27% | 94.67% | 85.70% |
| LilStressor v17 *(22.6M FP32)* | 96.28% [95.71, 96.83] | 96.36% | 94.59% | 90.98% | 84.40% |
| AccentUK Light | 96.14% [95.55, 96.70] | 96.31% | 92.43% | 93.44% | 84.30% |

## Statistical significance (paired tests)

UNLP comparisons use a cluster bootstrap over heteronym wordforms (2,000 resamples). Historical Blind audiobook comparisons use the exact paired McNemar test. W and L count wins and losses for the first model.

- **Extended v5 vs LilStressor v17:** UNLP Official Macro-F1 `−1.12 pp` (`11W / 12L`, `p = 0.526`, not statistically significant); UNLP Clean Macro-F1 `+1.24 pp` (`24W / 18L`, `p = 0.393`, not statistically significant); Blind heteronyms `1W / 2L` (`p = 1.000`).
- **Extended v5 vs Standard v5:** UNLP Official Macro-F1 `+6.04 pp` (`20W / 3L`, `p < 10⁻⁴`).

## Speed and memory (v0.6.0)

CPU p50 is the median inference time per UNLP 2025 sentence. tinyAccent used single-threaded K5 SIMD. LilStressor v17 used warmed ONNX inference on one CPU thread.

| System | Size | Peak RAM¹ | CPU p50 |
| --- | ---: | ---: | ---: |
| **tinyAccent Extended v5** | 9.6 MiB | 26.3 MiB | 7.84 ms |
| **tinyAccent Standard v5** | 9.6 MiB | 26.3 MiB | 7.77 ms |
| tinyAccent Extended v4 | 9.6 MiB | 26.3 MiB | 7.65 ms |
| tinyAccent Standard v3 | 8.4 MiB | 23.9 MiB | 5.89 ms |
| LilStressor v17 (FP32) | 86.7 MiB | 260.7 MiB | 10.69 ms |
| AccentUK Light | 483.7 MiB | 1,903 MiB | 106.5 ms |
| ukrainian-word-stress (Stanza) | 717.6 MiB | 1,445 MiB | 85.2 ms |
| stressifier (ByT5) | 1,143.1 MiB | 1,752 MiB | 456.8 ms |
| theodotus Transformer | 40.5 MiB | 225 MiB | 24.3 ms |
| Ukrainian Accentor 0.1.1 | 1.2 MiB | 618.7 MiB | 5.31 ms |

¹ For LilStressor v17, peak RAM covers the Python evaluation process, including datasets. For tinyAccent it covers model loading.

<details>
<summary>tinyAccent K5 latency percentiles and working set</summary>

Single-threaded desktop x86-64 CPU, one sentence per call, identical `.tacc` v1 binary format (`10,061,086` bytes / `9.6 MiB` for both `Extended v5` and `Standard v5`), unchanged v0.5.0 Rust runtime (`K3` safe default, `K5` SIMD, `K6` experimental W8A7).

| Model & Mode | Peak RAM | Working Set (after `drop`) | UNLP 2025 (mean / p50 / p95 / p99) | Blind (mean / p50) | Mykyta (mean / p50) |
|---|---:|---:|---:|---:|---:|
| **tinyAccent Extended v5 — SIMD `K5`** *(`--features simd`)* | **26.3 MiB** | **18.1–19.1 MiB** | **10.93 / 7.84 / 29.98 / 45.81 ms** | **7.40 / 6.77 ms** | **6.49 / 6.72 ms** |
| **tinyAccent Standard v5 — SIMD `K5`** *(`--features simd`)* | **26.3 MiB** | **18.1–19.1 MiB** | **10.94 / 7.77 / 30.34 / 45.49 ms** | **7.36 / 6.72 ms** | **6.37 / 6.51 ms** |

</details>

### Experimental W8A7 (K6)

On Windows x64, both v5 models matched all 2,134 reference stress predictions in the Stage 3 fixtures. The maximum absolute logit difference was 0.10083 for Extended v5 and 0.06898 for Standard v5. This check covers the bundled fixtures. The v0.6.0 CPU timings above use K5.

## Historical measurements from v0.5.0

The following measurements cover Extended v4 and Standard v3. The difference counts compare v0.5.0 with v0.4.0 using the same weights. See the [original report](https://github.com/314rock/TinyAccentor/blob/v0.5.0/BENCHMARKS.md) for all historical systems, source breakdowns and paired tests.

<details>
<summary>v0.5.0 source breakdown, audiobook metrics and paired tests</summary>

These tables use the original v0.5.0 model labels. In the UNLP table each cell gives Clean word accuracy, heteronym accuracy and heteronym macro-F1, in that order.

| Source | tinyAccent Extended v4 | tinyAccent Extended v3 | tinyAccent Standard v3 | AccentUK Light |
|---|---|---|---|---|
| Wikipedia | **97.95%** / **93.18%** / 87.62% | 97.81% / 91.82% / 76.90% | 95.95% / 86.82% / **92.38%** | 97.35% / 89.55% / 76.90% |
| PLUG | **97.10%** / **93.09%** / 87.22% | 97.07% / 92.58% / 87.22% | 95.85% / 88.75% / **93.44%** | 96.80% / 91.56% / 80.56% |
| Custom (hard heteronyms) | **90.86%** / **71.53%** / **71.79%** | 87.14% / 58.42% / 65.73% | 88.76% / 67.82% / 65.23% | 90.37% / 70.05% / **71.79%** |

**Blind audiobook, v0.5.0**

| System | Word [95% CI] | Unambig. | Heteronym | Het. macro-F1 | OOV | Sent. EM |
|---|---|---:|---:|---:|---:|---:|
| **tinyAccent Extended v4** | **96.31%** [95.73, 96.86] | 96.36% | 95.16% | 74.28% | 91.59% | **83.95%** |
| tinyAccent Extended v3 (v0.3) | **96.31%** [95.73, 96.86] | **96.40%** | 94.09% | 73.74% | **92.07%** | 83.73% |
| **tinyAccent Standard v3** | 95.66% [95.04, 96.27] | 95.76% | 93.55% | 84.69% | 91.11% | 81.44% |
| tinyAccent Standard v2 (v0.2) | 95.25% [94.60, 95.87] | 95.42% | 91.40% | 82.19% | 90.38% | 80.02% |
| AccentUK Light | 95.20% [94.56, 95.82] | 95.16% | **96.24%** | **92.44%** | 89.66% | 79.26% |

**Mykyta dev, v0.5.0**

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

**Historical paired tests.** Counts show wins and losses on identical words with the exact paired McNemar p-value.

| Comparison | Benchmark | All words | p | Heteronyms | p |
|---|---|---:|---:|---:|---:|
| **tinyAccent Extended v4** vs AccentUK Light | UNLP 2025 | **+170 / −126** | **0.012** | **+83 / −55** | **0.021** |
| **tinyAccent Extended v4** vs AccentUK Light | Blind audiobook | **+108 / −60** | **0.0003** | +4 / −6 | 0.754 |
| **tinyAccent Extended v4** vs AccentUK Light | Mykyta dev | **+100 / −26** | **< 10⁻⁶** | +3 / −1 | 0.625 |
| **tinyAccent Extended v4** vs tinyAccent Extended v3 | UNLP 2025 | **+90 / −30** | **< 10⁻⁶** | **+79 / −18** | **< 10⁻⁶** |
| **tinyAccent Extended v4** vs tinyAccent Extended v3 | Blind audiobook | +18 / −18 | 1.000 | +3 / −1 | 0.625 |
| **tinyAccent Extended v4** vs tinyAccent Extended v3 | Mykyta dev | +15 / −15 | 1.000 | +1 / −2 | 1.000 |
| **tinyAccent Extended v4** vs tinyAccent Standard v3 | UNLP 2025 | **+275 / −112** | **< 10⁻⁶** | **+116 / −56** | **< 10⁻⁵** |
| **tinyAccent Extended v4** vs tinyAccent Standard v3 | Blind audiobook | **+71 / −43** | **0.011** | +8 / −5 | 0.581 |
| **tinyAccent Extended v4** vs tinyAccent Standard v3 | Mykyta dev | **+84 / −30** | **< 10⁻⁶** | +13 / −7 | 0.263 |
| **tinyAccent Standard v3** vs tinyAccent Standard v2 | UNLP 2025 | **+96 / −50** | **0.0002** | **+67 / −25** | **0.00001** |
| **tinyAccent Standard v3** vs tinyAccent Standard v2 | Blind audiobook | **+41 / −23** | **0.033** | +6 / −2 | 0.289 |
| **tinyAccent Standard v3** vs tinyAccent Standard v2 | Mykyta dev | +18 / −36 | 0.020 | +1 / −4 | 0.375 |

</details>

<details>
<summary>Historical memory and runtime measurements</summary>

### Memory breakdown for v0.5.0

We report three distinct memory metrics:
- **Peak RAM (Peak Working Set):** momentary process peak during `Accentuator::from_bytes(&raw)` while both the raw `.tacc` bytes and the parsed engine coexist.
- **Working Set (steady-state):** resident OS working set after `drop(raw)` — reported right after load (idle) and after processing all 1,026 UNLP 2025 sentences.
- **WASM linear memory:** `WebAssembly.Memory` buffer size in Node.js V8 after freeing the input `.tacc` buffer and running all 1,026 UNLP 2025 sentences.

| Model | Cold load (`from_bytes`) | Peak RAM (v0.4 → v0.5) | Working Set after `drop(raw)` (idle / after 1,026 sents) | Private heap (idle) | WASM linear memory |
|---|---:|---:|---|---:|---:|
| **tinyAccent Extended v4** (`9.6 MiB`) | **6.5 ms** *(was ~28 ms)* | 52.1 → **26.3 MiB** *(−49%)* | **16.7–17.2 MiB** / **18.1–19.1 MiB** | 13.3 MiB | **21.9 MiB** |
| **tinyAccent Standard v3** (`8.4 MiB`) | **5.6 ms** | 47.0 → **23.9 MiB** *(−49%)* | **15.5 MiB** / **17.3–17.5 MiB** | 12.1 MiB | **19.3 MiB** |

### Inference modes for v0.5.0

| Model & Mode | UNLP 2025 (mean / p50 / p95 / p99) | Blind audiobook (mean / p50) | Mykyta dev (mean / p50) | Diffs vs v0.4.0 (2,942 sents) |
|---|---:|---:|---:|---:|
| tinyAccent Extended v4 — v0.4.0 baseline | 25.13 / 17.76 / 72.92 / 111.31 ms | 19.13 / 18.39 ms | 16.82 / 15.08 ms | baseline |
| **tinyAccent Extended v4 — v0.5 Safe `K3`** *(default, `forbid(unsafe)`)* | 20.70 / 14.47 / 59.73 / 94.84 ms | 14.95 / 14.80 ms | 13.02 / 12.10 ms | **`0 / 2,942`** |
| **tinyAccent Extended v4 — v0.5 SIMD `K5`** *(`--features simd`, AVX2+FMA)* | **10.61 / 7.65 / 28.91 / 44.84 ms** | **7.31 / 6.71 ms** | **6.31 / 6.48 ms** | **`0 / 2,942`** |
| tinyAccent Extended v4 — v0.5 W8A7 `K6` *(experimental `--features simd-w8a7`)* | 9.56 / 6.65 / 28.86 / 45.32 ms | 6.78 / 6.65 ms | 5.96 / 5.46 ms | `1 / 2,942` *(+1 correct)* |
| **tinyAccent Extended v4 — v0.5 WASM `K5`** *(`+simd128`, Node.js V8, 278 KiB `.wasm`)* | 19.83 / 13.36 / 56.72 / 87.28 ms | — | — | **`0 / 1,026`** *(UNLP)* |
| tinyAccent Standard v3 — v0.4.0 baseline | 17.91 / 13.32 / 49.76 / 82.86 ms | 12.24 / 12.09 ms | 10.56 / 10.45 ms | baseline |
| **tinyAccent Standard v3 — v0.5 Safe `K3`** *(default)* | 13.47 / 8.93 / 39.40 / 64.13 ms | 8.23 / 8.70 ms | 7.08 / 5.27 ms | **`0 / 2,942`** |
| **tinyAccent Standard v3 — v0.5 SIMD `K5`** *(`--features simd`)* | **7.61 / 5.89 / 20.73 / 33.82 ms** | **4.47 / 3.93 ms** | **3.91 / 3.93 ms** | **`0 / 2,942`** |
| tinyAccent Standard v3 — v0.5 W8A7 `K6` *(experimental `--features simd-w8a7`)* | 6.65 / 4.32 / 20.22 / 33.74 ms | 3.84 / 3.90 ms | 3.28 / 2.49 ms | `1 / 2,942` *(0.00% metric diff)* |
| **tinyAccent Standard v3 — v0.5 WASM `K5`** *(`+simd128`, Node.js V8)* | 14.64 / 10.39 / 41.64 / 67.29 ms | — | — | **`0 / 1,026`** *(UNLP)* |

*Note on experimental `K6` (`--features simd-w8a7`):* uses group-32 7-bit activations on Stage 3 layers (`k >= 256`) while keeping Stage 2 CNN and input projections in exact `W8A32`. Stage 3 `parity3` remains `2,134/2,134 (100.0000%)` (`max_logit_diff = 0.059`, `2.01 ms/sent`). The single Standard v3 sentence difference is an exact `conf = 0.000` tie on the double-stress free variant `шля́хо́м` (`0.00%` impact on all metrics); the single Extended v4 difference fixes one archaic OOV word (`ві́дповіди`).

</details>

## Reproduce

The commands below check the reference predictions in `fixtures/` and measure latency on your text. Each model matches 5,000/5,000 Stage 2 words and 2,134/2,134 Stage 3 targets in 500 sentences in both K3 and K5. The accuracy tables require the corresponding external evaluation sets and scorers. To test K3, run the parity commands immediately after the first build. Repeat after building K5.

```bash
# Default pure safe Rust (K3)
cargo build --release --locked

# Accelerated SIMD K5 (x86-64 AVX2+FMA / ARM64 NEON)
cargo build --release --locked --features simd

# Exact INT8 prediction parity against the reference implementation
./target/release/tinyaccent-bench parity  models/tinyaccent-extended-v5.tacc fixtures/stage2_ext_parity_5000.jsonl
./target/release/tinyaccent-bench parity3 models/tinyaccent-extended-v5.tacc fixtures/stage3_extended_v5_parity_500.jsonl
./target/release/tinyaccent-bench parity  models/tinyaccent-standard-v5.tacc fixtures/stage2_ext_parity_5000.jsonl
./target/release/tinyaccent-bench parity3 models/tinyaccent-standard-v5.tacc fixtures/stage3_standard_v5_parity_500.jsonl
# PARITY:  total=5000 cnn_int8_match=5000/5000 (100.0000%) ...
# PARITY3: sents=500 tokens=2134 exact_match=2134/2134 (100.0000%) max_logit_diff=0.00005

# Latency on your own text (one sentence per line)
./target/release/tinyaccent-bench run models/tinyaccent-extended-v5.tacc input.txt output.txt
```
