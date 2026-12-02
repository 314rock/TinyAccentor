# Benchmarks & Verification

All `tinyAccent` numbers are measured end-to-end using the compiled pure-Rust release binary (`tinyaccent-bench`) executing INT8 quantized weights on CPU, with **100.0000% verified Python ↔ Rust parity**.

---

## 1. Benchmark Suites

| Suite | Sentences | Multi-Syllable Words | Heteronyms | Domain | Leakage Policy |
|---|---:|---:|---:|---|---|
| **UNLP 2025** (frozen) | 1,026 | 9,455 | 1,235 | Wikipedia (`4,347`) + PLUG (`3,685`) + Custom hard heteronyms (`1,423`) | Strict 0 exact & 0 6-gram overlap; never used for training or tuning |
| **Blind Audio (`oleksa_tetiana`)** | 916 | 4,358 | 186 | Unseen multi-speaker Ukrainian audiobooks (`oleksa`: `2,223`, `tetiana`: `2,135`) | Strict 0 exact & 0 6-gram overlap; never used for training or tuning |
| **Mykyta Dev 1000** | 1,000 | 4,304 | 185 | Human-narrated Ukrainian audiobook dev set | Disjoint from `mykyta_train`; used only for temperature & routing calibration |

---

## 2. Main Comparison Table

### UNLP 2025 (Frozen Gold Test)

| System | Disk (MB) | Peak RSS (MB) | p50 (ms) | Word Acc | Unambig | Het Acc | Het Macro F1 | OOV_A | Sent EM |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **`tinyAccent Extended v2 (Exp D)`** | **9.595** | **51.0** | **14.40** | **95.78%** | **98.09%** | **80.40%** | 57.99% | **91.47%** | **66.47%** |
| `tinyAccent Extended v2 (Exp B)` | 9.595 | 50.9 | 13.32 | 95.21% | 97.76% | 78.22% | 58.90% | 91.16% | 62.96% |
| `tinyAccent Extended v1` | 9.542 | 50.9 | 13.98 | 94.74% | 97.54% | 76.11% | 57.93% | 91.47% | 60.23% |
| `tinyAccent Standard v2` | 8.365 | 46.0 | 12.48 | 94.34% | 96.82% | 77.81% | 56.99% | 86.47% | 57.99% |
| `tinyAccent Stage 2 Only` | 1.333 | — | — | 93.40% | 96.45% | 73.12% | 40.20% | 85.93% | 52.53% |
| `AccentUK Light` | 483.65 | 1,903.0 | 106.46 | 96.09% | 97.93% | 83.81% | 69.99% | 91.16% | 70.57% |
| `ukrainian-word-stress` (Stanza) | 717.59 | 1,445.0 | 85.18 | 88.70% | 92.15% | 65.75% | 52.11% | 69.49% | 41.62% |
| `stressifier` (ByT5 CT2 fixed) | 1,143.07 | 1,752.3 | 456.76 | 85.42% | 89.54% | 57.98% | 40.27% | 78.17% | 26.32% |
| `theodotus` Transformer | 40.50 | 224.8 | 24.30 | 83.51% | 89.16% | 45.91% | 35.22% | 69.33% | 27.10% |

**UNLP 2025 breakdown by source (`tinyAccent Extended v2`):**
- `wiki` (`4,347` words): **97.75%**
- `plug` (`3,685` words): **96.93%**
- `custom` (`1,423` words): **86.79%**
- Official UNLP strict scorer: `95.27%` Word Acc, `80.59%` Het Acc, `66.28%` Sentence EM.

### Blind Multi-Speaker Audio (`oleksa_tetiana`, 916 sents / 4,358 words)

| System | Disk (MB) | Peak RSS (MB) | Word Acc | Unambig | Het Acc | Het Macro F1 | OOV_A | Sent EM |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **`tinyAccent Extended v2 (Exp D)`** | **9.595** | **51.0** | **96.28%** | **96.36%** | **94.62%** | 73.74% | **91.83%** | **83.52%** |
| `tinyAccent Extended v1` | 9.542 | 50.9 | 95.73% | 95.83% | 93.55% | 81.95% | 91.47% | 81.99% |
| `tinyAccent Extended v2 (Exp B)` | 9.595 | 50.9 | 95.62% | — | 91.40% | 73.96% | 90.75% | 81.00% |
| `tinyAccent Standard v2` | 8.365 | 46.0 | 95.25% | 95.42% | 91.40% | 82.19% | 90.38% | 80.02% |
| `AccentUK Light` | 483.65 | 1,903.0 | 95.20% | 95.16% | 96.24% | 92.44% | 89.66% | 79.26% |

By speaker (`Extended v2`): `oleksa` = **96.49%** (`2,223` words), `tetiana` = **96.07%** (`2,135` words).

### Mykyta Dev 1000 (1,000 sents / 4,304 words)

| System | Word Acc | Unambig | Het Acc | OOV_A | Sent EM |
|---|---:|---:|---:|---:|---:|
| **`tinyAccent Extended v2 (Exp D)`** | **97.91%** | **98.08%** | **94.05%** | **95.77%** | **90.90%** |
| `tinyAccent Extended v1` | 97.58% | — | 94.05% | 94.95% | 89.60% |
| `tinyAccent Extended v2 (Exp B)` | 97.56% | — | 92.43% | 95.22% | 89.20% |
| `tinyAccent Standard v2` | 97.03% | — | 91.89% | 94.95% | 87.30% |
| `AccentUK Light` | 96.14% | 96.31% | 92.43% | 93.44% | 84.30% |
| `ukrainian-word-stress` (Stanza) | 87.66% | 87.57% | 89.73% | 54.64% | 57.70% |
| `theodotus` Transformer | 87.55% | 87.50% | 88.65% | 59.56% | 57.60% |
| `stressifier` (ByT5 CT2 fixed) | 85.06% | 85.26% | 80.54% | 72.13% | 48.60% |

---

## 3. Exact Paired McNemar Significance (`tinyAccent Extended v2 / Exp D`)

| Comparison (`Extended v2` vs ...) | Benchmark | All Words (`+ours/-theirs`) | Net | Exact `p` | Heteronyms (`+ours/-theirs`) | Net | Exact `p` |
|---|---|---:|---:|---:|---:|---:|---:|
| **vs `Exp B` (v1 teachers)** | UNLP 2025 | `+116 / -62` | **+54** | **`0.000063`** | `+80 / -53` | **+27** | **`0.02380`** |
| **vs `Exp B` (v1 teachers)** | Blind Audio | `+51 / -22` | **+29** | **`0.000914`** | `+10 / -4` | +6 | `0.17957` |
| **vs `Exp B` (v1 teachers)** | Mykyta Dev | `+38 / -23` | +15 | `0.07218` | `+11 / -8` | +3 | `0.64761` |
| **vs `Extended v1`** | UNLP 2025 | `+166 / -68` | **+98** | **`< 1e-6`** | `+108 / -55` | **+53** | **`0.00004`** |
| **vs `Extended v1`** | Blind Audio | `+48 / -24` | **+24** | **`0.00631`** | `+6 / -4` | +2 | `0.75391` |
| **vs `Standard v2`** | UNLP 2025 | `+269 / -133` | **+136** | **`< 1e-6`** | `+100 / -68` | **+32** | **`0.01651`** |
| **vs `Standard v2`** | Blind Audio | `+90 / -45` | **+45** | **`0.00013`** | `+9 / -3` | +6 | `0.14600` |
| **vs `AccentUK Light`** | Mykyta Dev | `+104 / -28` | **+76** | **`< 1e-6`** | `+5 / -2` | +3 | `0.45313` |
| **vs `AccentUK Light`** | Blind Audio | `+109 / -62` | **+47** | **`0.00040`** | `+3 / -6` | -3 | `0.50781` |
| **vs `AccentUK Light`** | UNLP 2025 | `+130 / -159` | -29 | `0.09938` | `+44 / -86` | -42 | `0.00029` |

---

## 4. Latency & Memory Profile (`tinyaccent-extended-v2.tacc`, Pure Rust CPU)

| Benchmark | Mean | p50 | p95 | p99 | Peak RSS |
|---|---:|---:|---:|---:|---:|
| `mykyta_dev_1000` (`1,000` sents) | 12.12 ms | **12.04 ms** | 28.73 ms | 37.73 ms | **51.0 MB** |
| `blind_oleksa_tetiana` (`916` sents) | 14.07 ms | **13.41 ms** | 31.30 ms | 38.27 ms | **51.0 MB** |
| `unlp2025` (`1,026` sents) | 21.73 ms | **14.40 ms** | 65.51 ms | 97.02 ms | **51.0 MB** |

---

## 5. Reproducing Parity & Latency Locally

```bash
cargo build --release

# 1. Verify Stage 2 INT8 Character CNN parity (5,000 words)
./target/release/tinyaccent-bench parity \
  models/tinyaccent-extended-v2.tacc \
  fixtures/stage2_ext_parity_5000.jsonl

# 2. Verify Stage 3 INT8 8-layer Transformer parity (500 sentences / 2,134 tokens)
./target/release/tinyaccent-bench parity3 \
  models/tinyaccent-extended-v2.tacc \
  fixtures/stage3_ext_v2_parity_500.jsonl

# 3. Benchmark latency on your own text file (one sentence per line)
./target/release/tinyaccent-bench run \
  models/tinyaccent-extended-v2.tacc \
  fixtures/sample_ukrainian.txt \
  output_stressed.txt
```
