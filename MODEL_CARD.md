# Model Card: tinyAccent v0.2 (`Extended v2 / Exp D` & `Standard v2`)

## Model Overview

`tinyAccent` is a compact, offline, pure-Rust/WASM contextual lexical stress engine for Ukrainian. Rather than relying on heavy runtime pipelines (Python, spaCy transformers, CTranslate2, or multi-hundred-megabyte neural ensembles), all linguistic knowledge and contextual disambiguation capacity is distilled at training time into a single quantized INT8 `.tacc` bundle (`8.37–9.60 MB`).

This release ships two models sharing the exact same `TACCST3\0` binary format and pure-safe-Rust inference engine:
1. **`models/tinyaccent-extended-v2.tacc` (`9.595 MB`)** — Flagship release (`Exp D`, checkpoint `ema@ep13`), trained on the E8-cleaned dataset with the defect-fixed `ext_v2` lexicon.
2. **`models/tinyaccent-standard-v2.tacc` (`8.365 MB`)** — Open-lexicon baseline (`Standard v2`, checkpoint `ema@ep7`), containing zero Lang-UK / ULIF dictionary data.

---

## Architecture

| Component | Extended v2 (`9.595 MB`) | Standard v2 (`8.365 MB`) |
|---|---|---|
| **Stage 0** | Non-destructive Ukrainian UTF-8 tokenizer, manual-stress lock guard, compound splitter, 4 output emitters | Identical |
| **Stage 1 FCD1** | `76,356` front-coded entries (`608.0 KB`): post-INT8 exception table + 1,252 case-only fixes + 11,208 single-stress hyphenated words + top-60K high-frequency fast-path | Front-coded Wiktionary exceptions + fast-path |
| **Stage 1 FCH1** | `44,557` front-coded homographs (`415.5 KB`, vowel candidate bitmasks + frequency priors) | `14,508` clean Wiktionary homographs |
| **Stage 2** | INT8 Character CNN-XL (dilated character convolutions, `5,000/5,000` Python↔Rust parity) | INT8 Character CNN-L (`5,000/5,000` parity) |
| **Stage 3** | `ctx_tx_8l_mt`: 8-layer Transformer (`6.45M` params, `6.366 MB` INT8), subword + affix + 12 orthographic shape features + vowel-centered char windows, universal all-vowel head | Identical (`6.45M` params, `6.366 MB` INT8) |
| **Auxiliary Training Heads** | 5 UD morphosyntactic heads (`UPOS`, `Case`, `Number`, `Gender`, `VerbForm`) achieving `97.4–99.5%` val acc; **discarded at export (`0 bytes` at inference)** | Identical |
| **Calibrated Routing** | `stage2_temp = 1.2`, `stage3_temp = 1.1`, `homograph_soft_beta = 999.0` (strict candidate mask), `unambig_override_tau = 1.01` | `stage3_temp = 1.1`, `oov_margin_tau = 0.4`, `oov_ctx_lambda = 0.3`, `unambig_override_tau = 0.93` |

---

## Training Data & Distillation Pipeline (`Extended v2 / Exp D`)

### Leakage Firewall (Zero Test Contamination)
Every training sentence passed through `TripleLeakageFirewall`, rejecting any exact sentence match or 6-gram word overlap against:
- `UNLP 2025` frozen test set (`1,026` sentences)
- `mykyta_dev_1000` dev set (`1,000` sentences)
- `blind_oleksa_tetiana` blind multi-speaker audiobook test (`916` sentences)

### Training Corpus (`325,718` train / `16,635` val sentences)
- **Tier 1 Gold Human Audio (100% preserved untouched):** `52,375` sentences (`serhiy` + `mykyta_train`, `99,919` gold homograph tokens).
- **Tier 2 Wikipedia Contextual Corpus (`290,000` sentences, `275,741` containing homographs / `685,463` homograph tokens):** Cleaned and distilled using the verified **`E4 → E8` cascade (`tau = 0.75`)** from **`E8_CLEAN_PROPOSED`**:
  - `T1_Morpho` (`Stanza uk` + `stress.trie` cased morpho + Clean-Wiktionary, weight `1.15`, `T = 1.70`)
  - `T2_XEnc_CT2` (`aloudreader/uk-stress-crossencoder`, weight `0.55`, `T = 3.35 / 4.40`)
  - `C1_UCU_WSD_Aug16_man` (`yuriilaba/ucu-wsd-aug16-generation_all_combined_pt-true_seed-123` on Ukrainian `serving_manifest` glosses, weight `0.75`, `T = 0.22`)
  - `C3_Naholos_Tagger` (`Mikhailo/naholos-tagger`, Apache-2.0 ByT5-base, weight `1.20`, `T = 6.50`)
  - `C4a_AccentUK_Full_NoComb` (`AccentUK mode="full"`, `combiner-v1` **physically blocked** via `_ensure_combiner = lambda: (None, None)`, asserted `eng._combiner is None` and `combiner_status_count == 0`, weight `0.90`, `T = 1.70`)
- **Teacher Audit v2 Validation (on `3,633` held-out gold sentences disjoint from all final tests and train):** `E8_CLEAN_PROPOSED` achieved `94.24%` Heteronym Acc, `80.33%` Heteronym Macro F1, and `77.21%` rare-reading accuracy (`+31.55 pp` over v1 teachers), with `95.7%` verified precision on rare-reading corrections.
- **Dataset Cleaning Diff (Exp B → Exp D):**
  - `408,848` v1 labels confirmed (`CE + KL`) + `48,542` confirmed soft-KL only
  - `7,810` high-confidence v1 errors corrected (**`6,856` → rare reading**, `954` → common reading)
  - `15,212` disputed v1 labels demoted to gentle soft-KL (`8,654`) or masked (`6,558`)
  - `125,676` previously abstained homographs recovered (`87,836` CE+KL + `37,840` pure soft-KL; **`30,844` rare readings**)
  - Total rare-reading training tokens increased **2.30×** (`43,048` → **`99,094`**)
  - `568,603` sparse soft-KL teacher distributions used alongside hard CE (`lambda_kl = 0.85`, `distill_temp = 1.25`, `14` epochs, `bs = 256`, `lr = 1.4e-3`, `seed = 42`, EMA decay `0.9985`).

---

## Evaluation Summary (`tinyaccent-extended-v2.tacc`, Pure Rust INT8)

| Benchmark | Sentences | Words | Word Acc [95% CI] | Unambig | Het Acc [95% CI] | Het Macro F1 | OOV_A | Sent EM | p50 CPU |
|---|---:|---:|---|---:|---|---:|---:|---:|---:|
| **UNLP 2025** (frozen) | 1,026 | 9,455 | **95.78%** `[95.33, 96.20]` | 98.09% | **80.40%** `[78.03, 82.65]` | 57.99% | 91.47% | **66.47%** | 14.40 ms |
| **Blind Audio (`oleksa_tetiana`)** | 916 | 4,358 | **96.28%** `[95.71, 96.83]` | 96.36% | **94.62%** `[91.15, 97.64]` | 73.74% | 91.83% | **83.52%** | 13.41 ms |
| **Mykyta Dev 1000** | 1,000 | 4,304 | **97.91%** `[97.47, 98.32]` | 98.08% | **94.05%** `[90.59, 97.22]` | 67.76% | 95.77% | **90.90%** | 12.04 ms |

- **Exact Peak RSS (Pure Rust):** `51.0 MB` (`Extended v2`), `46.0 MB` (`Standard v2`).
- **Python ↔ Rust INT8 Parity:** `5,000/5,000` (`100.0000%`, `max_prob_diff = 0.000007`) Stage 2; `2,134/2,134` (`100.0000%`, `max_logit_diff = 0.00005`) Stage 3.

---

## Known Limitations & Roadmap

1. **Long-Tail Rare Heteronym Macro F1 & Domain Coverage:** While `Extended v2` reaches `95.78%` Word Acc and `80.40%` Heteronym Micro Acc on `UNLP 2025` (and `97.75%` on UNLP Wikipedia / `96.93%` on UNLP PLUG), `UNLP 2025` `custom` adversarial heteronym sentences sit at `86.79%` and `Het Macro F1` at `57.99%` (vs `69.99%` for 50× larger `AccentUK Light`). Because Tier 2 training sentences come predominantly from encyclopedic Wikipedia prose, literary, conversational, imperative, and everyday semantic pairs (such as `замо́к` "door lock", `плачу́` "I pay", or `дорога́` "expensive" vs dominant encyclopedic `за́мок`/`доро́га`) remain underrepresented (`11,659` lexicon homographs currently appear with only 1 observed reading in training).
2. **Case-Only Ambiguity:** Stage 1 lexicon lookups are case-normalized except for the `1,252` explicitly protected case-only exceptions; rare proper-noun vs common-noun stress pairs outside that list rely on Stage 3 orthographic shape features.
3. **Max Context Window:** Sentences longer than `64` tokens are processed up to `MAX_TOKS = 64` in Stage 3; for long paragraphs, split into sentences before calling `accentuate()` for best accuracy and minimal latency.
4. **Next Planned Milestones:** Targeted literary (`UberText 2.0 Fiction`) and conversational speech transcript expansion with strict deficit-driven sampling and zero-leakage auditing.
