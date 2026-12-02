# Third-Party Notices and Model Data Provenance

`tinyaccent` intentionally separates the **runtime engine source code** from the **shipped model weight bundles** so downstream developers have clear, transparent licensing governance.

---

## 1. Runtime Source Code (`src/`, `examples/`, `tests/`, `Cargo.toml`)

- **License:** Apache License 2.0 (`LICENSE`).
- **Runtime Dependencies:** None (`0` external crates; pure safe Rust `#![forbid(unsafe_code)]`).

---

## 2. `models/tinyaccent-standard-v2.tacc` (`8.365 MB`) — Open-Lexicon Edition

Built **without** any Lang-UK / ULIF dictionary resources. Suitable as a clean, transparent baseline built strictly from open linguistic and speech datasets:

| Component / Source | Origin | Declared License / Notice |
|---|---|---|
| Base lexicon & glosses (Track A+) | Ukrainian Wiktionary (`ukwiktionary`) | CC BY-SA 4.0 |
| Contextual unlabeled text | Ukrainian Wikipedia (`ukwiki` XML streams) | CC BY-SA 4.0 |
| Tier 1 gold audio stress (`mykyta_train`, excl. `mykyta_dev_1000`) | `dmytro-m/uk-tts-stressed-mykyta` | Apache-2.0 |
| Tier 1 gold audio stress (`serhiy`, excl. `serhiy_42378`) | `dmytro-m/uk-tts-stressed-serhiy` | MIT (declared on HF card; audio-aligned literary recordings) |
| Offline morphological teacher | Stanford Stanza `uk` (`tokenize,pos`) | Apache-2.0 |
| Offline semantic teacher | `aloudreader/uk-stress-crossencoder` | Apache-2.0 (no audiobooks / no ULIF) |

---

## 3. `models/tinyaccent-extended-v2.tacc` (`9.595 MB`) — Flagship Extended Edition (Experiment D)

Achieves our highest accuracy across all three benchmark suites (`95.78%` UNLP 2025, `96.28%` Blind Audio, `97.91%` Mykyta Dev) while preserving the identical pure-Rust/WASM runtime and `9.595 MB` / `51.0 MB` RSS footprint.

In addition to the sources in Standard v2, Extended v2 incorporates:

| Component / Source | Origin | License / Governance Notice |
|---|---|---|
| Extended lexicon (`stress.txt` & `stress.trie` morpho tags) | `lang-uk/ukrainian-word-stress-dictionary` (commit `9254422`) | Derived upstream from *Dictionaries of Ukraine* (ULIF, `lcorp.ulif.org.ua/dictua/`), whose upstream redistribution license is unspecified/restricted. **Treat `tinyaccent-extended-v2.tacc` as a Research / Extended Lexicon edition** and verify compliance for your distribution context; use `tinyaccent-standard-v2.tacc` where strict open-lexicon provenance is required. |
| Offline contextual teacher (`C3`) | `Mikhailo/naholos-tagger` (`google/byt5-base` fine-tune) | Apache-2.0 |
| Offline contextual teacher (`C4a`, `combiner-v1` physically excluded) | `vacuum-in/accentuk` (`mode="full"`, `combiner=False`, `_ensure_combiner` disabled) | Apache-2.0 code & weights; AccentUK's own lexicon mixes ULIF + VESUM (NC) + Wiktionary + audio. `combiner-v1` was **physically prevented from loading** (`eng._combiner is None`, `combiner_status_count == 0`) to prevent any `lang-uk` dev-split contamination. |
| Offline semantic gloss teacher (`C1`) | `yuriilaba/ucu-wsd-aug16-generation_all_combined_pt-true_seed-123` | Research model fine-tuned from `sentence-transformers/paraphrase-multilingual-mpnet-base-v2` (Apache-2.0 base; HF card does not declare an explicit model license). |

---

## 4. Benchmark Hygiene Guarantee

All training corpora for both models were filtered through an automated **Triple Leakage Firewall** enforcing **0 exact sentence overlaps** and **0 six-gram word overlaps** against:
1. `UNLP 2025` frozen test set (`1,026` sentences)
2. `mykyta_dev_1000` development set (`1,000` sentences)
3. `blind_oleksa_tetiana` multi-speaker blind audiobook set (`916` sentences)

Neither `UNLP 2025` nor `blind_oleksa_tetiana` was used for training, teacher selection, calibration, or threshold tuning.
