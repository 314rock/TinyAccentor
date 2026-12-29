# Third-Party Notices and Data Provenance

tinyAccent keeps the **engine source code** separate from the **model files**, so that each can be licensed clearly.

## Source code

`src/`, `examples/`, `tests/`, `bindings/python/` and `Cargo.toml` are under the **Apache License 2.0** ([LICENSE](LICENSE)). The core engine has no third-party runtime dependencies; it uses only the Rust standard library.

## `models/tinyaccent-standard-v5.tacc`: Standard v5

Standard v5 uses the same lexicon and Stage 2 CNN as Extended v4. Its Stage 3 model was trained from scratch **without** `skypro1111/uk-stress-dataset`. The sources below apply to both v5 editions.

| Component | Source | License / notice |
|---|---|---|
| Stress lexicon and morphology tags | `lang-uk/ukrainian-word-stress-dictionary` + Ukrainian Wiktionary | Derived from *Dictionaries of Ukraine* (ULIF) and Wiktionary (CC BY-SA 4.0). Upstream ULIF redistribution terms are not clearly specified; verify compliance for your use case if redistributing. |
| Natural Ukrainian corpora | Ukrainian Wikipedia, Ukrainian Wikisource, Rada official texts, Court public texts, YODAS Ukrainian, UberText 2.0 (lang-uk) | CC BY-SA 4.0 / open public datasets / research corpus (UberText). Only derived stress labels and features are used in training, not embedded text. |
| Gold stress from speech | `dmytro-m/uk-tts-stressed-mykyta` (train split only), `dmytro-m/uk-tts-stressed-serhiy` | Apache-2.0 / MIT (as declared on dataset cards) |
| Verified contrastive heteronym & discourse corpora | Author-curated synthetic minimal pairs and cross-sentence discourse pairs verified against normative Ukrainian dictionaries | Included in model training only (no text embedded) |
| Offline labeling & pretraining teachers | `FacebookAI/xlm-roberta-large` (MIT), Stanford Stanza `uk` (Apache-2.0), `skypro1111/lilstressor-uk` v17 (Apache-2.0) | Used **only offline** during training; none is included in or required by the model file. |

## `models/tinyaccent-extended-v5.tacc`: Extended v5 (default)

Includes all Standard v5 components above, plus:

| Component | Source | License / notice |
|---|---|---|
| Additional natural & balanced homograph training data | `skypro1111/uk-stress-dataset` (`v1.1`) | Open research dataset (see upstream dataset card for terms). Used **only** during offline training of `tinyaccent-extended-v5.tacc`. |

## Previous open-lexicon edition

For an open-lexicon edition built without ULIF or UberText resources, see `tinyaccent-standard-v3.tacc` (`8.4 MiB`) archived at tag `v0.5.0`.

## Benchmark hygiene

All training text for both models (natural and contrastive) was strictly filtered against UNLP 2025, UK-StressBench v1, the blind audiobook test set, and the Mykyta dev set, with zero exact sentence matches and zero shared word 6-grams allowed. External benchmarks were never used for training, model selection, calibration, or tuning.
