# Third-Party Notices and Data Provenance

tinyAccent keeps the **engine source code** separate from the **model files**, so that each can be licensed clearly.

## Source code

`src/`, `examples/`, `tests/`, `bindings/python/` and `Cargo.toml` are under the **Apache License 2.0** ([LICENSE](LICENSE)). The core engine has no third-party runtime dependencies; it uses only the Rust standard library.

## `models/tinyaccent-standard-v3.tacc`: open-lexicon edition

Built **without** Lang-UK / ULIF dictionary resources and without UberText.

| Component | Source | License |
|---|---|---|
| Lexicon and glosses | Ukrainian Wiktionary | CC BY-SA 4.0 |
| Context text | Ukrainian Wikipedia, Ukrainian Wikisource, Rada official texts, YODAS Ukrainian | CC BY-SA 4.0 / open public datasets |
| Gold stress from speech | `dmytro-m/uk-tts-stressed-mykyta` (train split only) | Apache-2.0 |
| Gold stress from speech | `dmytro-m/uk-tts-stressed-serhiy` | MIT (as declared on the dataset card) |
| Custom synthetic heteronym dataset | Author-curated synthetic sentences targeting rare Ukrainian heteronyms | Included in model training only (no text embedded) |
| Morphology teacher (offline) | Stanford Stanza `uk` | Apache-2.0 |
| Semantic teacher (offline) | `aloudreader/uk-stress-crossencoder` | Apache-2.0 |

## `models/tinyaccent-extended-v4.tacc`: default, highest accuracy

This edition includes the open corpora and custom synthetic heteronym dataset above, plus:

| Component | Source | License / notice |
|---|---|---|
| Extended stress lexicon and morphology tags | `lang-uk/ukrainian-word-stress-dictionary` | Derived from *Dictionaries of Ukraine* (ULIF). Upstream redistribution terms are not clearly specified; verify compliance for your use case if redistributing. |
| Additional natural Ukrainian text | UberText 2.0 (lang-uk) | Research corpus; see upstream terms. Only derived stress labels and features are embedded in the model, not the text. |
| Offline labeling teachers | `Mikhailo/naholos-tagger` (Apache-2.0), `vacuum-in/accentuk` (Apache-2.0 code/weights; mixed upstream lexicon), `yuriilaba/ucu-wsd` (base Apache-2.0) | Used **only offline** during training; none is included in or required by the model file. |

## Benchmark hygiene

All training text for both models (natural and synthetic) was filtered against UNLP 2025, the blind audiobook test set, and the Mykyta dev set, with zero exact sentence matches and zero shared word 6-grams allowed. UNLP 2025 and the blind audiobook set were never used for training, model selection, calibration, or tuning.
