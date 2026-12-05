# Third-Party Notices and Data Provenance

tinyAccent keeps the **engine source code** separate from the **model files**, so that each can be licensed clearly.

## Source code

`src/`, `examples/`, `tests/` and `Cargo.toml` are under the **Apache License 2.0** ([LICENSE](LICENSE)). The engine has no third-party runtime dependencies; it uses only the Rust standard library.

## `models/tinyaccent-standard-v2.tacc`: open-data edition

Built **without** Lang-UK / ULIF dictionary resources.

| Component | Source | License |
|---|---|---|
| Lexicon and glosses | Ukrainian Wiktionary | CC BY-SA 4.0 |
| Context text | Ukrainian Wikipedia | CC BY-SA 4.0 |
| Gold stress from speech | `dmytro-m/uk-tts-stressed-mykyta` (train split only) | Apache-2.0 |
| Gold stress from speech | `dmytro-m/uk-tts-stressed-serhiy` | MIT (as declared on the dataset card) |
| Morphology teacher | Stanford Stanza `uk` | Apache-2.0 |
| Semantic teacher | `aloudreader/uk-stress-crossencoder` | Apache-2.0 |

## `models/tinyaccent-extended-v3.tacc`: default, highest accuracy

This edition contains everything above, plus:

| Component | Source | License / notice |
|---|---|---|
| Extended stress lexicon and morphology tags | `lang-uk/ukrainian-word-stress-dictionary` | Derived from *Dictionaries of Ukraine* (ULIF). The upstream redistribution terms are not clearly specified. **Treat this model as a research edition and verify compliance for your use case.** |
| Literary training text | UberText 2.0, fiction subcorpus (lang-uk) | Research corpus; see upstream terms. Only derived stress labels and features are embedded in the model, not the text. |
| Tagger teacher (offline) | `Mikhailo/naholos-tagger` (ByT5-base) | Apache-2.0 |
| Stress teacher (offline) | `vacuum-in/accentuk`, full mode with the combiner component disabled | Apache-2.0 code and weights. Its bundled lexicon has mixed upstream sources. |
| Word-sense teacher (offline) | `yuriilaba/ucu-wsd-aug16-generation_all_combined_pt-true_seed-123` | Base model Apache-2.0; no explicit license on the model card. |

Teachers were used **only offline** to produce training labels. None of them is included in or required by the model file.

## Benchmark hygiene

All training text for both models was filtered against UNLP 2025, the blind audiobook test set and the Mykyta dev set, with zero exact sentence matches and zero shared word 6-grams allowed. UNLP 2025 and the blind audiobook set were never used for training, model selection, calibration or tuning.
