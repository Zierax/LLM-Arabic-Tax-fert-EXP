# Gold Morpheme Sample — NoorGhateh (Tokens per Morpheme)

- **Sample:** 313 items / 312 unique words (261 scored: morphemes reconstruct the surface word; the rest are excluded from scoring), 435 gold morphemes in the scored subset, 1.67 morphemes/word
- **Source:** NoorGhateh public sample, Zenodo record 10.5281/zenodo.18138582 (CC BY 4.0), file `NoorGhateh_wordsxml.xml` SHA-256 `16b696705414824b230225d51b48b1e36fbbe7fcc9b7843150e65a3e41a5cadd`
- **Domain:** Classical jurisprudential Arabic (Sharayeh al-Islam); fine-grained human segmentation including inflectional slices.

## Tokens per gold morpheme

| Tokenizer | Tokens/word (raw) | Tokens per gold morpheme (raw word) | Tokens per gold morpheme (gold-segmented `+`) | Gold-seg/raw ratio [95% CI] | UNK rate (raw) |
|---|---:|---:|---:|---:|---:|
| `o200k` | 2.341 | 1.405 | 1.972 | 1.404x [1.358, 1.454] | 0.000 |
| `qwen3` | 2.341 | 1.405 | 1.901 | 1.354x [1.311, 1.397] | 0.000 |
| `aratoken` | 1.368 | 0.821 | 1.554 | 1.894x [1.790, 2.003] | 0.003 |
| `aratoken_lep` | 1.663 | 0.998 | 1.579 | 1.583x [1.507, 1.662] | 0.000 |
| `arabert` | 1.421 | 0.853 | 1.554 | 1.822x [1.730, 1.923] | 0.000 |
| `camelbert` | 1.536 | 0.922 | 1.759 | 1.908x [1.791, 2.025] | 0.000 |

## Segmentation quality against gold boundaries

| Segmenter | Scored words | Exact match | Boundary P | Boundary R | Boundary F1 |
|---|---:|---:|---:|---:|---:|
| d3lite | 261 | 0.812 | 0.962 | 0.736 | 0.834 |
| camel | 261 | 0.835 | 0.984 | 0.713 | 0.827 |
| farasa | 261 | 0.797 | 0.776 | 0.977 | 0.865 |

## Limitations

- Small public sample (313 items) from a classical jurisprudential domain; not representative of MSA news or dialect text.
- Gold scheme is fine-grained (stem + inflectional slices), unlike D3 clitic-only segmentation; boundary scores therefore cross schemes and should be read as upper-bound difficulty for D3-style segmenters.
- The `+` delimiter is counted as ordinary text; gold-segmented fertility includes delimiter cost.
- Arabic BERT baselines are not LLM tokenizers; `o200k` is an English-centric proxy, not Llama 4.
