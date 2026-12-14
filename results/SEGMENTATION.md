# Morphological Segmentation Effect — D3-lite Prototype

- **Corpus:** 1,499 documents / 50,000 words (`n_docs`, `n_words`)
- **Input:** `corpus.jsonl` (SHA-256 `fbc6e3972e95037f6e318eb402fb18d4de0ede428d888b16f71a372218c3c72a`)
- **Segmentation:** rule-based D3-lite clitic detachment (`core.py`), morphemes joined with `+`

This is an intrinsic prototype on the existing Arabic corpus. It is not a downstream-quality claim and uses no gold-morpheme denominator. Diacritized words are left unsplit on raw text by design; the `seg_after_norm` mode segments after AraToken normalization.

## Segmentation coverage

- Raw D3-lite: 27.4% of words split (13,703/50,000), 1.314 morphemes/word.
- After AraToken normalization: 32.0% of words split (16,000/49,987), 1.368 morphemes/word.

## Fertility by mode (all documents)

| Tokenizer | raw | d3lite | aratoken_norm | seg_after_norm |
|---|---:|---:|---:|---:|
| `o200k` | 2.372 | 3.012 | 1.856 | 2.572 |
| `qwen3` | 2.931 | 3.447 | 2.236 | 2.820 |
| `aratoken` | 2.318 | 2.961 | 1.270 | 2.075 |
| `aratoken_lep` | 1.334 | 2.012 | 1.357 | 2.147 |
| `arabert` | 1.275 | 1.899 | 1.323 | 2.044 |
| `camelbert` | 1.361 | 2.143 | 1.413 | 2.316 |

## Segmentation effect on raw text (d3lite vs raw)

| Tokenizer | Token ratio [95% CI] | Median delta | dz | p (Holm) | Significant |
|---|---:|---:|---:|---:|---|
| `qwen3` | 1.176x [1.162, 1.190] | +0.500 | +1.49 | 1.13e-221 | yes |
| `o200k` | 1.270x [1.249, 1.292] | +0.615 | +1.56 | 1.13e-221 | yes |
| `aratoken` | 1.277x [1.250, 1.304] | +0.643 | +1.54 | 1.13e-221 | yes |
| `arabert` | 1.489x [1.464, 1.515] | +0.615 | +1.59 | 1.13e-221 | yes |
| `aratoken_lep` | 1.508x [1.481, 1.535] | +0.667 | +1.56 | 1.13e-221 | yes |
| `camelbert` | 1.574x [1.543, 1.604] | +0.786 | +1.54 | 1.13e-221 | yes |

## Segmentation effect after normalization (seg_after_norm vs aratoken_norm)

| Tokenizer | Token ratio [95% CI] | Median delta | dz | p (Holm) | Significant |
|---|---:|---:|---:|---:|---|
| `qwen3` | 1.261x [1.251, 1.271] | +0.533 | +1.80 | 1.06e-242 | yes |
| `o200k` | 1.386x [1.371, 1.401] | +0.655 | +1.89 | 1.06e-242 | yes |
| `arabert` | 1.545x [1.524, 1.568] | +0.667 | +1.94 | 1.06e-242 | yes |
| `aratoken_lep` | 1.582x [1.558, 1.606] | +0.692 | +1.90 | 1.06e-242 | yes |
| `aratoken` | 1.633x [1.607, 1.659] | +0.722 | +1.90 | 1.06e-242 | yes |
| `camelbert` | 1.639x [1.614, 1.667] | +0.833 | +1.88 | 1.06e-242 | yes |

## Limitations

- Rule-based D3-lite only: conjunction/preposition/article proclitics and a final pronoun enclitic; verb inflection prefixes stay with the stem, and future `sa-` is not split in this prototype.
- Errors are expected (for example stem-initial letters can be misread as clitics); CAMeL/Farasa comparison and a gold-morpheme sample are follow-ups.
- The `+` delimiter is counted as ordinary text fed to each tokenizer, so fertility changes include delimiter cost.
- Arabic BERT baselines are not LLM tokenizers; `o200k` is an English-centric proxy, not Llama 4.
