# CAMeL Lexicon Segmentation vs D3-lite — MSA Stratum

- **Corpus:** 170 documents / 27,500 words (`n_docs`, `n_words`), MSA stratum only
- **Input:** `corpus.jsonl` (SHA-256 `fbc6e3972e95037f6e318eb402fb18d4de0ede428d888b16f71a372218c3c72a`); CAMeL segmented cache `camel_segmented.jsonl` (SHA-256 `d10f4ab04990dba4d35a7d41d619a9eab0cabb3c3afa65feb06b37552f788a2e`)

CAMeL segmentation is the CALIMA MSA lexicon D3 pattern (most frequent undiacritized `d3seg` boundary pattern per word, no context disambiguator; `camel_segment.py`, run under WSL). Morphemes are joined with `+`, so fertility changes include delimiter cost. This is an intrinsic token-count comparison, not a downstream-quality claim.

## Segmentation coverage (MSA stratum)

- CAMeL lexicon D3: 25.0% of words split (6,868/27,500), 1.274 morphemes/word; 4,625 words unanalyzed (16.8%, left unsplit), 438 diacritized words skipped.
- D3-lite rules: 33.3% of words split (9,157/27,500), 1.373 morphemes/word.

## Fertility by mode (MSA documents)

| Tokenizer | raw | d3lite | camel | aratoken_norm |
|---|---:|---:|---:|---:|
| `o200k` | 1.976 | 2.771 | 2.580 | 1.989 |
| `qwen3` | 2.413 | 3.055 | 2.895 | 2.433 |
| `aratoken` | 1.669 | 2.452 | 2.224 | 1.303 |
| `aratoken_lep` | 1.416 | 2.262 | 2.014 | 1.443 |
| `arabert` | 1.372 | 2.144 | 1.918 | 1.390 |
| `camelbert` | 1.523 | 2.480 | 2.221 | 1.535 |

## CAMeL segmentation effect on raw text (camel vs raw)

| Tokenizer | Token ratio [95% CI] | Median delta | dz | p (Holm) | Significant |
|---|---:|---:|---:|---:|---|
| `qwen3` | 1.200x [1.185, 1.215] | +0.453 | +2.54 | 7.24e-29 | yes |
| `o200k` | 1.306x [1.284, 1.329] | +0.570 | +2.65 | 7.24e-29 | yes |
| `aratoken` | 1.332x [1.306, 1.358] | +0.521 | +2.49 | 7.24e-29 | yes |
| `arabert` | 1.397x [1.366, 1.429] | +0.507 | +2.65 | 7.24e-29 | yes |
| `aratoken_lep` | 1.423x [1.390, 1.460] | +0.549 | +2.53 | 7.24e-29 | yes |
| `camelbert` | 1.459x [1.423, 1.495] | +0.635 | +2.56 | 7.24e-29 | yes |

## CAMeL segmentation effect after normalization (camel vs aratoken_norm)

| Tokenizer | Token ratio [95% CI] | Median delta | dz | p (Holm) | Significant |
|---|---:|---:|---:|---:|---|
| `qwen3` | 1.190x [1.175, 1.205] | +0.429 | +2.39 | 7.24e-29 | yes |
| `o200k` | 1.298x [1.277, 1.320] | +0.553 | +2.59 | 7.24e-29 | yes |
| `arabert` | 1.379x [1.347, 1.412] | +0.490 | +2.58 | 7.24e-29 | yes |
| `aratoken_lep` | 1.396x [1.363, 1.428] | +0.516 | +2.38 | 7.24e-29 | yes |
| `camelbert` | 1.448x [1.413, 1.484] | +0.625 | +2.55 | 7.24e-29 | yes |
| `aratoken` | 1.707x [1.667, 1.748] | +0.878 | +3.48 | 7.24e-29 | yes |

## D3-lite effect on the same MSA documents (d3lite vs raw)

| Tokenizer | Token ratio [95% CI] | Median delta | dz | p (Holm) | Significant |
|---|---:|---:|---:|---:|---|
| `qwen3` | 1.266x [1.250, 1.282] | +0.612 | +3.24 | 7.24e-29 | yes |
| `o200k` | 1.402x [1.379, 1.428] | +0.758 | +3.30 | 7.24e-29 | yes |
| `aratoken` | 1.469x [1.440, 1.499] | +0.765 | +3.39 | 7.24e-29 | yes |
| `arabert` | 1.562x [1.525, 1.600] | +0.756 | +3.53 | 7.24e-29 | yes |
| `aratoken_lep` | 1.598x [1.557, 1.637] | +0.823 | +3.36 | 7.24e-29 | yes |
| `camelbert` | 1.628x [1.587, 1.670] | +0.920 | +3.28 | 7.24e-29 | yes |

## Limitations

- Lexicon-level selection only: no context disambiguator (MLE/BERT) was applied, so ambiguous words get the most frequent CALIMA boundary pattern, which can be wrong in context.
- MSA stratum only (calima-msa-r13); Egyptian/Gulf strata would need their own CALIMA databases and are not covered here.
- The `+` delimiter is counted as ordinary text fed to each tokenizer.
- Arabic BERT baselines are not LLM tokenizers; `o200k` is an English-centric proxy, not Llama 4.
