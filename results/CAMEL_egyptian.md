# CAMeL Lexicon Segmentation vs D3-lite — egyptian Stratum

- **Corpus:** 806 documents / 10,000 words (`n_docs`, `n_words`), egyptian stratum only
- **Input:** `corpus.jsonl` (SHA-256 `fbc6e3972e95037f6e318eb402fb18d4de0ede428d888b16f71a372218c3c72a`); CAMeL segmented cache `camel_segmented_egyptian.jsonl` (SHA-256 `dfaf8e1a43affd91294af010c2aa9be80b6ffdba9ee9b31d026dfab697054f57`)

CAMeL segmentation is the CALIMA lexicon (calima-egy-r13) pattern (most frequent undiacritized lexicon boundary pattern per word (`d3seg` where available, `bw`-derived clitic pattern otherwise), no context disambiguator; `camel_segment.py`, run under WSL). Morphemes are joined with `+`, so fertility changes include delimiter cost. This is an intrinsic token-count comparison, not a downstream-quality claim.

## Segmentation coverage (egyptian stratum)

- CAMeL lexicon D3: 32.1% of words split (3,211/10,000), 1.349 morphemes/word; 1,076 words unanalyzed (10.8%, left unsplit), 166 diacritized words skipped.
- D3-lite rules: 30.6% of words split (3,060/10,000), 1.363 morphemes/word.

## Fertility by mode (egyptian documents)

| Tokenizer | raw | d3lite | camel | aratoken_norm |
|---|---:|---:|---:|---:|
| `o200k` | 1.713 | 2.405 | 2.380 | 1.705 |
| `qwen3` | 2.028 | 2.586 | 2.580 | 2.016 |
| `aratoken` | 1.409 | 2.119 | 2.085 | 1.235 |
| `aratoken_lep` | 1.270 | 1.985 | 1.953 | 1.284 |
| `arabert` | 1.224 | 1.896 | 1.884 | 1.231 |
| `camelbert` | 1.250 | 2.106 | 2.066 | 1.251 |

## CAMeL segmentation effect on raw text (camel vs raw)

| Tokenizer | Token ratio [95% CI] | Median delta | dz | p (Holm) | Significant |
|---|---:|---:|---:|---:|---|
| `qwen3` | 1.272x [1.262, 1.283] | +0.533 | +1.88 | 5.20e-131 | yes |
| `o200k` | 1.389x [1.375, 1.403] | +0.643 | +1.98 | 5.20e-131 | yes |
| `aratoken` | 1.480x [1.461, 1.500] | +0.667 | +1.95 | 5.20e-131 | yes |
| `aratoken_lep` | 1.538x [1.518, 1.557] | +0.667 | +2.01 | 5.20e-131 | yes |
| `arabert` | 1.539x [1.521, 1.559] | +0.643 | +2.06 | 5.20e-131 | yes |
| `camelbert` | 1.653x [1.631, 1.676] | +0.809 | +1.99 | 5.20e-131 | yes |

## CAMeL segmentation effect after normalization (camel vs aratoken_norm)

| Tokenizer | Token ratio [95% CI] | Median delta | dz | p (Holm) | Significant |
|---|---:|---:|---:|---:|---|
| `qwen3` | 1.279x [1.269, 1.290] | +0.538 | +1.90 | 9.37e-132 | yes |
| `o200k` | 1.396x [1.382, 1.410] | +0.667 | +2.03 | 7.24e-132 | yes |
| `aratoken_lep` | 1.522x [1.501, 1.540] | +0.643 | +1.96 | 9.37e-132 | yes |
| `arabert` | 1.530x [1.510, 1.548] | +0.640 | +2.02 | 9.37e-132 | yes |
| `camelbert` | 1.651x [1.628, 1.675] | +0.800 | +1.99 | 9.37e-132 | yes |
| `aratoken` | 1.688x [1.664, 1.713] | +0.833 | +2.05 | 3.79e-132 | yes |

## D3-lite effect on the same egyptian documents (d3lite vs raw)

| Tokenizer | Token ratio [95% CI] | Median delta | dz | p (Holm) | Significant |
|---|---:|---:|---:|---:|---|
| `qwen3` | 1.275x [1.264, 1.286] | +0.533 | +1.72 | 2.36e-130 | yes |
| `o200k` | 1.404x [1.389, 1.420] | +0.667 | +1.81 | 2.36e-130 | yes |
| `aratoken` | 1.504x [1.482, 1.525] | +0.667 | +1.79 | 2.36e-130 | yes |
| `arabert` | 1.550x [1.529, 1.569] | +0.667 | +1.86 | 2.36e-130 | yes |
| `aratoken_lep` | 1.563x [1.542, 1.584] | +0.667 | +1.83 | 2.36e-130 | yes |
| `camelbert` | 1.685x [1.658, 1.712] | +0.818 | +1.79 | 2.36e-130 | yes |

## Limitations

- Lexicon-level selection only: no context disambiguator (MLE/BERT) was applied, so ambiguous words get the most frequent CALIMA boundary pattern, which can be wrong in context.
- egyptian stratum only (calima-egy-r13); other strata are separate runs with their own CALIMA databases.
- The `+` delimiter is counted as ordinary text fed to each tokenizer.
- Arabic BERT baselines are not LLM tokenizers; `o200k` is an English-centric proxy, not Llama 4.
