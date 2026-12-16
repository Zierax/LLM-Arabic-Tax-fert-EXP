# CAMeL Lexicon Segmentation vs D3-lite — gulf Stratum

- **Corpus:** 394 documents / 5,000 words (`n_docs`, `n_words`), gulf stratum only
- **Input:** `corpus.jsonl` (SHA-256 `fbc6e3972e95037f6e318eb402fb18d4de0ede428d888b16f71a372218c3c72a`); CAMeL segmented cache `camel_segmented_gulf.jsonl` (SHA-256 `b711d674715149f91dd8216bd5999f3b629399fe575fecd049d6d51198820bda`)

CAMeL segmentation is the CALIMA lexicon (calima-glf-01) pattern (most frequent undiacritized lexicon boundary pattern per word (`d3seg` where available, `bw`-derived clitic pattern otherwise), no context disambiguator; `camel_segment.py`, run under WSL). Morphemes are joined with `+`, so fertility changes include delimiter cost. This is an intrinsic token-count comparison, not a downstream-quality claim.

## Segmentation coverage (gulf stratum)

- CAMeL lexicon D3: 25.0% of words split (1,251/5,000), 1.268 morphemes/word; 1,063 words unanalyzed (21.3%, left unsplit), 0 diacritized words skipped.
- D3-lite rules: 29.7% of words split (1,485/5,000), 1.361 morphemes/word.

## Fertility by mode (gulf documents)

| Tokenizer | raw | d3lite | camel | aratoken_norm |
|---|---:|---:|---:|---:|
| `o200k` | 1.705 | 2.353 | 2.179 | 1.705 |
| `qwen3` | 2.028 | 2.547 | 2.423 | 2.028 |
| `aratoken` | 1.260 | 1.962 | 1.783 | 1.260 |
| `aratoken_lep` | 1.292 | 1.986 | 1.816 | 1.292 |
| `arabert` | 1.254 | 1.907 | 1.750 | 1.254 |
| `camelbert` | 1.239 | 2.075 | 1.826 | 1.239 |

## CAMeL segmentation effect on raw text (camel vs raw)

| Tokenizer | Token ratio [95% CI] | Median delta | dz | p (Holm) | Significant |
|---|---:|---:|---:|---:|---|
| `qwen3` | 1.195x [1.184, 1.206] | +0.357 | +1.79 | 9.60e-64 | yes |
| `o200k` | 1.278x [1.263, 1.294] | +0.462 | +1.87 | 9.60e-64 | yes |
| `arabert` | 1.395x [1.374, 1.417] | +0.467 | +1.89 | 9.60e-64 | yes |
| `aratoken_lep` | 1.406x [1.384, 1.428] | +0.500 | +1.88 | 9.60e-64 | yes |
| `aratoken` | 1.415x [1.393, 1.438] | +0.500 | +1.82 | 9.60e-64 | yes |
| `camelbert` | 1.475x [1.448, 1.502] | +0.556 | +1.85 | 9.60e-64 | yes |

## CAMeL segmentation effect after normalization (camel vs aratoken_norm)

| Tokenizer | Token ratio [95% CI] | Median delta | dz | p (Holm) | Significant |
|---|---:|---:|---:|---:|---|
| `qwen3` | 1.195x [1.184, 1.206] | +0.357 | +1.79 | 9.60e-64 | yes |
| `o200k` | 1.278x [1.263, 1.293] | +0.462 | +1.87 | 9.60e-64 | yes |
| `arabert` | 1.395x [1.374, 1.417] | +0.467 | +1.89 | 9.60e-64 | yes |
| `aratoken_lep` | 1.406x [1.384, 1.429] | +0.500 | +1.88 | 9.60e-64 | yes |
| `aratoken` | 1.415x [1.392, 1.438] | +0.500 | +1.82 | 9.60e-64 | yes |
| `camelbert` | 1.475x [1.448, 1.500] | +0.556 | +1.85 | 9.60e-64 | yes |

## D3-lite effect on the same gulf documents (d3lite vs raw)

| Tokenizer | Token ratio [95% CI] | Median delta | dz | p (Holm) | Significant |
|---|---:|---:|---:|---:|---|
| `qwen3` | 1.256x [1.241, 1.271] | +0.467 | +1.54 | 1.00e-64 | yes |
| `o200k` | 1.380x [1.361, 1.400] | +0.615 | +1.66 | 1.00e-64 | yes |
| `arabert` | 1.520x [1.491, 1.550] | +0.615 | +1.68 | 1.00e-64 | yes |
| `aratoken_lep` | 1.538x [1.507, 1.569] | +0.667 | +1.63 | 1.00e-64 | yes |
| `aratoken` | 1.557x [1.526, 1.589] | +0.667 | +1.63 | 1.00e-64 | yes |
| `camelbert` | 1.675x [1.637, 1.717] | +0.786 | +1.65 | 1.00e-64 | yes |

## Limitations

- Lexicon-level selection only: no context disambiguator (MLE/BERT) was applied, so ambiguous words get the most frequent CALIMA boundary pattern, which can be wrong in context.
- gulf stratum only (calima-glf-01); other strata are separate runs with their own CALIMA databases.
- The `+` delimiter is counted as ordinary text fed to each tokenizer.
- Arabic BERT baselines are not LLM tokenizers; `o200k` is an English-centric proxy, not Llama 4.
