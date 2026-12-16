# Farasa Segmentation vs D3-lite — msa Stratum

- **Corpus:** 170 documents / 27,500 words (`n_docs`, `n_words`), msa stratum only
- **Input:** `corpus.jsonl` (SHA-256 `fbc6e3972e95037f6e318eb402fb18d4de0ede428d888b16f71a372218c3c72a`); Farasa segmented cache `farasa_segmented_msa.jsonl` (SHA-256 `18c5d41041ad8539d81a10694bbf1caaefc1bfda49d37e8c162f70e8dae7b16a`)

Farasa segmentation is the QCRI Farasa segmenter jar run directly (research use; `farasa_segment.py`, run under WSL). Morphemes are joined with `+`, so fertility changes include delimiter cost. This is an intrinsic token-count comparison, not a downstream-quality claim.

## Segmentation coverage (msa stratum)

- Farasa: 49.7% of words split (13,655/27,500), 1.708 morphemes/word; 884 words unanalyzed (3.2%, left unsplit), 438 diacritized words skipped.
- D3-lite rules: 33.3% of words split (9,157/27,500), 1.373 morphemes/word.

## Fertility by mode (msa documents)

| Tokenizer | raw | d3lite | farasa | aratoken_norm |
|---|---:|---:|---:|---:|
| `o200k` | 1.976 | 2.771 | 3.203 | 1.989 |
| `qwen3` | 2.413 | 3.055 | 3.466 | 2.433 |
| `aratoken` | 1.669 | 2.452 | 2.898 | 1.303 |
| `aratoken_lep` | 1.416 | 2.262 | 2.672 | 1.443 |
| `arabert` | 1.372 | 2.144 | 2.663 | 1.390 |
| `camelbert` | 1.523 | 2.480 | 2.986 | 1.535 |

## Farasa segmentation effect on raw text (farasa vs raw)

| Tokenizer | Token ratio [95% CI] | Median delta | dz | p (Holm) | Significant |
|---|---:|---:|---:|---:|---|
| `qwen3` | 1.436x [1.413, 1.459] | +0.970 | +3.53 | 7.24e-29 | yes |
| `o200k` | 1.621x [1.589, 1.654] | +1.136 | +3.59 | 7.24e-29 | yes |
| `aratoken` | 1.736x [1.692, 1.780] | +1.177 | +3.60 | 7.24e-29 | yes |
| `aratoken_lep` | 1.887x [1.834, 1.942] | +1.154 | +3.49 | 7.24e-29 | yes |
| `arabert` | 1.941x [1.885, 1.994] | +1.208 | +3.75 | 7.24e-29 | yes |
| `camelbert` | 1.961x [1.904, 2.017] | +1.375 | +3.49 | 7.24e-29 | yes |

## Farasa segmentation effect after normalization (farasa vs aratoken_norm)

| Tokenizer | Token ratio [95% CI] | Median delta | dz | p (Holm) | Significant |
|---|---:|---:|---:|---:|---|
| `qwen3` | 1.425x [1.401, 1.450] | +0.959 | +3.44 | 7.24e-29 | yes |
| `o200k` | 1.610x [1.578, 1.644] | +1.123 | +3.56 | 7.24e-29 | yes |
| `aratoken_lep` | 1.851x [1.798, 1.899] | +1.140 | +3.43 | 7.24e-29 | yes |
| `arabert` | 1.916x [1.863, 1.969] | +1.185 | +3.74 | 7.24e-29 | yes |
| `camelbert` | 1.945x [1.891, 2.000] | +1.373 | +3.48 | 7.24e-29 | yes |
| `aratoken` | 2.224x [2.169, 2.284] | +1.535 | +4.47 | 7.24e-29 | yes |

## D3-lite effect on the same documents (d3lite vs raw)

| Tokenizer | Token ratio [95% CI] | Median delta | dz | p (Holm) | Significant |
|---|---:|---:|---:|---:|---|
| `qwen3` | 1.266x [1.250, 1.282] | +0.612 | +3.24 | 7.24e-29 | yes |
| `o200k` | 1.402x [1.379, 1.427] | +0.758 | +3.30 | 7.24e-29 | yes |
| `aratoken` | 1.469x [1.438, 1.498] | +0.765 | +3.39 | 7.24e-29 | yes |
| `arabert` | 1.562x [1.526, 1.599] | +0.756 | +3.53 | 7.24e-29 | yes |
| `aratoken_lep` | 1.598x [1.560, 1.636] | +0.823 | +3.36 | 7.24e-29 | yes |
| `camelbert` | 1.628x [1.588, 1.669] | +0.920 | +3.28 | 7.24e-29 | yes |

## Limitations

- Farasa normalizes hamza/taa-marbuta/alef-maksura letters in its output; boundaries are transferred to the original surface by equal-length alignment, and words whose normalized length differs are left unsplit (counted as unanalyzed).
- Farasa is trained primarily for MSA (ATB-style segmentation); dialect strata are out-of-domain and coverage/errors are expected to be worse there.
- msa stratum only in this run; other strata need their own Farasa segmented caches.
- The `+` delimiter is counted as ordinary text fed to each tokenizer.
- Arabic BERT baselines are not LLM tokenizers; `o200k` is an English-centric proxy, not Llama 4.
