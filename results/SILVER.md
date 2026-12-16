# Silver Morpheme Samples — CAMeL Lexicon Reference (Not Human Gold)

Reference segmentation is lexicon-derived from the CALIMA databases used in the CAMeL arms (seeded uniform sample of 1,000 word types per stratum). These are silver labels, not human gold; human gold is the NoorGhateh sample (`GOLD.md`).
- **Input:** `corpus.jsonl` (SHA-256 `fbc6e3972e95037f6e318eb402fb18d4de0ede428d888b16f71a372218c3c72a`)

## msa (silver reference: calima-msa-r13)

- Sample: 1,000 word types sampled from 11,176 candidates (11,178 corpus types, 170 docs); 1,331 silver morphemes (1.33/word).

| Tokenizer | Tokens per silver morpheme (raw) | Tokens per silver morpheme (silver `+`) | Silver/raw ratio [95% CI] | UNK rate (raw) |
|---|---:|---:|---:|---:|
| `o200k` | 2.186 | 2.565 | 1.173x [1.154, 1.194] | 0.000 |
| `qwen3` | 2.254 | 2.569 | 1.140x [1.123, 1.156] | 0.000 |
| `aratoken` | 1.538 | 2.027 | 1.318x [1.277, 1.362] | 0.146 |
| `aratoken_lep` | 1.561 | 1.958 | 1.254x [1.222, 1.288] | 0.000 |
| `arabert` | 1.330 | 1.821 | 1.369x [1.324, 1.422] | 0.031 |
| `camelbert` | 1.485 | 2.086 | 1.405x [1.356, 1.457] | 0.023 |

D3-lite vs silver boundaries: exact match 0.744, boundary P 0.537 / R 0.861 / F1 0.661 (1,000 scored words).

## egyptian (silver reference: calima-egy-r13)

- Sample: 1,000 word types sampled from 4,351 candidates (4,351 corpus types, 806 docs); 1,417 silver morphemes (1.42/word).

| Tokenizer | Tokens per silver morpheme (raw) | Tokens per silver morpheme (silver `+`) | Silver/raw ratio [95% CI] | UNK rate (raw) |
|---|---:|---:|---:|---:|
| `o200k` | 1.837 | 2.261 | 1.231x [1.209, 1.254] | 0.000 |
| `qwen3` | 1.855 | 2.204 | 1.188x [1.170, 1.207] | 0.000 |
| `aratoken` | 1.127 | 1.694 | 1.503x [1.450, 1.560] | 0.088 |
| `aratoken_lep` | 1.294 | 1.733 | 1.339x [1.306, 1.375] | 0.000 |
| `arabert` | 0.986 | 1.529 | 1.550x [1.498, 1.602] | 0.014 |
| `camelbert` | 1.051 | 1.719 | 1.636x [1.576, 1.702] | 0.013 |

D3-lite vs silver boundaries: exact match 0.709, boundary P 0.552 / R 0.775 / F1 0.645 (1,000 scored words).

## gulf (silver reference: calima-glf-01)

- Sample: 1,000 word types sampled from 2,365 candidates (2,365 corpus types, 394 docs); 1,312 silver morphemes (1.31/word).

| Tokenizer | Tokens per silver morpheme (raw) | Tokens per silver morpheme (silver `+`) | Silver/raw ratio [95% CI] | UNK rate (raw) |
|---|---:|---:|---:|---:|
| `o200k` | 1.870 | 2.204 | 1.178x [1.159, 1.198] | 0.000 |
| `qwen3` | 1.913 | 2.210 | 1.155x [1.138, 1.174] | 0.000 |
| `aratoken` | 1.118 | 1.573 | 1.407x [1.361, 1.455] | 0.001 |
| `aratoken_lep` | 1.405 | 1.763 | 1.255x [1.225, 1.287] | 0.000 |
| `arabert` | 1.112 | 1.535 | 1.380x [1.338, 1.426] | 0.000 |
| `camelbert` | 1.124 | 1.621 | 1.442x [1.392, 1.496] | 0.000 |

D3-lite vs silver boundaries: exact match 0.605, boundary P 0.361 / R 0.660 / F1 0.467 (1,000 scored words).

## Limitations

- Silver reference is lexicon-derived (most frequent CALIMA pattern, no context disambiguator, no human adjudication); agreement with it is not agreement with human gold.
- Uniform sampling over word types (not tokens); frequent function words and rare types enter with equal probability.
- The `+` delimiter is counted as ordinary text; silver-segmented fertility includes delimiter cost.
- Arabic BERT baselines are not LLM tokenizers; `o200k` is an English-centric proxy, not Llama 4.
