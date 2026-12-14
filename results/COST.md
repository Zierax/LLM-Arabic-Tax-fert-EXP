# Priced Input-Cost Audit (Snapshot 2026-12-14)

- **Counts:** per-document cache `token_counts.jsonl` (SHA-256 `00622fd013ac3ef62deb63192efa9c31cf5745dbfd51cc303c442e80fe8076d3`); views `aratoken_norm` (headline) and `raw` (diagnostic)
- **Bootstrap:** 2,000 document resamples, 0.95 CI, seed `20261025`

## Price snapshot (USD per 1M input tokens, standard tier)

| Tokenizer | Host / basis | Input USD/1M | As of | Source |
|---|---|---:|---|---|
| `o200k` | GPT-4.1-mini via OpenAI API (o200k_base family host example) | 0.40 | 2026-12-14 | Host example GPT-4.1-mini (o200k_base family) on OpenAI API, standard input USD 0.40/1M tokens - https://developers.openai.com/api/docs/pricing |
| `qwen3` | Qwen3-8B via Alibaba Cloud Model Studio, Singapore (international) | 0.18 | 2026-12-14 | Qwen3-8B on Alibaba Cloud Model Studio (Singapore, international) standard input USD 0.18/1M tokens - https://www.alibabacloud.com/help/en/model-studio/qwen3-8b |
| `gemini` | Gemini 2.5 Flash via Google AI (price only; no counts) | 0.30 | 2026-12-14 | Gemini 2.5 Flash standard paid input (text) USD 0.30/1M tokens, Google AI pricing page - https://ai.google.dev/gemini-api/docs/pricing (price snapshot only; no Gemini counts without an API key) |

Local tokenizers (`aratoken`, `aratoken_lep`, `arabert`, `camelbert`) have no per-token API price and no cost row; see Limitations.

## Input cost per 1M words (all documents)

| Tokenizer | View | n_docs | Fertility [95% CI] | USD per 1M words [95% CI] |
|---|---|---:|---:|---:|
| `o200k` | aratoken_norm | 1,499 | 1.856 [1.832, 1.878] | 0.742 [0.733, 0.751] |
| `o200k` | raw | 1,499 | 2.372 [2.290, 2.455] | 0.949 [0.916, 0.982] |
| `qwen3` | aratoken_norm | 1,499 | 2.236 [2.209, 2.264] | 0.403 [0.398, 0.407] |
| `qwen3` | raw | 1,499 | 2.931 [2.825, 3.048] | 0.528 [0.509, 0.549] |

## Input cost per 1M words by stratum (aratoken_norm view)

| Stratum | `o200k` host (GPT-4.1-mini) | `qwen3` host (Alibaba Qwen3-8B) |
|---|---:|---:|
| msa | 0.796 [0.783, 0.807] | 0.438 [0.432, 0.444] |
| egyptian | 0.682 [0.675, 0.689] | 0.363 [0.359, 0.367] |
| gulf | 0.682 [0.673, 0.692] | 0.365 [0.360, 0.370] |
| diacritized | 0.667 [0.658, 0.676] | 0.351 [0.345, 0.356] |

## Cost ratio between priced hosts (qwen3 host / o200k host)

Cost ratio = (qwen3 tokens x $0.18) / (o200k tokens x $0.40) on the same documents. It is a price-weighted ratio, not a token-inflation ratio.

| View | Scope | n_docs | Cost ratio [95% CI] | Median delta USD/word | dz | p (Holm) | Significant |
|---|---|---:|---:|---:|---:|---:|---|
| aratoken_norm | all | 1,499 | 0.542x [0.540, 0.545] | -0.32286 | -5.24 | 1.47e-245 | yes |
| aratoken_norm | diacritized | 129 | 0.526x [0.522, 0.530] | -0.31636 | -9.53 | 1.32e-22 | yes |
| aratoken_norm | egyptian | 806 | 0.532x [0.529, 0.535] | -0.31833 | -4.85 | 1.17e-132 | yes |
| aratoken_norm | gulf | 394 | 0.535x [0.530, 0.540] | -0.31420 | -5.03 | 1.57e-65 | yes |
| aratoken_norm | msa | 170 | 0.550x [0.546, 0.555] | -0.34904 | -8.24 | 4.83e-29 | yes |
| raw | all | 1,499 | 0.556x [0.553, 0.559] | -0.33077 | -2.24 | 1.47e-245 | yes |
| raw | diacritized | 129 | 0.580x [0.577, 0.583] | -0.87333 | -8.70 | 1.32e-22 | yes |
| raw | egyptian | 806 | 0.533x [0.529, 0.536] | -0.31833 | -4.70 | 1.17e-132 | yes |
| raw | gulf | 394 | 0.535x [0.531, 0.540] | -0.31420 | -5.03 | 1.57e-65 | yes |
| raw | msa | 170 | 0.550x [0.545, 0.554] | -0.34953 | -7.74 | 4.83e-29 | yes |

## Limitations

- Input tokens only, standard tier snapshot; excludes output tokens, cached-input and batch discounts, and taxes.
- Local tokenizer counts exclude provider chat framing/template tokens; no provider-reported billed count was measured.
- No cost ratio vs the local aratoken reference is computed (no per-token price). Token inflation vs aratoken is reported in COMPARISON.md and is not a price.
- gemini price is snapshotted in config.yaml but no Gemini counts exist (no API key), so gemini has no cost row.
- Prices are a 2026-12-14 snapshot of list prices and will drift; re-fill `pricing:` in `config.yaml` before citing.
- Only input tokens are priced. Generation-heavy workloads also pay output prices, which differ by host and are out of scope here.
- `results/COMPARISON.md` predates this price snapshot; its cost table remains `-` because that audit computed no prices.
