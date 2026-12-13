# Cross-Language Token Premium — FLORES-200 English/Arabic

- **Split:** `devtest`; **paired sentences (n):** 1,012
- **English file:** `eng_Latn.devtest`; **Arabic file:** `arb_Arab.devtest`
- **Bootstrap:** 2,000 sentence-level replicates, 95% CI

Premium is Arabic tokens divided by English tokens for the same FLORES sentence under the same tokenizer. The primary mode is as-delivered (`raw` on both sides). Arabic-normalized values are diagnostic only: the AraToken pipeline is applied to Arabic text while English remains raw.

## Primary premium (as-delivered, `raw`)

| Tokenizer | Premium (AR/EN tokens) [95% CI] | English fertility | Arabic fertility | Arabic UNK rate | p (Holm) |
|---|---|---|---|---|---|
| `arabert` | 0.394 [0.390, 0.398] | 2.874 | 1.263 | 0.0506 | 2.19e-166 |
| `camelbert` | 0.464 [0.460, 0.469] | 2.707 | 1.402 | 0.0451 | 2.19e-166 |
| `aratoken` | 0.747 [0.735, 0.758] | 2.008 | 1.674 | 0.1574 | 7.55e-145 |
| `aratoken_lep` | 0.869 [0.861, 0.877] | 1.291 | 1.252 | 0.0000 | 2.46e-101 |
| `o200k` | 1.381 [1.367, 1.395] | 1.227 | 1.890 | 0.0000 | 1.01e-161 |
| `qwen3` | 1.628 [1.611, 1.647] | 1.261 | 2.290 | 0.0000 | 1.41e-165 |

## Byte premium (tokenizer-independent)

Raw Arabic/English bytes: **1.599** [1.585, 1.615] (211,263 Arabic bytes / 132,096 English bytes; n=1,012).

## Diagnostic: Arabic-normalized premium

| Tokenizer | Premium (AR norm / EN raw) [95% CI] | Arabic-norm UNK rate | p (Holm) |
|---|---|---|---|
| `arabert` | 0.402 [0.398, 0.406] | 0.0007 | 2.17e-166 |
| `camelbert` | 0.474 [0.469, 0.478] | 0.0000 | 2.17e-166 |
| `aratoken` | 0.549 [0.542, 0.556] | 0.0005 | 2.17e-166 |
| `aratoken_lep` | 0.895 [0.886, 0.904] | 0.0000 | 8.62e-75 |
| `o200k` | 1.366 [1.353, 1.380] | 0.0000 | 1.13e-162 |
| `qwen3` | 1.600 [1.583, 1.616] | 0.0000 | 1.53e-165 |

## Limitations

- Sentence pairs are aligned by FLORES line order in the same split; metadata domains are recorded in the JSON.
- This estimates a token-count premium for FLORES-style sentences only; it is not a downstream-quality claim.
- `o200k` is an English-centric proxy, not the gated Llama 4 tokenizer. Arabic BERT baselines are not LLM tokenizers.
- No gold-morpheme denominator is used here; byte premium is the cross-language denominator reported alongside tokens.
