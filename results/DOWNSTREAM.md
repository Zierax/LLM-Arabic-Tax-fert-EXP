# Downstream Proxy — Dialect Identification (Frozen AraBERT Probe)

- **Model:** `aubmindlab/bert-base-arabertv02 (local copy: bert-base-arabertv02)` (frozen encoder, logistic-regression probe on [CLS])
- **Classes:** msa, egyptian, gulf (diacritized docs excluded); split train/test per class: msa 42/18, egyptian 42/18, gulf 42/18
- **Test size:** n=54 documents; bootstrap 2,000 resamples, CI 0.95

## Probe performance by text mode (test documents)

| Mode | Accuracy [95% CI] | Macro-F1 [95% CI] | F1 msa | F1 egyptian | F1 gulf |
|---|---:|---:|---:|---:|---:|
| raw | 0.796 [0.685, 0.889] | 0.788 [0.672, 0.887] | 1.000 | 0.744 | 0.621 |
| aratoken_norm | 0.778 [0.667, 0.889] | 0.771 [0.657, 0.872] | 1.000 | 0.714 | 0.600 |
| d3lite | 0.870 [0.778, 0.944] | 0.869 [0.770, 0.947] | 1.000 | 0.821 | 0.788 |
| camel | 0.889 [0.796, 0.963] | 0.889 [0.792, 0.963] | 1.000 | 0.842 | 0.824 |

## Paired difference vs raw mode (test-doc bootstrap)

| Mode | Δ Accuracy [95% CI] | Δ Macro-F1 [95% CI] |
|---|---:|---:|
| aratoken_norm | [-0.056, +0.000] | [-0.055, +0.000] |
| d3lite | [-0.037, +0.185] | [-0.043, +0.200] |
| camel | [+0.000, +0.185] | [+0.006, +0.198] |

## Limitations

- Frozen-encoder linear probe only (no fine-tuning); absolute scores are probe-specific and not comparable to fine-tuned benchmark numbers.
- Documents truncated to 128 tokens in every mode equally; longer MSA documents lose tail content.
- CAMeL mode texts use the lexicon-level (no disambiguator) segmentations from camel_segment.py caches.
- Dialect labels are corpus strata as delivered; no independent label adjudication was performed.
