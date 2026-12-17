# Methodology — scientific reference (English)

Every claim requires `n`, `CI`, `view`, `stratum`. No narrative; objective only.

> Before measurement: `AraToken paper reports 1.199`. After: `our corpus: 1.270 [1.255, 1.286]` (`n`=1,499, `view`=`aratoken_norm`, `stratum`=`__all__`). Difference = corpus/preprocessing/revision (`revision`=`6feb597`); not contradiction.

---

## 1. Design — three separate arms (`TOKENIZATION.md`, `TTFT.md` if run, `REPORT.md` if prices configured)

| Arm (`results/*.md`) | Measures (`tokenization.json` / `results/*.md`) | Does not measure | Mode |
|---|---|---|---|
| A. Tokenizer benchmark (`TOKENIZATION.md`) | `token inflation` (`fertility` = tokens/word), chars/token (`metrics[*].chars_per_token`), bytes/token (`bytes_per_token`), UNK rate (`unk_rate`), per-stratum (`scope`=`stratum`), per-view (`raw`/`nfkc`/`aratoken_norm`) | Model quality, cost, latency | CPU, deterministic (`core.py` + `bench.py`) |
| B. Cost audit (`REPORT.md`) | `cost ratio` = `token inflation` × `provider price` / `reference price` (`config.yaml` pricing) | GPU cost, energy, output cost, caching effects | Tokenizer + pricing snapshot (`provider-reported count` for `gemini`; `local tokenizer count` for others) |
| C. TTFT benchmark (`TTFT.md`) | `TTFT slope (ms/token)` (median / p95 TTFT vs input `tokens` from `tokenization.json`) | Isolated tokenizer effect (`ttft` measures model + provider); quality of response | Streaming provider / vLLM (`docs/RUNBOOK.md` section 4) |

Separation required: combining produces unverifiable claims (e.g., "tokenizer X faster" measured across different providers or without `provider`/`stratum` specified). Each arm has separate file (`docs/METHODOLOGY.md` sections 1, 4, 8). `results/COMPARISON.md` synthesizes A + statistical comparison; does not claim B or C results.

---

## 2. Corpus (`data/corpus.jsonl`, `data/corpus_manifest.json`)

`n_words` = 50,000 exactly (`len(text.split())` — operational, not linguistic; Arabic clitics `w-`, `al-`, `bi-`, `li-`, `ka-` remain attached). `n_docs` = 1,499. `strata` budget exact; last doc may be shorter (`min_words`) to hit exact budget.

| `stratum` | `n_docs` | `n_words` | `diacritic_ratio` (`corpus_manifest.json`) | Source (`corpus_manifest.json` `revision`) |
|---|---:|---:|---:|---|
| `msa` | 170 | 27,500 | 0.3% | `wikimedia/wikipedia` `b04c8d1ceb` |
| `egyptian` | 806 | 10,000 | 0.5% | `dataflare/arabic-dialect-corpus` `5e5bfb` |
| `gulf` | 394 | 5,000 | 0.0% | Same source (`5e5bfb`) |
| `diacritized` | 129 | 7,500 | 79.0% | `arbml/tashkeela` `96cc2daa` |

`corpus_sha256`: `fbc6e3972e95037f6e318eb402fb18d4de0ede428d888b16f71a372218c3c72a` (`manifest.json` `file_sha256`). Not redistributable (`corpus.jsonl` gitignored; Tashkeela GPL-2.0; Wikipedia CC-BY-SA-4.0).

`raw` word count = 50,000; `aratoken_norm` = 49,987 (13 `diacritized` docs contain standalone diacritic cluster → empty after `normalize_aratoken`). `tokenization.json` `metrics[*].words` uses each `view`'s word count; paired statistical tests (`compare.py`) use `raw` denominator (`docs/METHODOLOGY.md` section 6).

---

## 3. Tokenizer registry (`tokenization.json` `meta.tokenizers[*]`)

Every identifier exact; no substitution.

| `tokenizer` (`tokenizer`) | `class` | Source / adapter version (`tokenization.json` `meta.tokenizers[*]`) |
|---|---|---|
| `o200k` (`o200k`) | `english-centric-proxy` | `tiktoken:o200k_base:200019` (`encoding`=`o200k_base`, vocab=200,019). **Not `Llama 4`** (`llama4` = `meta-llama/Llama-4-Scout-17B-16E-Instruct`, `revision`=`92f3b159...`, gated, unavailable; `optional`=true). |
| `qwen3` (`qwen3`) | `massive-multilingual` | `hf:Qwen/Qwen3-8B@b968826d...:Qwen2TokenizerFast` (`repo`=`Qwen/Qwen3-8B`, vocab=151,669) |
| `aratoken` (`aratoken`) | `arabic-specialized` | `sentencepiece` (`repo`=`mariklolik/AraToken`, `revision`=`6feb597...`, vocab=150K, `published_normalization`=`aratoken`) |
| `aratoken_lep` (`aratoken_lep`) | `arabic-specialized-extended` | `hf:mariklolik/AraToken-Qwen3-0.6B-LEP` (`revision`=`6ad58e6...`, vocab=282,826). **Separate vocabulary** from `aratoken`; not same vocab expanded. |
| `arabert` (`arabert`) | `arabic-bert-baseline` | `hf:aubmindlab/bert-base-arabertv02` (`revision`=`016fb9d...`, vocab ≈30K, `context_window`=512) |
| `camelbert` (`camelbert`) | `arabic-dialect-bert-baseline` | `hf:CAMeL-Lab/bert-base-arabic-camelbert-mix` (`revision`=`9be35279...`, vocab ≈30K, `context_window`=512) |

`arabert`/`camelbert` excluded from LLM-tokenizer headline ranking (`results/COMPARISON.md` `tokenizers[*].is_baseline` = `true`); included for `token inflation` context (baseline comparison) and UNK audit only.

---

## 4. Views (`tokenization.json` `meta.views` = [`raw`, `nfkc`, `aratoken_norm`])

All three applied to same whitespace-normalized text (`normalize_whitespace` in `core.py` line 119).

- `raw`: no external normalization (`normalize_view` `raw` = `text`; `core.py` line 150). Each tokenizer uses its own internal normalizer (`unigram` for `aratoken`, `NFKC`+`lower` for `qwen3`, `WordPiece` for BERT). Deployment view; **not** a pure vocabulary-efficiency comparison (confounded by normalizer differences + UNK behavior on out-of-distribution input).
- `nfkc`: `unicodedata.normalize("NFKC")` (`core.py` line 153). Control: isolates whether Unicode normalization drives the effect. Result: inert (`tokenization.json` `metrics[*].tokens` `nfkc` vs `raw` ≤ 8 token difference for any tokenizer; `view_paired[*].ratio` ≈ 1.0). Not headline driver.
- `aratoken_norm`: `normalize_aratoken` (`core.py` line 136): `NFKC` → `strip_diacritics` (`DIACRITIC_RE` line 53) → `ARATOKEN_TRANSLATION` (line 56: alif variants → bare alif; Arabic/Indic digits → Western digits; Arabic punctuation → Latin; tatweel `ـ` removed) → lowercase ASCII Latin (`_lowercase_ascii_latin` line 132). Common pre-tokenization pipeline; applied to **all** tokenizers before tokenization (`core.py` `normalize_view` line 154; `count` method `core.py` line 649). **Does not measure diacritized-input cost** (removes diacritics); `raw` required for that question. Changes `n_words` in 13 `diacritized` docs (standalone diacritic cluster → empty); `metrics[*].words` uses each `view`'s own count; paired tests use `raw` denominator (`docs/METHODOLOGY.md` section 2; `compare.py`).

---

## 5. Metrics (`tokenization.json` `metrics[*]`; `results/COMPARISON.md` terminology rules)

Every number in `results/COMPARISON.md` includes `tokenizer`, `stratum`, `view`, `n_docs`, `n_words`, value, `CI` (`95% CI` from document-level paired bootstrap, `n_boot`=2000, `seed`=20261025, `tokenization.json` `meta.bootstrap`), and `unk_rate` (if `raw` > 5%). If any of `n`, `CI`, `view`, `stratum` is missing, the number is incomplete.

- **`token inflation`** (`metrics[*].fertility` = `sum(tokens) / sum(words)`; `results/COMPARISON.md` refers to it as `token inflation` in text, though `tokenization.json` field name remains `fertility` for consistency). Example (`tokenizer`=`aratoken`, `view`=`aratoken_norm`, `stratum`=`__all__`): 1.270 [1.255, 1.286], `n_docs`=1,499, `n_words`=49,987.
- **`cost ratio`** (`cost` = `token inflation` × `provider price` / `reference price`). **Blocked**: `results/REPORT.md` cost audit = `—` for all rows; `config.yaml` `pricing` = `illustrative_price_usd_per_1m: 0.5` (artificial equal-price anchor only; not a real provider price). No headline `cost ratio` without configured `provider price`; any claim of "2.5x more expensive" requires two real prices.
- **`provider-reported count`** (`gemini` `countTokens`, `optional`=true, `api_key_env`=`GEMINI_API_KEY`): `gemini` excluded from this run (`tokenization.json` `meta.tokenizers[*]` does not include `gemini` in benchmark results; `provider-reported count` label applies only if included). `local tokenizer count` applies to all reported metrics (`o200k`, `qwen3`, `aratoken`, `aratoken_lep`, `arabert`, `camelbert`).
- **Unknown rate (`metrics[*].unk_rate` = `sum(unk) / sum(tokens)`): `raw` `aratoken` = 26.19% overall (`unk`=30,356 of 115,908); `diacritized` `stratum` = 47.93% (`unk`=23,778 of 49,614). `raw` `arabert` `diacritized` = 98.48% (`unk`=7,399 of 7,513). `raw` `camelbert` `diacritized` = 98.59% (`unk`=7,399 of 7,505). Not evidence of efficient encoding; token-count artefact (`results/COMPARISON.md` section 3.1; `docs/METHODOLOGY.md` section 6.3; `docs/RESEARCH.md` point 6).
- **Token ratio (`metrics[*].ratio` from `tokenization.json` `paired[*].ratio` = `sum(candidate tokens) / sum(reference tokens)`; same denominator = `sum(words)`). Example (`tokenizer`=`qwen3`, `view`=`aratoken_norm`, `stratum`=`__all__`): 1.761 [1.740, 1.782].
- **Paired difference (`metrics[*].diff_tokens_per_word` from `tokenization.json` `paired[*].diff_tokens_per_word` = `(tokens_c - tokens_r) / words_raw`): positive = candidate uses more tokens per word than reference. Example (`tokenizer`=`o200k`, `view`=`raw`, `stratum`=`__all__`): +0.053 [0.001, 0.103]. Example (`tokenizer`=`aratoken_lep`, `view`=`raw`, `stratum`=`__all__`): -0.572 [-0.611, -0.535].
- **Bootstrap interval (`metrics[*].fertility_ci` = [lower, upper] from 2,000 paired replicates, `seed`=20261025, `ci`=0.95, `tokenization.json` `meta.bootstrap`). Descriptive only; not multiplicity-adjusted (`docs/METHODOLOGY.md` section 7.1).
- **Context capacity (`metrics[*].context_words_equivalent` = `context_window / fertility`; approximate words per context). `o200k` `raw` = 128,000 / 2.372 ≈ 53,971 words equivalent. Not quality measure.
- **`TTFT slope (ms/token)`**: `docs/METHODOLOGY.md` section 8 (`TTFT slope (ms/token)` definition); `docs/RUNBOOK.md` section 4 (protocol requires `nvidia-smi` verification + `vLLM`; `results/TTFT.md` = `not_executed` if not run). Not reported (`results/COMPARISON.md` section 2: "No TTFT result").
- **`token inflation` vs `cost ratio`** (`results/COMPARISON.md`): text uses `token inflation` (e.g., "token inflation = 2.372 [2.289, 2.458]"); `cost` mentioned only with `—` (`cost ratio` blocked by missing `provider price`).
- **`o200k proxy`** (`tokenizer`=`o200k`, `class`=`english-centric-proxy`): never labeled `Llama 4` in `results/COMPARISON.md` or any output; `llama4` (`optional`=true, `revision`=`92f3b159...`) unavailable; no substitution claim made (`docs/METHODOLOGY.md` section 5.2; `docs/RESEARCH.md` claim 5; `docs/RUNBOOK.md` checklist).
- **`provider-reported count`** (`gemini`): excluded (`optional`=true); `local tokenizer count` applies to all `metrics[*].tokens` (`results/COMPARISON.md` all tables labeled accordingly).
- **Every number completeness check**: `results/COMPARISON.md` line 1 header (`tokenizer`, `view`, `stratum`, `n_docs`, `n_words`, `fertility`, `CI`); table rows include `n_docs` (1,499 for `__all__`; per-stratum counts from `corpus_manifest.json`); paired test rows include `stratum`, `tokenizer`, `median_diff` [IQR], `mean_diff`, `dz`, `rank_biserial`, `win_rate_less`/`win_rate_equal`, `p`, `p_holm`, `significant` (`yes`/`no`). Any missing `n`, `CI`, `view`, or `stratum` = incomplete.

---

## 6. Statistical protocol (`results/COMPARISON.md` section 2; `docs/METHODOLOGY.md` section 7)

Every comparison paired by document (`compare.py`; `results/comparison.json`). Difference (`d_i`):

```
d_i = (tokens_candidate_i - tokens_reference_i) / words_raw_i
```

- **Reference (`reference_tokenizer`)**: `aratoken` (`results/tokenization.json` `meta.reference_tokenizer`).
- **Test**: two-sided paired Wilcoxon signed-rank (`wilcoxon_signed_rank`), normal approximation, average-rank tie correction (`tie_groups`), tie-corrected variance (`variance` = `n*(n+1)*(2n+1)/24 - sum(t^3 - t)/48`), continuity correction (`w_plus` > mean: `(w_plus - mean - 0.5) / sqrt(variance)`). Zero differences discarded (`nonzero`); `n_nonzero` and tie rate (`win_rate_equal` / `n`) reported.
- **Multiplicity** (`docs/METHODOLOGY.md` section 7.3; `results/COMPARISON.md` section 2): Holm step-down (`holm`) within declared families (`apply_holm`): all-doc `raw` LLM (3), all-doc `raw` BERT (2), all-doc `aratoken_norm` LLM (3), all-doc `aratoken_norm` BERT (2), per-stratum `raw` LLM (4 × 3 = 12), per-stratum `raw` BERT (4 × 2 = 8), per-stratum `aratoken_norm` LLM (4 × 3 = 12), per-stratum `aratoken_norm` BERT (4 × 2 = 8), all-doc view ablation (6). Per-stratum view ablation uses separate 6-tokenizer family per `stratum`. `results/COMPARISON.md` significance table (`section 7`) reports family, `n_tests`, `n_significant`, `not_significant` (tokenizer/stratum with `p_holm` ≥ 0.05).
- **Effect sizes (`results/COMPARISON.md` paired table)**: Cohen's `dz` (`mean_diff / sd_diff`, sample SD); rank-biserial (`(w_plus - w_minus) / (w_plus + w_minus)`). Positive = more tokens for candidate.
- **Weighting difference (`docs/METHODOLOGY.md` section 7.4)**: Wilcoxon weights documents equally; aggregate `ratio` weights words. They can disagree (`results/COMPARISON.md` section 3.4: `o200k` `raw` aggregate ratio 1.023 [1.001, 1.047] vs `median_diff` +0.357 vs `win_rate_less` 16.7% — aggregate pulled toward 1.0 by `diacritized` minority where `o200k` wins big due to `aratoken` `raw` UNK collapse). Both reported; interpretation requires both values (`COMPARISON.md` line 15: "positive `delta` means ..."; section 3.4 table with all statistics).
- **Implementation (`docs/METHODOLOGY.md` section 7; `compare.py`)**: Python standard library only (`import` list: `argparse`, `json`, `math`, `collections.defaultdict`, `datetime`, `pathlib`, `typing`). `scipy` unavailable; `numpy` 2.5.4 installed but not required for `compare.py`. `results/COMPARISON.md` line 55: `scipy` not installed and not required.

### 6.1 Cross-language premium (FLORES-200, `premium.py`)

- **Source:** FLORES-200 `devtest` (`n` = 1,012 aligned sentence pairs, `eng_Latn`/`arb_Arab`); per-file SHA-256 and metadata domains are recorded in `results/premium.json`. The tarball URL is pinned in `config.yaml` (`premium.source_url`); extracted sentence files are local artefacts and are not stored in the outputs (counts and hashes only).
- **Measure:** per tokenizer, premium = `sum(Arabic tokens) / sum(English tokens)` on the same sentences. Primary mode is as-delivered (`raw` on both sides). The Arabic-normalized mode is diagnostic only (AraToken pipeline on Arabic text; English remains `raw`). Byte premium (Arabic bytes / English bytes) is reported as the tokenizer-independent cross-language denominator. A premium below 1 for Arabic-specialized/BERT tokenizers reflects their poor English encoding, not an Arabic advantage.
- **Statistics:** sentence-level paired bootstrap ratio intervals (2,000 replicates), Wilcoxon signed-rank on `(ar-en)/en_words` diffs, Holm correction within each mode family. Every premium number must state split, `n`, mode/view and denominator.
- **Results:** `results/PREMIUM.md` + `results/premium.json`. Headline `raw` premiums: `qwen3` 1.628 [1.611, 1.647], `o200k` proxy 1.381 [1.367, 1.395], `aratoken_lep` 0.869 [0.861, 0.877]; byte premium 1.599 [1.585, 1.615] (`n` = 1,012 pairs).
- **Limits:** FLORES-style sentences only; alignment is by line order within the split (per FLORES README); no gold-morpheme denominator is used here.

### 6.2 Morphological segmentation prototype (D3-lite, `segmentation.py`)

- **Method:** rule-based D3-lite clitic detachment in `core.py` (`segment_text_d3lite`): conjunction/preposition proclitics, definite article, and one final pronoun enclitic, with morphemes joined by `+`. Modes measured on the existing 50,000-word corpus: `raw`, `aratoken_norm`, `d3lite` (raw segmented; diacritized words left unsplit by design), and `seg_after_norm` (segment after AraToken normalization). The `+` delimiter is counted as ordinary tokenizer input.
- **Coverage:** raw segmentation splits 27.4% of words (1.314 morphemes/word); after normalization, 32.0% (1.368 morphemes/word).
- **Result:** post-hoc segmentation increases token counts for all six tokenizers (segmentation ratios 1.176–1.574 on raw text and 1.261–1.639 after normalization; all Holm-significant). Interpretation is narrow: forcing morpheme boundaries with `+` on off-the-shelf tokenizers costs tokens; any morphological benefit requires a tokenizer trained or adapted with boundary constraints, not preprocessing alone. No gold-morpheme or downstream-quality claim is made.
- **Limits:** rule-based errors are expected (stem-initial letters can be misread as clitics; future `sa-` is not split; verb inflection prefixes stay with the stem). CAMeL comparison and a gold-morpheme sample are reported in sections 6.4-6.5; Farasa comparison remains a follow-up. Results: `results/SEGMENTATION.md` + `results/segmentation.json`.

### 6.3 Priced input-cost audit (`cost.py`)

- **Method:** price snapshot in `config.yaml` `pricing` (as of 2026-12-14): `o200k` host example GPT-4.1-mini on OpenAI API, standard input USD 0.40/1M tokens (o200k_base family); `qwen3` Qwen3-8B on Alibaba Cloud Model Studio Singapore, USD 0.18/1M; `gemini` USD 0.30/1M (price only, no counts without an API key). Per-document local counts come from `results/cache/token_counts.jsonl`; cost per 1M words = fertility x price, CIs by 2,000-resample document bootstrap (seed 20261025). The only cost ratio computed is `qwen3` host / `o200k` host (paired bootstrap; Wilcoxon/Holm over the 10-test family of 2 views x 5 scopes). No cost ratio vs the local `aratoken` reference is computed (no per-token price).
- **Result:** headline view `aratoken_norm`, all documents: `o200k` host USD 0.742 [0.733, 0.751] per 1M words; `qwen3` host USD 0.403 [0.398, 0.407]; cost ratio 0.542 [0.540, 0.545] (per-stratum 0.526-0.550). `qwen3` uses more tokens (token inflation vs `o200k` = 1.205x on the same view) but its list price per token is 0.45x, so host input cost is lower: cost is host-and-price dependent, not a tokenizer-only property.
- **Limits:** snapshot list prices, input tokens only, standard tier; excludes output prices, cached-input/batch discounts, taxes, and provider chat framing tokens (local counts stand in for billed tokens per host tokenizer family). Results: `results/COST.md` + `results/cost.json`.

### 6.4 CAMeL lexicon segmentation comparison (`camel_segment.py`, `camel_compare.py`)

- **Method:** WSL `camel_tools` 1.6.0, CALIMA MSA database `calima-msa-r13`; per word, the most frequent undiacritized `d3seg` boundary pattern among lexicon analyses (patterns must reconstruct the surface word), morphemes joined with `+`, no context disambiguator. Windows-side counting on the MSA stratum (170 docs, 27,500 words) under modes `raw`, `aratoken_norm`, `d3lite`, `camel`. Databases without `d3seg` (`calima-glf-01`, `calima-egy-r13`) use a `bw`-derived clitic pattern instead (section 6.6).
- **Coverage:** CAMeL splits 25.0% of words (1.274 morphemes/word); 16.8% of words are unanalyzed and left unsplit, 438 diacritized words skipped. D3-lite splits 33.3% on the same documents.
- **Result:** CAMeL segmentation still increases token counts for all six tokenizers vs raw (ratios 1.200-1.459, all Holm-significant), but less than D3-lite on the same documents (1.266-1.628). A better segmenter reduces the penalty; `+` preprocessing on off-the-shelf tokenizers remains net-negative in token count.
- **Limits:** lexicon-level selection can be wrong in context; delimiter cost included. Dialect strata are separate runs (section 6.6). Results: `results/CAMEL.md` + `results/camel_segmentation.json`.

### 6.5 Gold morpheme sample - NoorGhateh (`gold_sample.py`)

- **Method:** NoorGhateh public sample (Zenodo 10.5281/zenodo.18138582, CC BY 4.0; 313 items, classical jurisprudential Arabic, fine-grained human segmentation). Scored subset: 261 items whose gold morphemes reconstruct the surface word (435 morphemes, 1.67/word); the remaining 52 items are excluded from scoring. Metrics: tokens per gold morpheme on the raw word and on the gold-segmented `+` form; D3-lite and CAMeL boundary precision/recall/F1 and exact match against gold boundaries.
- **Result:** tokens per gold morpheme (raw word): `aratoken` 0.821, `arabert` 0.853, `camelbert` 0.922, `aratoken_lep` 0.998, `o200k` 1.405, `qwen3` 1.405. Gold segmentation with `+` increases tokens for every tokenizer (ratios 1.354-1.908), replicating sections 6.2/6.4 with human segmentation. Boundary scores: D3-lite P 0.962 / R 0.736 / F1 0.834 (exact 0.812); CAMeL P 0.984 / R 0.713 / F1 0.827 (exact 0.835); Farasa P 0.776 / R 0.977 / F1 0.865 (exact 0.797, section 6.7).
- **Limits:** small classical-domain sample, not representative of MSA news or dialects; gold scheme includes inflectional slices (finer than D3), so boundary recall is bounded by scheme mismatch. Results: `results/GOLD.md` + `results/gold.json`.

### 6.6 CAMeL dialect strata (Egyptian, Gulf)

- **Method:** same protocol as section 6.4 with `calima-egy-r13` (806 docs, 10,000 words) and `calima-glf-01` (394 docs, 5,000 words). Neither database provides `d3seg`; patterns are derived from the undiacritized `bw` analysis by splitting only at clitic pieces (conjunction/preposition proclitics, definite article, future particle, pronoun enclitics) and merging inflectional pieces with the stem (`camel_segment.py` `_pattern_from_bw`).
- **Coverage:** Egyptian splits 32.1% of words (10.8% unanalyzed, 166 diacritized skipped); Gulf splits 25.0% (21.3% unanalyzed). D3-lite splits 30.6% (Egyptian) and 29.7% (Gulf) on the same documents.
- **Result:** CAMeL segmentation increases token counts for all six tokenizers in both dialects (Egyptian ratios 1.272-1.653 vs raw; Gulf 1.195-1.475; all Holm-significant), at magnitudes comparable to D3-lite on the same documents (Egyptian 1.275-1.685; Gulf 1.256-1.675). The negative intrinsic effect replicates outside MSA.
- **Limits:** `bw`-derived patterns approximate D3 (tag-based clitic filtering, no `d3seg` gold fields in these databases); lexicon-level selection without disambiguation. Results: `results/CAMEL_egyptian.md`, `results/CAMEL_gulf.md` (+ matching JSON).

### 6.7 Farasa segmentation (MSA) (`farasa_segment.py`, `farasa_compare.py`)

- **Method:** QCRI Farasa segmenter jar (`qcri/FarasaSegmenter`, research use) run directly in WSL batch mode (one Java invocation for all unique words; the `farasapy` wrapper's binaries host no longer resolves, and its GitHub release assets are empty). Farasa normalizes hamza/ta-marbuta/alef-maksura in its output; boundaries are transferred to the original surface by equal-length alignment, words with length mismatch stay unsplit. Windows-side counting on MSA (170 docs, 27,500 words), modes `raw`, `aratoken_norm`, `d3lite`, `farasa`.
- **Coverage:** Farasa splits 49.7% of words (1.708 morphemes/word), 3.2% unanalyzed; finer than D3-lite (33.3%) and CAMeL (25.0%) — it also splits stem-final ة and verb inflection suffixes.
- **Result:** Farasa segmentation increases token counts for all six tokenizers vs raw (ratios 1.436-1.961, all Holm-significant), more than CAMeL (1.200-1.459) and D3-lite (1.266-1.628) on the same documents: finer (more accurate) segmentation costs more tokens. Against the human gold sample (section 6.5), Farasa has the best boundary F1 (0.865; P 0.776 / R 0.977).
- **Limits:** MSA-trained segmenter (dialect use is out-of-domain and not run here); orthographic normalization transferred by alignment (documented above); delimiter cost included. Results: `results/FARASA.md` + `results/farasa_segmentation.json`.

### 6.8 Silver morpheme samples (`silver_sample.py`)

- **Method:** tokens-per-morpheme scoring against CALIMA-lexicon silver references per stratum (seeded uniform sample of 1,000 word types per stratum from the `camel_segment.py` caches), with bootstrap CIs for the silver-segmentation token ratio, and D3-lite boundary scores vs silver. Silver labels are lexicon-derived, not human gold (human gold: section 6.5).
- **Result:** silver segmentation with `+` increases tokens for every tokenizer in all three strata (ratios MSA 1.140-1.405, Egyptian 1.188-1.636, Gulf 1.155-1.442). Raw-word tokens per silver morpheme: MSA `arabert` 1.330 to `qwen3` 2.254; Egyptian `arabert` 0.986 to `qwen3` 1.855; Gulf `arabert` 1.112 to `qwen3` 1.913.
- **Limits:** silver agreement is not human-gold agreement; uniform type sampling (not token-weighted); delimiter cost included. Results: `results/SILVER.md` + `results/silver.json`.

### 6.9 Downstream proxy - dialect identification (`downstream_probe.py`, WSL)

- **Method:** frozen AraBERT (`aubmindlab/bert-base-arabertv02`, local copy) [CLS] embeddings + logistic-regression probe (balanced, C=1.0, standardized) for 3-way dialect identification (MSA / Egyptian / Gulf; diacritized excluded). Stratified subsample of 60 docs/class (seeded shuffle, train 42 / test 18 per class; test n=54) due to measured CPU embedding cost (~20 s/doc for MSA at 256 tokens; CUDA unavailable in WSL); truncation 128 tokens in all modes; embeddings cached per mode under `results/cache/embeddings/`. Modes: `raw`, `aratoken_norm`, `d3lite`, `camel` (Farasa caches exist only for MSA, so no Farasa mode). Accuracy / macro-F1 with 2,000-resample test-doc bootstrap CIs; paired differences vs `raw`.
- **Result:** `raw` accuracy 0.796 [0.685, 0.889], macro-F1 0.788 [0.672, 0.887] (MSA F1 1.000; Egyptian 0.744; Gulf 0.621). `camel` accuracy 0.889 [0.796, 0.963], macro-F1 0.889 [0.792, 0.963]; paired delta vs `raw`: accuracy [-0.000, +0.185] (touching zero), macro-F1 [+0.006, +0.198]. `d3lite` delta CIs include zero (accuracy [-0.037, +0.185]); `aratoken_norm` delta is non-positive ([-0.056, +0.000]). Reading: lexicon segmentation may help this frozen probe on dialect discrimination (mainly Gulf F1 0.621 -> 0.824), but with n=54 the evidence is suggestive, not conclusive — segmentation that costs tokens (sections 6.2-6.8) does not clearly hurt this downstream proxy.
- **Limits:** frozen-encoder probe only (no fine-tuning; not comparable to fine-tuned benchmarks); small subsampled test set with wide CIs; 128-token truncation; corpus stratum labels as delivered. Results: `results/DOWNSTREAM.md` + `results/downstream.json`.

---

## 7. Threats / limitations (`docs/METHODOLOGY.md` section 9; `results/COMPARISON.md` section 8; `docs/RESEARCH.md` point 6; `docs/RUNBOOK.md` hardware verification)

- **Cost (`cost ratio`) scoped to priced hosts**: priced snapshot 2026-12-14 in `config.yaml` `pricing` (section 6.3). `cost ratio` is computed only between priced hosts (`qwen3`/Alibaba vs `o200k`/GPT-4.1-mini host example; headline 0.542). No cost ratio vs the local `aratoken` reference (no per-token price); `token inflation` vs `aratoken` (section 5) is not a price. `results/COMPARISON.md` predates the snapshot and its cost table remains `-`.
- **No TTFT (`TTFT slope`) result**: `docs/RUNBOOK.md` section 4 protocol defined (`nvidia-smi` verification required + `vLLM`); not executed (`results/TTFT.md` = `not_executed`; `hardware_unverified` if applicable). `results/COMPARISON.md` line 5: no `TTFT slope (ms/token)` claim made.
- **Main corpus has no English arm**: the 50,000-word corpus in section 2 remains Arabic-only; no English whitespace-`token inflation` comparison on unrelated corpora is made from it. The separate FLORES premium arm (section 6.1) is content-matched and does not change the main-corpus claims.
- **Downstream quality scoped to a frozen probe**: `token inflation` (`fertility`) ≠ model quality. Section 6.9 reports one downstream proxy (frozen AraBERT dialect-ID probe, test n=54): segmentation modes do not clearly hurt it, and CAMeL mode is suggestively above `raw` (macro-F1 delta [+0.006, +0.198]). No fine-tuned or generation-quality claim is made. UNK extremes remain as before (`arabert` `raw` `diacritized` `unk_rate` = 98.48%; `camelbert` = 98.59%) and are not evidence of efficient encoding.
- **Raw confounded (`docs/METHODOLOGY.md` section 4)**: `raw` mixes vocabulary, internal normalizer differences (`normalize_aratoken` vs tokenizer's own `NFKC`/`lower`/`WordPiece`), and UNK behavior (`aratoken` `raw` out-of-distribution). `aratoken_norm` removes confound but also removes diacritics; it answers vocabulary-efficiency questions (`token inflation` comparison), not diacritized-cost questions (`docs/METHODOLOGY.md` section 4.3; `docs/RESEARCH.md` H5; `results/COMPARISON.md` section 3.4; `docs/METHODOLOGY.md` section 9.4).
- **Corpus-specific (`docs/METHODOLOGY.md` section 3)**: micro-average (`metrics[*].scope`=`all`) word-weighted; MSA (`stratum`=`msa`) 55% dominates. Per-stratum (`scope`=`stratum`) is required for honest reading (`results/COMPARISON.md` section 5; `docs/METHODOLOGY.md` section 3.3). Macro-average (`stratum` mean) not headline.
- **Paper comparison (`docs/RESEARCH.md` point 2)**: `AraToken paper reports 1.199`; `our corpus: 1.270 [1.255, 1.286]` (`view`=`aratoken_norm`, `stratum`=`__all__`, `n_docs`=1,499, `revision`=`6feb597`). Not contradiction; reflects corpus (`msa` 55%, `egyptian` 20%, `gulf` 10%, `diacritized` 15%) vs paper's corpus, preprocessing (`normalize_aratoken`), tokenizer revision (`revision` pinned in `corpus_manifest.json` and `tokenization.json` `meta.tokenizers[*]`).
- **`provider-reported count` (`gemini`) excluded (`docs/METHODOLOGY.md` section 5; `docs/RUNBOOK.md` checklist)**: only `local tokenizer count` reported (`results/tokenization.json` `metrics[*].tokens`).
- **`o200k proxy` not `Llama 4` (`docs/METHODOLOGY.md` section 5; `docs/RESEARCH.md` claim 1)**: `o200k` (`class`=`english-centric-proxy`) never labeled `Llama 4`; `llama4` (`optional`=true, `revision` pinned) unavailable; no substitution claim made.

---

## 8. Reproduce (`docs/RUNBOOK.md` section 2-6; `docs/METHODOLOGY.md` section 11)

```bash
# Build (first run only; pinned revisions in config.yaml after manifest verification)
python bench.py corpus
# Verify: total_docs = 1,499; total_words = 50,000; revisions pinned (manifest file_sha256 recorded)
# Tokenizer benchmark (CPU only; local tokenizer count; no paid API)
python bench.py tokenize --tokenizers o200k,qwen3,aratoken,aratoken_lep,arabert,camelbert
# Verify: results/tokenization.json (90 metric rows); results/cache/token_counts.jsonl (26,982 rows = 6 tokenizers x 3 views x 1,499 docs)
# Statistical comparison (standard library; scipy not required)
python compare.py --results-dir results --out-dir results
# Verify: results/COMPARISON.md + results/comparison.json; every number includes n, CI, view, stratum; no Arabic text; terminology rules met (token inflation, cost ratio blocked, TTFT slope blocked, o200k proxy label, provider-reported count excluded, local tokenizer count present)
# Cross-language premium (extract FLORES-200 first; default local layout data/flores200_dataset)
python premium.py --flores-root data/flores200_dataset --split devtest
# Verify: results/PREMIUM.md + results/premium.json (n=1,012 pairs on devtest; raw premium primary, Arabic-normalized diagnostic labelled; byte premium reported)
# D3-lite segmentation prototype (existing corpus; CPU)
python segmentation.py
# Verify: results/SEGMENTATION.md + results/segmentation.json (n=1,499 docs, 50,000 words; modes raw/aratoken_norm/d3lite/seg_after_norm labelled)
# Gold morpheme sample (first pass writes results/cache/gold_words.txt for the CAMeL step; download NoorGhateh_wordsxml.xml from Zenodo 10.5281/zenodo.18138582 into data/ first, CC BY 4.0)
python gold_sample.py
# Verify: results/GOLD.md + results/gold.json (313 items, 261 scored; tokens per gold morpheme; D3-lite boundary scores)
# CAMeL lexicon segmentation (WSL side first: pip install camel-tools; camel_data -i morphology-db-msa-r13)
python3 camel_segment.py --gold-words results/cache/gold_words.txt
python camel_compare.py
# Verify: results/CAMEL.md + results/camel_segmentation.json (MSA n=170 docs, 27,500 words; modes raw/aratoken_norm/d3lite/camel)
python gold_sample.py
# Verify: GOLD.md/gold.json now include CAMeL gold-word segmentation quality
# CAMeL dialect strata (WSL: camel_data -i morphology-db-egy-r13 morphology-db-glf-01)
python3 camel_segment.py --db calima-egy-r13 --stratum egyptian --out results/cache/camel_segmented_egyptian.jsonl
python3 camel_segment.py --db calima-glf-01 --stratum gulf --out results/cache/camel_segmented_gulf.jsonl
python camel_compare.py --stratum egyptian --db-name calima-egy-r13 --camel-cache results/cache/camel_segmented_egyptian.jsonl --out-stem camel_segmentation_egyptian
python camel_compare.py --stratum gulf --db-name calima-glf-01 --camel-cache results/cache/camel_segmented_gulf.jsonl --out-stem camel_segmentation_gulf
# Verify: results/CAMEL_egyptian.md + results/CAMEL_gulf.md (+ JSON)
# Farasa segmentation MSA (WSL: FarasaSegmenter jar from qcri/FarasaSegmenter; see farasa_segment.py docstring)
python3 farasa_segment.py --stratum msa --gold-words results/cache/gold_words.txt
python farasa_compare.py --stratum msa
# Verify: results/FARASA.md + results/farasa_segmentation.json (MSA n=170 docs; modes raw/aratoken_norm/d3lite/farasa)
python gold_sample.py
# Verify: GOLD.md/gold.json now also include Farasa boundary scores (F1 0.865)
# Silver morpheme samples per stratum (uses CAMeL caches; silver, not human gold)
python silver_sample.py
# Verify: results/SILVER.md + results/silver.json (1,000 types per stratum)
# Downstream proxy (WSL; needs camel caches for all three strata + AraBERT weights; embeddings cached under results/cache/embeddings/)
python3 downstream_probe.py --model <path-to-bert-base-arabertv02> --max-per-class 60 --max-length 128
# Verify: results/DOWNSTREAM.md + results/downstream.json (test n=54; modes raw/aratoken_norm/d3lite/camel; paired diffs vs raw)
# Priced input-cost audit (cached counts + pricing snapshot in config.yaml)
python cost.py
# Verify: results/COST.md + results/cost.json (20 priced rows; 10 cost-ratio tests; gemini price-only)
# Report synthesis (optional; REPORT.md not required for MVP; deleted to minimize files)
python bench.py report --out-dir results
```
