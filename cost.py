#!/usr/bin/env python3
"""Priced input-cost audit from cached per-document token counts.

Reads ``results/cache/token_counts.jsonl`` (produced by ``bench.py tokenize``)
and the ``pricing:`` block in ``config.yaml``. For tokenizers with a real
provider price *and* local counts it reports, per view and scope:
tokens/word (fertility) with a document-bootstrap CI, and input cost in USD
per 1M words (fertility x USD per 1M input tokens) with the CI scaled by
the same price. A cost ratio is computed only between two priced hosts
(Qwen3-8B on Alibaba Cloud Model Studio vs the GPT-4.1-mini host example
for the o200k proxy). No cost ratio vs the local ``aratoken`` reference is
computed: it has no per-token price. Token inflation ratios vs ``aratoken``
remain in ``results/COMPARISON.md`` and are not prices.

Prices are standard-tier input-only snapshots (see ``pricing:`` sources and
``as_of`` dates in ``config.yaml``), excluding output, cached-input and
batch discounts, and taxes. Local counts exclude provider chat framing /
template tokens, so they stand in for billed input tokens per host
tokenizer family, not for a provider-reported count.

Outputs (default ``results/``):
    cost.json  per-scope cost rows and priced-host cost ratios
    COST.md    English summary tables
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path
from typing import Any

import core
from compare import describe_diffs, holm
from segmentation import fmt, fmt_ci, fmt_p, fmt_signed, setup_logging

log = logging.getLogger(__name__)

VIEWS = ("aratoken_norm", "raw")
# The only priced-host pair with local counts for both sides. Numerator is
# the candidate side of every cost ratio.
COST_PAIR = ("qwen3", "o200k")


def load_counts(cache_path: Path) -> dict[tuple[str, str], dict[str, dict[str, Any]]]:
    """(tokenizer, view) -> doc_id -> cache row."""
    counts: dict[tuple[str, str], dict[str, dict[str, Any]]] = {}
    with open(cache_path, encoding="utf-8") as fh:
        for line in fh:
            if not line.strip():
                continue
            row = json.loads(line)
            key = (str(row["tokenizer"]), str(row["view"]))
            counts.setdefault(key, {})[str(row["doc_id"])] = row
    return counts


def scope_rows(
    counts: dict[tuple[str, str], dict[str, dict[str, Any]]],
    tokenizer: str,
    view: str,
) -> dict[str, list[dict[str, Any]]]:
    by_doc = counts.get((tokenizer, view), {})
    scopes: dict[str, list[dict[str, Any]]] = {"all": list(by_doc.values())}
    for row in by_doc.values():
        scopes.setdefault(str(row["stratum"]), []).append(row)
    return scopes


def build_cost(
    cfg: dict[str, Any],
    counts: dict[tuple[str, str], dict[str, dict[str, Any]]],
    *,
    cache_path: Path,
    n_boot_override: int | None,
) -> dict[str, Any]:
    analysis = cfg.get("analysis", {})
    n_boot = int(n_boot_override or analysis.get("bootstrap", {}).get("n_boot", 2000))
    ci_level = float(analysis.get("bootstrap", {}).get("ci", 0.95))
    seed = int(cfg.get("project", {}).get("seed", 20261025))
    pricing = cfg.get("pricing", {}) or {}

    prices: dict[str, dict[str, Any]] = {}
    for name, info in pricing.items():
        raw = (info or {}).get("input_usd_per_1m")
        if raw not in (None, ""):
            prices[str(name)] = {
                "input_usd_per_1m": float(raw),
                "as_of": (info or {}).get("as_of"),
                "source": (info or {}).get("source"),
            }
    counted = {tok for (tok, _view) in counts}
    priced_with_counts = sorted(set(prices) & counted)
    price_only = sorted(set(prices) - counted)
    unpriced = sorted(counted - set(prices))

    rows: list[dict[str, Any]] = []
    for tokenizer in priced_with_counts:
        price = prices[tokenizer]["input_usd_per_1m"]
        for view in VIEWS:
            for scope, group in scope_rows(counts, tokenizer, view).items():
                if not group:
                    continue
                tokens = sum(int(r["tokens"]) for r in group)
                words = sum(int(r["words"]) for r in group)
                unk = sum(int(r.get("unk", 0)) for r in group)
                if not words or not tokens:
                    continue
                fertility = tokens / words
                fert_ci = core.bootstrap_micro_ci(
                    [(int(r["tokens"]), int(r["words"])) for r in group],
                    n_boot=n_boot,
                    ci=ci_level,
                    seed=core.seed_int(
                        f"{tokenizer}|{view}|{'__all__' if scope == 'all' else scope}"
                    ),
                )
                rows.append(
                    {
                        "tokenizer": tokenizer,
                        "view": view,
                        "scope": "all" if scope == "all" else "stratum",
                        "stratum": scope,
                        "docs": len(group),
                        "words": words,
                        "tokens": tokens,
                        "unk": unk,
                        "unk_rate": unk / tokens if tokens else None,
                        "fertility": fertility,
                        "fertility_ci": fert_ci,
                        "input_usd_per_1m_tokens": price,
                        "cost_usd_per_1m_words": fertility * price,
                        "cost_usd_per_1m_words_ci": [
                            (fert_ci[0] * price if fert_ci[0] is not None else None),
                            (fert_ci[1] * price if fert_ci[1] is not None else None),
                        ],
                        "price_as_of": prices[tokenizer]["as_of"],
                        "price_source": prices[tokenizer]["source"],
                    }
                )

    ratios: list[dict[str, Any]] = []
    candidate, reference = COST_PAIR
    if candidate in priced_with_counts and reference in priced_with_counts:
        p_cand = prices[candidate]["input_usd_per_1m"]
        p_ref = prices[reference]["input_usd_per_1m"]
        for view in VIEWS:
            cand_docs = counts.get((candidate, view), {})
            ref_docs = counts.get((reference, view), {})
            common = sorted(set(cand_docs) & set(ref_docs))
            strata = ["all"] + sorted({str(cand_docs[d]["stratum"]) for d in common})
            for scope in strata:
                doc_ids = [
                    d for d in common
                    if scope == "all" or str(cand_docs[d]["stratum"]) == scope
                ]
                if len(doc_ids) < 2:
                    continue
                pairs = [
                    (
                        int(cand_docs[d]["tokens"]) * p_cand,
                        int(ref_docs[d]["tokens"]) * p_ref,
                        int(cand_docs[d]["words"]),
                    )
                    for d in doc_ids
                ]
                boot = core.paired_bootstrap(
                    pairs, n_boot=n_boot, ci=ci_level,
                    seed=core.seed_int(f"cost-ratio|{view}|{scope}"),
                )
                diffs = [
                    (int(cand_docs[d]["tokens"]) * p_cand - int(ref_docs[d]["tokens"]) * p_ref)
                    / int(cand_docs[d]["words"])
                    for d in doc_ids
                ]
                ratios.append(
                    {
                        "candidate": candidate,
                        "reference": reference,
                        "view": view,
                        "scope": "all" if scope == "all" else "stratum",
                        "stratum": scope,
                        "docs": len(doc_ids),
                        "candidate_price_usd_per_1m": p_cand,
                        "reference_price_usd_per_1m": p_ref,
                        "cost_ratio": boot.get("ratio"),
                        "cost_ratio_ci": boot.get("ratio_ci"),
                        "diff_usd_per_word": boot.get("diff_tokens_per_word"),
                        "test": describe_diffs(diffs),
                    }
                )
        if ratios:
            adjusted = holm([r["test"]["p"] for r in ratios])
            for entry, p_holm in zip(ratios, adjusted):
                entry["test"]["family"] = "cost_ratio_qwen3_vs_o200k_host"
                entry["test"]["p_holm"] = p_holm
                entry["test"]["significant_holm"] = p_holm < 0.05

    return {
        "meta": {
            "created_at": core.now_iso(),
            "counts_cache": cache_path.name,
            "counts_cache_sha256": core.sha256_file(cache_path),
            "views": list(VIEWS),
            "bootstrap": {"n_boot": n_boot, "ci": ci_level, "seed": seed},
            "config_file": Path(cfg.get("_config_path", "config.yaml")).name,
            "price_only_tokenizers": price_only,
            "unpriced_counted_tokenizers": unpriced,
            "notes": [
                "Input tokens only, standard tier snapshot; excludes output tokens, cached-input and batch discounts, and taxes.",
                "Local tokenizer counts exclude provider chat framing/template tokens; no provider-reported billed count was measured.",
                "No cost ratio vs the local aratoken reference is computed (no per-token price). Token inflation vs aratoken is reported in COMPARISON.md and is not a price.",
                "gemini price is snapshotted in config.yaml but no Gemini counts exist (no API key), so gemini has no cost row.",
            ],
        },
        "prices": prices,
        "rows": rows,
        "cost_ratios": ratios,
    }


def row_index(result: dict[str, Any]) -> dict[tuple[str, str, str], dict[str, Any]]:
    return {(r["tokenizer"], r["view"], r["stratum"]): r for r in result["rows"]}


def render_markdown(result: dict[str, Any]) -> str:
    meta = result["meta"]
    prices = result["prices"]
    idx = row_index(result)
    lines: list[str] = []
    add = lines.append
    add("# Priced Input-Cost Audit (Snapshot 2026-12-14)")
    add("")
    add(f"- **Counts:** per-document cache `{meta['counts_cache']}` (SHA-256 `{meta['counts_cache_sha256']}`); views `aratoken_norm` (headline) and `raw` (diagnostic)")
    add(f"- **Bootstrap:** {meta['bootstrap']['n_boot']:,} document resamples, {meta['bootstrap']['ci']:.2f} CI, seed `{meta['bootstrap']['seed']}`")
    add("")
    add("## Price snapshot (USD per 1M input tokens, standard tier)")
    add("")
    add("| Tokenizer | Host / basis | Input USD/1M | As of | Source |")
    add("|---|---|---:|---|---|")
    hosts = {
        "o200k": "GPT-4.1-mini via OpenAI API (o200k_base family host example)",
        "qwen3": "Qwen3-8B via Alibaba Cloud Model Studio, Singapore (international)",
        "gemini": "Gemini 2.5 Flash via Google AI (price only; no counts)",
    }
    for name in ["o200k", "qwen3", "gemini"]:
        info = prices.get(name)
        if not info:
            continue
        add(f"| `{name}` | {hosts.get(name, '-')} | {info['input_usd_per_1m']:.2f} | {info['as_of']} | {info['source']} |")
    add("")
    add("Local tokenizers (`aratoken`, `aratoken_lep`, `arabert`, `camelbert`) have no per-token API price and no cost row; see Limitations.")
    add("")
    add("## Input cost per 1M words (all documents)")
    add("")
    add("| Tokenizer | View | n_docs | Fertility [95% CI] | USD per 1M words [95% CI] |")
    add("|---|---|---:|---:|---:|")
    for name in ["o200k", "qwen3"]:
        for view in VIEWS:
            row = idx.get((name, view, "all"))
            if not row:
                continue
            add(
                f"| `{name}` | {view} | {row['docs']:,} | {fmt(row['fertility'])} {fmt_ci(row['fertility_ci'])} "
                f"| {fmt(row['cost_usd_per_1m_words'], 3)} {fmt_ci(row['cost_usd_per_1m_words_ci'])} |"
            )
    add("")
    add("## Input cost per 1M words by stratum (aratoken_norm view)")
    add("")
    add("| Stratum | `o200k` host (GPT-4.1-mini) | `qwen3` host (Alibaba Qwen3-8B) |")
    add("|---|---:|---:|")
    for stratum in ["msa", "egyptian", "gulf", "diacritized"]:
        cells = []
        for name in ["o200k", "qwen3"]:
            row = idx.get((name, "aratoken_norm", stratum))
            cells.append(
                f"{fmt(row['cost_usd_per_1m_words'], 3)} {fmt_ci(row['cost_usd_per_1m_words_ci'])}" if row else "-"
            )
        add(f"| {stratum} | {cells[0]} | {cells[1]} |")
    add("")
    add("## Cost ratio between priced hosts (qwen3 host / o200k host)")
    add("")
    add("Cost ratio = (qwen3 tokens x $0.18) / (o200k tokens x $0.40) on the same documents. It is a price-weighted ratio, not a token-inflation ratio.")
    add("")
    add("| View | Scope | n_docs | Cost ratio [95% CI] | Median delta USD/word | dz | p (Holm) | Significant |")
    add("|---|---|---:|---:|---:|---:|---:|---|")
    for entry in sorted(result["cost_ratios"], key=lambda r: (r["view"], r["stratum"] != "all", r["stratum"])):
        test = entry["test"]
        add(
            f"| {entry['view']} | {entry['stratum']} | {entry['docs']:,} | {fmt(entry['cost_ratio'])}x {fmt_ci(entry['cost_ratio_ci'])} "
            f"| {fmt_signed(test['median_diff'], 5)} | {fmt_signed(test['dz'], 2)} | {fmt_p(test['p_holm'])} | {'yes' if test['significant_holm'] else 'no'} |"
        )
    add("")
    add("## Limitations")
    add("")
    for note in meta["notes"]:
        add(f"- {note}")
    add("- Prices are a 2026-12-14 snapshot of list prices and will drift; re-fill `pricing:` in `config.yaml` before citing.")
    add("- Only input tokens are priced. Generation-heavy workloads also pay output prices, which differ by host and are out of scope here.")
    add("- `results/COMPARISON.md` predates this price snapshot; its cost table remains `-` because that audit computed no prices.")
    add("")
    return "\n".join(lines).rstrip() + "\n"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Compute priced input-cost rows from cached token counts.")
    parser.add_argument("--config", default="config.yaml")
    parser.add_argument("--cache", default="results/cache/token_counts.jsonl", help="Per-document token-count cache from bench.py tokenize")
    parser.add_argument("--out-dir", default="results")
    parser.add_argument("--n-boot", type=int, default=None, help="Bootstrap resamples (default: config analysis.bootstrap.n_boot)")
    parser.add_argument("--verbose", action="store_true")
    args = parser.parse_args(argv)
    setup_logging(args.verbose)

    cfg = core.load_config(args.config)
    cache_path = Path(args.cache)
    if not cache_path.exists():
        print(f"Counts cache not found: {cache_path}", file=sys.stderr)
        print("Run `python bench.py tokenize` first to build results/cache/token_counts.jsonl.", file=sys.stderr)
        return 2
    counts = load_counts(cache_path)
    result = build_cost(cfg, counts, cache_path=cache_path, n_boot_override=args.n_boot)
    if not result["rows"]:
        print("No priced tokenizers with cached counts; fill pricing: in config.yaml first.", file=sys.stderr)
        return 2

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    core._atomic_write_json(out_dir / "cost.json", result)
    core._atomic_write_text(out_dir / "COST.md", render_markdown(result))
    print(
        f"Cost OK: {len(result['rows'])} priced rows, {len(result['cost_ratios'])} cost-ratio tests "
        f"(price-only: {', '.join(result['meta']['price_only_tokenizers']) or 'none'})"
    )
    print(f"Wrote: {out_dir / 'cost.json'}")
    print(f"Wrote: {out_dir / 'COST.md'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
