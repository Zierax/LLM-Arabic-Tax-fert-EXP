#!/usr/bin/env python3
"""CAMeL lexicon D3 segmentation vs D3-lite on one corpus stratum.

Windows-side counting companion to ``camel_segment.py`` (WSL side, produces
``results/cache/camel_segmented.jsonl``). Modes on the same documents:

- ``raw``: corpus text as delivered.
- ``aratoken_norm``: published AraToken normalization.
- ``d3lite``: rule-based D3-lite segmentation on raw text (``core.py``).
- ``camel``: CAMeL CALIMA lexicon segmentation (most frequent undiacritized
  pattern per word: ``d3seg`` where the database provides it, else a
  ``bw``-derived clitic pattern; see ``camel_segment.py``).

Outputs (default ``results/``):
    camel_segmentation.json  per-document counts, aggregates, paired effects
    CAMEL.md                 English summary tables
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path
from typing import Any

import core
from compare import holm
from segmentation import (
    fmt,
    fmt_ci,
    fmt_p,
    fmt_signed,
    paired_effect,
    segmentation_stats,
    setup_logging,
)

log = logging.getLogger(__name__)

MODES = ("raw", "aratoken_norm", "d3lite", "camel")
DEFAULT_TOKENIZERS = ["o200k", "qwen3", "aratoken", "aratoken_lep", "arabert", "camelbert"]


def load_camel_cache(path: Path) -> dict[str, dict[str, Any]]:
    rows: dict[str, dict[str, Any]] = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            row = json.loads(line)
            rows[str(row["doc_id"])] = row
    return rows


def build_camel_comparison(
    cfg: dict[str, Any],
    docs: list[dict[str, Any]],
    *,
    tokenizers: list[str],
    input_path: Path,
    camel_rows: dict[str, dict[str, Any]],
    camel_cache_path: Path,
    stratum_name: str = "msa",
    db_name: str = "calima-msa-r13",
) -> dict[str, Any]:
    analysis = cfg.get("analysis", {})
    n_boot = int(analysis.get("bootstrap", {}).get("n_boot", 2000))
    ci = float(analysis.get("bootstrap", {}).get("ci", 0.95))
    seed = int(cfg.get("project", {}).get("seed", 20261025))

    adapters, statuses = core.build_adapters(cfg, tokenizers, strict=False)
    if not adapters:
        raise SystemExit("no tokenizers available; inspect statuses in the output")

    texts_by_mode: dict[str, list[str]] = {
        "raw": [doc["text"] for doc in docs],
        "aratoken_norm": [core.normalize_view(doc["text"], "aratoken_norm") for doc in docs],
        "d3lite": [core.segment_text_d3lite(doc["text"]) for doc in docs],
        "camel": [str(camel_rows[doc["doc_id"]]["segmented_text"]) for doc in docs],
    }
    seg_stats = {
        "d3lite": segmentation_stats(texts_by_mode["raw"], texts_by_mode["d3lite"]),
        "camel": segmentation_stats(texts_by_mode["raw"], texts_by_mode["camel"]),
    }
    camel_coverage = {
        "words": sum(int(r["words"]) for r in camel_rows.values()),
        "split_words": sum(int(r["split_words"]) for r in camel_rows.values()),
        "morphemes": sum(int(r["morphemes"]) for r in camel_rows.values()),
        "unanalyzed_words": sum(int(r["unanalyzed_words"]) for r in camel_rows.values()),
        "diacritized_skipped": sum(int(r["diacritized_skipped"]) for r in camel_rows.values()),
    }
    camel_coverage["unanalyzed_rate"] = (
        camel_coverage["unanalyzed_words"] / camel_coverage["words"]
        if camel_coverage["words"]
        else 0.0
    )

    counts: dict[str, dict[str, list[dict[str, Any]]]] = {}
    aggregates: list[dict[str, Any]] = []
    by_tokenizer: dict[str, Any] = {}

    for name, adapter in adapters.items():
        log.info("camel comparison counts with %s", name)
        counts[name] = {}
        spec = cfg["tokenizers"][name]
        context_window = spec.get("context_window")
        context_window = int(context_window) if context_window else None
        for mode in MODES:
            rows: list[dict[str, Any]] = []
            for doc, text in zip(docs, texts_by_mode[mode]):
                counted = adapter.count(text, mode)
                rows.append(
                    {
                        "doc_id": doc["doc_id"],
                        "stratum": doc["stratum"],
                        "tokens": int(counted["tokens"]),
                        "unk": int(counted.get("unk", 0)),
                        "words": core.count_words(text),
                        "chars": len(text),
                        "bytes": len(text.encode("utf-8")),
                    }
                )
            counts[name][mode] = rows
            aggregates.extend(
                core.aggregate_rows(
                    rows,
                    docs,
                    cfg,
                    tokenizer=name,
                    view=mode,
                    class_label=str(spec.get("class", "unknown")),
                    context_window=context_window,
                )
            )

        by_tokenizer[name] = {
            "status": statuses.get(name, {}),
            "camel_vs_raw": paired_effect(
                counts[name]["camel"], counts[name]["raw"], docs,
                n_boot=n_boot, ci=ci, seed=core.seed_int(f"camel|{name}|camel-vs-raw"),
            ),
            "camel_vs_norm": paired_effect(
                counts[name]["camel"], counts[name]["aratoken_norm"], docs,
                n_boot=n_boot, ci=ci, seed=core.seed_int(f"camel|{name}|camel-vs-norm"),
            ),
            "d3lite_vs_raw": paired_effect(
                counts[name]["d3lite"], counts[name]["raw"], docs,
                n_boot=n_boot, ci=ci, seed=core.seed_int(f"camel|{name}|d3lite-vs-raw"),
            ),
        }

    for family_key in ("camel_vs_raw", "camel_vs_norm", "d3lite_vs_raw"):
        names = list(by_tokenizer)
        adjusted = holm([by_tokenizer[n][family_key]["test"]["p"] for n in names])
        for name, p_holm in zip(names, adjusted):
            test = by_tokenizer[name][family_key]["test"]
            test["family"] = family_key
            test["p_holm"] = p_holm
            test["significant_holm"] = p_holm < 0.05

    summary = core.summarize_corpus(docs)
    return {
        "meta": {
            "created_at": core.now_iso(),
            "input": Path(input_path).name,
            "input_sha256": core.sha256_file(input_path),
            "camel_cache": camel_cache_path.name,
            "camel_cache_sha256": core.sha256_file(camel_cache_path),
            "n_docs": len(docs),
            "n_words": summary["total_words"],
            "modes": list(MODES),
            "tokenizers": tokenizers,
            "bootstrap": {"n_boot": n_boot, "ci": ci, "seed": seed},
            "config_file": Path(cfg.get("_config_path", "config.yaml")).name,
            "stratum": stratum_name,
            "camel_db": db_name,
            "camel_method": (
                f"CAMeL Tools CALIMA lexicon ({db_name}): most frequent "
                "undiacritized lexicon boundary pattern per word (d3seg where "
                "available, bw-derived clitic pattern otherwise), no context "
                "disambiguator; see camel_segment.py"
            ),
        },
        "corpus": summary,
        "tokenizers": statuses,
        "segmentation_stats": seg_stats,
        "camel_coverage": camel_coverage,
        "aggregates": aggregates,
        "by_tokenizer": by_tokenizer,
        "counts": counts,
    }


def aggregate_index(result: dict[str, Any]) -> dict[tuple[str, str], dict[str, Any]]:
    index = {}
    for row in result["aggregates"]:
        if row["scope"] == "all":
            index[(row["tokenizer"], row["view"])] = row
    return index


def render_markdown(result: dict[str, Any]) -> str:
    meta = result["meta"]
    agg = aggregate_index(result)
    camel = result["segmentation_stats"]["camel"]
    d3 = result["segmentation_stats"]["d3lite"]
    cov = result["camel_coverage"]
    lines: list[str] = []
    add = lines.append
    stratum_name = str(meta.get("stratum", "msa"))
    db_name = str(meta.get("camel_db", "calima-msa-r13"))
    add(f"# CAMeL Lexicon Segmentation vs D3-lite — {stratum_name} Stratum")
    add("")
    add(f"- **Corpus:** {meta['n_docs']:,} documents / {meta['n_words']:,} words (`n_docs`, `n_words`), {stratum_name} stratum only")
    add(f"- **Input:** `{meta['input']}` (SHA-256 `{meta['input_sha256']}`); CAMeL segmented cache `{meta['camel_cache']}` (SHA-256 `{meta['camel_cache_sha256']}`)")
    add("")
    add(
        f"CAMeL segmentation is the CALIMA lexicon ({db_name}) pattern (most frequent "
        "undiacritized lexicon boundary pattern per word (`d3seg` where "
        "available, `bw`-derived clitic pattern otherwise), no context "
        "disambiguator; `camel_segment.py`, run under WSL). Morphemes are joined "
        "with `+`, so fertility changes include delimiter cost. This is an "
        "intrinsic token-count comparison, not a downstream-quality claim."
    )
    add("")
    add(f"## Segmentation coverage ({stratum_name} stratum)")
    add("")
    add(
        f"- CAMeL lexicon D3: {camel['split_word_rate'] * 100:.1f}% of words split "
        f"({camel['split_words']:,}/{camel['words']:,}), {camel['morphemes_per_word']:.3f} morphemes/word; "
        f"{cov['unanalyzed_words']:,} words unanalyzed ({cov['unanalyzed_rate'] * 100:.1f}%, left unsplit), "
        f"{cov['diacritized_skipped']:,} diacritized words skipped."
    )
    add(
        f"- D3-lite rules: {d3['split_word_rate'] * 100:.1f}% of words split "
        f"({d3['split_words']:,}/{d3['words']:,}), {d3['morphemes_per_word']:.3f} morphemes/word."
    )
    add("")
    add(f"## Fertility by mode ({stratum_name} documents)")
    add("")
    add("| Tokenizer | raw | d3lite | camel | aratoken_norm |")
    add("|---|---:|---:|---:|---:|")
    for name in meta["tokenizers"]:
        if (name, "raw") not in agg:
            continue
        add(
            f"| `{name}` | {fmt(agg[(name, 'raw')]['fertility'])} | {fmt(agg[(name, 'd3lite')]['fertility'])} "
            f"| {fmt(agg[(name, 'camel')]['fertility'])} | {fmt(agg[(name, 'aratoken_norm')]['fertility'])} |"
        )
    add("")
    for title, key in [
        ("CAMeL segmentation effect on raw text (camel vs raw)", "camel_vs_raw"),
        ("CAMeL segmentation effect after normalization (camel vs aratoken_norm)", "camel_vs_norm"),
        (f"D3-lite effect on the same {stratum_name} documents (d3lite vs raw)", "d3lite_vs_raw"),
    ]:
        add(f"## {title}")
        add("")
        add("| Tokenizer | Token ratio [95% CI] | Median delta | dz | p (Holm) | Significant |")
        add("|---|---:|---:|---:|---:|---|")
        rows = []
        for name, entry in result["by_tokenizer"].items():
            effect = entry[key]
            rows.append((effect["ratio"] or 999.0, name, effect))
        for _, name, effect in sorted(rows):
            test = effect["test"]
            add(
                f"| `{name}` | {fmt(effect['ratio'])}x {fmt_ci(effect['ratio_ci'])} | {fmt_signed(test['median_diff'])} "
                f"| {fmt_signed(test['dz'], 2)} | {fmt_p(test['p_holm'])} | {'yes' if test['significant_holm'] else 'no'} |"
            )
        add("")
    add("## Limitations")
    add("")
    add("- Lexicon-level selection only: no context disambiguator (MLE/BERT) was applied, so ambiguous words get the most frequent CALIMA boundary pattern, which can be wrong in context.")
    add(f"- {stratum_name} stratum only ({db_name}); other strata are separate runs with their own CALIMA databases.")
    add("- The `+` delimiter is counted as ordinary text fed to each tokenizer.")
    add("- Arabic BERT baselines are not LLM tokenizers; `o200k` is an English-centric proxy, not Llama 4.")
    add("")
    return "\n".join(lines).rstrip() + "\n"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Compare CAMeL lexicon segmentation with D3-lite on one stratum.")
    parser.add_argument("--config", default="config.yaml")
    parser.add_argument("--input", default=None, help="Corpus JSONL (default: config corpus_path)")
    parser.add_argument("--camel-cache", default="results/cache/camel_segmented.jsonl", help="CAMeL segmented cache from camel_segment.py (WSL)")
    parser.add_argument("--stratum", default="msa")
    parser.add_argument("--db-name", default="calima-msa-r13", help="CALIMA database name used for the cache (recorded in outputs)")
    parser.add_argument("--tokenizers", default=None, help="Comma-separated tokenizer names")
    parser.add_argument("--out-dir", default="results")
    parser.add_argument("--out-stem", default=None, help="Output basename stem (default: camel_segmentation / CAMEL; use e.g. camel_segmentation_gulf for dialect runs)")
    parser.add_argument("--limit", type=int, default=None, help="Only first N docs of the stratum (smoke)")
    parser.add_argument("--verbose", action="store_true")
    args = parser.parse_args(argv)
    setup_logging(args.verbose)

    cfg = core.load_config(args.config)
    input_path = (
        core.resolve_path(cfg, args.input)
        if args.input
        else core.resolve_path(cfg, cfg["project"]["corpus_path"])
    )
    if not input_path.exists():
        print(f"Input not found: {input_path}", file=sys.stderr)
        return 2
    camel_cache_path = Path(args.camel_cache)
    if not camel_cache_path.exists():
        print(f"CAMeL cache not found: {camel_cache_path}", file=sys.stderr)
        print("Run camel_segment.py under WSL first (see docs/METHODOLOGY.md).", file=sys.stderr)
        return 2
    camel_rows = load_camel_cache(camel_cache_path)

    docs = [d for d in core.load_corpus(input_path) if str(d.get("stratum")) == args.stratum]
    missing = [d["doc_id"] for d in docs if d["doc_id"] not in camel_rows]
    if missing:
        print(f"CAMeL cache missing {len(missing)} docs (first: {missing[0]}); regenerate with camel_segment.py", file=sys.stderr)
        return 2
    if args.limit:
        docs = docs[: args.limit]
    tokenizers = (
        [p.strip() for p in args.tokenizers.split(",") if p.strip()]
        if args.tokenizers
        else list(DEFAULT_TOKENIZERS)
    )

    result = build_camel_comparison(
        cfg, docs, tokenizers=tokenizers, input_path=input_path,
        camel_rows=camel_rows, camel_cache_path=camel_cache_path,
        stratum_name=args.stratum, db_name=args.db_name,
    )
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    stem = args.out_stem or "camel_segmentation"
    md_stem = "CAMEL" if args.out_stem is None else stem.replace("camel_segmentation", "CAMEL")
    core._atomic_write_json(out_dir / f"{stem}.json", result)
    core._atomic_write_text(out_dir / f"{md_stem}.md", render_markdown(result))
    print(
        f"CAMeL comparison OK: {result['meta']['n_docs']:,} docs, "
        f"{result['meta']['n_words']:,} words, {len(result['aggregates'])} aggregate rows"
    )
    print(f"Wrote: {out_dir / (stem + '.json')}")
    print(f"Wrote: {out_dir / (md_stem + '.md')}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
