#!/usr/bin/env python3
"""Intrinsic effect of D3-lite Arabic clitic segmentation.

This is a prototype intrinsic experiment, not a downstream-quality claim.
The same documents and tokenizers are counted under four text conditions:

- ``raw``: corpus text as delivered (whitespace-normalized at build time).
- ``aratoken_norm``: published AraToken normalization applied to all text.
- ``d3lite``: rule-based D3-lite clitic segmentation on raw text
  (diacritized words are left unsplit by design; see ``core.py``).
- ``seg_after_norm``: AraToken normalization first, then D3-lite segmentation.

Segmentation joins morphemes inside a word with ``+`` (ATB/D3-style marker),
so any fertility change includes the cost of that marker as fed to each
tokenizer. No gold-morpheme denominator is used yet; CAMeL/Farasa comparison
and tokens-per-morpheme evaluation are follow-ups.

Outputs (default ``results/``):
    segmentation.json  per-document counts, aggregates and paired statistics
    SEGMENTATION.md    English summary tables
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

log = logging.getLogger(__name__)

MODES = ("raw", "aratoken_norm", "d3lite", "seg_after_norm")


def setup_logging(verbose: bool) -> None:
    logging.basicConfig(
        level=logging.DEBUG if verbose else logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
        datefmt="%H:%M:%S",
    )
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            try:
                stream.reconfigure(encoding="utf-8", errors="replace")
            except Exception:
                pass


def transform_text(text: str, mode: str) -> str:
    if mode == "raw":
        return text
    if mode == "aratoken_norm":
        return core.normalize_view(text, "aratoken_norm")
    if mode == "d3lite":
        return core.segment_text_d3lite(text)
    if mode == "seg_after_norm":
        return core.segment_text_d3lite(core.normalize_view(text, "aratoken_norm"))
    raise ValueError(f"unknown mode: {mode!r}")


def segmentation_stats(texts: list[str], segmented: list[str]) -> dict[str, Any]:
    total_words = 0
    split_words = 0
    morphemes = 0
    for original, transformed in zip(texts, segmented):
        original_words = original.split()
        transformed_words = transformed.split()
        total_words += len(transformed_words)
        for word in transformed_words:
            markers = word.count("+")
            morphemes += 1 + markers
            if markers:
                split_words += 1
        # Word counts must agree: segmentation never adds/removes whitespace.
        assert len(original_words) == len(transformed_words)
    return {
        "words": total_words,
        "split_words": split_words,
        "split_word_rate": split_words / total_words if total_words else 0.0,
        "morphemes": morphemes,
        "morphemes_per_word": morphemes / total_words if total_words else 0.0,
    }


def paired_effect(
    candidate_rows: list[dict[str, Any]],
    reference_rows: list[dict[str, Any]],
    docs: list[dict[str, Any]],
    *,
    n_boot: int,
    ci: float,
    seed: int,
) -> dict[str, Any]:
    pairs = [
        (int(c["tokens"]), int(r["tokens"]), int(doc["n_words"]))
        for c, r, doc in zip(candidate_rows, reference_rows, docs)
    ]
    bootstrap = core.paired_bootstrap(pairs, n_boot=n_boot, ci=ci, seed=seed)
    diffs = [
        (int(c["tokens"]) - int(r["tokens"])) / int(doc["n_words"])
        for c, r, doc in zip(candidate_rows, reference_rows, docs)
    ]
    return {
        **bootstrap,
        "test": describe_diffs(diffs),
    }


def build_segmentation(
    cfg: dict[str, Any],
    docs: list[dict[str, Any]],
    *,
    tokenizers: list[str],
    input_path: Path,
) -> dict[str, Any]:
    analysis = cfg.get("analysis", {})
    n_boot = int(analysis.get("bootstrap", {}).get("n_boot", 2000))
    ci = float(analysis.get("bootstrap", {}).get("ci", 0.95))
    seed = int(cfg.get("project", {}).get("seed", 20261025))

    adapters, statuses = core.build_adapters(cfg, tokenizers, strict=False)
    if not adapters:
        raise SystemExit("no tokenizers available; inspect statuses in the output")

    texts_by_mode: dict[str, list[str]] = {
        mode: [transform_text(doc["text"], mode) for doc in docs] for mode in MODES
    }
    seg_stats = {
        "d3lite": segmentation_stats(
            [doc["text"] for doc in docs], texts_by_mode["d3lite"]
        ),
        "seg_after_norm": segmentation_stats(
            texts_by_mode["aratoken_norm"], texts_by_mode["seg_after_norm"]
        ),
    }

    counts: dict[str, dict[str, list[dict[str, Any]]]] = {}
    aggregates: list[dict[str, Any]] = []
    by_tokenizer: dict[str, Any] = {}

    for name, adapter in adapters.items():
        log.info("segmentation counts with %s", name)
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

        raw_effect = paired_effect(
            counts[name]["d3lite"],
            counts[name]["raw"],
            docs,
            n_boot=n_boot,
            ci=ci,
            seed=core.seed_int(f"segmentation|{name}|d3lite-vs-raw"),
        )
        norm_effect = paired_effect(
            counts[name]["seg_after_norm"],
            counts[name]["aratoken_norm"],
            docs,
            n_boot=n_boot,
            ci=ci,
            seed=core.seed_int(f"segmentation|{name}|seg_after_norm-vs-aratoken_norm"),
        )
        by_tokenizer[name] = {
            "status": statuses.get(name, {}),
            "segmentation_effect_raw": raw_effect,
            "segmentation_effect_normalized": norm_effect,
        }

    for family_key in ("segmentation_effect_raw", "segmentation_effect_normalized"):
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
            "n_docs": len(docs),
            "n_words": summary["total_words"],
            "modes": list(MODES),
            "tokenizers": tokenizers,
            "bootstrap": {"n_boot": n_boot, "ci": ci, "seed": seed},
            "config_file": Path(cfg.get("_config_path", "config.yaml")).name,
            "segmentation": "D3-lite rule-based clitic detachment in core.py; morphemes joined with +",
        },
        "corpus": summary,
        "tokenizers": statuses,
        "segmentation_stats": seg_stats,
        "aggregates": aggregates,
        "by_tokenizer": by_tokenizer,
        "counts": counts,
    }


def fmt(x: Any, digits: int = 3) -> str:
    if x is None:
        return "-"
    return f"{float(x):.{digits}f}"


def fmt_ci(ci: Any) -> str:
    if not ci or ci[0] is None or ci[1] is None:
        return "-"
    return f"[{ci[0]:.3f}, {ci[1]:.3f}]"


def fmt_signed(x: Any, digits: int = 3) -> str:
    if x is None:
        return "-"
    return f"{float(x):+.{digits}f}"


def fmt_p(p: Any) -> str:
    if p is None:
        return "-"
    p = float(p)
    if p < 0.001:
        return f"{p:.2e}"
    return f"{p:.3g}"


def aggregate_index(result: dict[str, Any]) -> dict[tuple[str, str], dict[str, Any]]:
    index = {}
    for row in result["aggregates"]:
        if row["scope"] == "all":
            index[(row["tokenizer"], row["view"])] = row
    return index


def render_markdown(result: dict[str, Any]) -> str:
    meta = result["meta"]
    agg = aggregate_index(result)
    lines: list[str] = []
    add = lines.append
    add("# Morphological Segmentation Effect — D3-lite Prototype")
    add("")
    add(f"- **Corpus:** {meta['n_docs']:,} documents / {meta['n_words']:,} words (`n_docs`, `n_words`)")
    add(f"- **Input:** `{meta['input']}` (SHA-256 `{meta['input_sha256']}`)")
    add(f"- **Segmentation:** rule-based D3-lite clitic detachment (`core.py`), morphemes joined with `+`")
    add("")
    add(
        "This is an intrinsic prototype on the existing Arabic corpus. It is not "
        "a downstream-quality claim and uses no gold-morpheme denominator. "
        "Diacritized words are left unsplit on raw text by design; the "
        "`seg_after_norm` mode segments after AraToken normalization."
    )
    add("")
    seg_raw = result["segmentation_stats"]["d3lite"]
    seg_norm = result["segmentation_stats"]["seg_after_norm"]
    add("## Segmentation coverage")
    add("")
    add(
        f"- Raw D3-lite: {seg_raw['split_word_rate'] * 100:.1f}% of words split "
        f"({seg_raw['split_words']:,}/{seg_raw['words']:,}), "
        f"{seg_raw['morphemes_per_word']:.3f} morphemes/word."
    )
    add(
        f"- After AraToken normalization: {seg_norm['split_word_rate'] * 100:.1f}% of words split "
        f"({seg_norm['split_words']:,}/{seg_norm['words']:,}), "
        f"{seg_norm['morphemes_per_word']:.3f} morphemes/word."
    )
    add("")
    add("## Fertility by mode (all documents)")
    add("")
    add("| Tokenizer | raw | d3lite | aratoken_norm | seg_after_norm |")
    add("|---|---:|---:|---:|---:|")
    for name in result["meta"]["tokenizers"]:
        if (name, "raw") not in agg:
            continue
        add(
            f"| `{name}` | {fmt(agg[(name, 'raw')]['fertility'])} | {fmt(agg[(name, 'd3lite')]['fertility'])} "
            f"| {fmt(agg[(name, 'aratoken_norm')]['fertility'])} | {fmt(agg[(name, 'seg_after_norm')]['fertility'])} |"
        )
    add("")
    for title, key in [
        ("Segmentation effect on raw text (d3lite vs raw)", "segmentation_effect_raw"),
        ("Segmentation effect after normalization (seg_after_norm vs aratoken_norm)", "segmentation_effect_normalized"),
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
    add("- Rule-based D3-lite only: conjunction/preposition/article proclitics and a final pronoun enclitic; verb inflection prefixes stay with the stem, and future `sa-` is not split in this prototype.")
    add("- Errors are expected (for example stem-initial letters can be misread as clitics); CAMeL/Farasa comparison and a gold-morpheme sample are follow-ups.")
    add("- The `+` delimiter is counted as ordinary text fed to each tokenizer, so fertility changes include delimiter cost.")
    add("- Arabic BERT baselines are not LLM tokenizers; `o200k` is an English-centric proxy, not Llama 4.")
    add("")
    return "\n".join(lines).rstrip() + "\n"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Measure D3-lite segmentation effect on token counts.")
    parser.add_argument("--config", default="config.yaml")
    parser.add_argument("--input", default=None, help="Corpus JSONL (default: config corpus_path)")
    parser.add_argument("--tokenizers", default=None, help="Comma-separated tokenizer names")
    parser.add_argument("--out-dir", default="results")
    parser.add_argument("--limit", type=int, default=None, help="Only first N docs (smoke)")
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
    docs = core.load_corpus(input_path)
    if args.limit:
        docs = docs[: args.limit]
    tokenizers = (
        [p.strip() for p in args.tokenizers.split(",") if p.strip()]
        if args.tokenizers
        else ["o200k", "qwen3", "aratoken", "aratoken_lep", "arabert", "camelbert"]
    )

    result = build_segmentation(cfg, docs, tokenizers=tokenizers, input_path=input_path)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    core._atomic_write_json(out_dir / "segmentation.json", result)
    core._atomic_write_text(out_dir / "SEGMENTATION.md", render_markdown(result))
    print(
        f"Segmentation OK: {result['meta']['n_docs']:,} docs, "
        f"{result['meta']['n_words']:,} words, {len(result['aggregates'])} aggregate rows"
    )
    print(f"Wrote: {out_dir / 'segmentation.json'}")
    print(f"Wrote: {out_dir / 'SEGMENTATION.md'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
