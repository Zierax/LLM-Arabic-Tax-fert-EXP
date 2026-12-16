#!/usr/bin/env python3
"""Tokens-per-morpheme on CAMeL-lexicon silver samples (MSA/dialects).

The reference segmentation here is derived from the CALIMA lexicon segmentations
already computed for the CAMeL arms (``camel_segment.py`` caches). It is a
*silver* reference — lexicon-derived, not human gold — and is labelled as such
everywhere. Human gold remains the NoorGhateh sample in ``gold_sample.py``.

Per stratum, word types are sampled deterministically (seeded, uniform over
types with a valid lexicon segmentation), and each tokenizer is scored on
tokens per silver morpheme for the raw word and the silver-segmented ``+``
form, with a bootstrap CI for the segmentation ratio. D3-lite boundaries are
also scored against the silver reference.

Outputs (default ``results/``):
    silver.json  per-stratum metrics and sampled instances
    SILVER.md    English summary tables (silver labelling in every table note)
"""

from __future__ import annotations

import argparse
import json
import logging
import random
import sys
from collections import Counter
from pathlib import Path
from typing import Any

import core
from gold_sample import ratio_bootstrap_ci, segmentation_quality
from segmentation import fmt, fmt_ci, setup_logging

log = logging.getLogger(__name__)

DEFAULT_TOKENIZERS = ["o200k", "qwen3", "aratoken", "aratoken_lep", "arabert", "camelbert"]
DEFAULT_CACHES = {
    "msa": "results/cache/camel_segmented.jsonl",
    "egyptian": "results/cache/camel_segmented_egyptian.jsonl",
    "gulf": "results/cache/camel_segmented_gulf.jsonl",
}
DB_LABELS = {
    "msa": "calima-msa-r13",
    "egyptian": "calima-egy-r13",
    "gulf": "calima-glf-01",
}


def load_word_map(
    docs: list[dict[str, Any]], cache_path: Path
) -> tuple[dict[str, str], dict[str, Any]]:
    """Align corpus words with segmented cache words (same whitespace order)."""
    rows: dict[str, dict[str, Any]] = {}
    for line in cache_path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            row = json.loads(line)
            rows[str(row["doc_id"])] = row
    word_map: dict[str, str] = {}
    docs_seen = 0
    docs_skipped = 0
    for doc in docs:
        row = rows.get(str(doc["doc_id"]))
        if row is None:
            docs_skipped += 1
            continue
        original_words = str(doc["text"]).split()
        segmented_words = str(row["segmented_text"]).split()
        if len(original_words) != len(segmented_words):
            docs_skipped += 1
            continue
        docs_seen += 1
        for original, segmented in zip(original_words, segmented_words):
            word_map.setdefault(original, segmented)
    stats = {
        "cache_sha256": core.sha256_file(cache_path),
        "docs_seen": docs_seen,
        "docs_skipped": docs_skipped,
        "word_types_mapped": len(word_map),
    }
    return word_map, stats


def build_silver(
    cfg: dict[str, Any],
    docs: list[dict[str, Any]],
    *,
    tokenizers: list[str],
    input_path: Path,
    strata: list[str],
    caches: dict[str, Path],
    n_sample: int,
) -> dict[str, Any]:
    analysis = cfg.get("analysis", {})
    n_boot = int(analysis.get("bootstrap", {}).get("n_boot", 2000))
    ci_level = float(analysis.get("bootstrap", {}).get("ci", 0.95))
    seed = int(cfg.get("project", {}).get("seed", 20261025))

    adapters, statuses = core.build_adapters(cfg, tokenizers, strict=False)
    if not adapters:
        raise SystemExit("no tokenizers available; inspect statuses in the output")

    by_stratum: dict[str, Any] = {}
    for stratum in strata:
        stratum_docs = [d for d in docs if str(d.get("stratum")) == stratum]
        cache_path = caches[stratum]
        if not cache_path.exists():
            raise SystemExit(
                f"CAMeL cache for stratum {stratum!r} not found: {cache_path}; "
                "run camel_segment.py for that stratum/database first"
            )
        word_map, cache_stats = load_word_map(stratum_docs, cache_path)
        counter: Counter[str] = Counter()
        for doc in stratum_docs:
            counter.update(str(doc["text"]).split())
        candidates = sorted(
            word
            for word in counter
            if word in word_map and "".join(word_map[word].split("+")) == word
        )
        rng = random.Random(core.seed_int(f"silver|{stratum}"))
        sampled = rng.sample(candidates, min(n_sample, len(candidates)))
        sampled_sorted = sorted(sampled)
        instances = [
            {
                "word": word,
                "morphemes": [p for p in word_map[word].split("+") if p],
                "corpus_freq": int(counter[word]),
            }
            for word in sampled_sorted
        ]
        total_morphemes = sum(len(i["morphemes"]) for i in instances)

        def silver_text(item: dict[str, Any], mode: str) -> str:
            if mode == "raw":
                return item["word"]
            if mode == "silver":
                return "+".join(item["morphemes"])
            if mode == "d3lite":
                return core.segment_word_d3lite(item["word"])
            raise ValueError(mode)

        per_tokenizer: dict[str, Any] = {}
        for name, adapter in adapters.items():
            log.info("silver counts %s/%s", stratum, name)
            item_counts: list[dict[str, int]] = []
            totals = {mode: {"tokens": 0, "unk": 0} for mode in ("raw", "silver", "d3lite")}
            for item in instances:
                row: dict[str, int] = {}
                for mode in ("raw", "silver", "d3lite"):
                    counted = adapter.count(silver_text(item, mode), mode)
                    row[mode] = int(counted["tokens"])
                    totals[mode]["tokens"] += int(counted["tokens"])
                    totals[mode]["unk"] += int(counted.get("unk", 0))
                item_counts.append(row)
            entry: dict[str, Any] = {
                "status": statuses.get(name, {}),
                "tokens": totals,
                "tokens_per_morpheme_raw": (
                    totals["raw"]["tokens"] / total_morphemes if total_morphemes else None
                ),
                "tokens_per_morpheme_silver": (
                    totals["silver"]["tokens"] / total_morphemes if total_morphemes else None
                ),
                "unk_rate_raw": (
                    totals["raw"]["unk"] / totals["raw"]["tokens"] if totals["raw"]["tokens"] else None
                ),
            }
            for mode in ("silver", "d3lite"):
                entry[f"ratio_{mode}_vs_raw"] = (
                    totals[mode]["tokens"] / totals["raw"]["tokens"]
                    if totals["raw"]["tokens"]
                    else None
                )
                entry[f"ratio_{mode}_vs_raw_ci"] = ratio_bootstrap_ci(
                    [(row[mode], row["raw"]) for row in item_counts],
                    n_boot=n_boot,
                    ci_level=ci_level,
                    seed=core.seed_int(f"silver|{stratum}|{name}|{mode}-vs-raw"),
                )
            per_tokenizer[name] = entry

        d3lite_quality = segmentation_quality(
            [
                (item, core.segment_word_d3lite(item["word"]).split("+"))
                for item in instances
            ]
        )
        by_stratum[stratum] = {
            "db_label": DB_LABELS.get(stratum, "unknown"),
            "cache_file": cache_path.name,
            "cache_stats": cache_stats,
            "n_docs": len(stratum_docs),
            "n_word_types": len(counter),
            "n_candidates": len(candidates),
            "n_sampled": len(instances),
            "n_morphemes": total_morphemes,
            "morphemes_per_word": total_morphemes / len(instances) if instances else None,
            "by_tokenizer": per_tokenizer,
            "d3lite_quality_vs_silver": d3lite_quality,
            "instances": instances,
        }

    return {
        "meta": {
            "created_at": core.now_iso(),
            "input": Path(input_path).name,
            "input_sha256": core.sha256_file(input_path),
            "reference": "silver (CALIMA lexicon segmentation from camel_segment.py caches); NOT human gold",
            "strata": list(strata),
            "n_sample_per_stratum": n_sample,
            "n_boot": n_boot,
            "ci": ci_level,
            "seed": seed,
            "config_file": Path(cfg.get("_config_path", "config.yaml")).name,
        },
        "by_stratum": by_stratum,
        "tokenizers": statuses,
    }


def render_markdown(result: dict[str, Any]) -> str:
    meta = result["meta"]
    lines: list[str] = []
    add = lines.append
    add("# Silver Morpheme Samples — CAMeL Lexicon Reference (Not Human Gold)")
    add("")
    add(
        "Reference segmentation is lexicon-derived from the CALIMA databases used in the CAMeL arms "
        f"(seeded uniform sample of {meta['n_sample_per_stratum']:,} word types per stratum). "
        "These are silver labels, not human gold; human gold is the NoorGhateh sample (`GOLD.md`)."
    )
    add(f"- **Input:** `{meta['input']}` (SHA-256 `{meta['input_sha256']}`)")
    add("")
    for stratum, data in result["by_stratum"].items():
        add(f"## {stratum} (silver reference: {data['db_label']})")
        add("")
        mpw = data["morphemes_per_word"]
        mpw_text = f"{mpw:.2f}/word" if mpw is not None else "-"
        add(
            f"- Sample: {data['n_sampled']:,} word types sampled from {data['n_candidates']:,} candidates "
            f"({data['n_word_types']:,} corpus types, {data['n_docs']:,} docs); "
            f"{data['n_morphemes']:,} silver morphemes ({mpw_text})."
        )
        add("")
        add("| Tokenizer | Tokens per silver morpheme (raw) | Tokens per silver morpheme (silver `+`) | Silver/raw ratio [95% CI] | UNK rate (raw) |")
        add("|---|---:|---:|---:|---:|")
        for name, entry in data["by_tokenizer"].items():
            add(
                f"| `{name}` | {fmt(entry['tokens_per_morpheme_raw'])} | {fmt(entry['tokens_per_morpheme_silver'])} "
                f"| {fmt(entry.get('ratio_silver_vs_raw'))}x {fmt_ci(entry.get('ratio_silver_vs_raw_ci'))} "
                f"| {fmt(entry['unk_rate_raw'], 3)} |"
            )
        add("")
        q = data["d3lite_quality_vs_silver"]
        add(
            f"D3-lite vs silver boundaries: exact match {fmt(q['exact_match_rate'])}, "
            f"boundary P {fmt(q['boundary_precision'])} / R {fmt(q['boundary_recall'])} / F1 {fmt(q['boundary_f1'])} "
            f"({q['n_scored']:,} scored words)."
        )
        add("")
    add("## Limitations")
    add("")
    add("- Silver reference is lexicon-derived (most frequent CALIMA pattern, no context disambiguator, no human adjudication); agreement with it is not agreement with human gold.")
    add("- Uniform sampling over word types (not tokens); frequent function words and rare types enter with equal probability.")
    add("- The `+` delimiter is counted as ordinary text; silver-segmented fertility includes delimiter cost.")
    add("- Arabic BERT baselines are not LLM tokenizers; `o200k` is an English-centric proxy, not Llama 4.")
    add("")
    return "\n".join(lines).rstrip() + "\n"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Tokens-per-morpheme on CAMeL-lexicon silver samples.")
    parser.add_argument("--config", default="config.yaml")
    parser.add_argument("--input", default=None, help="Corpus JSONL (default: config corpus_path)")
    parser.add_argument("--strata", default="msa,egyptian,gulf", help="Comma-separated strata")
    parser.add_argument("--cache-dir", default="results/cache", help="Directory holding camel_segmented caches")
    parser.add_argument("--n-sample", type=int, default=1000, help="Word types sampled per stratum")
    parser.add_argument("--tokenizers", default=None, help="Comma-separated tokenizer names")
    parser.add_argument("--out-dir", default="results")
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
    strata = [s.strip() for s in args.strata.split(",") if s.strip()]
    cache_dir = Path(args.cache_dir)
    caches: dict[str, Path] = {}
    for stratum in strata:
        default_name = DEFAULT_CACHES.get(stratum)
        if default_name is None:
            print(f"Unknown stratum {stratum!r}; known: {sorted(DEFAULT_CACHES)}", file=sys.stderr)
            return 2
        caches[stratum] = cache_dir / Path(default_name).name
    tokenizers = (
        [p.strip() for p in args.tokenizers.split(",") if p.strip()]
        if args.tokenizers
        else list(DEFAULT_TOKENIZERS)
    )
    result = build_silver(
        cfg, docs, tokenizers=tokenizers, input_path=input_path,
        strata=strata, caches=caches, n_sample=int(args.n_sample),
    )
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    core._atomic_write_json(out_dir / "silver.json", result)
    core._atomic_write_text(out_dir / "SILVER.md", render_markdown(result))
    summary = ", ".join(
        f"{s}: {d['n_sampled']:,} types" for s, d in result["by_stratum"].items()
    )
    print(f"Silver OK: {summary}")
    print(f"Wrote: {out_dir / 'silver.json'}")
    print(f"Wrote: {out_dir / 'SILVER.md'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
