#!/usr/bin/env python3
"""Tokens-per-morpheme evaluation on the NoorGhateh gold sample.

Gold source: NoorGhateh public sample (313 items) from Zenodo record
10.5281/zenodo.18138582 (CC BY 4.0), classical jurisprudential Arabic
(Sharayeh al-Islam), human-expert fine-grained segmentation. Download
``NoorGhateh_wordsxml.xml`` from that record to ``data/`` (not committed).

Per tokenizer this reports tokens per gold morpheme on the raw word and on
the gold-segmented form (morphemes joined with ``+``, delimiter cost
included), plus the segmentation token ratio with a word-bootstrap CI.
D3-lite (and CAMeL lexicon segmentation, if ``results/cache/camel_gold.json``
exists) are scored against gold boundaries (exact match, boundary
precision/recall/F1). The gold scheme is fine-grained (inflectional slices
included), so boundary scores are not directly D3-scheme scores.

Outputs (default ``results/``):
    gold.json   per-tokenizer metrics, segmentation quality, instances
    GOLD.md     English summary tables
    results/cache/gold_words.txt  unique gold words (input for camel_segment.py)
"""

from __future__ import annotations

import argparse
import json
import logging
import random
import sys
import xml.etree.ElementTree as ET
from collections import Counter
from pathlib import Path
from typing import Any

import core
from segmentation import fmt, fmt_ci, setup_logging

log = logging.getLogger(__name__)

DEFAULT_TOKENIZERS = ["o200k", "qwen3", "aratoken", "aratoken_lep", "arabert", "camelbert"]
ZENODO_URL = "https://zenodo.org/records/18138582"
ZENODO_FILE_URL = "https://zenodo.org/api/records/18138582/files/NoorGhateh_wordsxml.xml/content"


def load_gold(xml_path: Path) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    root = ET.parse(xml_path).getroot()
    items: list[dict[str, Any]] = []
    affix_counter: Counter[str] = Counter()
    for item in root.findall("item"):
        word = str(item.attrib.get("NoorWords", "")).strip()
        slices = [w for w in item if w.tag == "word"]
        slices.sort(key=lambda w: int(w.attrib.get("Seq", "0") or 0))
        morphemes = [str(w.attrib.get("Slice", "")) for w in slices]
        for w in slices:
            affix_counter[str(w.attrib.get("Affix", ""))] += 1
        items.append(
            {
                "word": word,
                "morphemes": morphemes,
                "affixes": [str(w.attrib.get("Affix", "")) for w in slices],
                "concat_ok": "".join(morphemes) == word,
            }
        )
    stats = {
        "n_items": len(items),
        "n_unique_words": len({i["word"] for i in items}),
        "n_concat_ok": sum(1 for i in items if i["concat_ok"]),
        "n_morphemes": sum(len(i["morphemes"]) for i in items),
        "affix_value_counts": dict(sorted(affix_counter.items(), key=lambda kv: -kv[1])),
        "n_diacritized_words": sum(
            1 for i in items if core.DIACRITIC_RE.search(i["word"])
        ),
    }
    return items, stats


def split_morphemes(segmented: str) -> list[str]:
    return segmented.split("+")


def boundary_positions(morphemes: list[str]) -> set[int]:
    positions = set()
    total = 0
    for morph in morphemes[:-1]:
        total += len(morph)
        positions.add(total)
    return positions


def segmentation_quality(
    instances: list[tuple[dict[str, Any], list[str]]],
) -> dict[str, Any]:
    """instances: (gold item, predicted morphemes). Micro boundary P/R/F1."""
    exact = 0
    scored = 0
    tp = fp = fn = 0
    for gold_item, predicted in instances:
        gold_morphemes = gold_item["morphemes"]
        if "".join(predicted) != gold_item["word"]:
            continue
        scored += 1
        if predicted == gold_morphemes:
            exact += 1
        gold_pos = boundary_positions(gold_morphemes)
        pred_pos = boundary_positions(predicted)
        tp += len(gold_pos & pred_pos)
        fp += len(pred_pos - gold_pos)
        fn += len(gold_pos - pred_pos)
    precision = tp / (tp + fp) if (tp + fp) else None
    recall = tp / (tp + fn) if (tp + fn) else None
    f1 = (
        2 * precision * recall / (precision + recall)
        if precision is not None and recall is not None and (precision + recall)
        else None
    )
    return {
        "n_scored": scored,
        "exact_match_rate": exact / scored if scored else None,
        "boundary_precision": precision,
        "boundary_recall": recall,
        "boundary_f1": f1,
        "boundary_tp": tp,
        "boundary_fp": fp,
        "boundary_fn": fn,
    }


def ratio_bootstrap_ci(
    pairs: list[tuple[int, int]], *, n_boot: int, ci_level: float, seed: int
) -> list[float | None]:
    """Bootstrap CI for sum(numerator)/sum(denominator) over instances."""
    if len(pairs) < 2 or n_boot <= 0:
        return [None, None]
    rng = random.Random(seed)
    n = len(pairs)
    stats: list[float] = []
    for _ in range(n_boot):
        num = 0
        den = 0
        for _ in range(n):
            a, b = pairs[rng.randrange(n)]
            num += a
            den += b
        if den:
            stats.append(num / den)
    if not stats:
        return [None, None]
    alpha = (1.0 - ci_level) / 2.0
    return [
        core.percentile(stats, alpha * 100.0),
        core.percentile(stats, (1.0 - alpha) * 100.0),
    ]


def build_gold(
    cfg: dict[str, Any],
    items: list[dict[str, Any]],
    gold_stats: dict[str, Any],
    *,
    tokenizers: list[str],
    xml_path: Path,
    camel_gold: dict[str, str] | None,
    farasa_gold: dict[str, str] | None = None,
) -> dict[str, Any]:
    analysis = cfg.get("analysis", {})
    n_boot = int(analysis.get("bootstrap", {}).get("n_boot", 2000))
    ci_level = float(analysis.get("bootstrap", {}).get("ci", 0.95))
    seed = int(cfg.get("project", {}).get("seed", 20261025))

    adapters, statuses = core.build_adapters(cfg, tokenizers, strict=False)
    if not adapters:
        raise SystemExit("no tokenizers available; inspect statuses in the output")

    valid_items = [i for i in items if i["concat_ok"] and i["morphemes"]]
    total_morphemes = sum(len(i["morphemes"]) for i in valid_items)

    def segmented_text(item: dict[str, Any], mode: str) -> str:
        if mode == "raw":
            return item["word"]
        if mode == "gold":
            return "+".join(item["morphemes"])
        if mode == "d3lite":
            return core.segment_word_d3lite(item["word"])
        if mode == "camel":
            assert camel_gold is not None
            return camel_gold.get(item["word"], item["word"])
        if mode == "farasa":
            assert farasa_gold is not None
            return farasa_gold.get(item["word"], item["word"])
        raise ValueError(mode)

    modes = (
        ["raw", "gold", "d3lite"]
        + (["camel"] if camel_gold else [])
        + (["farasa"] if farasa_gold else [])
    )
    by_tokenizer: dict[str, Any] = {}
    for name, adapter in adapters.items():
        log.info("gold counts with %s", name)
        per_mode: dict[str, dict[str, int]] = {}
        for mode in modes:
            tokens = 0
            unk = 0
            for item in valid_items:
                counted = adapter.count(segmented_text(item, mode), mode)
                tokens += int(counted["tokens"])
                unk += int(counted.get("unk", 0))
            per_mode[mode] = {"tokens": tokens, "unk": unk}
        entry: dict[str, Any] = {
            "status": statuses.get(name, {}),
            "n_words": len(valid_items),
            "n_morphemes": total_morphemes,
            "morphemes_per_word": total_morphemes / len(valid_items) if valid_items else None,
            "tokens": per_mode,
            "tokens_per_morpheme_raw": per_mode["raw"]["tokens"] / total_morphemes if total_morphemes else None,
            "tokens_per_morpheme_goldseg": per_mode["gold"]["tokens"] / total_morphemes if total_morphemes else None,
            "unk_rate_raw": per_mode["raw"]["unk"] / per_mode["raw"]["tokens"] if per_mode["raw"]["tokens"] else None,
        }
        for mode in ("gold", "d3lite", "camel", "farasa"):
            if mode not in per_mode:
                continue
            pairs = []
            for item in valid_items:
                seg_tokens = int(adapter.count(segmented_text(item, mode), mode)["tokens"])
                raw_tokens = int(adapter.count(item["word"], "raw")["tokens"])
                pairs.append((seg_tokens, raw_tokens))
            entry[f"ratio_{mode}_vs_raw"] = (
                per_mode[mode]["tokens"] / per_mode["raw"]["tokens"]
                if per_mode["raw"]["tokens"]
                else None
            )
            entry[f"ratio_{mode}_vs_raw_ci"] = ratio_bootstrap_ci(
                pairs, n_boot=n_boot, ci_level=ci_level,
                seed=core.seed_int(f"gold|{name}|{mode}-vs-raw"),
            )
        by_tokenizer[name] = entry

    d3lite_instances = [
        (item, split_morphemes(core.segment_word_d3lite(item["word"])))
        for item in valid_items
    ]
    quality: dict[str, Any] = {"d3lite": segmentation_quality(d3lite_instances)}
    if camel_gold:
        camel_instances = [
            (item, split_morphemes(camel_gold.get(item["word"], item["word"])))
            for item in valid_items
        ]
        quality["camel"] = segmentation_quality(camel_instances)
    if farasa_gold:
        farasa_instances = [
            (item, split_morphemes(farasa_gold.get(item["word"], item["word"])))
            for item in valid_items
        ]
        quality["farasa"] = segmentation_quality(farasa_instances)

    instances_out = [
        {
            "word": item["word"],
            "morphemes": item["morphemes"],
            "affixes": item["affixes"],
            "d3lite": core.segment_word_d3lite(item["word"]),
            **({"camel": camel_gold.get(item["word"], item["word"])} if camel_gold else {}),
            **({"farasa": farasa_gold.get(item["word"], item["word"])} if farasa_gold else {}),
        }
        for item in valid_items
    ]

    return {
        "meta": {
            "created_at": core.now_iso(),
            "dataset": "NoorGhateh public sample (Zenodo 10.5281/zenodo.18138582, CC BY 4.0)",
            "dataset_url": ZENODO_URL,
            "input": xml_path.name,
            "input_sha256": core.sha256_file(xml_path),
            "domain": "Classical jurisprudential Arabic (Sharayeh al-Islam), fine-grained human segmentation",
            "n_boot": n_boot,
            "ci": ci_level,
            "seed": seed,
            "config_file": Path(cfg.get("_config_path", "config.yaml")).name,
            "camel_gold_available": camel_gold is not None,
            "farasa_gold_available": farasa_gold is not None,
        },
        "gold_stats": gold_stats,
        "by_tokenizer": by_tokenizer,
        "segmentation_quality": quality,
        "instances": instances_out,
    }


def render_markdown(result: dict[str, Any]) -> str:
    meta = result["meta"]
    stats = result["gold_stats"]
    lines: list[str] = []
    add = lines.append
    add("# Gold Morpheme Sample — NoorGhateh (Tokens per Morpheme)")
    add("")
    scored_entry = next(iter(result["by_tokenizer"].values()), {})
    scored_morphemes = int(scored_entry.get("n_morphemes", 0) or 0)
    scored_words = int(scored_entry.get("n_words", 0) or 0)
    add(
        f"- **Sample:** {stats['n_items']:,} items / {stats['n_unique_words']:,} unique words "
        f"({stats['n_concat_ok']:,} scored: morphemes reconstruct the surface word; the rest are excluded from scoring), "
        f"{scored_morphemes:,} gold morphemes in the scored subset, "
        f"{scored_morphemes / max(scored_words, 1):.2f} morphemes/word"
    )
    add(f"- **Source:** NoorGhateh public sample, Zenodo record 10.5281/zenodo.18138582 (CC BY 4.0), file `{meta['input']}` SHA-256 `{meta['input_sha256']}`")
    add("- **Domain:** Classical jurisprudential Arabic (Sharayeh al-Islam); fine-grained human segmentation including inflectional slices.")
    add("")
    add("## Tokens per gold morpheme")
    add("")
    add("| Tokenizer | Tokens/word (raw) | Tokens per gold morpheme (raw word) | Tokens per gold morpheme (gold-segmented `+`) | Gold-seg/raw ratio [95% CI] | UNK rate (raw) |")
    add("|---|---:|---:|---:|---:|---:|")
    for name, entry in result["by_tokenizer"].items():
        add(
            f"| `{name}` | {fmt(entry['tokens']['raw']['tokens'] / max(entry['n_words'], 1))} "
            f"| {fmt(entry['tokens_per_morpheme_raw'])} | {fmt(entry['tokens_per_morpheme_goldseg'])} "
            f"| {fmt(entry.get('ratio_gold_vs_raw'))}x {fmt_ci(entry.get('ratio_gold_vs_raw_ci'))} "
            f"| {fmt(entry['unk_rate_raw'], 3)} |"
        )
    add("")
    add("## Segmentation quality against gold boundaries")
    add("")
    add("| Segmenter | Scored words | Exact match | Boundary P | Boundary R | Boundary F1 |")
    add("|---|---:|---:|---:|---:|---:|")
    for name, q in result["segmentation_quality"].items():
        add(
            f"| {name} | {q['n_scored']:,} | {fmt(q['exact_match_rate'])} | {fmt(q['boundary_precision'])} "
            f"| {fmt(q['boundary_recall'])} | {fmt(q['boundary_f1'])} |"
        )
    add("")
    add("## Limitations")
    add("")
    add("- Small public sample (313 items) from a classical jurisprudential domain; not representative of MSA news or dialect text.")
    add("- Gold scheme is fine-grained (stem + inflectional slices), unlike D3 clitic-only segmentation; boundary scores therefore cross schemes and should be read as upper-bound difficulty for D3-style segmenters.")
    add("- The `+` delimiter is counted as ordinary text; gold-segmented fertility includes delimiter cost.")
    add("- Arabic BERT baselines are not LLM tokenizers; `o200k` is an English-centric proxy, not Llama 4.")
    add("")
    return "\n".join(lines).rstrip() + "\n"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Tokens-per-morpheme evaluation on the NoorGhateh gold sample.")
    parser.add_argument("--config", default="config.yaml")
    parser.add_argument("--xml", default="data/NoorGhateh_wordsxml.xml", help="NoorGhateh XML (Zenodo 10.5281/zenodo.18138582)")
    parser.add_argument("--camel-gold", default="results/cache/camel_gold.json", help="Optional CAMeL word->segmentation map (camel_segment.py --gold-words)")
    parser.add_argument("--farasa-gold", default="results/cache/farasa_gold.json", help="Optional Farasa word->segmentation map (farasa_segment.py --gold-words)")
    parser.add_argument("--words-out", default="results/cache/gold_words.txt", help="Write unique gold words here (CAMeL step input)")
    parser.add_argument("--tokenizers", default=None, help="Comma-separated tokenizer names")
    parser.add_argument("--limit", type=int, default=None, help="Only first N items (smoke)")
    parser.add_argument("--out-dir", default="results")
    parser.add_argument("--verbose", action="store_true")
    args = parser.parse_args(argv)
    setup_logging(args.verbose)

    xml_path = Path(args.xml)
    if not xml_path.exists():
        print(f"Gold XML not found: {xml_path}", file=sys.stderr)
        print(f"Download NoorGhateh_wordsxml.xml from {ZENODO_FILE_URL}", file=sys.stderr)
        print(f"and place it at {xml_path} (dataset: {ZENODO_URL}, CC BY 4.0).", file=sys.stderr)
        return 2

    items, gold_stats = load_gold(xml_path)
    if args.limit:
        items = items[: args.limit]

    words_out = Path(args.words_out)
    words_out.parent.mkdir(parents=True, exist_ok=True)
    unique_words = list(dict.fromkeys(i["word"] for i in items if i["word"]))
    words_out.write_text("\n".join(unique_words) + "\n", encoding="utf-8")
    print(f"Wrote gold word list: {words_out} ({len(unique_words):,} unique words)")

    camel_gold: dict[str, str] | None = None
    camel_path = Path(args.camel_gold)
    if camel_path.exists():
        camel_gold = json.loads(camel_path.read_text(encoding="utf-8"))
        print(f"Using CAMeL gold-word segmentation: {camel_path} ({len(camel_gold):,} words)")
    else:
        print(f"No CAMeL gold map at {camel_path}; camel mode skipped (run camel_segment.py --gold-words first).")

    farasa_gold: dict[str, str] | None = None
    farasa_path = Path(args.farasa_gold)
    if farasa_path.exists():
        farasa_gold = json.loads(farasa_path.read_text(encoding="utf-8"))
        print(f"Using Farasa gold-word segmentation: {farasa_path} ({len(farasa_gold):,} words)")
    else:
        print(f"No Farasa gold map at {farasa_path}; farasa mode skipped (run farasa_segment.py --gold-words first).")

    cfg = core.load_config(args.config)
    tokenizers = (
        [p.strip() for p in args.tokenizers.split(",") if p.strip()]
        if args.tokenizers
        else list(DEFAULT_TOKENIZERS)
    )
    result = build_gold(
        cfg, items, gold_stats, tokenizers=tokenizers, xml_path=xml_path,
        camel_gold=camel_gold, farasa_gold=farasa_gold,
    )
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    core._atomic_write_json(out_dir / "gold.json", result)
    core._atomic_write_text(out_dir / "GOLD.md", render_markdown(result))
    print(
        f"Gold OK: {result['gold_stats']['n_items']:,} items, "
        f"{result['gold_stats']['n_morphemes']:,} morphemes, {len(result['by_tokenizer'])} tokenizers"
    )
    print(f"Wrote: {out_dir / 'gold.json'}")
    print(f"Wrote: {out_dir / 'GOLD.md'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
