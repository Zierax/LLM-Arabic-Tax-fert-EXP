#!/usr/bin/env python3
"""Segment the MSA stratum with the CAMeL Tools CALIMA lexicon (WSL side).

This script is the CAMeL side of ``camel_compare.py``. It must run where
``camel_tools`` and the ``calima-msa-r13`` morphology database are installed
(here: WSL, ``pip install camel-tools`` then
``camel_data -i morphology-db-msa-r13``). It uses only the standard library
plus ``camel_tools`` so it also runs in a minimal WSL Python.

Method (deterministic, documented in docs/METHODOLOGY.md §6.4): for each
word, ``Analyzer.analyze`` returns all CALIMA lexicon analyses. Analyses
carrying a diacritized D3 segmentation (``d3seg``, e.g. calima-msa-r13) are
used directly: strip diacritics, drop empty pieces. Older databases
(calima-glf-01) have no ``d3seg`` field; for them a D3-style pattern is
derived from the undiacritized ``bw`` analysis string by splitting only at
clitic pieces (conjunction/preposition proclitics, definite article,
future particle, pronoun enclitics, by POS tag) and merging inflectional
pieces with the stem; ``(null)`` pieces are dropped. Only patterns whose
morphemes reconstruct the surface word exactly are kept; the most frequent
pattern wins (ties broken by first occurrence). There is no context
disambiguator, so this is a lexicon-level D3 segmentation, not the full
CAMeL disambiguated pipeline. Words with no valid pattern stay unsplit.

Outputs (under ``results/cache/``, gitignored derived data):
    camel_segmented.jsonl  one row per MSA document
    camel_gold.json        optional word -> segmentation map (--gold-words)

Run in WSL from the repository root, e.g.:
    python3 camel_segment.py
    python3 camel_segment.py --gold-words results/cache/gold_words.txt
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from collections import Counter
from pathlib import Path

DIACRITIC_RE = re.compile(
    "[\u064b-\u0652\u0670\u0640\u06d6-\u06dc\u06df-\u06e8\u06ea-\u06ed]"
)


def strip_diacritics(text: str) -> str:
    return DIACRITIC_RE.sub("", text)


_CLITIC_TAG_PREFIXES = (
    "CONJ",
    "SUB_CONJ",
    "PREP",
    "DET",
    "FUT_PART",
    "POSS_PRON",
    "OBJ_PRON",
)


def _pattern_from_bw(bw: str, word: str) -> str | None:
    """Derive a D3-style pattern from an undiacritized ``bw`` string.

    ``bw`` pieces look like ``surface/TAG`` joined by ``+`` (older CALIMA
    databases without ``d3seg``). Split only at clitic pieces; merge all
    other pieces (stem + inflection) into single chunks. ``(null)`` pieces
    and empty surfaces are dropped. Returns None unless the pieces
    reconstruct ``word`` exactly.
    """
    segments: list[str] = []
    current = ""
    for piece in bw.split("+"):
        surface, sep, tag = piece.partition("/")
        surface = strip_diacritics(surface.strip())
        if not surface or surface == "(null)":
            continue
        tag = tag.strip() if sep else ""
        is_clitic = tag.startswith(_CLITIC_TAG_PREFIXES) or tag == "PART"
        if is_clitic:
            if current:
                segments.append(current)
                current = ""
            segments.append(surface)
        else:
            current += surface
    if current:
        segments.append(current)
    if not segments or "".join(segments) != word:
        return None
    return "+".join(segments)


def undiacritized_d3_pattern(analysis: dict, word: str) -> str | None:
    """Return the undiacritized D3 pattern for one analysis, or None."""
    d3seg = analysis.get("d3seg")
    if d3seg:
        pieces = [strip_diacritics(p) for p in re.split(r"\+_?", d3seg)]
        pieces = [p for p in pieces if p]
        if pieces and "".join(pieces) == word:
            return "+".join(pieces)
        return None
    bw = analysis.get("bw")
    if bw:
        return _pattern_from_bw(str(bw), word)
    return None


def segment_word(word: str, analyzer, cache: dict[str, tuple[str, str]]) -> tuple[str, str]:
    """Return (segmented_word, status); status in ok/unanalyzed/diacritized."""
    if word in cache:
        return cache[word]
    if DIACRITIC_RE.search(word):
        result = (word, "diacritized")
    else:
        patterns: list[str] = []
        for analysis in analyzer.analyze(word):
            pattern = undiacritized_d3_pattern(analysis, word)
            if pattern is not None:
                patterns.append(pattern)
        if patterns:
            counts = Counter(patterns)
            best_count = max(counts.values())
            chosen = next(p for p in patterns if counts[p] == best_count)
            result = (chosen, "ok")
        else:
            result = (word, "unanalyzed")
    cache[word] = result
    return result


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Segment corpus MSA stratum with CAMeL CALIMA lexicon (WSL)."
    )
    parser.add_argument("--db", default="calima-msa-r13", help="CAMeL morphology database")
    parser.add_argument("--stratum", default="msa", help="Corpus stratum to segment")
    parser.add_argument("--input", default=None, help="Corpus JSONL (default: data/corpus.jsonl)")
    parser.add_argument("--out", default=None, help="Output JSONL (default: results/cache/camel_segmented.jsonl)")
    parser.add_argument("--gold-words", default=None, help="Optional word list (one per line) to segment into results/cache/camel_gold.json")
    args = parser.parse_args(argv)

    repo = Path(__file__).resolve().parent
    input_path = Path(args.input) if args.input else repo / "data" / "corpus.jsonl"
    out_path = Path(args.out) if args.out else repo / "results" / "cache" / "camel_segmented.jsonl"
    if not input_path.exists():
        print(f"Input not found: {input_path}", file=sys.stderr)
        return 2

    try:
        from camel_tools.morphology.analyzer import Analyzer
        from camel_tools.morphology.database import MorphologyDB
    except ImportError as exc:
        print(f"camel_tools unavailable in this Python: {exc}", file=sys.stderr)
        print("Run this script in WSL where camel-tools is installed.", file=sys.stderr)
        return 2

    db = MorphologyDB.builtin_db(args.db)
    analyzer = Analyzer(db)
    cache: dict[str, tuple[str, str]] = {}

    docs = [
        json.loads(line)
        for line in input_path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    docs = [d for d in docs if d.get("stratum") == args.stratum]
    if not docs:
        print(f"No documents with stratum {args.stratum!r} in {input_path}", file=sys.stderr)
        return 2

    out_path.parent.mkdir(parents=True, exist_ok=True)
    totals = {"docs": 0, "words": 0, "split_words": 0, "morphemes": 0,
              "unanalyzed_words": 0, "diacritized_skipped": 0}
    with open(out_path, "w", encoding="utf-8", newline="\n") as fh:
        for index, doc in enumerate(docs, start=1):
            segmented_words = []
            split_words = 0
            morphemes = 0
            unanalyzed = 0
            diacritized = 0
            for word in doc["text"].split():
                segmented, status = segment_word(word, analyzer, cache)
                segmented_words.append(segmented)
                markers = segmented.count("+")
                morphemes += 1 + markers
                if markers:
                    split_words += 1
                if status == "unanalyzed":
                    unanalyzed += 1
                elif status == "diacritized":
                    diacritized += 1
            row = {
                "doc_id": doc["doc_id"],
                "stratum": doc["stratum"],
                "segmented_text": " ".join(segmented_words),
                "words": len(segmented_words),
                "split_words": split_words,
                "morphemes": morphemes,
                "unanalyzed_words": unanalyzed,
                "diacritized_skipped": diacritized,
            }
            fh.write(json.dumps(row, ensure_ascii=False) + "\n")
            totals["docs"] += 1
            totals["words"] += row["words"]
            totals["split_words"] += split_words
            totals["morphemes"] += morphemes
            totals["unanalyzed_words"] += unanalyzed
            totals["diacritized_skipped"] += diacritized
            if index % 50 == 0:
                print(f"  {index}/{len(docs)} docs, {len(cache):,} unique words cached", flush=True)

    print(
        f"CAMeL segment OK: {totals['docs']:,} docs, {totals['words']:,} words, "
        f"{totals['split_words']:,} split ({totals['split_words'] / max(totals['words'], 1) * 100:.1f}%), "
        f"{totals['unanalyzed_words']:,} unanalyzed, {totals['diacritized_skipped']:,} diacritized skipped"
    )
    print(f"Wrote: {out_path}")

    if args.gold_words:
        gold_path = Path(args.gold_words)
        if not gold_path.exists():
            print(f"Gold words file not found: {gold_path}", file=sys.stderr)
            return 2
        words = [ln.strip() for ln in gold_path.read_text(encoding="utf-8").splitlines() if ln.strip()]
        mapping: dict[str, str] = {}
        ok = 0
        for word in words:
            segmented, status = segment_word(word, analyzer, cache)
            mapping[word] = segmented
            if status == "ok":
                ok += 1
        gold_out = repo / "results" / "cache" / "camel_gold.json"
        gold_out.write_text(
            json.dumps(mapping, ensure_ascii=False, indent=1, sort_keys=True) + "\n",
            encoding="utf-8",
        )
        print(f"Gold words: {len(words):,} words, {ok:,} analyzed ({ok / max(len(words), 1) * 100:.1f}%)")
        print(f"Wrote: {gold_out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
