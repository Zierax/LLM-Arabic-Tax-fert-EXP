#!/usr/bin/env python3
"""Segment a corpus stratum with Farasa (WSL side, direct jar batch mode).

This script is the Farasa side of ``farasa_compare.py``. It runs the QCRI
Farasa segmenter jar directly (no farasapy wrapper: its binaries host
``farasa-api.qcri.org`` no longer resolves). Setup in WSL:

    curl -L -o ~/farasa_seg.zip https://codeload.github.com/qcri/FarasaSegmenter/zip/refs/heads/master
    python3 -c "import zipfile; zipfile.ZipFile('/home/zierax/farasa_seg.zip').extractall('/home/zierax')"
    # -> ~/FarasaSegmenter-master/{FarasaSrc,FarasaData}  (research use only)

Method: unique words of the stratum (plus optional gold words) are written
one per line to a temp file and segmented in ONE Java invocation
(``farasa.TestCase`` with classpath ``dist/Farasa.jar:lib/*.jar`` and
``FarasaDataDir`` pointing at the data directory, trailing slash required).
Output lines are aligned positionally. Farasa normalizes some letters in
its output (hamza forms, taa marbuta, alef maksura); when the normalized
pieces have the same total length as the surface word, the boundaries are
transferred onto the original surface by length alignment, otherwise the
word is left unsplit and counted as unanalyzed. Diacritized words are
skipped by design (not sent to the jar).

Outputs (under ``results/cache/``, gitignored derived data):
    farasa_segmented_<stratum>.jsonl  one row per document
    farasa_gold.json                  optional word -> segmentation map

Run in WSL from the repository root, e.g.:
    python3 farasa_segment.py --stratum msa
    python3 farasa_segment.py --stratum msa --gold-words results/cache/gold_words.txt
"""

from __future__ import annotations

import argparse
import json
import os
import re
import subprocess
import sys
import tempfile
from pathlib import Path

DIACRITIC_RE = re.compile(
    "[\u064b-\u0652\u0670\u0640\u06d6-\u06dc\u06df-\u06e8\u06ea-\u06ed]"
)


def find_farasa_home(explicit: str | None) -> Path:
    candidates: list[Path] = []
    if explicit:
        candidates.append(Path(explicit).expanduser())
    env_home = os.environ.get("FARASA_HOME")
    if env_home:
        candidates.append(Path(env_home).expanduser())
    candidates.append(Path.home() / "FarasaSegmenter-master")
    for cand in candidates:
        src = cand / "FarasaSrc"
        if (cand / "FarasaData").is_dir() and (src / "dist" / "Farasa.jar").is_file():
            return cand
    searched = ", ".join(str(c) for c in candidates)
    raise SystemExit(
        f"FarasaSegmenter not found (searched: {searched}).\n"
        "Set up per the docstring (codeload zip from qcri/FarasaSegmenter) "
        "or pass --farasa-home / FARASA_HOME."
    )


def run_farasa_batch(words: list[str], farasa_home: Path) -> dict[str, str]:
    """Segment unique words in one Java invocation; returns word -> output line."""
    if not words:
        return {}
    src = farasa_home / "FarasaSrc"
    jars = sorted((src / "lib").glob("*.jar"))
    classpath = ":".join([str(src / "dist" / "Farasa.jar")] + [str(j) for j in jars])
    data_dir = str(farasa_home / "FarasaData") + "/"
    env = dict(os.environ)
    env["FarasaDataDir"] = data_dir
    with tempfile.TemporaryDirectory() as tmp:
        in_path = Path(tmp) / "words.txt"
        out_path = Path(tmp) / "segmented.txt"
        err_path = Path(tmp) / "stderr.txt"
        in_path.write_text("\n".join(words) + "\n", encoding="utf-8")
        with open(in_path, encoding="utf-8") as fin, open(
            out_path, "w", encoding="utf-8"
        ) as fout, open(err_path, "w", encoding="utf-8") as ferr:
            proc = subprocess.run(
                [
                    "java",
                    "-Dfile.encoding=UTF-8",
                    "-cp",
                    classpath,
                    "farasa.TestCase",
                ],
                cwd=str(src),
                env=env,
                stdin=fin,
                stdout=fout,
                stderr=ferr,
                timeout=3600,
            )
        if proc.returncode != 0:
            err_text = err_path.read_text(encoding="utf-8", errors="replace")[:1500]
            raise SystemExit(f"Farasa jar failed (exit {proc.returncode}): {err_text}")
        lines = out_path.read_text(encoding="utf-8").splitlines()
    # Drop any banner lines: the jar prints init messages before results.
    if len(lines) > len(words):
        lines = lines[-len(words) :]
    if len(lines) != len(words):
        raise SystemExit(
            f"Farasa output lines ({len(lines)}) != input words ({len(words)}); "
            "refusing to misalign segments."
        )
    return dict(zip(words, lines))


def segment_word(word: str, batch_map: dict[str, str]) -> tuple[str, str]:
    """Return (segmented_word, status); status in ok/unanalyzed/diacritized.

    Farasa output is orthographically normalized (e.g. ة->ه, إ->ا). If the
    normalized pieces reconstruct the word exactly, use them. Else if their
    total length equals the word length, transfer boundaries onto the
    original surface by slicing the word at cumulative piece lengths.
    """
    if DIACRITIC_RE.search(word):
        return word, "diacritized"
    raw_out = batch_map.get(word, "")
    pieces = "+".join(str(raw_out).split()).split("+")
    pieces = [p for p in pieces if p]
    if not pieces:
        return word, "unanalyzed"
    if "".join(pieces) == word:
        return "+".join(pieces), "ok"
    if sum(len(p) for p in pieces) == len(word):
        sliced: list[str] = []
        pos = 0
        for piece in pieces:
            sliced.append(word[pos : pos + len(piece)])
            pos += len(piece)
        return "+".join(sliced), "ok"
    return word, "unanalyzed"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Segment corpus stratum with Farasa jar (WSL, batch mode).")
    parser.add_argument("--stratum", default="msa", help="Corpus stratum to segment")
    parser.add_argument("--farasa-home", default=None, help="FarasaSegmenter home (default: ~/FarasaSegmenter-master or $FARASA_HOME)")
    parser.add_argument("--input", default=None, help="Corpus JSONL (default: data/corpus.jsonl)")
    parser.add_argument("--out", default=None, help="Output JSONL (default: results/cache/farasa_segmented_<stratum>.jsonl)")
    parser.add_argument("--gold-words", default=None, help="Optional word list (one per line) to segment into results/cache/farasa_gold.json")
    args = parser.parse_args(argv)

    repo = Path(__file__).resolve().parent
    input_path = Path(args.input) if args.input else repo / "data" / "corpus.jsonl"
    out_path = (
        Path(args.out)
        if args.out
        else repo / "results" / "cache" / f"farasa_segmented_{args.stratum}.jsonl"
    )
    if not input_path.exists():
        print(f"Input not found: {input_path}", file=sys.stderr)
        return 2

    docs = [
        json.loads(line)
        for line in input_path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    docs = [d for d in docs if d.get("stratum") == args.stratum]
    if not docs:
        print(f"No documents with stratum {args.stratum!r} in {input_path}", file=sys.stderr)
        return 2

    gold_words: list[str] = []
    if args.gold_words:
        gold_path = Path(args.gold_words)
        if not gold_path.exists():
            print(f"Gold words file not found: {gold_path}", file=sys.stderr)
            return 2
        gold_words = [
            ln.strip()
            for ln in gold_path.read_text(encoding="utf-8").splitlines()
            if ln.strip()
        ]

    farasa_home = find_farasa_home(args.farasa_home)
    unique_words = sorted(
        {word for doc in docs for word in str(doc["text"]).split()}
        | set(gold_words)
    )
    sendable = [w for w in unique_words if not DIACRITIC_RE.search(w)]
    print(f"Farasa batch: {len(sendable):,} unique words ({len(unique_words) - len(sendable):,} diacritized skipped)", flush=True)
    batch_map = run_farasa_batch(sendable, farasa_home)
    cache: dict[str, tuple[str, str]] = {
        w: segment_word(w, batch_map) for w in unique_words
    }

    out_path.parent.mkdir(parents=True, exist_ok=True)
    totals = {"docs": 0, "words": 0, "split_words": 0, "morphemes": 0,
              "unanalyzed_words": 0, "diacritized_skipped": 0}
    with open(out_path, "w", encoding="utf-8", newline="\n") as fh:
        for doc in docs:
            segmented_words = []
            split_words = 0
            morphemes = 0
            unanalyzed = 0
            diacritized = 0
            for word in str(doc["text"]).split():
                segmented, status = cache[word]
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

    print(
        f"Farasa segment OK: {totals['docs']:,} docs, {totals['words']:,} words, "
        f"{totals['split_words']:,} split ({totals['split_words'] / max(totals['words'], 1) * 100:.1f}%), "
        f"{totals['unanalyzed_words']:,} unanalyzed, {totals['diacritized_skipped']:,} diacritized skipped"
    )
    print(f"Wrote: {out_path}")

    if gold_words:
        mapping: dict[str, str] = {}
        ok = 0
        for word in gold_words:
            segmented, status = cache[word]
            mapping[word] = segmented
            if status == "ok":
                ok += 1
        gold_out = repo / "results" / "cache" / "farasa_gold.json"
        gold_out.write_text(
            json.dumps(mapping, ensure_ascii=False, indent=1, sort_keys=True) + "\n",
            encoding="utf-8",
        )
        print(f"Gold words: {len(gold_words):,} words, {ok:,} analyzed ({ok / max(len(gold_words), 1) * 100:.1f}%)")
        print(f"Wrote: {gold_out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
