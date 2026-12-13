#!/usr/bin/env python3
"""Cross-language token premium on FLORES-200 (English vs Arabic).

This complements the Arabic-only fertility benchmark in ``core.py``. The
premium is computed on content-matched sentence pairs: for the same FLORES
sentence, Arabic tokens divided by English tokens under the same tokenizer.
It is not a comparison of fertility on unrelated corpora.

Primary mode is as-delivered text (English raw vs Arabic raw; each tokenizer
uses its internal normalizer). The Arabic-normalized mode is diagnostic only:
the AraToken pipeline is applied to Arabic text, while English text remains
raw. Byte premium is reported as a tokenizer-independent denominator.

Outputs (default ``results/``):
    premium.json  machine-readable per-sentence counts and paired statistics
    PREMIUM.md    English summary tables
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
from collections import Counter
from pathlib import Path
from typing import Any

import core
from compare import describe_diffs, holm

log = logging.getLogger(__name__)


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


def read_aligned_sentences(
    flores_root: Path, split: str, english_code: str, arabic_code: str
) -> dict[str, Any]:
    en_path = flores_root / split / f"{english_code}.{split}"
    ar_path = flores_root / split / f"{arabic_code}.{split}"
    if not en_path.exists() or not ar_path.exists():
        raise SystemExit(
            f"FLORES files not found under {flores_root}: "
            f"{en_path.name}, {ar_path.name}. "
            "Pass --flores-root pointing at the extracted flores200_dataset directory."
        )

    def load(path: Path) -> list[str]:
        lines = path.read_text(encoding="utf-8").splitlines()
        return [core.normalize_whitespace(line) for line in lines]

    english = load(en_path)
    arabic = load(ar_path)
    if len(english) != len(arabic):
        raise SystemExit(
            f"alignment length mismatch: English {len(english)} vs Arabic {len(arabic)}"
        )
    pairs = [
        (en, ar)
        for en, ar in zip(english, arabic)
        if en.strip() and ar.strip()
    ]
    if len(pairs) != len(english):
        raise SystemExit("empty sentence(s) found in aligned FLORES files")

    metadata_rows: list[dict[str, str]] = []
    metadata_path = flores_root / f"metadata_{split}.tsv"
    if metadata_path.exists():
        lines = metadata_path.read_text(encoding="utf-8").splitlines()
        if lines:
            header = lines[0].split("\t")
            for line in lines[1:]:
                values = line.split("\t")
                metadata_rows.append(
                    {header[i]: values[i] if i < len(values) else "" for i in range(len(header))}
                )
        if len(metadata_rows) != len(pairs):
            raise SystemExit(
                f"metadata alignment mismatch: {len(metadata_rows)} rows vs {len(pairs)} sentences"
            )

    return {
        "english_path": en_path,
        "arabic_path": ar_path,
        "metadata_path": metadata_path if metadata_path.exists() else None,
        "english": [en for en, _ in pairs],
        "arabic": [ar for _, ar in pairs],
        "metadata": metadata_rows,
    }


def count_sentence(adapter: core.BaseAdapter, text: str, view: str) -> dict[str, int]:
    result = adapter.count(text, view)
    return {"tokens": int(result["tokens"]), "unk": int(result.get("unk", 0))}


def paired_stats(
    pairs: list[tuple[int, int, int]], *, n_boot: int, ci: float, seed: int
) -> dict[str, Any]:
    """Premium ratio CI plus Wilcoxon/Holm-ready paired diffs.

    ``pairs`` are (arabic_tokens, english_tokens, english_words). The ratio is
    sum(arabic)/sum(english); diffs are (arabic-english)/english_words.
    """

    bootstrap = core.paired_bootstrap(pairs, n_boot=n_boot, ci=ci, seed=seed)
    diffs = [(ar - en) / words if words else 0.0 for ar, en, words in pairs]
    total_ar = sum(ar for ar, _, _ in pairs)
    total_en = sum(en for _, en, _ in pairs)
    return {
        "n_pairs": len(pairs),
        "tokens_arabic": total_ar,
        "tokens_english": total_en,
        "ratio_ar_over_en": total_ar / total_en if total_en else None,
        "ratio_ci": bootstrap.get("ratio_ci"),
        "diff_tokens_per_english_word": bootstrap.get("diff_tokens_per_word"),
        "diff_ci": bootstrap.get("diff_ci"),
        "test": describe_diffs(diffs),
    }


def fertility_stats(
    token_word_pairs: list[tuple[int, int]], *, n_boot: int, ci: float, seed: int
) -> dict[str, Any]:
    tokens = sum(t for t, _ in token_word_pairs)
    words = sum(w for _, w in token_word_pairs)
    return {
        "tokens": tokens,
        "words": words,
        "fertility": tokens / words if words else None,
        "fertility_ci": core.bootstrap_micro_ci(
            token_word_pairs, n_boot=n_boot, ci=ci, seed=seed
        ),
    }


def build_premium(
    cfg: dict[str, Any],
    data: dict[str, Any],
    *,
    tokenizers: list[str],
    n_boot: int,
    ci: float,
) -> dict[str, Any]:
    english: list[str] = data["english"]
    arabic: list[str] = data["arabic"]
    arabic_norm = [core.normalize_view(text, "aratoken_norm") for text in arabic]

    adapters, statuses = core.build_adapters(cfg, tokenizers, strict=False)
    if not adapters:
        raise SystemExit("no tokenizers available; inspect statuses in the output")

    en_words = [core.count_words(t) for t in english]
    ar_words = [core.count_words(t) for t in arabic]
    ar_norm_words = [core.count_words(t) for t in arabic_norm]
    en_bytes = [len(t.encode("utf-8")) for t in english]
    ar_bytes = [len(t.encode("utf-8")) for t in arabic]
    ar_norm_bytes = [len(t.encode("utf-8")) for t in arabic_norm]

    by_tokenizer: dict[str, Any] = {}
    sentence_rows: dict[str, list[dict[str, int]]] = {}

    for name, adapter in adapters.items():
        log.info("counting premium sentences with %s", name)
        rows: list[dict[str, int]] = []
        for idx, (en_text, ar_text, ar_norm_text) in enumerate(
            zip(english, arabic, arabic_norm)
        ):
            en = count_sentence(adapter, en_text, "raw")
            ar = count_sentence(adapter, ar_text, "raw")
            arn = count_sentence(adapter, ar_norm_text, "aratoken_norm")
            rows.append(
                {
                    "sentence_id": idx,
                    "en_tokens": en["tokens"],
                    "ar_raw_tokens": ar["tokens"],
                    "ar_norm_tokens": arn["tokens"],
                    "en_unk": en["unk"],
                    "ar_raw_unk": ar["unk"],
                    "ar_norm_unk": arn["unk"],
                    "en_words": en_words[idx],
                    "ar_raw_words": ar_words[idx],
                    "ar_norm_words": ar_norm_words[idx],
                    "en_bytes": en_bytes[idx],
                    "ar_raw_bytes": ar_bytes[idx],
                    "ar_norm_bytes": ar_norm_bytes[idx],
                }
            )
        sentence_rows[name] = rows

        raw_pairs = [
            (r["ar_raw_tokens"], r["en_tokens"], r["en_words"]) for r in rows
        ]
        norm_pairs = [
            (r["ar_norm_tokens"], r["en_tokens"], r["en_words"]) for r in rows
        ]
        raw_stats = paired_stats(
            raw_pairs,
            n_boot=n_boot,
            ci=ci,
            seed=core.seed_int(f"premium|{name}|raw"),
        )
        norm_stats = paired_stats(
            norm_pairs,
            n_boot=n_boot,
            ci=ci,
            seed=core.seed_int(f"premium|{name}|aratoken_norm"),
        )
        en_unk = sum(r["en_unk"] for r in rows)
        ar_raw_unk = sum(r["ar_raw_unk"] for r in rows)
        ar_norm_unk = sum(r["ar_norm_unk"] for r in rows)
        by_tokenizer[name] = {
            "status": statuses.get(name, {}),
            "english": fertility_stats(
                [(r["en_tokens"], r["en_words"]) for r in rows],
                n_boot=n_boot,
                ci=ci,
                seed=core.seed_int(f"premium-fertility|{name}|en"),
            )
            | {
                "unk": en_unk,
                "unk_rate": en_unk / sum(r["en_tokens"] for r in rows)
                if rows
                else None,
            },
            "arabic_raw": fertility_stats(
                [(r["ar_raw_tokens"], r["ar_raw_words"]) for r in rows],
                n_boot=n_boot,
                ci=ci,
                seed=core.seed_int(f"premium-fertility|{name}|ar-raw"),
            )
            | {
                "unk": ar_raw_unk,
                "unk_rate": ar_raw_unk / sum(r["ar_raw_tokens"] for r in rows)
                if rows
                else None,
            },
            "arabic_norm": fertility_stats(
                [(r["ar_norm_tokens"], r["ar_norm_words"]) for r in rows],
                n_boot=n_boot,
                ci=ci,
                seed=core.seed_int(f"premium-fertility|{name}|ar-norm"),
            )
            | {
                "unk": ar_norm_unk,
                "unk_rate": ar_norm_unk / sum(r["ar_norm_tokens"] for r in rows)
                if rows
                else None,
            },
            "premium_raw": raw_stats,
            "premium_arabic_normalized": norm_stats,
        }

    for mode_key in ("premium_raw", "premium_arabic_normalized"):
        names = list(by_tokenizer)
        adjusted = holm([by_tokenizer[n][mode_key]["test"]["p"] for n in names])
        for name, p_holm in zip(names, adjusted):
            test = by_tokenizer[name][mode_key]["test"]
            test["family"] = mode_key
            test["p_holm"] = p_holm
            test["significant_holm"] = p_holm < 0.05

    byte_pairs_raw = list(zip(ar_bytes, en_bytes, en_words))
    byte_pairs_norm = list(zip(ar_norm_bytes, en_bytes, en_words))
    byte_stats = {
        "raw": paired_stats(
            byte_pairs_raw,
            n_boot=n_boot,
            ci=ci,
            seed=core.seed_int("premium|bytes|raw"),
        ),
        "arabic_normalized": paired_stats(
            byte_pairs_norm,
            n_boot=n_boot,
            ci=ci,
            seed=core.seed_int("premium|bytes|aratoken_norm"),
        ),
    }
    for mode in byte_stats.values():
        test = mode["test"]
        test["family"] = "byte_premium"
        test["p_holm"] = test["p"]
        test["significant_holm"] = test["p"] < 0.05

    domains = Counter(
        row.get("domain", "") for row in data.get("metadata", []) if row.get("domain")
    )
    return {
        "meta": {
            "created_at": core.now_iso(),
            "split": data["split"],
            "n_pairs": len(english),
            "english_file": Path(data["english_path"]).name,
            "arabic_file": Path(data["arabic_path"]).name,
            "english_sha256": core.sha256_file(data["english_path"]),
            "arabic_sha256": core.sha256_file(data["arabic_path"]),
            "metadata_file": Path(data["metadata_path"]).name
            if data.get("metadata_path")
            else None,
            "domains": dict(sorted(domains.items())),
            "tokenizers": tokenizers,
            "bootstrap": {"n_boot": n_boot, "ci": ci, "seed": cfg["project"].get("seed")},
            "config_file": Path(cfg.get("_config_path", "config.yaml")).name,
        },
        "tokenizers": statuses,
        "by_tokenizer": by_tokenizer,
        "byte_premium": byte_stats,
        "sentences": sentence_rows,
    }


def fmt(x: Any, digits: int = 3) -> str:
    if x is None:
        return "-"
    return f"{float(x):.{digits}f}"


def fmt_ci(ci: Any) -> str:
    if not ci or ci[0] is None or ci[1] is None:
        return "-"
    return f"[{ci[0]:.3f}, {ci[1]:.3f}]"


def fmt_p(p: Any) -> str:
    if p is None:
        return "-"
    p = float(p)
    if p < 0.001:
        return f"{p:.2e}"
    return f"{p:.3g}"


def render_markdown(result: dict[str, Any]) -> str:
    meta = result["meta"]
    lines: list[str] = []
    add = lines.append
    add("# Cross-Language Token Premium — FLORES-200 English/Arabic")
    add("")
    add(f"- **Split:** `{meta['split']}`; **paired sentences (n):** {meta['n_pairs']:,}")
    add(f"- **English file:** `{meta['english_file']}`; **Arabic file:** `{meta['arabic_file']}`")
    add(f"- **Bootstrap:** {meta['bootstrap']['n_boot']:,} sentence-level replicates, 95% CI")
    add("")
    add(
        "Premium is Arabic tokens divided by English tokens for the same FLORES "
        "sentence under the same tokenizer. The primary mode is as-delivered "
        "(`raw` on both sides). Arabic-normalized values are diagnostic only: "
        "the AraToken pipeline is applied to Arabic text while English remains raw."
    )
    add("")
    add("## Primary premium (as-delivered, `raw`)")
    add("")
    add("| Tokenizer | Premium (AR/EN tokens) [95% CI] | English fertility | Arabic fertility | Arabic UNK rate | p (Holm) |")
    add("|---|---|---|---|---|---|")
    rows = []
    for name, entry in result["by_tokenizer"].items():
        prem = entry["premium_raw"]
        rows.append((prem["ratio_ar_over_en"] or 999.0, name, entry))
    for _, name, entry in sorted(rows):
        prem = entry["premium_raw"]
        add(
            f"| `{name}` | {fmt(prem['ratio_ar_over_en'])} {fmt_ci(prem['ratio_ci'])} "
            f"| {fmt(entry['english']['fertility'])} | {fmt(entry['arabic_raw']['fertility'])} "
            f"| {fmt(entry['arabic_raw']['unk_rate'], 4)} | {fmt_p(prem['test']['p_holm'])} |"
        )
    add("")
    byte_raw = result["byte_premium"]["raw"]
    add("## Byte premium (tokenizer-independent)")
    add("")
    add(
        f"Raw Arabic/English bytes: **{fmt(byte_raw['ratio_ar_over_en'])}** "
        f"{fmt_ci(byte_raw['ratio_ci'])} "
        f"({byte_raw['tokens_arabic']:,} Arabic bytes / {byte_raw['tokens_english']:,} English bytes; "
        f"n={byte_raw['n_pairs']:,})."
    )
    add("")
    add("## Diagnostic: Arabic-normalized premium")
    add("")
    add("| Tokenizer | Premium (AR norm / EN raw) [95% CI] | Arabic-norm UNK rate | p (Holm) |")
    add("|---|---|---|---|")
    rows = []
    for name, entry in result["by_tokenizer"].items():
        prem = entry["premium_arabic_normalized"]
        rows.append((prem["ratio_ar_over_en"] or 999.0, name, entry))
    for _, name, entry in sorted(rows):
        prem = entry["premium_arabic_normalized"]
        add(
            f"| `{name}` | {fmt(prem['ratio_ar_over_en'])} {fmt_ci(prem['ratio_ci'])} "
            f"| {fmt(entry['arabic_norm']['unk_rate'], 4)} | {fmt_p(prem['test']['p_holm'])} |"
        )
    add("")
    add("## Limitations")
    add("")
    add("- Sentence pairs are aligned by FLORES line order in the same split; metadata domains are recorded in the JSON.")
    add("- This estimates a token-count premium for FLORES-style sentences only; it is not a downstream-quality claim.")
    add("- `o200k` is an English-centric proxy, not the gated Llama 4 tokenizer. Arabic BERT baselines are not LLM tokenizers.")
    add("- No gold-morpheme denominator is used here; byte premium is the cross-language denominator reported alongside tokens.")
    add("")
    return "\n".join(lines).rstrip() + "\n"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Compute FLORES-200 English/Arabic token premium.")
    parser.add_argument("--config", default="config.yaml")
    parser.add_argument(
        "--flores-root",
        default="data/flores200_dataset",
        help="Extracted flores200_dataset directory containing dev/devtest files",
    )
    parser.add_argument("--split", default=None, choices=["dev", "devtest"])
    parser.add_argument("--tokenizers", default=None, help="Comma-separated tokenizer names")
    parser.add_argument("--out-dir", default="results")
    parser.add_argument("--limit", type=int, default=None, help="Only first N sentence pairs (smoke)")
    args = parser.parse_args(argv)
    setup_logging(False)

    cfg = core.load_config(args.config)
    premium_cfg = cfg.get("premium", {}) or {}
    split = args.split or str(premium_cfg.get("split", "devtest"))
    english_code = str(premium_cfg.get("english_code", "eng_Latn"))
    arabic_code = str(premium_cfg.get("arabic_code", "arb_Arab"))

    data = read_aligned_sentences(Path(args.flores_root), split, english_code, arabic_code)
    if args.limit:
        data["english"] = data["english"][: args.limit]
        data["arabic"] = data["arabic"][: args.limit]
        data["metadata"] = data.get("metadata", [])[: args.limit]
    data["split"] = split

    tokenizers = (
        [p.strip() for p in args.tokenizers.split(",") if p.strip()]
        if args.tokenizers
        else ["o200k", "qwen3", "aratoken", "aratoken_lep", "arabert", "camelbert"]
    )
    analysis = cfg.get("analysis", {})
    n_boot = int(analysis.get("bootstrap", {}).get("n_boot", 2000))
    ci = float(analysis.get("bootstrap", {}).get("ci", 0.95))

    result = build_premium(cfg, data, tokenizers=tokenizers, n_boot=n_boot, ci=ci)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    core._atomic_write_json(out_dir / "premium.json", result)
    core._atomic_write_text(out_dir / "PREMIUM.md", render_markdown(result))
    print(f"Premium OK: {result['meta']['n_pairs']:,} pairs, {len(result['by_tokenizer'])} tokenizers")
    print(f"Wrote: {out_dir / 'premium.json'}")
    print(f"Wrote: {out_dir / 'PREMIUM.md'}")
    byte_raw = result["byte_premium"]["raw"]
    print(
        f"Byte premium (raw): {byte_raw['ratio_ar_over_en']:.3f} "
        f"[{byte_raw['ratio_ci'][0]:.3f}, {byte_raw['ratio_ci'][1]:.3f}]"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
