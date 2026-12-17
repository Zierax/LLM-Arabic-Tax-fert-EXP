#!/usr/bin/env python3
"""Downstream proxy: dialect identification with a frozen AraBERT encoder.

Run this script under WSL (where ``camel_tools``/torch/sklearn and the AraBERT
weights live). A linear probe (logistic regression) is trained on frozen
AraBERT [CLS] embeddings to classify documents into MSA / Egyptian / Gulf.
Each text mode (raw, aratoken_norm, d3lite, camel, and farasa when its caches
exist) gets its own embeddings and probe, trained/tested on the same seeded
document split. Accuracy and macro-F1 are reported with document-bootstrap
CIs, plus paired differences vs the raw mode.

This is a downstream *proxy* (frozen-encoder probe), not a fine-tuned
benchmark claim. Diacritized documents are excluded (text style, not dialect).

Outputs (under ``results/``):
    downstream.json  per-mode metrics, CIs, paired diffs vs raw
    DOWNSTREAM.md    English summary tables
"""

from __future__ import annotations

import argparse
import json
import logging
import random
import sys
from pathlib import Path
from typing import Any

import core

log = logging.getLogger(__name__)

MODEL_ID = "aubmindlab/bert-base-arabertv02"
CLASSES = ["msa", "egyptian", "gulf"]
CAMEL_CACHES = {
    "msa": "camel_segmented.jsonl",
    "egyptian": "camel_segmented_egyptian.jsonl",
    "gulf": "camel_segmented_gulf.jsonl",
}
FARASA_CACHES = {
    "msa": "farasa_segmented_msa.jsonl",
    "egyptian": "farasa_segmented_egyptian.jsonl",
    "gulf": "farasa_segmented_gulf.jsonl",
}


def setup_logging(verbose: bool) -> None:
    logging.basicConfig(
        level=logging.DEBUG if verbose else logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8", errors="replace")


def load_cache_map(path: Path) -> dict[str, str]:
    rows: dict[str, str] = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            row = json.loads(line)
            rows[str(row["doc_id"])] = str(row["segmented_text"])
    return rows


def mode_texts(
    doc: dict[str, Any],
    mode: str,
    camel_maps: dict[str, dict[str, str]],
    farasa_maps: dict[str, dict[str, str]] | None,
) -> str:
    text = str(doc["text"])
    if mode == "raw":
        return text
    if mode == "aratoken_norm":
        return core.normalize_view(text, "aratoken_norm")
    if mode == "d3lite":
        return core.segment_text_d3lite(text)
    if mode == "camel":
        return camel_maps[str(doc["stratum"])][str(doc["doc_id"])]
    if mode == "farasa":
        assert farasa_maps is not None
        return farasa_maps[str(doc["stratum"])][str(doc["doc_id"])]
    raise ValueError(mode)


def embed_texts(texts: list[str], tokenizer, model, batch_size: int = 32, max_length: int = 512):
    import numpy as np
    import torch

    order = sorted(range(len(texts)), key=lambda i: len(texts[i]))
    embeddings_sorted = []
    with torch.inference_mode():
        for start in range(0, len(order), batch_size):
            idx_batch = order[start : start + batch_size]
            batch = [texts[i] for i in idx_batch]
            encoded = tokenizer(
                batch,
                padding=True,
                truncation=True,
                max_length=max_length,
                return_tensors="pt",
            )
            out = model(**encoded)
            cls = out.last_hidden_state[:, 0, :].cpu().numpy()
            embeddings_sorted.append(cls)
            if (start // batch_size) % 10 == 0:
                log.info("embedded %d/%d", start, len(texts))
    sorted_emb = np.concatenate(embeddings_sorted, axis=0)
    result = np.empty_like(sorted_emb)
    for pos, idx in enumerate(order):
        result[idx] = sorted_emb[pos]
    return result


def load_or_embed(mode: str, split: str, docs, tokenizer, model, cache_dir: Path, max_length: int, mode_text_fn):
    import numpy as np

    cache_dir.mkdir(parents=True, exist_ok=True)
    cache_path = cache_dir / f"embeddings_{mode}_{split}.npz"
    doc_ids = [str(d["doc_id"]) for d in docs]
    if cache_path.exists():
        try:
            data = np.load(cache_path, allow_pickle=False)
            if list(data["doc_ids"]) == doc_ids:
                log.info("loaded cached embeddings %s/%s", mode, split)
                return data["embeddings"]
            log.warning("cache doc_ids mismatch for %s/%s; recomputing", mode, split)
        except Exception as exc:
            log.warning("cache load failed %s/%s (%s); recomputing", mode, split, exc)
    texts = [mode_text_fn(d) for d in docs]
    embeddings = embed_texts(texts, tokenizer, model, max_length=max_length)
    np.savez(cache_path, doc_ids=np.array(doc_ids), embeddings=embeddings)
    log.info("saved embeddings cache %s/%s", mode, split)
    return embeddings


def bootstrap_ci(values: list[float], ci_level: float) -> list[float | None]:
    if not values:
        return [None, None]
    alpha = (1.0 - ci_level) / 2.0
    return [
        core.percentile(values, alpha * 100.0),
        core.percentile(values, (1.0 - alpha) * 100.0),
    ]


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Frozen AraBERT dialect-ID downstream probe (WSL).")
    parser.add_argument("--model", default=MODEL_ID, help="HF model id or local model directory")
    parser.add_argument("--config", default=None, help="Config path (default: config.yaml next to this script)")
    parser.add_argument("--input", default=None, help="Corpus JSONL (default: config corpus_path)")
    parser.add_argument("--test-frac", type=float, default=0.3)
    parser.add_argument("--max-per-class", type=int, default=None, help="Cap docs per class before splitting (smoke/speed)")
    parser.add_argument("--max-length", type=int, default=512, help="Tokenizer truncation length")
    parser.add_argument("--verbose", action="store_true")
    args = parser.parse_args(argv)
    setup_logging(args.verbose)

    repo = Path(__file__).resolve().parent
    cfg = core.load_config(Path(args.config) if args.config else repo / "config.yaml")
    input_path = (
        core.resolve_path(cfg, args.input)
        if args.input
        else core.resolve_path(cfg, cfg["project"]["corpus_path"])
    )
    if not input_path.exists():
        print(f"Input not found: {input_path}", file=sys.stderr)
        return 2
    seed = int(cfg.get("project", {}).get("seed", 20261025))
    ci_level = float(cfg.get("analysis", {}).get("bootstrap", {}).get("ci", 0.95))
    n_boot = int(cfg.get("analysis", {}).get("bootstrap", {}).get("n_boot", 2000))

    cache_dir = repo / "results" / "cache"
    camel_maps: dict[str, dict[str, str]] = {}
    for stratum in CLASSES:
        path = cache_dir / CAMEL_CACHES[stratum]
        if not path.exists():
            print(f"CAMeL cache missing for {stratum}: {path}", file=sys.stderr)
            print("Run camel_segment.py for each stratum/database first.", file=sys.stderr)
            return 2
        camel_maps[stratum] = load_cache_map(path)
    farasa_maps: dict[str, dict[str, str]] | None = {}
    for stratum in CLASSES:
        path = cache_dir / FARASA_CACHES[stratum]
        if path.exists():
            farasa_maps[stratum] = load_cache_map(path)
        else:
            farasa_maps = None
            break

    docs = [d for d in core.load_corpus(input_path) if str(d.get("stratum")) in CLASSES]
    by_class: dict[str, list[dict[str, Any]]] = {c: [] for c in CLASSES}
    for doc in docs:
        by_class[str(doc["stratum"])].append(doc)
    train_docs: list[dict[str, Any]] = []
    test_docs: list[dict[str, Any]] = []
    split_stats: dict[str, Any] = {}
    for cls in CLASSES:
        class_docs = list(by_class[cls])
        random.Random(core.seed_int(f"downstream|{cls}")).shuffle(class_docs)
        if args.max_per_class:
            class_docs = class_docs[: int(args.max_per_class)]
        n_test = max(1, int(round(len(class_docs) * float(args.test_frac))))
        test_docs.extend(class_docs[:n_test])
        train_docs.extend(class_docs[n_test:])
        split_stats[cls] = {"total": len(class_docs), "train": len(class_docs) - n_test, "test": n_test}
    log.info("split: train=%d test=%d", len(train_docs), len(test_docs))

    missing_camel = [
        d["doc_id"] for d in train_docs + test_docs
        if str(d["doc_id"]) not in camel_maps[str(d["stratum"])]
    ]
    if missing_camel:
        print(f"CAMeL caches missing {len(missing_camel)} docs (first: {missing_camel[0]})", file=sys.stderr)
        return 2

    modes = ["raw", "aratoken_norm", "d3lite", "camel"] + (["farasa"] if farasa_maps else [])

    import numpy as np
    import torch
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import accuracy_score, f1_score
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    from transformers import AutoModel, AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(args.model)
    model = AutoModel.from_pretrained(args.model)
    model.eval()
    commit_hash = getattr(model.config, "_commit_hash", None)

    y_train = np.array([str(d["stratum"]) for d in train_docs])
    y_test = np.array([str(d["stratum"]) for d in test_docs])
    predictions: dict[str, Any] = {}

    results_by_mode: dict[str, Any] = {}
    cache_dir = repo / "results" / "cache" / "embeddings"
    for mode in modes:
        log.info("embedding mode %s (train)", mode)
        x_train = load_or_embed(
            mode, "train", train_docs, tokenizer, model, cache_dir, int(args.max_length),
            lambda d, m=mode: mode_texts(d, m, camel_maps, farasa_maps),
        )
        log.info("embedding mode %s (test)", mode)
        x_test = load_or_embed(
            mode, "test", test_docs, tokenizer, model, cache_dir, int(args.max_length),
            lambda d, m=mode: mode_texts(d, m, camel_maps, farasa_maps),
        )
        probe = make_pipeline(
            StandardScaler(),
            LogisticRegression(max_iter=1000, class_weight="balanced", C=1.0),
        )
        probe.fit(x_train, y_train)
        pred = probe.predict(x_test)
        predictions[mode] = pred
        per_class_f1 = f1_score(y_test, pred, average=None, labels=CLASSES, zero_division=0)
        results_by_mode[mode] = {
            "accuracy": float(accuracy_score(y_test, pred)),
            "macro_f1": float(f1_score(y_test, pred, average="macro", zero_division=0)),
            "per_class_f1": {cls: float(v) for cls, v in zip(CLASSES, per_class_f1)},
        }

    rng = random.Random(core.seed_int("downstream|bootstrap"))
    n_test = len(test_docs)
    boot: dict[str, dict[str, list[float]]] = {
        mode: {"accuracy": [], "macro_f1": []} for mode in modes
    }
    raw_pred = predictions["raw"]
    diffs: dict[str, dict[str, list[float]]] = {
        mode: {"accuracy": [], "macro_f1": []} for mode in modes if mode != "raw"
    }
    for _ in range(n_boot):
        idx = [rng.randrange(n_test) for _ in range(n_test)]
        y_true_b = y_test[idx]
        raw_b = raw_pred[idx]
        raw_acc_b = accuracy_score(y_true_b, raw_b)
        raw_f1_b = f1_score(y_true_b, raw_b, average="macro", zero_division=0)
        for mode in modes:
            pred_b = predictions[mode][idx]
            acc_b = accuracy_score(y_true_b, pred_b)
            f1_b = f1_score(y_true_b, pred_b, average="macro", zero_division=0)
            boot[mode]["accuracy"].append(float(acc_b))
            boot[mode]["macro_f1"].append(float(f1_b))
            if mode != "raw":
                diffs[mode]["accuracy"].append(float(acc_b - raw_acc_b))
                diffs[mode]["macro_f1"].append(float(f1_b - raw_f1_b))
    for mode in modes:
        results_by_mode[mode]["accuracy_ci"] = bootstrap_ci(boot[mode]["accuracy"], ci_level)
        results_by_mode[mode]["macro_f1_ci"] = bootstrap_ci(boot[mode]["macro_f1"], ci_level)
        if mode != "raw":
            results_by_mode[mode]["diff_vs_raw"] = {
                "accuracy": bootstrap_ci(diffs[mode]["accuracy"], ci_level),
                "macro_f1": bootstrap_ci(diffs[mode]["macro_f1"], ci_level),
            }

    model_label = MODEL_ID if not Path(args.model).is_absolute() else f"{MODEL_ID} (local copy: {Path(args.model).name})"
    result = {
        "meta": {
            "created_at": core.now_iso(),
            "model": model_label,
            "model_commit": commit_hash,
            "probe": "logistic regression (balanced, C=1.0) on frozen AraBERT [CLS], standardized features",
            "classes": CLASSES,
            "split": split_stats,
            "test_frac": float(args.test_frac),
            "modes": modes,
            "seed": seed,
            "n_boot": n_boot,
            "ci": ci_level,
            "input": input_path.name,
            "input_sha256": core.sha256_file(input_path),
            "max_length": int(args.max_length),
            "embeddings_cache": "results/cache/embeddings/embeddings_<mode>_<split>.npz (doc_id-keyed)",
            "max_per_class": args.max_per_class,
        },
        "by_mode": results_by_mode,
    }

    out_dir = repo / "results"
    out_dir.mkdir(parents=True, exist_ok=True)
    core._atomic_write_json(out_dir / "downstream.json", result)

    def fmt(x: Any, digits: int = 3) -> str:
        return "-" if x is None else f"{float(x):.{digits}f}"

    def fmt_ci(ci: Any) -> str:
        if not ci or ci[0] is None or ci[1] is None:
            return "-"
        return f"[{ci[0]:.3f}, {ci[1]:.3f}]"

    lines: list[str] = []
    add = lines.append
    add("# Downstream Proxy — Dialect Identification (Frozen AraBERT Probe)")
    add("")
    add(f"- **Model:** `{model_label}` (frozen encoder, logistic-regression probe on [CLS])")
    add(f"- **Classes:** {', '.join(CLASSES)} (diacritized docs excluded); split train/test per class: " + ", ".join(
        f"{c} {s['train']:,}/{s['test']:,}" for c, s in split_stats.items()
    ))
    add(f"- **Test size:** n={len(test_docs):,} documents; bootstrap {n_boot:,} resamples, CI {ci_level:.2f}")
    add("")
    add("## Probe performance by text mode (test documents)")
    add("")
    add("| Mode | Accuracy [95% CI] | Macro-F1 [95% CI] | F1 msa | F1 egyptian | F1 gulf |")
    add("|---|---:|---:|---:|---:|---:|")
    for mode in modes:
        r = results_by_mode[mode]
        add(
            f"| {mode} | {fmt(r['accuracy'])} {fmt_ci(r['accuracy_ci'])} | {fmt(r['macro_f1'])} {fmt_ci(r['macro_f1_ci'])} "
            f"| {fmt(r['per_class_f1']['msa'])} | {fmt(r['per_class_f1']['egyptian'])} | {fmt(r['per_class_f1']['gulf'])} |"
        )
    add("")
    add("## Paired difference vs raw mode (test-doc bootstrap)")
    add("")
    add("| Mode | Δ Accuracy [95% CI] | Δ Macro-F1 [95% CI] |")
    add("|---|---:|---:|")
    def fmt_signed_ci(ci: Any) -> str:
        if not ci or ci[0] is None or ci[1] is None:
            return "-"
        return f"[{ci[0]:+.3f}, {ci[1]:+.3f}]"

    for mode in modes:
        if mode == "raw":
            continue
        d = results_by_mode[mode]["diff_vs_raw"]
        add(f"| {mode} | {fmt_signed_ci(d['accuracy'])} | {fmt_signed_ci(d['macro_f1'])} |")
    add("")
    add("## Limitations")
    add("")
    add("- Frozen-encoder linear probe only (no fine-tuning); absolute scores are probe-specific and not comparable to fine-tuned benchmark numbers.")
    add(f"- Documents truncated to {int(args.max_length)} tokens in every mode equally; longer MSA documents lose tail content.")
    add("- CAMeL mode texts use the lexicon-level (no disambiguator) segmentations from camel_segment.py caches.")
    add("- Dialect labels are corpus strata as delivered; no independent label adjudication was performed.")
    add("")
    core._atomic_write_text(out_dir / "DOWNSTREAM.md", "\n".join(lines).rstrip() + "\n")
    print(f"Downstream OK: {len(modes)} modes, test n={len(test_docs):,}")
    print(f"Wrote: {out_dir / 'downstream.json'}")
    print(f"Wrote: {out_dir / 'DOWNSTREAM.md'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
