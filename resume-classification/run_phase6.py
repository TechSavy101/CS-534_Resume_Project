"""Phase 6: how much of each model's signal comes from formatting and length?

Every run uses the full local dataset (all 208 source groups, 668/84/80 résumés in the
manifest's train/validation/test splits; unresolved_identifiers.csv is not applied
because nothing leaves the machine) and scores each model on four text conditions:

  original             the résumé text as supplied
  format_only          redaction placeholders ([PERSON], [URL], ...) removed, then
                       bullets, Markdown, typographic characters and all whitespace
                       normalized (run_all.strip_formatting)
  length_only_control  original text capped at --truncate-chars characters
  format_and_length    format_only text, then capped

The cap is a maximum: longer documents are cut back to the last whitespace at or
before the cap, and shorter documents are left as they are (no padding).

Logistic regression C is chosen on validation macro-F1 and the selected model,
fitted on training data only, is scored once on test. Outputs go to
<out>/cap_<N>/<model set>/. Local encoder vectors are cached per document in
<out>/embedding_cache/, so adding an encoder later does not recompute the others.
No hosted API is called; Hugging Face is used in offline mode from the local cache.
"""

import os

# Local only: load encoders from the Hugging Face cache without contacting the Hub.
os.environ.setdefault("HF_HUB_OFFLINE", "1")

import argparse
import datetime
import hashlib
import importlib.metadata
import json
import math
import platform
import re
import sys
from pathlib import Path
from statistics import median

import numpy as np
from sklearn.metrics import accuracy_score, f1_score, recall_score
from sklearn.preprocessing import StandardScaler

import run_all
from prepare_data import LABELS, write_csv
from run_all import (
    C_GRID,
    EMBEDDING_MODELS,
    EXPECTED_SIZES,
    HERE,
    SPLITS,
    TFIDF_SETTINGS,
    build_features,
    dataset_fingerprint,
    encode_resumes,
    load_splits,
    make_encoder,
    select_and_test,
    split_text,
    strip_formatting,
)

CONDITIONS = ("original", "format_only", "length_only_control", "format_and_length")
CAPPED = ("length_only_control", "format_and_length")
BASELINES = {"length_only": "log_chars;log_words",
             "length_format": "log_chars;log_words;log_nonblank_lines;log_placeholders"}
LOCAL_MODELS = ("length_only", "length_format", "tfidf", *EMBEDDING_MODELS)
DEFAULT_MODELS = ("length_only", "length_format", "tfidf", "minilm", "bge")
DEFAULT_OUT = HERE / "results_phase6"

# Markers written by the redaction step. Bracketed template fill-ins from the generator
# ([Number], [Company Name], ...) are résumé content, not redactions, and are kept.
REDACTION_PLACEHOLDERS = ("PERSON", "URL", "PHONE", "ADDRESS", "EMAIL", "HANDLE")
PLACEHOLDER = re.compile(r"\[(?:%s)\]" % "|".join(REDACTION_PLACEHOLDERS))

DEPENDENCIES = ("numpy", "scipy", "scikit-learn", "threadpoolctl", "sentence-transformers",
                "transformers", "torch", "huggingface-hub", "tokenizers")


# ---------------------------------------------------------------------- conditions


def normalize_format(text):
    return strip_formatting(PLACEHOLDER.sub(" ", text))


def cap_chars(text, cap):
    """At most `cap` characters, cut back to a word boundary; shorter text is unchanged."""
    if len(text) <= cap:
        return text
    cut = text[:cap]
    if not text[cap].isspace():
        boundary = max(cut.rfind(" "), cut.rfind("\n"), cut.rfind("\t"))
        if boundary > 0:
            cut = cut[:boundary]
    return cut.rstrip()


def build_conditions(original, cap):
    """{condition: {split: [texts]}} plus the uncapped source text of each capped condition."""
    raw = {s: [row[2] for row in rows] for s, rows in original.items()}
    formatted = {s: [normalize_format(t) for t in texts] for s, texts in raw.items()}
    texts = {
        "original": raw,
        "format_only": formatted,
        "length_only_control": {s: [cap_chars(t, cap) for t in ts] for s, ts in raw.items()},
        "format_and_length": {s: [cap_chars(t, cap) for t in ts] for s, ts in formatted.items()},
    }
    before_cap = {"length_only_control": raw, "format_and_length": formatted}
    for condition in CAPPED:
        assert all(len(t) <= cap for ts in texts[condition].values() for t in ts), condition
    return texts, before_cap


def line_count(text):
    return sum(1 for line in text.splitlines() if line.strip())


def placeholder_count(text):
    return len(PLACEHOLDER.findall(text))


# ------------------------------------------------------------------------ features


def length_format_features(texts):
    return np.array([[math.log1p(len(t)), math.log1p(len(t.split())),
                      math.log1p(line_count(t)), math.log1p(placeholder_count(t))]
                     for t in texts])


class CachedLocalEncoders:
    """Local sentence-transformers encoders with a per-document vector cache.

    Uses run_all.make_encoder to load models, and run_experiment's split_text and
    encode_resumes for per-model chunking and pooling. A vector is keyed by the
    model ID and the exact text, so it is reused across conditions, caps, model sets
    and later runs.
    """

    def __init__(self, names, cache_root):
        self.names = list(names)
        self.cache_root = cache_root
        self.loaded = make_encoder(self.names, openai_cache=None).models if self.names else {}

    def path(self, name, text):
        model_id = EMBEDDING_MODELS[name]
        key = hashlib.sha256(f"{model_id}\n{text}".encode()).hexdigest()
        return self.cache_root / name / f"{key}.npy"

    def encode(self, name, texts_by_split):
        model = self.loaded[name]
        unique = dict.fromkeys(t for texts in texts_by_split.values() for t in texts)
        missing = [t for t in unique if not self.path(name, t).exists()]
        print(f"  {name}: {len(unique)} distinct texts, {len(unique) - len(missing)} cached, "
              f"{len(missing)} to encode", flush=True)
        if missing:
            vectors = encode_resumes(model, [split_text(t, [model]) for t in missing])
            (self.cache_root / name).mkdir(parents=True, exist_ok=True)
            for text, vector in zip(missing, vectors):
                np.save(self.path(name, text), vector.astype(np.float32))
        return {s: np.stack([np.load(self.path(name, t)) for t in texts])
                for s, texts in texts_by_split.items()}


def features_for(model, texts_by_split, encoders):
    if model == "length_format":
        scaler = StandardScaler().fit(length_format_features(texts_by_split["train"]))
        return {s: scaler.transform(length_format_features(t)) for s, t in texts_by_split.items()}
    # length_only and tfidf come from run_all unchanged (transforms fitted on train only).
    return build_features(model, texts_by_split, lambda name: encoders.encode(name, texts_by_split))


# --------------------------------------------------------------------- descriptions


def model_id(name):
    if name in EMBEDDING_MODELS:
        return EMBEDDING_MODELS[name]
    if name == "tfidf":
        return "tfidf:" + ";".join(f"{k}={v}" for k, v in sorted(TFIDF_SETTINGS.items())).replace(", ", "-")
    return f"{name}:{BASELINES[name]}"


def model_revision(name):
    """Commit hash of the locally cached Hugging Face snapshot, if any."""
    if name not in EMBEDDING_MODELS:
        return None
    try:
        from huggingface_hub import try_to_load_from_cache

        path = try_to_load_from_cache(EMBEDDING_MODELS[name], "config.json")
        return Path(path).parent.name if isinstance(path, str) else None
    except Exception:  # metadata only; never block a run on it
        return None


def versions():
    found = {"python": platform.python_version(), "platform": platform.platform()}
    for package in DEPENDENCIES:
        try:
            found[package] = importlib.metadata.version(package)
        except importlib.metadata.PackageNotFoundError:
            found[package] = None
    return found


def split_counts(original):
    return {
        s: {"source_groups": len({r[0] for r in rows}), "resumes": len(rows),
            **{label: sum(r[1] == label for r in rows) for label in LABELS}}
        for s, rows in original.items()
    }


def cap_coverage(original, before_cap, cap):
    rows = []
    for condition in CAPPED:
        for split in SPLITS:
            for label in LABELS:
                lengths = [len(t) for (_, lab, _), t in zip(original[split], before_cap[condition][split])
                           if lab == label]
                rows.append((condition, cap, split, label, len(lengths),
                             sum(n < cap for n in lengths), sum(n == cap for n in lengths),
                             sum(n > cap for n in lengths), f"{median(lengths):.1f}"))
    return rows


def class_text_stats(original, texts):
    rows = []
    for condition in CONDITIONS:
        for split in ("all", *SPLITS):
            for label in LABELS:
                selected = [t for s in (SPLITS if split == "all" else (split,))
                            for (_, lab, _), t in zip(original[s], texts[condition][s]) if lab == label]
                rows.append((condition, split, label, len(selected),
                             f"{median(len(t) for t in selected):.1f}", f"{median(line_count(t) for t in selected):.1f}",
                             f"{100 * sum(placeholder_count(t) > 0 for t in selected) / len(selected):.1f}"))
    return rows


# ----------------------------------------------------------------------------- main


def protected(out):
    """An existing results folder from an earlier phase that this run must not write into."""
    for path in (out, *out.parents):
        if path.parent == HERE and path.name.startswith("results") \
                and not path.name.startswith("results_phase6"):
            return path
    return None


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--dataset", type=Path, default=HERE / "dataset",
                        help="Directory containing manifest_all_complete.csv and the class folders")
    parser.add_argument("--models", nargs="+", choices=LOCAL_MODELS, default=list(DEFAULT_MODELS),
                        help="Local models only (default: %(default)s)")
    parser.add_argument("--truncate-chars", type=int, default=2000, metavar="N",
                        help="Character cap for the length-controlled conditions (default: %(default)s)")
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT,
                        help="Root output folder (default: results_phase6)")
    args = parser.parse_args(argv)
    if args.truncate_chars < 1:
        parser.error("--truncate-chars must be a positive integer")
    out_root = args.out.resolve()
    if protected(out_root):
        parser.error(f"--out {args.out} is inside {protected(out_root)}, an earlier phase's results")

    models = [m for m in LOCAL_MODELS if m in set(args.models)]  # canonical order
    cap = args.truncate_chars
    run_dir = out_root / f"cap_{cap}" / "+".join(models)

    try:
        original, _ = load_splits(args.dataset, check_sizes=True, exclude_unresolved=False)
    except (OSError, ValueError) as error:
        parser.exit(1, f"{error}\n")
    counts = split_counts(original)
    if {s: counts[s]["resumes"] for s in SPLITS} != EXPECTED_SIZES:
        parser.exit(1, f"Split sizes {counts} differ from expected {EXPECTED_SIZES}\n")

    texts, before_cap = build_conditions(original, cap)
    labels = {s: [r[1] for r in rows] for s, rows in original.items()}
    encoders = CachedLocalEncoders([m for m in models if m in EMBEDDING_MODELS],
                                   out_root / "embedding_cache")

    summary, val_rows, predictions = [], [], []
    for condition in CONDITIONS:
        print(f"\n=== {condition}", flush=True)
        for model in models:
            features = features_for(model, texts[condition], encoders)
            val_scores, best, predicted = select_and_test(features, labels)
            actual = labels["test"]
            recalls = recall_score(actual, predicted, labels=LABELS, average=None, zero_division=0)
            test_f1 = f1_score(actual, predicted, labels=LABELS, average="macro", zero_division=0)
            test_acc = accuracy_score(actual, predicted)
            print(f"  {model:<14} C={best['C']:<6g} val macro-F1 {best['val_macro_f1']:.3f} | "
                  f"test macro-F1 {test_f1:.3f} acc {test_acc:.3f}", flush=True)
            summary.append((model, model_id(model), condition, cap if condition in CAPPED else "",
                            best["C"], f"{best['val_macro_f1']:.6f}", f"{test_f1:.6f}",
                            f"{test_acc:.6f}", *(f"{r:.6f}" for r in recalls),
                            features["train"].shape[1], *(len(labels[s]) for s in SPLITS)))
            val_rows.extend((model, condition, r["C"], f"{r['val_macro_f1']:.6f}",
                             f"{r['val_accuracy']:.6f}", r["C"] == best["C"]) for r in val_scores)
            predictions.extend((model, condition, sid, true, pred, true == pred)
                               for (sid, true, _), pred in zip(original["test"], predicted))

    write_csv(run_dir / "summary.csv",
              ("model", "model_id", "condition", "cap_chars", "selected_C", "val_macro_f1",
               "test_macro_f1", "test_accuracy", *(f"recall_{label}" for label in LABELS),
               "n_features", "n_train", "n_validation", "n_test"), summary)
    write_csv(run_dir / "validation_scores.csv",
              ("model", "condition", "C", "val_macro_f1", "val_accuracy", "selected"), val_rows)
    write_csv(run_dir / "test_predictions.csv",
              ("model", "condition", "source_id", "true_label", "predicted_label", "correct"),
              predictions)
    write_csv(run_dir / "cap_coverage.csv",
              ("condition", "cap_chars", "split", "class", "n_docs", "n_shorter_than_cap",
               "n_equal_to_cap", "n_truncated", "median_chars_before_cap"),
              cap_coverage(original, before_cap, cap))
    write_csv(run_dir / "class_text_stats.csv",
              ("condition", "split", "class", "n_docs", "median_chars", "median_lines",
               "pct_with_redaction_placeholder"), class_text_stats(original, texts))
    run_info = {
        "phase": 6,
        "created": datetime.datetime.now().isoformat(timespec="seconds"),
        "command": [Path(sys.argv[0]).name, *(argv if argv is not None else sys.argv[1:])],
        "cap_chars": cap,
        "conditions": list(CONDITIONS),
        "models": {m: {"model_id": model_id(m), "revision": model_revision(m)} for m in models},
        "split_counts": counts,
        "dataset": {"path": str(args.dataset.resolve()), "sha256": dataset_fingerprint(args.dataset),
                    "unresolved_identifiers_applied": False},
        "redaction_placeholders": [f"[{p}]" for p in REDACTION_PLACEHOLDERS],
        "c_grid": list(C_GRID),
        "line_count": "non-blank lines",
        "hosted_api_calls": 0,
        "dependency_versions": versions(),
    }
    (run_dir / "run_info.json").write_text(json.dumps(run_info, indent=2) + "\n", encoding="utf-8")
    print(f"\nWrote {len(summary)} summary rows to {run_dir}")
    return run_dir


if __name__ == "__main__":
    main()
