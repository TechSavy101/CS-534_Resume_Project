"""Phase 7: zero-shot Binoculars detection on the 80 held-out test résumés (no training).

Uses the official Binoculars implementation (https://github.com/ahans30/Binoculars) with
its default Falcon-7B observer / Falcon-7B-Instruct performer pair, 512 observed tokens,
and its built-in thresholds. Binoculars is treated as a binary detector:
human_original = human; light_ai_edit, heavy_ai_edit, ai_from_scratch = AI. A lower
Binoculars score means more likely AI-generated (predict: score < threshold -> AI).

Data: dataset/manifest_all_complete.csv with run_all.py's reviewed exclusions (unresolved
source groups dropped); only the test split (20 source groups, 80 documents). Conditions:
original text and run_all.control_text (formatting stripped, word count equalized within
each source group).

Scores are cached per document (keyed by models, token limit, precision, and text) in
results_phase7_binoculars/score_cache.jsonl so an interrupted run resumes. Nothing is
installed by this script, and no OpenAI API is called. Models load from the local Hugging
Face cache unless --allow-download is given.
"""

import os

import argparse
import csv
import hashlib
import importlib
import json
import platform
import sys
import time
from collections import defaultdict
from pathlib import Path

SETUP = """\
Binoculars is not importable. Setup (one time, from resume-classification/):

  git clone https://github.com/ahans30/Binoculars.git ../third_party/Binoculars
  .venv/bin/pip install accelerate sentencepiece
  # Either install without its pinned deps (its requirements.txt pins transformers 4.31,
  # which would downgrade this venv):
  .venv/bin/pip install --no-deps -e ../third_party/Binoculars
  # ...or skip installing and pass:  --binoculars-repo ../third_party/Binoculars

Models (about 14 GB each in bfloat16; ~28 GB download, ~28 GB RAM or GPU memory):
  .venv/bin/huggingface-cli download tiiuae/falcon-7b
  .venv/bin/huggingface-cli download tiiuae/falcon-7b-instruct
  (or run once with --allow-download)

Binoculars uses cuda:0 (and cuda:1 if present), otherwise the CPU. On a CPU-only
machine expect very slow scoring; a CUDA GPU is strongly recommended.
"""

HERE = Path(__file__).resolve().parent
OUT = HERE / "results_phase7_binoculars"
PROTECTED = ("results_openai_three_encoders", "results_phase6", "results_phase6_bias_checks")
ENCODER_RUN = HERE / "results_openai_three_encoders"
SHAPE_RUN = HERE / "results_phase6_bias_checks"
GROUP_MAPPING = ENCODER_RUN / "report_figures" / "source_group_mapping.csv"
DEFAULT_OBSERVER = "tiiuae/falcon-7b"
DEFAULT_PERFORMER = "tiiuae/falcon-7b-instruct"
EXPECTED_TEST = {"documents": 80, "groups": 20}
CONDITIONS = ("original", "controlled")
BINARY = ("human", "ai")


def parse_args(argv):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--dataset", type=Path, default=HERE / "dataset")
    parser.add_argument("--out", type=Path, default=OUT)
    parser.add_argument("--conditions", nargs="+", choices=CONDITIONS, default=list(CONDITIONS))
    parser.add_argument("--mode", choices=("low-fpr", "accuracy"), default="low-fpr",
                        help="Built-in Binoculars threshold used for predicted_binary "
                             "(both are reported in the metrics file)")
    parser.add_argument("--binoculars-repo", type=Path, default=None,
                        help="Path to a clone of the Binoculars repo, used instead of an install")
    parser.add_argument("--observer", default=DEFAULT_OBSERVER)
    parser.add_argument("--performer", default=DEFAULT_PERFORMER)
    parser.add_argument("--max-tokens", type=int, default=512,
                        help="Binoculars max_token_observed (official default 512)")
    parser.add_argument("--float32", action="store_true",
                        help="Load models in float32 instead of the official bfloat16")
    parser.add_argument("--allow-download", action="store_true",
                        help="Allow Hugging Face downloads (default: local cache only)")
    parser.add_argument("--overwrite", action="store_true",
                        help="Replace existing result files (the score cache is always reused)")
    return parser, parser.parse_args(argv)


def import_binoculars(repo):
    if repo is not None:
        if not (repo / "binoculars" / "detector.py").exists():
            raise SystemExit(f"{repo} is not a Binoculars clone (no binoculars/detector.py)\n\n{SETUP}")
        sys.path.insert(0, str(repo.resolve()))
    try:
        package = importlib.import_module("binoculars")
        detector = importlib.import_module("binoculars.detector")
    except ImportError as error:
        raise SystemExit(f"Cannot import Binoculars ({error}).\n\n{SETUP}") from None
    return package.Binoculars, detector


def check_models_cached(models):
    from huggingface_hub import try_to_load_from_cache

    missing = [m for m in models if not isinstance(try_to_load_from_cache(m, "config.json"), str)]
    if missing:
        raise SystemExit(f"Models not in the local Hugging Face cache: {missing}. Download them "
                         f"first or pass --allow-download.\n\n{SETUP}")


# ----------------------------------------------------------------- data


def load_test(dataset):
    from prepare_data import FOLDERS, LABELS, read_csv
    from run_all import MANIFEST, load_splits

    by_split, excluded = load_splits(dataset, check_sizes=True, exclude_unresolved=True)
    test = {(sid, label): text for sid, label, text in by_split["test"]}
    order = [(r["source_id"], FOLDERS[r["class_name"]])
             for r in read_csv(dataset / MANIFEST, ("source_id", "class_name", "split"))
             if r["split"] == "test" and r["source_id"] not in excluded]
    if sorted(order) != sorted(test):
        raise SystemExit("Manifest test rows do not match the loaded test documents")
    classes = defaultdict(list)
    for sid, label in order:
        classes[sid].append(label)
    bad = {sid: c for sid, c in classes.items() if sorted(c) != sorted(LABELS)}
    if bad:
        raise SystemExit(f"Test groups without exactly one document per class: {bad}")
    if (len(order), len(classes)) != (EXPECTED_TEST["documents"], EXPECTED_TEST["groups"]):
        raise SystemExit(f"Expected 80 test documents in 20 groups, found {len(order)} in {len(classes)}")
    return [(sid, label, test[(sid, label)]) for sid, label in order], excluded


def group_labels(items):
    """Reuse G01-G20 from the Phase 4/5 report figures when present, else manifest order."""
    order = list(dict.fromkeys(sid for sid, _, _ in items))
    if GROUP_MAPPING.exists():
        with GROUP_MAPPING.open(newline="", encoding="utf-8") as f:
            mapping = {r["source_id"]: r["group_label"] for r in csv.DictReader(f)}
        if set(mapping) == set(order):
            return mapping, str(GROUP_MAPPING)
    return {sid: f"G{n:02d}" for n, sid in enumerate(order, 1)}, "manifest test order"


# ----------------------------------------------------------------- scoring


class ScoreCache:
    def __init__(self, path, settings):
        self.path, self.settings, self.entries = path, settings, {}
        if path.exists():
            for line in path.read_text(encoding="utf-8").splitlines():
                if line.strip():
                    entry = json.loads(line)
                    self.entries[entry["key"]] = entry

    def key(self, text):
        blob = json.dumps(self.settings, sort_keys=True) + "\n" + text
        return hashlib.sha256(blob.encode()).hexdigest()

    def get(self, text):
        return self.entries.get(self.key(text))

    def add(self, text, entry):
        entry = {"key": self.key(text), **entry}
        self.entries[entry["key"]] = entry
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self.path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(entry) + "\n")


def score_all(texts, cache, make_detector):
    """{text: cache entry}, scoring uncached texts one at a time (no padding, as in predict)."""
    todo = [t for t in dict.fromkeys(texts) if cache.get(t) is None]
    print(f"Binoculars: {len(set(texts))} distinct texts, {len(set(texts)) - len(todo)} cached, "
          f"{len(todo)} to score", flush=True)
    if todo:
        detector = make_detector()
        tokenizer = getattr(detector, "tokenizer", None)
        for n, text in enumerate(todo, 1):
            start = time.perf_counter()
            score = float(detector.compute_score(text))
            tokens = len(tokenizer(text)["input_ids"]) if tokenizer is not None else None
            cache.add(text, {"score": score, "tokens_total": tokens,
                             "seconds": round(time.perf_counter() - start, 3)})
            print(f"  {n}/{len(todo)} score {score:.4f} ({time.perf_counter() - start:.1f}s)",
                  flush=True)
    return {t: cache.get(t) for t in texts}


# ----------------------------------------------------------------- metrics


def binary_metrics(true, predicted, ai_scores=None):
    """true/predicted in {'human','ai'}; ai_scores higher = more AI (for AUROC)."""
    from sklearn.metrics import accuracy_score, f1_score, roc_auc_score

    human = [p for t, p in zip(true, predicted) if t == "human"]
    ai = [p for t, p in zip(true, predicted) if t == "ai"]
    return {
        "accuracy": accuracy_score(true, predicted),
        "macro_f1": f1_score(true, predicted, labels=list(BINARY), average="macro", zero_division=0),
        "auroc": roc_auc_score([t == "ai" for t in true], ai_scores) if ai_scores is not None else None,
        "human_false_positive_rate": sum(p == "ai" for p in human) / len(human),
        "ai_recall": sum(p == "ai" for p in ai) / len(ai),
        "n_human": len(human), "n_ai": len(ai),
    }


def fmt(value):
    return "" if value is None else f"{value:.6f}" if isinstance(value, float) else value


# ----------------------------------------------------------------- plots


def plot_confusions(matrices, path):
    import matplotlib.pyplot as plt
    from matplotlib.colors import Normalize

    fig, axes = plt.subplots(1, len(matrices), figsize=(5.6 * len(matrices), 4.8),
                             layout="constrained", squeeze=False)
    try:
        for ax, (condition, counts) in zip(axes[0], matrices.items()):
            pct = 100 * counts / counts.sum(axis=1, keepdims=True)
            image = ax.imshow(pct, cmap="Blues", norm=Normalize(0, 100))
            for a in range(2):
                for b in range(2):
                    ax.text(b, a, f"{counts[a, b]}\n{pct[a, b]:.0f}%", ha="center", va="center",
                            fontsize=11, color="white" if pct[a, b] > 60 else "black")
            ax.set_xticks(range(2), ["human", "AI"])
            ax.set_yticks(range(2), ["human (20)", "AI (60)"])
            ax.set(xlabel="Binoculars prediction", ylabel="True label", title=f"{condition} text")
        fig.colorbar(image, ax=axes, shrink=0.85, label="Row percentage")
        fig.suptitle("Binoculars (zero-shot) on 80 held-out résumés: counts and row percentages")
        fig.savefig(path, dpi=170)
    finally:
        plt.close(fig)


def plot_scores(rows, thresholds, labels, colors, short, path):
    import matplotlib.pyplot as plt
    import numpy as np

    conditions = list(dict.fromkeys(r["condition"] for r in rows))
    fig, axes = plt.subplots(1, len(conditions), figsize=(6.5 * len(conditions), 5),
                             layout="constrained", sharey=True, squeeze=False)
    rng = np.random.default_rng(0)
    try:
        for ax, condition in zip(axes[0], conditions):
            data = [[r["score"] for r in rows if r["condition"] == condition and r["true_class"] == l]
                    for l in labels]
            ax.boxplot(data, widths=0.5, showfliers=False, medianprops={"color": "black"})
            for k, (label, values) in enumerate(zip(labels, data), 1):
                ax.scatter(k + rng.uniform(-0.12, 0.12, len(values)), values, s=22,
                           color=colors[label], alpha=0.85, zorder=3)
            for name, value, style in (("low-fpr", thresholds["low-fpr"], "--"),
                                       ("accuracy", thresholds["accuracy"], ":")):
                ax.axhline(value, color="0.3", linestyle=style, linewidth=1,
                           label=f"{name} threshold {value:.3f}")
            ax.set_xticks(range(1, len(labels) + 1), [short[l] for l in labels])
            ax.set(title=f"{condition} text", ylabel="Binoculars score (lower = more AI-like)")
            ax.legend(fontsize=8, loc="upper right")
        fig.suptitle("Binoculars score by true class (20 documents per class)")
        fig.savefig(path, dpi=170)
    finally:
        plt.close(fig)


def plot_roc(curves, path):
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(5.6, 5.2), layout="constrained")
    try:
        for condition, (fpr, tpr, auc) in curves.items():
            ax.plot(fpr, tpr, linewidth=2, label=f"{condition} (AUROC {auc:.3f})")
        ax.plot([0, 1], [0, 1], color="0.6", linestyle="--", linewidth=1, label="chance")
        ax.set(xlabel="False-positive rate (human flagged as AI)", ylabel="AI recall",
               title="Binoculars ROC, human vs AI (60 AI, 20 human)", xlim=(0, 1), ylim=(0, 1.01))
        ax.legend(loc="lower right")
        fig.savefig(path, dpi=170)
    finally:
        plt.close(fig)


def plot_groups(rows, gid, threshold, mode, labels, colors, short, path):
    import matplotlib.pyplot as plt

    conditions = list(dict.fromkeys(r["condition"] for r in rows))
    order = sorted(gid, key=gid.get)
    fig, axes = plt.subplots(len(conditions), 1, figsize=(14, 4.4 * len(conditions)),
                             layout="constrained", sharex=True, squeeze=False)
    try:
        for ax, condition in zip(axes[:, 0], conditions):
            score = {(r["source_id"], r["true_class"]): r["score"]
                     for r in rows if r["condition"] == condition}
            for x, sid in enumerate(order):
                ys = [score[(sid, l)] for l in labels]
                ax.plot([x] * 4, ys, color="0.75", linewidth=1, zorder=1)
            for k, label in enumerate(labels):
                ax.scatter([x + (k - 1.5) * 0.08 for x in range(len(order))],
                           [score[(sid, label)] for sid in order], s=40, color=colors[label],
                           label=short[label], edgecolor="white", linewidth=0.5, zorder=3)
            ax.axhline(threshold, color="0.3", linestyle="--", linewidth=1,
                       label=f"{mode} threshold {threshold:.3f}")
            ax.set(title=f"{condition} text", ylabel="Binoculars score (lower = more AI-like)")
            ax.legend(fontsize=8, ncol=5, loc="upper right")
        axes[-1, 0].set_xticks(range(len(order)), [gid[s] for s in order])
        axes[-1, 0].set_xlabel("Source group (same G01–G20 labels as the Phase 4/5 figures)")
        fig.suptitle("Binoculars score for the four versions of each held-out résumé")
        fig.savefig(path, dpi=170)
    finally:
        plt.close(fig)


# ----------------------------------------------------------------- comparison


def encoder_comparison(binoculars_rows, items):
    """Binary human-vs-AI metrics for saved four-class predictions (read only)."""
    rows, notes = list(binoculars_rows), []
    test_keys = {(sid, label) for sid, label, _ in items}
    for name, path, model_col in (
            ("encoder", ENCODER_RUN / "test_predictions.csv", "model"),
            ("shape_shortcut", SHAPE_RUN / "shortcut_baseline_predictions.csv", None)):
        if not path.exists():
            notes.append(f"{path} not found; no {name} comparison")
            continue
        with path.open(newline="", encoding="utf-8") as f:
            saved = list(csv.DictReader(f))
        groups = defaultdict(list)
        for r in saved:
            groups[(r[model_col] if model_col else "shape_shortcut_baseline", r["condition"])].append(r)
        for (model, condition), preds in groups.items():
            keys = {(r["source_id"], r["true_label"]) for r in preds}
            if keys != test_keys:
                notes.append(f"{model} {condition}: predictions are not the same 80 test documents; skipped")
                continue
            true = ["human" if r["true_label"] == "human_original" else "ai" for r in preds]
            pred = ["human" if r["predicted_label"] == "human_original" else "ai" for r in preds]
            m = binary_metrics(true, pred)
            rows.append({"model": model, "condition": condition,
                         "method": "4-class prediction collapsed to human vs AI (trained)",
                         "threshold": "", **m,
                         "auroc_note": "not available: only hard predictions were saved"})
    return rows, notes


# ----------------------------------------------------------------- main


def main(argv=None):
    parser, args = parse_args(argv)
    if not args.allow_download:
        os.environ.setdefault("HF_HUB_OFFLINE", "1")
        os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
    out = args.out.resolve()
    for name in PROTECTED:
        root = (HERE / name).resolve()
        if out == root or root in out.parents:
            parser.error(f"--out {out} is inside {root}, which must not be modified")
    files = {name: out / name for name in (
        "binoculars_predictions.csv", "binoculars_binary_metrics.csv",
        "binoculars_confusion_matrix_original.csv", "binoculars_confusion_matrix_controlled.csv",
        "binoculars_score_by_class.csv", "comparison_to_encoders.csv", "phase7_summary.md",
        "run_info.json")}
    existing = [str(p) for p in files.values() if p.exists()]
    if existing and not args.overwrite:
        parser.error("Would overwrite (pass --overwrite):\n  " + "\n  ".join(existing))

    Binoculars, detector_module = import_binoculars(args.binoculars_repo)
    thresholds = {"low-fpr": detector_module.BINOCULARS_FPR_THRESHOLD,
                  "accuracy": detector_module.BINOCULARS_ACCURACY_THRESHOLD}
    official = (args.observer, args.performer) == (DEFAULT_OBSERVER, DEFAULT_PERFORMER) \
        and not args.float32 and args.max_tokens == 512

    import numpy as np
    from sklearn.metrics import confusion_matrix, roc_curve

    from heldout_embeddings import CLASS_COLORS
    from prepare_data import LABELS, write_csv
    from run_all import control_text

    short = {"human_original": "human", "light_ai_edit": "light AI",
             "heavy_ai_edit": "heavy AI", "ai_from_scratch": "AI from scratch"}
    items, excluded = load_test(args.dataset)
    gid, gid_source = group_labels(items)
    print(f"Test split: {len(items)} documents, {len(gid)} source groups; "
          f"{len(excluded)} unresolved groups excluded")
    texts = {"original": items}
    if "controlled" in args.conditions:
        texts["controlled"] = control_text({"test": items})["test"]
    texts = {c: texts[c] for c in args.conditions}

    settings = {"observer": args.observer, "performer": args.performer,
                "max_token_observed": args.max_tokens, "bfloat16": not args.float32}
    cache = ScoreCache(out / "score_cache.jsonl", settings)

    def make_detector():
        if not args.allow_download:
            check_models_cached([args.observer, args.performer])
        print(f"Loading Binoculars ({args.observer} / {args.performer}); this needs ~28 GB "
              "of memory for the default Falcon-7B pair", flush=True)
        return Binoculars(observer_name_or_path=args.observer,
                          performer_name_or_path=args.performer,
                          use_bfloat16=not args.float32,
                          max_token_observed=args.max_tokens, mode=args.mode)

    started = time.time()
    scores = score_all([t for c in texts for _, _, t in texts[c]], cache, make_detector)

    out.mkdir(parents=True, exist_ok=True)
    (out / "plots").mkdir(exist_ok=True)
    threshold = thresholds[args.mode]
    rows = []
    for condition, docs in texts.items():
        for sid, label, text in docs:
            entry = scores[text]
            rows.append({
                "condition": condition, "group_label": gid[sid], "source_id": sid,
                "true_class": label, "true_binary": "human" if label == LABELS[0] else "ai",
                "score": entry["score"],
                # identical rule to Binoculars.predict(): score < threshold -> AI
                "predicted_binary": "ai" if entry["score"] < threshold else "human",
                "predicted_low_fpr": "ai" if entry["score"] < thresholds["low-fpr"] else "human",
                "predicted_accuracy": "ai" if entry["score"] < thresholds["accuracy"] else "human",
                "tokens_total": entry["tokens_total"],
                "tokens_scored": None if entry["tokens_total"] is None
                else min(entry["tokens_total"], args.max_tokens),
                "truncated": None if entry["tokens_total"] is None
                else entry["tokens_total"] > args.max_tokens,
                "words": len(text.split()),
            })
    pred_cols = ("condition", "group_label", "source_id", "true_class", "true_binary", "score",
                 "predicted_binary", "predicted_low_fpr", "predicted_accuracy", "tokens_total",
                 "tokens_scored", "truncated", "words")
    write_csv(files["binoculars_predictions.csv"], pred_cols,
              [tuple(fmt(r[c]) if c == "score" else ("" if r[c] is None else r[c]) for c in pred_cols)
               for r in rows])

    metric_rows, matrices, curves = [], {}, {}
    for condition in texts:
        cond = [r for r in rows if r["condition"] == condition]
        true = [r["true_binary"] for r in cond]
        ai_scores = [-r["score"] for r in cond]  # lower Binoculars score = more AI
        for mode in ("low-fpr", "accuracy"):
            pred = [r["predicted_low_fpr" if mode == "low-fpr" else "predicted_accuracy"] for r in cond]
            m = binary_metrics(true, pred, ai_scores)
            per_class = {f"recall_{l}": sum(r[f"predicted_{mode.replace('-', '_')}"] == "ai"
                                            for r in cond if r["true_class"] == l) / 20
                         for l in LABELS[1:]}
            metric_rows.append({"model": "binoculars", "condition": condition,
                                "method": f"zero-shot, built-in {mode} threshold"
                                          + (" (selected)" if mode == args.mode else ""),
                                "threshold": thresholds[mode], **m, **per_class})
        counts = confusion_matrix(true, [r["predicted_binary"] for r in cond], labels=list(BINARY))
        matrices[condition] = counts
        name = f"binoculars_confusion_matrix_{condition}.csv"
        if name in files:
            write_csv(files[name], ("true \\ predicted", *BINARY, *(f"row_pct_{b}" for b in BINARY)),
                      [(t, *counts[i], *(f"{100 * x / counts[i].sum():.1f}" for x in counts[i]))
                       for i, t in enumerate(BINARY)])
        fpr, tpr, _ = roc_curve([t == "ai" for t in true], ai_scores)
        curves[condition] = (fpr, tpr, next(r["auroc"] for r in metric_rows
                                            if r["condition"] == condition))
    metric_cols = ("model", "condition", "method", "threshold", "accuracy", "macro_f1", "auroc",
                   "human_false_positive_rate", "ai_recall", "recall_light_ai_edit",
                   "recall_heavy_ai_edit", "recall_ai_from_scratch", "n_human", "n_ai")
    write_csv(files["binoculars_binary_metrics.csv"], metric_cols,
              [tuple(fmt(r.get(c)) for c in metric_cols) for r in metric_rows])

    class_rows = []
    for condition in texts:
        for label in LABELS:
            values = np.array([r["score"] for r in rows
                               if r["condition"] == condition and r["true_class"] == label])
            flagged = sum(r["predicted_binary"] == "ai" for r in rows
                          if r["condition"] == condition and r["true_class"] == label)
            class_rows.append((condition, label, "human" if label == LABELS[0] else "ai",
                               len(values), *(f"{v:.6f}" for v in (
                                   values.mean(), values.std(ddof=1), np.median(values),
                                   values.min(), values.max())),
                               flagged, f"{flagged / len(values):.3f}"))
    write_csv(files["binoculars_score_by_class.csv"],
              ("condition", "class", "binary", "n", "mean_score", "std_score", "median_score",
               "min_score", "max_score", "predicted_ai", "share_predicted_ai"), class_rows)

    selected = [r for r in metric_rows if r["method"].endswith("(selected)")]
    comparison, notes = encoder_comparison(selected, items)
    comp_cols = ("model", "condition", "method", "threshold", "accuracy", "macro_f1", "auroc",
                 "human_false_positive_rate", "ai_recall", "n_human", "n_ai", "auroc_note")
    write_csv(files["comparison_to_encoders.csv"], comp_cols,
              [tuple(fmt(r.get(c)) for c in comp_cols) for r in comparison])

    plots = out / "plots"
    plot_confusions(matrices, plots / "binoculars_confusion_matrices.png")
    plot_scores(rows, thresholds, LABELS, CLASS_COLORS, short, plots / "binoculars_score_by_class.png")
    plot_roc(curves, plots / "binoculars_roc.png")
    plot_groups(rows, gid, threshold, args.mode, LABELS, CLASS_COLORS, short,
                plots / "binoculars_score_by_source_group.png")

    run_info = {
        "binoculars_source": "https://github.com/ahans30/Binoculars",
        "binoculars_module": str(Path(detector_module.__file__).resolve()),
        **settings, "mode": args.mode, "thresholds": thresholds,
        "official_configuration": official,
        "device": "cuda" if _cuda() else "cpu (Binoculars uses CUDA when available, else CPU)",
        "test_documents": len(items), "source_groups": len(gid),
        "excluded_groups": sorted(excluded), "group_labels": gid_source,
        "conditions": list(texts), "trained": False, "openai_api_calls": 0,
        "scoring_seconds_this_run": round(time.time() - started, 1),
        "python": platform.python_version(), "versions": _versions(),
        "comparison_notes": notes,
    }
    files["run_info.json"].write_text(json.dumps(run_info, indent=2) + "\n", encoding="utf-8")
    write_summary(files["phase7_summary.md"], metric_rows, class_rows, comparison, notes, run_info,
                  rows, args.mode)

    for r in metric_rows:
        print(f"{r['condition']:<10} {r['method']:<45} acc {r['accuracy']:.3f}  "
              f"macro-F1 {r['macro_f1']:.3f}  AUROC {r['auroc']:.3f}  "
              f"human FPR {r['human_false_positive_rate']:.3f}  AI recall {r['ai_recall']:.3f}")
    if not official:
        print("WARNING: non-official configuration; the built-in thresholds were calibrated for "
              "Falcon-7B / Falcon-7B-Instruct at bfloat16 with 512 tokens.")
    print("\nOutputs:")
    for path in sorted(p for p in out.rglob("*") if p.is_file() and p.name != "score_cache.jsonl"):
        print(f"  {path}")
    return files


def _cuda():
    try:
        import torch
        return torch.cuda.is_available()
    except ImportError:
        return False


def _versions():
    from importlib.metadata import PackageNotFoundError, version
    found = {}
    for name in ("torch", "transformers", "accelerate", "scikit-learn", "Binoculars"):
        try:
            found[name] = version(name)
        except PackageNotFoundError:
            found[name] = None
    return found


def write_summary(path, metric_rows, class_rows, comparison, notes, info, rows, mode):
    sel = {r["condition"]: r for r in metric_rows if r["method"].endswith("(selected)")}
    lines = ["# Phase 7: Binoculars zero-shot detector", "",
             f"Official Binoculars ({info['observer']} observer, {info['performer']} performer, "
             f"{info['max_token_observed']} tokens, {'bfloat16' if info['bfloat16'] else 'float32'}), "
             f"not trained or tuned. Built-in `{mode}` threshold {info['thresholds'][mode]:.4f}: "
             "score below it means AI. Evaluated as binary human vs AI on the reviewed held-out "
             f"test split: {info['test_documents']} documents from {info['source_groups']} source "
             f"groups (20 human, 60 AI); {len(info['excluded_groups'])} unresolved groups excluded. "
             "No OpenAI API calls.", ""]
    if not info["official_configuration"]:
        lines += ["**Non-official configuration:** the built-in thresholds were calibrated for the "
                  "Falcon-7B pair at bfloat16 with 512 tokens, so predictions here are not the "
                  "official detector's.", ""]
    truncated = [r for r in rows if r["truncated"]]
    if rows and rows[0]["tokens_total"] is not None:
        lines += [f"Binoculars reads only the first {info['max_token_observed']} tokens: "
                  f"{len(truncated)} of {len(rows)} scored documents were longer and were truncated.", ""]

    lines += ["## Binary results", "",
              "| text | threshold | accuracy | macro-F1 | AUROC | human FPR | AI recall | light / heavy / scratch recall |",
              "|---|---|---|---|---|---|---|---|"]
    for r in metric_rows:
        lines.append(f"| {r['condition']} | {r['method'].split('built-in ')[1]} | {r['accuracy']:.3f} | "
                     f"{r['macro_f1']:.3f} | {r['auroc']:.3f} | {r['human_false_positive_rate']:.3f} | "
                     f"{r['ai_recall']:.3f} | {r['recall_light_ai_edit']:.2f} / "
                     f"{r['recall_heavy_ai_edit']:.2f} / {r['recall_ai_from_scratch']:.2f} |")
    lines += ["", "AUROC does not depend on the threshold. With 20 human documents, one false "
              "positive moves the human FPR by 0.05.", "",
              "## Mean score by class (lower = more AI-like)", "",
              "| text | human | light AI | heavy AI | AI from scratch |", "|---|---|---|---|---|"]
    for condition in sel:
        means = {r[1]: float(r[4]) for r in class_rows if r[0] == condition}
        lines.append(f"| {condition} | " + " | ".join(f"{means[l]:.3f}" for l in
                     ("human_original", "light_ai_edit", "heavy_ai_edit", "ai_from_scratch")) + " |")

    lines += ["", "## Comparison (binary human vs AI)", ""]
    others = [r for r in comparison if r["model"] != "binoculars"]
    if others:
        lines += ["Encoder and shape-baseline rows collapse their saved four-class test predictions "
                  "to human vs AI. They were trained on this dataset; Binoculars was not. Only hard "
                  "predictions were saved for them, so their AUROC is unavailable.", "",
                  "| model | text | accuracy | macro-F1 | AUROC | human FPR | AI recall |",
                  "|---|---|---|---|---|---|---|"]
        for r in comparison:
            auc = f"{r['auroc']:.3f}" if r.get("auroc") is not None else "n/a"
            lines.append(f"| {r['model']} | {r['condition']} | {r['accuracy']:.3f} | "
                         f"{r['macro_f1']:.3f} | {auc} | {r['human_false_positive_rate']:.3f} | "
                         f"{r['ai_recall']:.3f} |")
    else:
        lines.append("No saved encoder predictions were found, so the comparison is limited to "
                     "Binoculars' standalone metrics.")
    for note in notes:
        lines.append(f"- {note}")
    lines += ["", "Caveats: 20 human and 60 AI documents give wide confidence intervals; the AI "
              "classes are mostly edits of human résumés, which zero-shot detectors are not "
              "designed for; résumé text (lists, fragments, redaction markers) is far from the "
              "news/essay text Binoculars was calibrated on.", ""]
    path.write_text("\n".join(lines), encoding="utf-8")


if __name__ == "__main__":
    main()
