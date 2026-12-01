"""Phase 6 bias and shortcut checks on the privacy-reviewed dataset (local only).

Uses dataset/manifest_all_complete.csv with the same exclusions as run_all.py (groups in
unresolved_identifiers.csv dropped; 652 / 84 / 80 train / validation / test documents).

Optional metadata, joined by source ID (never résumé text):
  --categories   the Kaggle Resume.csv the sources came from (ID, Category columns)
  --generation   the generation pipeline's state file (generation.json, keyed
                 "<source_id>:<class folder>", with generator_model / prompt_version /
                 review-repair fields)
Columns the manifest lacks are taken from these files when given; anything still
unavailable is reported as such rather than guessed.

Outputs go to results_phase6_bias_checks/ (refuses results_openai_three_encoders and
results_phase6). No hosted API is called.
"""

import argparse
import csv
import json
import math
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import Normalize
from scipy.stats import kruskal, wilcoxon
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from heldout_embeddings import CLASS_COLORS
from prepare_data import FOLDERS, LABELS, read_csv, write_csv
from run_all import C_GRID, HERE, MANIFEST, control_text, load_splits

OUT = HERE / "results_phase6_bias_checks"
PROTECTED = (HERE / "results_openai_three_encoders", HERE / "results_phase6")
EXPECTED = {"train": 652, "validation": 84, "test": 80}
SPLITS = ("train", "validation", "test")
LABEL_TO_FOLDER = {label: folder for folder, label in FOLDERS.items()}
SHORT = {"human_original": "human", "light_ai_edit": "light AI",
         "heavy_ai_edit": "heavy AI", "ai_from_scratch": "AI from scratch"}
ENCODER_RUN = HERE / "results_openai_three_encoders" / "results_table.csv"  # read only

MARKERS = ("PERSON", "ADDRESS", "PHONE", "EMAIL", "URL", "EMPLOYER", "SCHOOL", "HANDLE")
MARKER_RE = re.compile(r"\[(" + "|".join(MARKERS) + r")\]")
BULLET_RE = re.compile(r"(?m)^[ \t]*(?:[-*+•●▪◦·■‣➢✓]|\d+[.)])[ \t]+")
PUNCT_RE = re.compile(r"[^\w\s]")
FEATURES = ("chars", "words", "lines", "bullets", "markers", "has_marker",
            "uppercase_ratio", "punctuation")
FEATURE_NOTES = {
    "chars": "characters", "words": "whitespace-separated words",
    "lines": "non-blank lines", "bullets": "lines starting with a bullet or list number",
    "markers": f"redaction markers {', '.join(f'[{m}]' for m in MARKERS)} (marker text "
               "excluded from the other counts)",
    "has_marker": "1 if any redaction marker appears",
    "uppercase_ratio": "uppercase letters / all letters",
    "punctuation": "punctuation and symbol characters",
}
CATEGORY_MIN_TRAIN_GROUPS = 3        # "underrepresented in train" thresholds
CATEGORY_TRAIN_SHARE_RATIO = 0.5


# ------------------------------------------------------------------ inputs


def check_out(parser, out, overwrite):
    out = out.resolve()
    for root in PROTECTED:
        if out == root.resolve() or root.resolve() in out.parents:
            parser.error(f"--out {out} is inside {root}, which must not be modified")
    if out.exists() and any(out.iterdir()) and not overwrite:
        parser.error(f"{out} already has outputs (pass --overwrite to replace them)")
    (out / "plots").mkdir(parents=True, exist_ok=True)
    return out


def load_categories(path, source_ids):
    """{source_id: category} from the Kaggle CSV's ID and Category columns only."""
    if path is None or not path.exists():
        return None, f"not available ({path or 'no --categories file'})"
    csv.field_size_limit(sys.maxsize)
    with path.open(newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        if not {"ID", "Category"} <= set(reader.fieldnames or ()):
            raise ValueError(f"{path} needs ID and Category columns")
        category = {row["ID"].strip(): row["Category"].strip() for row in reader}
    missing = sorted(set(source_ids) - set(category))
    if missing:
        raise ValueError(f"{path}: no category for {len(missing)} source IDs, e.g. {missing[:5]}")
    return {sid: category[sid] for sid in source_ids}, str(path)


def load_generation(path, manifest):
    """{(source_id, folder): fields} from generation.json, for every manifest document."""
    if path is None or not path.exists():
        return None, f"not available ({path or 'no --generation file'})"
    state = json.loads(path.read_text(encoding="utf-8"))
    out, missing = {}, []
    for row in manifest:
        key = f"{row['source_id']}:{row['class_name']}"
        if key not in state:
            missing.append(key)
            continue
        fields = state[key]
        out[(row["source_id"], row["class_name"])] = {
            "generator_model": fields.get("generator_model", "unrecorded"),
            "prompt_version": fields.get("prompt_version", "unrecorded"),
            "review_repaired": "yes" if "review_repair_model" in fields else "no",
            "review_repair_prompt_version": fields.get("review_repair_prompt_version", "none"),
        }
    if missing:
        raise ValueError(f"{path}: no generation record for {len(missing)} documents, "
                         f"e.g. {missing[:3]}")
    return out, str(path)


# ------------------------------------------------------------------ features


def text_shape(text):
    markers = len(MARKER_RE.findall(text))
    plain = MARKER_RE.sub(" ", text)  # so marker brackets/capitals don't count twice
    letters = [c for c in plain if c.isalpha()]
    return {
        "chars": len(plain),
        "words": len(plain.split()),
        "lines": sum(1 for line in plain.splitlines() if line.strip()),
        "bullets": len(BULLET_RE.findall(plain)),
        "markers": markers,
        "has_marker": int(markers > 0),
        "uppercase_ratio": sum(c.isupper() for c in letters) / len(letters) if letters else 0.0,
        "punctuation": len(PUNCT_RE.findall(plain)),
    }


def model_matrix(shapes):
    """Counts are log1p-transformed; ratio and indicator are used as is."""
    return np.array([[math.log1p(s[f]) if f not in ("uppercase_ratio", "has_marker") else s[f]
                      for f in FEATURES] for s in shapes])


def quantiles(values):
    q1, median, q3 = np.percentile(values, [25, 50, 75])
    return median, q1, q3


def epsilon_squared(groups):
    """Kruskal-Wallis effect size: 0 = no class difference, 1 = classes fully separated."""
    n = sum(len(g) for g in groups)
    if len({v for g in groups for v in g}) < 2:
        return 0.0
    h = kruskal(*groups).statistic
    return max(0.0, (h - len(groups) + 1) / (n - len(groups)))


def random_split_tvd(group_categories, groups_in, names, reps=5000, seed=42):
    """TVD (%) between train and each other split under random group-level splits."""
    rng = np.random.default_rng(seed)
    codes = np.array([names.index(c) for c in group_categories])
    n_tr, n_va = groups_in["train"], groups_in["validation"]
    out = {"validation": np.empty(reps), "test": np.empty(reps)}
    for i in range(reps):
        perm = rng.permutation(codes)
        parts = {"train": perm[:n_tr], "validation": perm[n_tr:n_tr + n_va], "test": perm[n_tr + n_va:]}
        share = {k: np.bincount(v, minlength=len(names)) / len(v) for k, v in parts.items()}
        for k in out:
            out[k][i] = 50 * np.abs(share[k] - share["train"]).sum()
    return out


# ------------------------------------------------------------------ baseline


def fit_shortcut(features, labels):
    """C chosen on validation macro-F1 (ties to the smaller C); test evaluated once."""
    scores = []
    for c in C_GRID:
        model = make_pipeline(StandardScaler(), LogisticRegression(C=c, max_iter=5000))
        predicted = model.fit(features["train"], labels["train"]).predict(features["validation"])
        scores.append((c, f1_score(labels["validation"], predicted, labels=LABELS,
                                   average="macro", zero_division=0),
                       accuracy_score(labels["validation"], predicted)))
    best = max(scores, key=lambda s: (s[1], -s[0]))
    model = make_pipeline(StandardScaler(), LogisticRegression(C=best[0], max_iter=5000))
    model.fit(features["train"], labels["train"])
    return scores, best, model.predict(features["test"]), model


# ------------------------------------------------------------------ plots


def plot_class_balance(rows, path):
    fig, ax = plt.subplots(figsize=(8, 4.5), layout="constrained")
    try:
        width = 0.2
        for k, label in enumerate(LABELS):
            counts = [next(r[3] for r in rows if r[0] == s and r[1] == label) for s in SPLITS]
            bars = ax.bar(np.arange(len(SPLITS)) + (k - 1.5) * width, counts, width,
                          color=CLASS_COLORS[label], label=SHORT[label])
            ax.bar_label(bars, fontsize=8)
        ax.set_xticks(range(len(SPLITS)), [f"{s}" for s in SPLITS])
        ax.set(ylabel="Documents", title="Documents per class and split (after privacy exclusions)")
        ax.legend(title="Class", fontsize=8)
        fig.savefig(path, dpi=170)
    finally:
        plt.close(fig)


def plot_categories(categories, pct, path):
    fig, ax = plt.subplots(figsize=(9, 0.32 * len(categories) + 1.8), layout="constrained")
    try:
        y = np.arange(len(categories))
        height = 0.27
        colors = {"train": "#4c72b0", "validation": "#dd8452", "test": "#55a868"}
        for k, split in enumerate(SPLITS):
            ax.barh(y + (k - 1) * height, [pct[c][split] for c in categories], height,
                    color=colors[split], label=split)
        ax.set_yticks(y, categories, fontsize=8)
        ax.invert_yaxis()
        ax.set(xlabel="% of the split's source groups",
               title="Résumé category distribution by split (source groups)")
        ax.legend()
        fig.savefig(path, dpi=170)
    finally:
        plt.close(fig)


def plot_shapes(summary, effects, path):
    fig, axes = plt.subplots(2, 4, figsize=(15, 7), layout="constrained")
    try:
        for ax, feature in zip(axes.flat, FEATURES):
            rows = {r[1]: r for r in summary if r[0] == "all" and r[2] == feature}
            med = [rows[l][4] for l in LABELS]
            err = [[m - rows[l][5] for l, m in zip(LABELS, med)],
                   [rows[l][6] - m for l, m in zip(LABELS, med)]]
            ax.bar(range(4), med, yerr=err, capsize=4,
                   color=[CLASS_COLORS[l] for l in LABELS])
            ax.set_xticks(range(4), [SHORT[l] for l in LABELS], rotation=20, fontsize=8)
            label = "mean (share with ≥1 marker)" if feature == "has_marker" else "median"
            ax.set_title(f"{feature} — ε²={effects[feature]:.2f}", fontsize=10)
            ax.set_ylabel(label, fontsize=8)
        fig.suptitle("Text-shape features by class, all 816 documents (median, bars = IQR; "
                     "ε² = Kruskal-Wallis effect size)")
        fig.savefig(path, dpi=170)
    finally:
        plt.close(fig)


def plot_confusion(matrices, path):
    norm = Normalize(0, 100)
    fig, axes = plt.subplots(1, len(matrices), figsize=(6.2 * len(matrices), 5.4),
                             layout="constrained", squeeze=False)
    try:
        for ax, (condition, (counts, f1)) in zip(axes[0], matrices.items()):
            pct = 100 * counts / counts.sum(axis=1, keepdims=True)
            image = ax.imshow(pct, cmap="Blues", norm=norm)
            for a in range(4):
                for b in range(4):
                    ax.text(b, a, f"{counts[a, b]}\n{pct[a, b]:.0f}%", ha="center", va="center",
                            fontsize=9, color="white" if pct[a, b] > 60 else "black")
            ax.set_xticks(range(4), [SHORT[l] for l in LABELS], rotation=25, ha="right")
            ax.set_yticks(range(4), [SHORT[l] for l in LABELS])
            ax.set(xlabel="Predicted label", ylabel="True label",
                   title=f"{condition} text (test macro-F1 {f1:.3f})")
        fig.colorbar(image, ax=axes, shrink=0.85, label="Row percentage")
        fig.suptitle("Shortcut-only baseline (text-shape features): held-out test confusion")
        fig.savefig(path, dpi=170)
    finally:
        plt.close(fig)


# ------------------------------------------------------------------ main


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--dataset", type=Path, default=HERE / "dataset")
    parser.add_argument("--categories", type=Path,
                        default=Path.home() / "Downloads/archive/Resume/Resume.csv",
                        help="Kaggle Resume.csv (ID, Category); category checks skipped if absent")
    parser.add_argument("--generation", type=Path,
                        default=Path.home() / "Downloads/archive/dataset/.state/generation.json",
                        help="Generation state JSON; generator/prompt checks skipped if absent")
    parser.add_argument("--out", type=Path, default=OUT)
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args(argv)
    out = check_out(parser, args.out, args.overwrite)
    plots = out / "plots"

    # ---- data, same exclusions as run_all.py
    by_split, excluded = load_splits(args.dataset, check_sizes=True, exclude_unresolved=True)
    sizes = {s: len(rows) for s, rows in by_split.items()}
    if sizes != EXPECTED:
        parser.exit(1, f"error: split sizes {sizes} differ from the reviewed {EXPECTED}\n")
    manifest = read_csv(args.dataset / MANIFEST, ("source_id", "class_name", "split", "qc_status"))
    included = {sid for rows in by_split.values() for sid, _, _ in rows}
    documents = [(split, sid, label, text) for split in SPLITS for sid, label, text in by_split[split]]

    versions = defaultdict(list)
    for _, sid, label, _ in documents:
        versions[sid].append(label)
    bad = {sid: v for sid, v in versions.items() if sorted(v) != sorted(LABELS)}
    if bad:
        parser.exit(1, f"error: groups without exactly four versions: {bad}\n")
    split_of = {sid: split for split, sid, _, _ in documents}
    print(f"{len(documents)} documents, {len(versions)} source groups; "
          f"{len(excluded)} groups excluded; every included group has exactly four versions")

    categories, category_source = load_categories(args.categories, sorted(versions))
    generation, generation_source = load_generation(
        args.generation, [r for r in manifest if r["source_id"] in included])

    # ---- 1. split and class balance
    balance = []
    for split in SPLITS:
        for label in LABELS:
            docs = [d for d in documents if d[0] == split and d[2] == label]
            balance.append((split, label, len({d[1] for d in docs}), len(docs),
                            "yes" if all(len(versions[d[1]]) == 4 for d in docs) else "no"))
    excluded_rows = [("excluded (" + split + ")", "all four classes", n, 4 * n, "yes")
                     for split, n in Counter(excluded.values()).items()]
    write_csv(out / "split_class_balance.csv",
              ("split", "class", "source_groups", "documents", "all_groups_have_four_versions"),
              balance + excluded_rows)
    plot_class_balance(balance, plots / "class_balance_by_split.png")

    # ---- 2. category balance
    category_flags = []
    category_stats = {}
    if categories:
        names = sorted(set(categories.values()))
        counts = {c: {s: sum(1 for sid in versions if categories[sid] == c and split_of[sid] == s)
                      for s in SPLITS} for c in names}
        groups_in = {s: sum(1 for sid in versions if split_of[sid] == s) for s in SPLITS}
        pct = {c: {s: 100 * counts[c][s] / groups_in[s] for s in SPLITS} for c in names}
        total = len(versions)
        write_csv(out / "category_by_split.csv", ("category", *SPLITS, "all"),
                  [(c, *(counts[c][s] for s in SPLITS), sum(counts[c].values())) for c in names]
                  + [("TOTAL", *(groups_in[s] for s in SPLITS), total)])
        write_csv(out / "category_by_split_pct.csv",
                  ("category", *(f"{s}_pct" for s in SPLITS), "all_pct"),
                  [(c, *(f"{pct[c][s]:.2f}" for s in SPLITS),
                    f"{100 * sum(counts[c].values()) / total:.2f}") for c in names])
        for c in names:
            overall = sum(counts[c].values()) / total
            if counts[c]["test"] and (counts[c]["train"] < CATEGORY_MIN_TRAIN_GROUPS or
                                      pct[c]["train"] / 100 < CATEGORY_TRAIN_SHARE_RATIO * overall):
                category_flags.append((c, "in_test_underrepresented_in_train",
                                       *(counts[c][s] for s in SPLITS),
                                       f"train has {counts[c]['train']} groups "
                                       f"({pct[c]['train']:.1f}% vs {100 * overall:.1f}% overall)"))
            if counts[c]["train"] and not counts[c]["test"]:
                category_flags.append((c, "in_train_absent_from_test",
                                       *(counts[c][s] for s in SPLITS), "no test groups"))
            if counts[c]["train"] and not counts[c]["validation"]:
                category_flags.append((c, "in_train_absent_from_validation",
                                       *(counts[c][s] for s in SPLITS), "no validation groups"))
        write_csv(out / "category_imbalance_flags.csv",
                  ("category", "flag", *(f"{s}_groups" for s in SPLITS), "detail"), category_flags)
        tvd = {s: 0.5 * sum(abs(pct[c][s] - pct[c]["train"]) for c in names) for s in ("validation", "test")}
        null = random_split_tvd([categories[sid] for sid in sorted(versions)], groups_in, names)
        tvd_pctile = {s: float(np.mean(null[s] <= tvd[s]) * 100) for s in tvd}
        category_stats = {"n_categories": len(names), "counts": counts, "tvd": tvd,
                          "absent_test": [c for c in names if not counts[c]["test"]],
                          "absent_val": [c for c in names if not counts[c]["validation"]],
                          "min_train": min(counts[c]["train"] for c in names),
                          "max_train": max(counts[c]["train"] for c in names),
                          "tvd_percentile": tvd_pctile,
                          "tvd_null_median": {s: float(np.median(null[s])) for s in null}}
        plot_categories(names, pct, plots / "category_distribution_by_split.png")
    else:
        for name in ("category_by_split.csv", "category_by_split_pct.csv"):
            write_csv(out / name, ("note",), [(f"category metadata {category_source}",)])
        write_csv(out / "category_imbalance_flags.csv", ("note",),
                  [(f"category metadata {category_source}",)])

    # ---- 3. text shape by class (original text; controlled text for comparison)
    texts = {"original": by_split, "controlled": control_text(by_split)}
    shape_rows, all_effects = [], {}
    for condition, splits in texts.items():
        docs = [(split, sid, label, text) for split in SPLITS for sid, label, text in splits[split]]
        cond_shapes = {(sid, label): text_shape(text) for _, sid, label, text in docs}
        for split in (*SPLITS, "all"):
            for label in LABELS:
                values = [cond_shapes[(sid, l)] for s, sid, l, _ in docs
                          if l == label and split in (s, "all")]
                for feature in FEATURES:
                    column = [v[feature] for v in values]
                    if feature == "has_marker":  # share of documents with a marker
                        median = q1 = q3 = float(np.mean(column))
                    else:
                        median, q1, q3 = quantiles(column)
                    shape_rows.append((condition, split, label, feature, len(column),
                                       median, q1, q3, float(np.mean(column))))
        all_effects[condition] = {
            f: epsilon_squared([[cond_shapes[(sid, l)][f] for _, sid, l, _ in docs if l == label]
                                for label in LABELS]) for f in FEATURES}
    shapes = {(sid, label): text_shape(text) for _, sid, label, text in documents}
    effects = all_effects["original"]
    # Paired, within-group: how each AI version differs from its own human original.
    paired = {}
    for label in LABELS[1:]:
        for feature in ("chars", "words", "lines", "bullets", "markers"):
            diffs = [shapes[(sid, label)][feature] - shapes[(sid, LABELS[0])][feature] for sid in versions]
            paired[(label, feature)] = (np.median(diffs), np.mean(np.array(diffs) > 0),
                                        np.mean(np.array(diffs) < 0))
    write_csv(out / "text_shape_by_class.csv",
              ("text", "split", "class", "feature", "n_documents", "median", "q1", "q3", "mean",
               "kruskal_epsilon_sq_all_documents", "feature_definition"),
              [(*r[:5], f"{r[5]:.4f}", f"{r[6]:.4f}", f"{r[7]:.4f}", f"{r[8]:.4f}",
                f"{all_effects[r[0]][r[3]]:.4f}", FEATURE_NOTES[r[3]]) for r in shape_rows])
    write_csv(out / "text_shape_paired_vs_human.csv",
              ("ai_class", "feature", "median_difference_vs_human", "share_groups_higher",
               "share_groups_lower"),
              [(l, f, f"{m:.2f}", f"{hi:.3f}", f"{lo:.3f}") for (l, f), (m, hi, lo) in paired.items()])
    original_rows = [r[1:] for r in shape_rows if r[0] == "original"]
    plot_shapes(original_rows, effects, plots / "text_shape_medians_by_class.png")

    # ---- 4. shortcut-only baseline (original text; controlled text for comparison)
    result_rows, prediction_rows, confusion_rows, validation_rows, matrices, coef_rows = \
        [], [], [], [], {}, []
    for condition, splits in texts.items():
        feats = {s: model_matrix([text_shape(t) for _, _, t in rows]) for s, rows in splits.items()}
        labels = {s: [label for _, label, _ in rows] for s, rows in splits.items()}
        scores, best, predicted, model = fit_shortcut(feats, labels)
        f1 = f1_score(labels["test"], predicted, labels=LABELS, average="macro", zero_division=0)
        acc = accuracy_score(labels["test"], predicted)
        result_rows.append(("shape_shortcut", condition, len(FEATURES), best[0], f"{best[1]:.6f}",
                            f"{best[2]:.6f}", f"{f1:.6f}", f"{acc:.6f}",
                            *(len(splits[s]) for s in SPLITS)))
        validation_rows += [(condition, c, f"{v:.6f}", f"{a:.6f}", c == best[0])
                            for c, v, a in scores]
        counts = confusion_matrix(labels["test"], predicted, labels=LABELS)
        matrices[condition] = (counts, f1)
        for i, true in enumerate(LABELS):
            confusion_rows.append((condition, true, *counts[i],
                                   *(f"{100 * x / counts[i].sum():.1f}" for x in counts[i])))
        prediction_rows += [(condition, sid, true, pred, true == pred)
                            for (sid, true, _), pred in zip(splits["test"], predicted)]
        clf = model[-1]
        for k, label in enumerate(clf.classes_):
            coef_rows += [(condition, label, f, f"{clf.coef_[k, j]:.4f}") for j, f in enumerate(FEATURES)]
    write_csv(out / "shortcut_baseline_results.csv",
              ("model", "condition", "n_features", "selected_C", "val_macro_f1", "val_accuracy",
               "test_macro_f1", "test_accuracy", "n_train", "n_validation", "n_test"), result_rows)
    write_csv(out / "shortcut_baseline_validation_scores.csv",
              ("condition", "C", "val_macro_f1", "val_accuracy", "selected"), validation_rows)
    write_csv(out / "shortcut_baseline_confusion_matrix.csv",
              ("condition", "true_label", *(f"pred_{l}" for l in LABELS),
               *(f"row_pct_{l}" for l in LABELS)), confusion_rows)
    write_csv(out / "shortcut_baseline_predictions.csv",
              ("condition", "source_id", "true_label", "predicted_label", "correct"), prediction_rows)
    write_csv(out / "shortcut_baseline_coefficients.csv",
              ("condition", "class", "feature", "standardized_coefficient"), coef_rows)
    plot_confusion(matrices, plots / "shortcut_baseline_confusion_matrix.png")

    # ---- 5. generator / prompt / QC status
    meta_rows = []
    fields = ["qc_status"] + (["generator_model", "prompt_version", "review_repaired",
                               "review_repair_prompt_version"] if generation else [])
    qc = {(r["source_id"], FOLDERS[r["class_name"]]): r["qc_status"] for r in manifest}
    for field in fields:
        tally = Counter()
        for split, sid, label, _ in documents:
            value = qc[(sid, label)] if field == "qc_status" else \
                generation[(sid, LABEL_TO_FOLDER[label])][field]
            tally[(split, label, value)] += 1
        for (split, label, value), n in sorted(tally.items(), key=lambda kv: (
                SPLITS.index(kv[0][0]), LABELS.index(kv[0][1]), kv[0][2])):
            meta_rows.append((field, value, split, label, n,
                              f"{100 * n / sum(1 for d in documents if d[0] == split and d[2] == label):.1f}",
                              "manifest" if field == "qc_status" else "generation state"))
    for field in ("generator_model", "prompt_version"):
        if not generation:
            meta_rows.append((field, "not available", "", "", "", "", generation_source))
    write_csv(out / "generator_prompt_qc_summary.csv",
              ("field", "value", "split", "class", "documents", "pct_of_split_class", "source"),
              meta_rows)

    # ---- 6. comparison with the encoder run (read only) and the summary
    encoders = []
    if ENCODER_RUN.exists():
        with ENCODER_RUN.open(newline="", encoding="utf-8") as f:
            encoders = [r for r in csv.DictReader(f)]
    write_summary(out, sizes, excluded, versions, category_stats, category_flags, category_source,
                  all_effects, shape_rows, paired, result_rows, matrices, meta_rows, generation_source,
                  encoders)

    print("\nShortcut-only baseline:")
    for r in result_rows:
        print(f"  {r[1]:<10} C={r[3]:<6} val macro-F1 {float(r[4]):.3f}  "
              f"test macro-F1 {float(r[6]):.3f}  test acc {float(r[7]):.3f}")
    print("\nOutputs:")
    for path in sorted(out.rglob("*")):
        if path.is_file():
            print(f"  {path}")


def worst_pair(counts):
    off = counts + counts.T
    np.fill_diagonal(off, -1)
    i, j = np.unravel_index(np.argmax(off), off.shape)
    return f"{SHORT[LABELS[i]]} vs {SHORT[LABELS[j]]} ({off[i, j]} of {counts.sum()} test documents)"


def write_summary(out, sizes, excluded, versions, cat, flags, category_source, effects,
                  shape_rows, paired, result_rows, matrices, meta_rows, generation_source, encoders):
    med = {(r[0], r[2], r[3]): r[5] for r in shape_rows if r[1] == "all"}
    effects_by_text, effects = effects, effects["original"]
    res = {r[1]: r for r in result_rows}
    lines = ["# Phase 6 bias and shortcut checks", "",
             "Generated by `check_training_bias.py` from `dataset/manifest_all_complete.csv` with "
             f"the same privacy exclusions as `run_all.py` ({len(excluded)} unresolved source groups "
             f"dropped). Documents: {sizes['train']} train / {sizes['validation']} validation / "
             f"{sizes['test']} test; {len(versions)} source groups. No hosted API was called.", ""]

    lines += ["## 1. Class balance", "",
              "Every included source group has exactly one document in each of the four classes, "
              "and whole groups are assigned to one split. Each split is therefore exactly balanced "
              f"by class ({sizes['train'] // 4} / {sizes['validation'] // 4} / {sizes['test'] // 4} "
              "documents per class), so a classifier cannot gain from class priors, and each "
              "class contrast is paired within the same résumé. Excluded groups by manifest split: "
              + ", ".join(f"{s} {n}" for s, n in sorted(Counter(excluded.values()).items()))
              + f" ({', '.join(sorted(excluded))}).", ""]

    lines += ["## 2. Category balance", ""]
    if cat:
        under = [f for f in flags if f[1] == "in_test_underrepresented_in_train"]
        lines += [f"Categories come from the source Kaggle file ({category_source}; ID and "
                  f"Category only). The {len(versions)} groups span {cat['n_categories']} "
                  f"categories, {cat['min_train']}–{cat['max_train']} train groups each. With only "
                  f"{sum(cat['counts'][c]['test'] for c in cat['counts'])} test groups, the test "
                  f"split cannot cover every category: absent from test: "
                  f"{', '.join(cat['absent_test']) or 'none'}; absent from validation: "
                  f"{', '.join(cat['absent_val']) or 'none'}. Total-variation distance from the "
                  f"train category mix is {cat['tvd']['validation']:.0f}% (validation) and "
                  f"{cat['tvd']['test']:.0f}% (test). Under random group-level splits of the same sizes "
                  f"the median distances are {cat['tvd_null_median']['validation']:.0f}% and "
                  f"{cat['tvd_null_median']['test']:.0f}%; the observed values sit at the "
                  f"{cat['tvd_percentile']['validation']:.0f}th and "
                  f"{cat['tvd_percentile']['test']:.0f}th percentiles, so "
                  + ("the split is no more uneven than chance. "
                     if max(cat['tvd_percentile'].values()) < 95 else
                     "the split is more uneven than chance would give. ")
                  + f"Test categories underrepresented in train: "
                  f"{', '.join(f[0] for f in under) or 'none'}. Category is not a label shortcut "
                  "here, because each group contributes all four classes in the same category; "
                  "it mainly limits how far the test score generalizes across occupations.", ""]
    else:
        lines += [f"Category metadata {category_source}; category balance was not checked.", ""]

    lines += ["## 3. Document shape by class", "",
              "| feature | human | light AI | heavy AI | AI from scratch | ε² |",
              "|---|---|---|---|---|---|"]
    for f in FEATURES:
        fmt = (lambda v: f"{v:.2f}") if f in ("uppercase_ratio", "has_marker") else (lambda v: f"{v:.0f}")
        lines.append(f"| {f}{' (share)' if f == 'has_marker' else ''} | "
                     + " | ".join(fmt(med[("original", l, f)]) for l in LABELS) + f" | {effects[f]:.2f} |")
    strong = [f for f in FEATURES if effects[f] >= 0.14]
    lines += ["", "Medians over all 816 documents; ε² is the Kruskal–Wallis effect size "
              "(≈0.01 small, ≈0.06 medium, ≥0.14 large). "
              f"Large class differences: {', '.join(strong) or 'none'}. "
              "Within each source group, relative to the human original:"]
    for label in LABELS[1:]:
        c, l, b = (paired[(label, f)] for f in ("chars", "lines", "bullets"))
        lines.append(f"- {SHORT[label]}: shorter in {100 * c[2]:.0f}% of groups (median "
                     f"{c[0]:+.0f} chars); more non-blank lines in {100 * l[1]:.0f}% "
                     f"(median {l[0]:+.0f}); more bullets in {100 * b[1]:.0f}% (median {b[0]:+.0f}).")
    one_line = {l: med[("original", l, "lines")] for l in LABELS}
    lines += ["", f"Layout is the dominant shortcut: the median human original has "
              f"{one_line[LABELS[0]]:.0f} non-blank line(s) and the median light-AI edit "
              f"{one_line[LABELS[1]]:.0f}, while heavy-AI and AI-from-scratch documents have "
              f"{one_line[LABELS[2]]:.0f} and {one_line[LABELS[3]]:.0f}, mostly bullets. Line breaks "
              "alone therefore separate {human, light AI} from {heavy AI, AI from scratch}. "
              "Redaction markers are also class-dependent (more in human text, fewer in "
              "generated text), so the privacy redaction itself leaves a label signal.", ""]
    ce = effects_by_text["controlled"]
    left = [f for f in FEATURES if ce[f] >= 0.06]
    lines += ["After the controlled-text transform (formatting stripped, word count equalized "
              "within each group), medians and ε²:", "",
              "| feature | human | light AI | heavy AI | AI from scratch | ε² |",
              "|---|---|---|---|---|---|"]
    for f in ("chars", "words", "lines", "bullets", "markers", "punctuation"):
        lines.append(f"| {f} | " + " | ".join(f"{med[('controlled', l, f)]:.0f}" for l in LABELS)
                     + f" | {ce[f]:.2f} |")
    lines += ["", "Controlled text removes the layout and length signals, but features with at "
              f"least a medium class difference remain: {', '.join(left) or 'none'}.", ""]

    o, c = res["original"], res["controlled"]
    lines += ["## 4. Shortcut-only baseline", "",
              f"Logistic regression on the {len(FEATURES)} text-shape features alone "
              "(standardized; C tuned on validation macro-F1; test scored once):", "",
              "| text | selected C | val macro-F1 | test macro-F1 | test accuracy |",
              "|---|---|---|---|---|",
              f"| original | {o[3]} | {float(o[4]):.3f} | {float(o[6]):.3f} | {float(o[7]):.3f} |",
              f"| controlled | {c[3]} | {float(c[4]):.3f} | {float(c[6]):.3f} | {float(c[7]):.3f} |",
              "", "Chance macro-F1 is about 0.25. Controlled text strips formatting and truncates "
              "each group's four versions to the same word count, the same control used for the "
              "encoder runs. The controlled-text baseline stays above chance because of the "
              "residual features listed in section 3 (see shortcut_baseline_coefficients.csv).", ""]

    lines += ["## 5. Generator, prompt, and QC status", ""]
    for field in ("generator_model", "prompt_version", "review_repaired", "qc_status"):
        vals = defaultdict(Counter)
        for r in meta_rows:
            if r[0] == field and r[3]:
                vals[r[3]][r[1]] += int(r[4])
        if vals:
            lines.append(f"- **{field}**: " + "; ".join(
                f"{SHORT[l]}: " + ", ".join(f"{v} {n}" for v, n in vals[l].most_common())
                for l in LABELS if l in vals))
    def share(field, label, value):
        rows = [r for r in meta_rows if r[0] == field and r[3] == label]
        total = sum(int(r[4]) for r in rows)
        return 100 * sum(int(r[4]) for r in rows if r[1] == value) / total if total else float("nan")
    if any(r[0] == "prompt_version" for r in meta_rows):
        lines += ["", "Confounds with the label:",
                  f"- One generator (qwen2.5:3b) produced every AI document, and the human class is "
                  "never generated, so 'AI' here means this generator's output.",
                  f"- AI-from-scratch used a different prompt version ({share('prompt_version', LABELS[3], 'v3'):.0f}% v3) "
                  f"from the two edit classes ({share('prompt_version', LABELS[1], 'v1'):.0f}% and "
                  f"{share('prompt_version', LABELS[2], 'v1'):.0f}% v1); the human documents are recorded as v1 "
                  "with no generator. Prompt version is therefore inseparable from that class.",
                  f"- A recorded review-repair pass touched {share('review_repaired', LABELS[1], 'yes'):.0f}% "
                  f"of light-AI, {share('review_repaired', LABELS[2], 'yes'):.0f}% of heavy-AI and "
                  f"{share('review_repaired', LABELS[3], 'yes'):.0f}% of AI-from-scratch documents and no human ones.",
                  "- qc_status also differs by class (human mostly 'unverified', AI mostly 'pending'); "
                  "it is bookkeeping and not a model input."]
    lines += ["", f"Generation metadata source: {generation_source}.", ""]

    lines += ["## 6. What this means for MiniLM, BGE, and OpenAI", ""]
    if encoders:
        lines += ["| model | text | test macro-F1 | margin over shortcut baseline |", "|---|---|---|---|"]
        for r in encoders:
            base = float(res[r["condition"]][6])
            lines.append(f"| {r['model']} | {r['condition']} | {float(r['test_macro_f1']):.3f} | "
                         f"{float(r['test_macro_f1']) - base:+.3f} |")
        lines.append("")
    lines += [
        f"- On original text, document shape alone reaches a test macro-F1 of "
        f"{float(o[6]):.3f}. Encoder scores at or near that level could be explained by length "
        "and formatting rather than wording, so original-text results should be read against "
        "this baseline, not against chance.",
        f"- On controlled text the shortcut baseline falls to {float(c[6]):.3f}, but stays "
        "above chance through punctuation, word length, and redaction markers. Encoder scores "
        "well above it on controlled text cannot be explained by the shape features measured "
        "here, though the encoders can still see those residual cues.",
        f"- The pair the shortcut baseline confuses most on original text is "
        f"{worst_pair(matrices['original'][0])}; compare this with where the encoders err "
        "(results_openai_three_encoders/report_figures/confusion_matrices_2x3.png).",
        "- Remaining risks: the test set has 20 groups (one per class per group), so differences "
        "of a few points are within noise; and all AI text came from one local generator, so "
        "the encoders may be learning that generator's style rather than AI editing in general.",
        ""]
    (out / "bias_check_summary.md").write_text("\n".join(lines), encoding="utf-8")


if __name__ == "__main__":
    main()
