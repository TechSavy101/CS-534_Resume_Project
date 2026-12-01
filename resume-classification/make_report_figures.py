"""Phase 4/5 report figures for the completed MiniLM / BGE / OpenAI run (no API calls).

Source of truth: results_openai_three_encoders/ (run_info.json, results_table.csv,
validation_scores.csv, test_predictions.csv, excluded_groups.csv). Encoders: minilm, bge,
openai_large only (no mpnet).

Embeddings are reused, never requested:
  * openai_large: the run's chunk cache (.openai_embedding_cache), chunked and pooled
    exactly as run_all.OpenAIEncoder does. A missing vector stops the script; the OpenAI
    client factory is replaced by one that raises, so no request can be sent.
  * minilm, bge: the validated held-out cache in results_phase6/test_embedding_cache
    (read only). If it is stale, the vectors are computed locally into
    report_figures/embedding_cache instead; results_phase6 is never written.

Before plotting, the dataset is checked against the run: same reviewed fingerprint,
same 4 excluded groups, 652/84/80 split, and 20 test groups each holding exactly one
résumé per class. Unless --skip-prediction-check is given, openai_large is refit at its
selected C on the cached vectors and must reproduce the run's saved test predictions.

Outputs (report_figures/):
  {minilm,bge,openai_large,combined_minilm_bge_openai}_raw_vs_group_centered_tsne.png
  confusion_matrices_2x3.png, source_group_mapping.csv, phase4_5_metrics_table.csv,
  report_info.json
"""

import os

os.environ.setdefault("HF_HUB_OFFLINE", "1")  # local encoders only

import argparse
import csv
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import Normalize
from scipy.spatial import ConvexHull, QhullError
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score

from heldout_embeddings import CACHE_DIR, CLASS_COLORS, expected_meta, group_center, \
    load_test_resumes, read_cache, test_embeddings
from plot_group_centered_tsne import combine, perplexity_for, project
from prepare_data import LABELS, read_csv, write_csv
from run_all import API_EMBEDDING_MODELS, HERE, OpenAIEncoder, control_text, \
    dataset_fingerprint, load_splits, pool

RUN = HERE / "results_openai_three_encoders"
MODELS = ("minilm", "bge", "openai_large")
COMBINED = "combined_minilm_bge_openai"
CONDITIONS = ("original", "controlled")
EXPECTED = {"train": 652, "validation": 84, "test": 80, "excluded_groups": 4, "test_groups": 20}
SEED, PERPLEXITY = 42, 26
SHORT = {"human_original": "human", "light_ai_edit": "light AI",
         "heavy_ai_edit": "heavy AI", "ai_from_scratch": "AI from scratch"}


class NoAPI:
    """Client factory that refuses: this script must never call the OpenAI API."""

    calls = 0

    def __call__(self):
        NoAPI.calls += 1
        raise RuntimeError("make_report_figures.py must not call the OpenAI API")


# ----------------------------------------------------------------- run checks


def load_run(run, dataset):
    """Check the dataset matches the completed run; return its splits and saved results."""
    info = json.loads((run / "run_info.json").read_text(encoding="utf-8"))
    if list(info["models"]) != list(MODELS):
        raise ValueError(f"{run} models {info['models']} != {list(MODELS)}")
    fingerprint = dataset_fingerprint(dataset)
    if fingerprint != info["deidentification_review"]["dataset_sha256"]:
        raise ValueError("Dataset differs from the reviewed dataset the run used")

    by_split, excluded = load_splits(dataset, check_sizes=True, exclude_unresolved=True)
    saved_excluded = {r["source_id"]: r["manifest_split"]
                      for r in read_csv(run / "excluded_groups.csv", ("source_id", "manifest_split"))}
    if excluded != saved_excluded or len(excluded) != EXPECTED["excluded_groups"]:
        raise ValueError(f"Excluded groups {excluded} != run's {saved_excluded}")
    sizes = {s: len(rows) for s, rows in by_split.items()}
    if sizes != {s: EXPECTED[s] for s in sizes}:
        raise ValueError(f"Split sizes {sizes} differ from the run's 652/84/80")

    with (run / "results_table.csv").open(newline="", encoding="utf-8") as f:
        table = [r for r in csv.DictReader(f)]
    with (run / "test_predictions.csv").open(newline="", encoding="utf-8") as f:
        predictions = [r for r in csv.DictReader(f)]
    with (run / "validation_scores.csv").open(newline="", encoding="utf-8") as f:
        validation = [r for r in csv.DictReader(f)]
    return info, fingerprint, by_split, excluded, table, predictions, validation


def test_items(dataset, by_split):
    """Held-out résumés in manifest order, matching the run's (exclusion-applied) test split."""
    items = load_test_resumes(dataset)  # validates 80 résumés / 20 groups / one per class
    if sorted(items) != sorted(by_split["test"]):
        raise ValueError("Held-out résumés differ from the run's test split")
    classes = {}
    for sid, label, _ in items:
        classes.setdefault(sid, []).append(label)
    bad = {sid: c for sid, c in classes.items() if sorted(c) != sorted(LABELS)}
    if bad or len(classes) != EXPECTED["test_groups"]:
        raise ValueError(f"Test groups must hold exactly one résumé per class: {bad or len(classes)}")
    return items


def group_labels(items):
    """G01..G20 in order of first appearance in the manifest's test rows."""
    order = list(dict.fromkeys(sid for sid, _, _ in items))
    return {sid: f"G{n:02d}" for n, sid in enumerate(order, 1)}


# ----------------------------------------------------------------- embeddings


def openai_vectors(encoder, texts, what):
    """Pooled vectors for texts from the chunk cache; error listing anything missing."""
    per_text = [encoder.chunks(t) for t in texts]
    missing = {c for cs in per_text for c in cs if not encoder.cache_path(c).exists()}
    if missing:
        raise ValueError(
            f"openai_large: {len(missing)} cached chunk vector(s) missing for {what} under "
            f"{encoder.cache_dir}. This script never calls the API; rerun run_all.py with "
            f"--models openai_large to fill the cache first.")
    return np.stack([pool([np.load(encoder.cache_path(c)) for c in cs]) for cs in per_text])


def local_vectors(items, fallback_dir):
    """minilm/bge test vectors from the Phase 6 cache (read only), else computed locally."""
    vectors, sources = {}, {}
    for name in ("minilm", "bge"):
        cached, status = read_cache(CACHE_DIR / f"{name}.npz", expected_meta(name, items))
        if cached is not None:
            vectors[name], sources[name] = cached, str(CACHE_DIR / f"{name}.npz")
        else:
            print(f"{name}: Phase 6 cache unusable ({status}); computing into {fallback_dir}")
            vectors[name] = test_embeddings([name], items, fallback_dir)[name]
            sources[name] = str(fallback_dir / f"{name}.npz")
    return vectors, sources


def check_openai_predictions(encoder, by_split, table, predictions):
    """Refit openai_large at the run's selected C; it must reproduce the saved predictions."""
    datasets = {"original": by_split, "controlled": control_text(by_split)}
    for condition, splits in datasets.items():
        row = next(r for r in table if r["model"] == "openai_large" and r["condition"] == condition)
        features = {s: openai_vectors(encoder, [t for _, _, t in rows], f"{condition} {s}")
                    for s, rows in splits.items() if s != "validation"}
        clf = LogisticRegression(C=float(row["selected_C"]), max_iter=5000)
        clf.fit(features["train"], [label for _, label, _ in splits["train"]])
        predicted = clf.predict(features["test"])
        saved = {(r["source_id"], r["true_label"]): r["predicted_label"] for r in predictions
                 if r["model"] == "openai_large" and r["condition"] == condition}
        refit = {(sid, label): p for (sid, label, _), p in zip(splits["test"], predicted)}
        agree = sum(saved[k] == refit[k] for k in saved)
        print(f"openai_large {condition}: refit on cached vectors reproduces "
              f"{agree}/{len(saved)} saved test predictions")
        if agree != len(saved):
            raise ValueError(f"openai_large {condition}: cached vectors do not reproduce the run")


# ----------------------------------------------------------------- figures


def draw_hull(ax, points, color):
    try:
        hull = ConvexHull(points)
    except QhullError:
        return
    ring = points[np.append(hull.vertices, hull.vertices[0])]
    ax.fill(ring[:, 0], ring[:, 1], color=color, alpha=0.10, zorder=1, linewidth=0)
    ax.plot(ring[:, 0], ring[:, 1], color=color, alpha=0.55, linewidth=1.0, zorder=1)


def tsne_figure(title, raw, centered, items, gid, path):
    labels = np.array([label for _, label, _ in items])
    sids = np.array([sid for sid, _, _ in items])
    fig, axes = plt.subplots(1, 2, figsize=(15, 6.8), layout="constrained")
    try:
        raw_xy = project(raw, SEED, PERPLEXITY)
        cen_xy = project(centered, SEED, PERPLEXITY)

        ax = axes[0]
        for sid in gid:  # thin lines from each human résumé to its three AI variants
            rows = np.flatnonzero(sids == sid)
            human = rows[labels[rows] == LABELS[0]][0]
            for r in rows:
                if r != human:
                    ax.plot(*raw_xy[[human, r]].T, color="0.55", linewidth=0.6,
                            alpha=0.7, zorder=1)
        for label in LABELS:
            pts = raw_xy[labels == label]
            ax.scatter(pts[:, 0], pts[:, 1], s=34, color=CLASS_COLORS[label], label=SHORT[label],
                       edgecolor="white", linewidth=0.4, zorder=3)
        for r in np.flatnonzero(labels == LABELS[0]):
            ax.annotate(gid[sids[r]], raw_xy[r], xytext=(3, 3), textcoords="offset points",
                        fontsize=7, color="0.15", zorder=4)
        ax.set(title="Raw embeddings (lines join each human résumé to its AI variants)",
               xlabel="t-SNE 1", ylabel="t-SNE 2")
        ax.legend(title="True class", fontsize=8, title_fontsize=9, loc="best")

        ax = axes[1]
        for label in LABELS:
            pts = cen_xy[labels == label]
            draw_hull(ax, pts, CLASS_COLORS[label])
            ax.scatter(pts[:, 0], pts[:, 1], s=34, color=CLASS_COLORS[label], label=SHORT[label],
                       edgecolor="white", linewidth=0.4, zorder=3)
        ax.set(title="Group-centered embeddings (source-group mean subtracted; class hulls)",
               xlabel="t-SNE 1", ylabel="t-SNE 2")
        fig.suptitle(f"{title}: {len(items)} held-out résumés, {len(gid)} source groups "
                     f"(G01–G{len(gid):02d}); t-SNE seed {SEED}, perplexity {PERPLEXITY}")
        fig.savefig(path, dpi=180, format="png")
    finally:
        plt.close(fig)


def confusion_figure(predictions, run, path):
    norm = Normalize(vmin=0, vmax=100)  # shared scale: row percentage
    fig, axes = plt.subplots(2, 3, figsize=(15, 9.6), layout="constrained")
    matrices = {}
    try:
        for i, condition in enumerate(CONDITIONS):
            for j, model in enumerate(MODELS):
                rows = [r for r in predictions if r["model"] == model and r["condition"] == condition]
                counts = confusion_matrix([r["true_label"] for r in rows],
                                          [r["predicted_label"] for r in rows], labels=LABELS)
                saved = read_csv(run / "confusion" / f"{model}_{condition}_confusion_counts.csv",
                                 ("true \\ predicted", *LABELS))
                if [[int(r[c]) for c in LABELS] for r in saved] != counts.tolist():
                    raise ValueError(f"{model} {condition}: predictions disagree with saved confusion")
                pct = 100 * counts / counts.sum(axis=1, keepdims=True)
                matrices[(model, condition)] = counts
                ax = axes[i, j]
                image = ax.imshow(pct, cmap="Blues", norm=norm)
                for a in range(len(LABELS)):
                    for b in range(len(LABELS)):
                        ax.text(b, a, f"{counts[a, b]}\n{pct[a, b]:.0f}%", ha="center",
                                va="center", fontsize=9,
                                color="white" if pct[a, b] > 60 else "black")
                accuracy = np.trace(counts) / counts.sum()
                ax.set_title(f"{model} — {condition} text (acc {accuracy:.3f})", fontsize=11)
                ax.set_xticks(range(len(LABELS)), [SHORT[l] for l in LABELS], rotation=25,
                              ha="right", fontsize=9)
                ax.set_yticks(range(len(LABELS)), [SHORT[l] for l in LABELS], fontsize=9)
                if i == 1:
                    ax.set_xlabel("Predicted label")
                if j == 0:
                    ax.set_ylabel(f"{condition.capitalize()} text\nTrue label")
        fig.colorbar(image, ax=axes, shrink=0.8, label="Row percentage (% of true class)")
        fig.suptitle("Held-out test confusion matrices (80 résumés, 20 per class): "
                     "counts and row percentages")
        fig.savefig(path, dpi=180, format="png")
    finally:
        plt.close(fig)
    return matrices


def metrics_table(table, validation, predictions, path):
    """Paper table; every value is cross-checked against the saved validation and predictions."""
    columns = ("model", "condition", "selected_C", "val_macro_f1", "test_macro_f1",
               "test_accuracy", "n_train", "n_validation", "n_test")
    out = []
    for condition in CONDITIONS:
        for model in MODELS:
            row = next(r for r in table if r["model"] == model and r["condition"] == condition)
            chosen = [r for r in validation if r["model"] == model and r["condition"] == condition
                      and r["selected"] == "True"]
            if len(chosen) != 1 or float(chosen[0]["C"]) != float(row["selected_C"]):
                raise ValueError(f"{model} {condition}: selected C disagrees with validation scores")
            preds = [r for r in predictions if r["model"] == model and r["condition"] == condition]
            truth = [r["true_label"] for r in preds]
            guess = [r["predicted_label"] for r in preds]
            f1 = f1_score(truth, guess, labels=LABELS, average="macro", zero_division=0)
            if abs(f1 - float(row["test_macro_f1"])) > 1e-5 or \
                    abs(accuracy_score(truth, guess) - float(row["test_accuracy"])) > 1e-5:
                raise ValueError(f"{model} {condition}: saved metrics disagree with predictions")
            if (int(row["n_train"]), int(row["n_validation"]), int(row["n_test"])) != \
                    (EXPECTED["train"], EXPECTED["validation"], EXPECTED["test"]):
                raise ValueError(f"{model} {condition}: unexpected split sizes")
            out.append(tuple(row[c] for c in columns))
    write_csv(path, columns, out)
    return out


# ----------------------------------------------------------------- main


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--run", type=Path, default=RUN, help="Completed run folder")
    parser.add_argument("--dataset", type=Path, default=HERE / "dataset")
    parser.add_argument("--openai-cache", type=Path, default=HERE / ".openai_embedding_cache")
    parser.add_argument("--overwrite", action="store_true", help="Replace existing report figures")
    parser.add_argument("--skip-prediction-check", action="store_true",
                        help="Skip refitting openai_large to confirm the cache reproduces the run")
    args = parser.parse_args(argv)
    run = args.run.resolve()
    out = run / "report_figures"
    files = {name: out / f"{name}_raw_vs_group_centered_tsne.png" for name in (*MODELS, COMBINED)}
    files |= {"confusion": out / "confusion_matrices_2x3.png",
              "mapping": out / "source_group_mapping.csv",
              "metrics": out / "phase4_5_metrics_table.csv",
              "report_info": out / "report_info.json"}
    existing = [str(p) for p in files.values() if p.exists()]
    if existing and not args.overwrite:
        parser.error("Would overwrite (pass --overwrite):\n  " + "\n  ".join(existing))

    try:
        info, fingerprint, by_split, excluded, table, predictions, validation = \
            load_run(run, args.dataset)
        items = test_items(args.dataset, by_split)
        if perplexity_for(len(items)) != PERPLEXITY:
            raise ValueError(f"Perplexity rule gives {perplexity_for(len(items))}, not {PERPLEXITY}")
        gid = group_labels(items)

        encoder = OpenAIEncoder(API_EMBEDDING_MODELS["openai_large"], args.openai_cache, NoAPI())
        vectors, sources = local_vectors(items, out / "embedding_cache")
        vectors["openai_large"] = openai_vectors(encoder, [t for _, _, t in items], "original test")
        sources["openai_large"] = str(encoder.cache_dir)
        if vectors["openai_large"].shape[1] != info["api_models"]["openai_large"]["dimensions"]:
            raise ValueError("openai_large cached vectors do not have the run's dimensions")
        if not args.skip_prediction_check:
            check_openai_predictions(encoder, by_split, table, predictions)
    except ValueError as error:
        parser.exit(1, f"error: {error}\n")

    out.mkdir(parents=True, exist_ok=True)
    write_csv(files["mapping"], ("group_label", "source_id", "split", "classes"),
              [(g, sid, "test", ";".join(LABELS)) for sid, g in gid.items()])
    for name in MODELS:
        centered = group_center(vectors[name], items)
        tsne_figure(f"{name} ({vectors[name].shape[1]} dims)", vectors[name], centered,
                    items, gid, files[name])
        print(f"{name}: {files[name]}")
    raw, centered = combine(vectors, items, list(MODELS))
    dims = " + ".join(str(vectors[m].shape[1]) for m in MODELS)
    tsne_figure(f"Combined minilm + bge + openai_large ({dims} = {raw.shape[1]} dims, equal weight)",
                raw, centered, items, gid, files[COMBINED])
    print(f"{COMBINED}: {files[COMBINED]}")
    confusion_figure(predictions, run, files["confusion"])
    rows = metrics_table(table, validation, predictions, files["metrics"])

    report_info = {
        "source_run": str(run), "models": list(MODELS), "dataset_sha256": fingerprint,
        "splits": {s: len(r) for s, r in by_split.items()}, "excluded_groups": sorted(excluded),
        "test_groups": len(gid), "tsne": {"seed": SEED, "perplexity": PERPLEXITY, "init": "random"},
        "combined": "per-encoder L2-normalized blocks concatenated (group-centered: centered "
                    "within each encoder, then each residual normalized)",
        "embedding_sources": sources,
        "openai_prediction_check": not args.skip_prediction_check,
        "openai_api_calls": NoAPI.calls,
    }
    files["report_info"].write_text(json.dumps(report_info, indent=2) + "\n", encoding="utf-8")
    if NoAPI.calls:
        raise RuntimeError("An OpenAI client was requested")

    print("\nmodel         condition   C      val_F1  test_F1 test_acc")
    for r in rows:
        print(f"{r[0]:<13} {r[1]:<11} {r[2]:<6} {float(r[3]):.3f}   {float(r[4]):.3f}   {float(r[5]):.3f}")
    print(f"\nOpenAI API calls: {NoAPI.calls}\nOutputs:")
    for path in files.values():
        print(f"  {path}")
    return files


if __name__ == "__main__":
    main()
