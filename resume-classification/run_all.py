"""Phase 3: compare length_only, TF-IDF, MiniLM, and BGE on the manifest splits.

Every model uses the train/validation/test assignment stored in
dataset/manifest_all_complete.csv. Logistic regression C is chosen by validation
macro-F1, and the chosen model (fitted on training data only) is scored once on test.

Each model runs on two text conditions:
  original    the résumé text as supplied
  controlled  formatting removed (bullets, markup, line breaks, typographic
              characters) and every version in a source group truncated to the
              word count of that group's shortest version
"""

import argparse
import math
import os
import re
import unicodedata
import warnings
from collections import defaultdict
from pathlib import Path

os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")  # UMAP forks after tokenizing

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
)
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

from prepare_data import FOLDERS, LABELS, load_dataset, read_csv, write_csv
from run_experiment import MODELS as EMBEDDING_MODELS
from run_experiment import encode_resumes, save_tsne, split_text

HERE = Path(__file__).resolve().parent
SPLITS = ("train", "validation", "test")
EXPECTED_SIZES = {"train": 668, "validation": 84, "test": 80}
ALL_MODELS = ("length_only", "tfidf", *EMBEDDING_MODELS)
CONDITIONS = ("original", "controlled")
C_GRID = (0.01, 0.1, 1.0, 10.0, 100.0)

# scikit-learn 1.6 passes an option newer SciPy no longer accepts; the fit is unaffected.
warnings.filterwarnings("ignore", message="Unknown solver options: iprint")

# Same settings as TD-IDF.py.
TFIDF_SETTINGS = dict(
    lowercase=True,
    stop_words="english",
    ngram_range=(1, 2),
    max_features=5000,
    token_pattern=r"(?u)\b[a-zA-Z]+\b",
)


# --------------------------------------------------------------------------- data


def load_splits(root, check_sizes):
    """Return {split: [(source_id, label, text), ...]} after validating the manifest."""
    rows, _ = load_dataset(root)  # checks paths, unlisted files, 4 nonblank versions per group
    manifest = read_csv(root / "manifest_all_complete.csv", ("source_id", "class_name", "split"))

    split_of = defaultdict(set)
    classes_of = defaultdict(list)
    for record in manifest:
        split_of[record["source_id"]].add(record["split"])
        classes_of[record["source_id"]].append(record["class_name"])

    problems = []
    for source_id in sorted(split_of):
        splits = split_of[source_id]
        if len(splits) != 1:
            problems.append(f"Source {source_id}: appears in several splits {sorted(splits)}")
        elif not splits <= set(SPLITS):
            problems.append(f"Source {source_id}: unknown split {sorted(splits)}")
        if sorted(classes_of[source_id]) != sorted(FOLDERS):
            problems.append(f"Source {source_id}: classes {sorted(classes_of[source_id])}")
    if problems:
        raise ValueError("\n".join(problems))

    by_split = {split: [] for split in SPLITS}
    for row in rows:
        (split,) = split_of[row[0]]
        by_split[split].append(row)

    ids = {split: {row[0] for row in subset} for split, subset in by_split.items()}
    for a, b in (("train", "validation"), ("train", "test"), ("validation", "test")):
        if ids[a] & ids[b]:
            raise ValueError(f"{a} and {b} share source IDs: {sorted(ids[a] & ids[b])[:5]}")

    for split, subset in by_split.items():
        counts = {label: sum(row[1] == label for row in subset) for label in LABELS}
        print(f"{split:>10}: {len(ids[split])} sources, {len(subset)} résumés {counts}")
        if len(set(counts.values())) != 1:
            raise ValueError(f"{split}: classes are unbalanced {counts}")
    if check_sizes:
        sizes = {split: len(subset) for split, subset in by_split.items()}
        if sizes != EXPECTED_SIZES:
            raise ValueError(f"Split sizes {sizes} differ from expected {EXPECTED_SIZES}")
    return by_split


TYPOGRAPHY = str.maketrans({
    "‘": "'", "’": "'", "“": '"', "”": '"',
    "–": "-", "—": "-", "−": "-", "…": "...", " ": " ",
})
BULLET = re.compile(r"(?m)^\s*(?:[-*+•●▪◦·■‣>]+|#+)\s*")
MARKUP = re.compile(r"\*\*|__|(?<!\w)[*_](?=\w)|(?<=\w)[*_](?!\w)|`|\|")


def strip_formatting(text):
    text = unicodedata.normalize("NFKC", text).translate(TYPOGRAPHY)
    text = BULLET.sub(" ", text)
    text = MARKUP.sub(" ", text)
    return " ".join(text.split())


def control_text(by_split):
    """Remove formatting, then equalize word count within each source group."""
    controlled = {}
    for split, subset in by_split.items():
        stripped = [(sid, label, strip_formatting(text).split()) for sid, label, text in subset]
        shortest = defaultdict(lambda: math.inf)
        for sid, _, words in stripped:
            shortest[sid] = min(shortest[sid], len(words))
        controlled[split] = [
            (sid, label, " ".join(words[: shortest[sid]])) for sid, label, words in stripped
        ]
    return controlled


# ----------------------------------------------------------------------- features


def length_features(texts):
    return np.array([[math.log1p(len(t)), math.log1p(len(t.split()))] for t in texts])


def build_features(model_name, texts_by_split, encoders):
    """Return {split: feature matrix}, fitting any transform on training text only."""
    if model_name == "length_only":
        scaler = StandardScaler().fit(length_features(texts_by_split["train"]))
        return {s: scaler.transform(length_features(t)) for s, t in texts_by_split.items()}
    if model_name == "tfidf":
        tfidf = TfidfVectorizer(**TFIDF_SETTINGS).fit(texts_by_split["train"])
        return {s: tfidf.transform(t) for s, t in texts_by_split.items()}
    return encoders(model_name)


def make_encoder(embedding_names):
    """Encode each split once per embedding model.

    Chunks are cut per model (not shared across models as in run_experiment.py) so an
    encoder's features do not change depending on which other models --models selects.
    """
    if not embedding_names:
        return None
    from sentence_transformers import SentenceTransformer

    models = {}
    for name in embedding_names:
        print(f"Loading {EMBEDDING_MODELS[name]} on CPU", flush=True)
        models[name] = SentenceTransformer(
            EMBEDDING_MODELS[name], device="cpu", trust_remote_code=False
        )

    def encode_all(texts_by_split):
        cache = {}

        def encoders(name):
            if name not in cache:
                model = models[name]
                print(f"Encoding {sum(map(len, texts_by_split.values()))} résumés with {name}", flush=True)
                cache[name] = {
                    s: encode_resumes(model, [split_text(t, [model]) for t in texts])
                    for s, texts in texts_by_split.items()
                }
            return cache[name]

        return encoders

    return encode_all


# ------------------------------------------------------------------ fit and score


def select_and_test(features, labels):
    val_scores = []
    for c in C_GRID:
        clf = LogisticRegression(C=c, max_iter=5000).fit(features["train"], labels["train"])
        predicted = clf.predict(features["validation"])
        val_scores.append({
            "C": c,
            "val_macro_f1": f1_score(labels["validation"], predicted, labels=LABELS, average="macro", zero_division=0),
            "val_accuracy": accuracy_score(labels["validation"], predicted),
        })
    # Highest macro-F1; ties go to the smaller (more regularized) C.
    best = max(val_scores, key=lambda r: (r["val_macro_f1"], -r["C"]))
    clf = LogisticRegression(C=best["C"], max_iter=5000).fit(features["train"], labels["train"])
    return val_scores, best, clf.predict(features["test"])


# ------------------------------------------------------------------------ outputs


def write_report(path, actual, predicted):
    report = classification_report(
        actual, predicted, labels=LABELS, output_dict=True, zero_division=0
    )
    rows = []
    for key, values in report.items():
        if key == "accuracy":
            rows.append((key, "", "", f"{values:.6f}", len(actual)))
        else:
            rows.append((key, f"{values['precision']:.6f}", f"{values['recall']:.6f}",
                         f"{values['f1-score']:.6f}", int(values["support"])))
    write_csv(path, ("class", "precision", "recall", "f1", "support"), rows)


def write_confusion(prefix, actual, predicted, title, plots):
    counts = confusion_matrix(actual, predicted, labels=LABELS)
    totals = counts.sum(axis=1, keepdims=True)
    percent = np.divide(100 * counts, totals, out=np.zeros(counts.shape), where=totals != 0)
    header = ("true \\ predicted", *LABELS)
    write_csv(prefix.with_name(prefix.name + "_counts.csv"), header,
              [(label, *row) for label, row in zip(LABELS, counts.tolist())])
    write_csv(prefix.with_name(prefix.name + "_row_pct.csv"), header,
              [(label, *(f"{v:.2f}" for v in row)) for label, row in zip(LABELS, percent)])
    if not plots:
        return
    fig, ax = plt.subplots(figsize=(7, 6), layout="constrained")
    try:
        image = ax.imshow(percent, cmap="Blues", vmin=0, vmax=100)
        for i in range(len(LABELS)):
            for j in range(len(LABELS)):
                ax.text(j, i, f"{counts[i, j]}\n{percent[i, j]:.0f}%", ha="center", va="center",
                        color="white" if percent[i, j] > 55 else "black")
        ax.set(xticks=range(len(LABELS)), yticks=range(len(LABELS)),
               xticklabels=LABELS, yticklabels=LABELS,
               xlabel="Predicted", ylabel="True", title=title)
        ax.tick_params(axis="x", rotation=30)
        fig.colorbar(image, ax=ax, label="Row %")
        fig.savefig(prefix.with_name(prefix.name + ".png"), dpi=160)
    finally:
        plt.close(fig)


def save_umap(name, vectors, rows, seed, path):
    import umap

    with threadpool_limits(limits=1):
        coordinates = umap.UMAP(
            n_components=2, n_neighbors=min(15, len(rows) - 1), random_state=seed, n_jobs=1
        ).fit_transform(vectors)
    labels = np.asarray([row[1] for row in rows])
    fig, ax = plt.subplots(figsize=(8, 6), layout="constrained")
    try:
        for label in LABELS:
            points = coordinates[labels == label]
            ax.scatter(points[:, 0], points[:, 1], label=label, alpha=0.8)
        ax.set(title=f"{name} test embeddings", xlabel="UMAP 1", ylabel="UMAP 2")
        ax.legend()
        path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(path, dpi=160, format="png")
    finally:
        plt.close(fig)


# --------------------------------------------------------------------------- main


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--dataset", type=Path, default=HERE / "dataset",
                        help="Directory containing manifest_all_complete.csv and the class folders")
    parser.add_argument("--models", nargs="+", choices=ALL_MODELS, default=list(ALL_MODELS))
    parser.add_argument("--out", type=Path, default=HERE / "results_all")
    parser.add_argument("--no-plots", action="store_true", help="Skip all PNG figures")
    parser.add_argument("--seed", type=int, default=42, help="Seed for UMAP and t-SNE")
    parser.add_argument("--any-split-sizes", action="store_true",
                        help=f"Do not require split sizes {EXPECTED_SIZES}")
    args = parser.parse_args()
    models = list(dict.fromkeys(args.models))
    plots = not args.no_plots

    try:
        original = load_splits(args.dataset, check_sizes=not args.any_split_sizes)
    except (OSError, ValueError) as error:
        parser.exit(1, f"{error}\n")
    datasets = {"original": original, "controlled": control_text(original)}
    labels = {s: [row[1] for row in rows] for s, rows in original.items()}
    for condition, data in datasets.items():  # same résumés, same order, in every condition
        assert all([r[:2] for r in data[s]] == [r[:2] for r in original[s]] for s in SPLITS), condition

    encode_all = make_encoder([m for m in models if m in EMBEDDING_MODELS])

    out = args.out
    results, val_rows, prediction_rows = [], [], []
    for condition, data in datasets.items():
        texts = {s: [row[2] for row in rows] for s, rows in data.items()}
        words = [len(t.split()) for t in texts["train"]]
        print(f"\n=== {condition} text: median {np.median(words):.0f} training words", flush=True)
        encoders = encode_all(texts) if encode_all else None
        for model in models:
            tag = f"{model}_{condition}"
            features = build_features(model, texts, encoders)
            val_scores, best, predicted = select_and_test(features, labels)
            actual = labels["test"]
            test_f1 = f1_score(actual, predicted, labels=LABELS, average="macro", zero_division=0)
            test_acc = accuracy_score(actual, predicted)
            print(f"{tag:<24} C={best['C']:<6g} val macro-F1 {best['val_macro_f1']:.3f} "
                  f"| test macro-F1 {test_f1:.3f} acc {test_acc:.3f}", flush=True)

            results.append((model, condition, best["C"], f"{best['val_macro_f1']:.6f}",
                            f"{best['val_accuracy']:.6f}", f"{test_f1:.6f}", f"{test_acc:.6f}",
                            features["train"].shape[1], *(len(labels[s]) for s in SPLITS)))
            val_rows.extend((model, condition, r["C"], f"{r['val_macro_f1']:.6f}",
                             f"{r['val_accuracy']:.6f}", r["C"] == best["C"]) for r in val_scores)
            prediction_rows.extend((model, condition, sid, true, pred, true == pred)
                                   for (sid, true, _), pred in zip(data["test"], predicted))
            write_report(out / "reports" / f"{tag}_classification_report.csv", actual, predicted)
            (out / "confusion").mkdir(parents=True, exist_ok=True)
            write_confusion(out / "confusion" / f"{tag}_confusion", actual, predicted,
                            f"{model} ({condition}) test, C={best['C']:g}", plots)
            if plots and model in EMBEDDING_MODELS:
                title = f"{model} ({condition})"
                save_umap(title, features["test"], data["test"], args.seed,
                          out / "plots" / f"{tag}_umap.png")
                save_tsne(title, features["test"], data["test"], args.seed,
                          out / "plots" / f"{tag}_tsne.png")

    write_csv(out / "results_table.csv",
              ("model", "condition", "selected_C", "val_macro_f1", "val_accuracy",
               "test_macro_f1", "test_accuracy", "n_features", "n_train", "n_validation", "n_test"),
              results)
    write_csv(out / "validation_scores.csv",
              ("model", "condition", "C", "val_macro_f1", "val_accuracy", "selected"), val_rows)
    write_csv(out / "test_predictions.csv",
              ("model", "condition", "source_id", "true_label", "predicted_label", "correct"),
              prediction_rows)
    print(f"\nWrote {len(results)} result rows to {out / 'results_table.csv'}")


if __name__ == "__main__":
    main()
