"""Compare length_only, TF-IDF, local encoders, and OpenAI embeddings on the manifest splits.

Every model uses the train/validation/test assignment stored in
dataset/manifest_all_complete.csv, restricted to eligible source groups: any group
listed in dataset/unresolved_identifiers.csv is dropped whole, for every model.
Logistic regression C is chosen by validation macro-F1, and the chosen model
(fitted on training data only) is scored once on test.

Each model runs on two text conditions:
  original    the résumé text as supplied
  controlled  formatting removed (bullets, markup, line breaks, typographic
              characters) and every version in a source group truncated to the
              word count of that group's shortest version

openai_large sends résumé text to the OpenAI Embeddings API. Before any request the
script requires OPENAI_API_KEY and a de-identification review file whose
dataset_sha256 matches the current manifest, identifier list, and text files.
"""

import argparse
import datetime
import hashlib
import json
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
from run_experiment import MODELS as PHASE3_EMBEDDING_MODELS
from run_experiment import encode_resumes, save_tsne, split_text

EMBEDDING_MODELS = {  # local sentence-transformers encoders
    **PHASE3_EMBEDDING_MODELS,
    "mpnet": "sentence-transformers/all-mpnet-base-v2",
}
API_EMBEDDING_MODELS = {  # remote encoders; gated by the de-identification review
    "openai_large": "text-embedding-3-large",
}

HERE = Path(__file__).resolve().parent
SPLITS = ("train", "validation", "test")
EXPECTED_SIZES = {"train": 668, "validation": 84, "test": 80}  # before exclusions
ALL_MODELS = ("length_only", "tfidf", *EMBEDDING_MODELS, *API_EMBEDDING_MODELS)
CONDITIONS = ("original", "controlled")
C_GRID = (0.01, 0.1, 1.0, 10.0, 100.0)

MANIFEST = "manifest_all_complete.csv"
UNRESOLVED = "unresolved_identifiers.csv"
REVIEW_FIELDS = ("dataset_sha256", "deidentified", "reviewed_by", "reviewed_on")

OPENAI_MAX_INPUT_TOKENS = 8191      # per input, text-embedding-3-*
# Per-request caps, whichever is reached first. The API allows 2048 inputs and 300k
# tokens per request, but its count ran ~1.33x above the local tiktoken count (a batch
# counted locally under 250k was rejected at 333,228 tokens), so keep a wide margin.
OPENAI_BATCH_MAX_INPUTS = 64
OPENAI_BATCH_MAX_TOKENS = 100_000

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


def load_unresolved(root, known_ids):
    """Source IDs with unresolved identifiers, or None if the list file is absent."""
    path = root / UNRESOLVED
    if not path.exists():
        return None
    ids = {row["source_id"].strip() for row in read_csv(path, ("source_id",))}
    unknown = ids - known_ids
    if unknown:
        raise ValueError(f"{path}: source IDs not in the manifest: {sorted(unknown)}")
    return ids


def load_splits(root, check_sizes, exclude_unresolved=True):
    """Return ({split: [(source_id, label, text), ...]}, excluded source IDs).

    Validates the manifest, then drops every group listed in unresolved_identifiers.csv
    unless exclude_unresolved is False (local-only analyses that keep the full dataset).
    """
    rows, _ = load_dataset(root)  # checks paths, unlisted files, 4 nonblank versions per group
    manifest = read_csv(root / MANIFEST, ("source_id", "class_name", "split"))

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

    if check_sizes:
        sizes = {split: sum(len(classes_of[s]) for s in split_of if split in split_of[s])
                 for split in SPLITS}
        if sizes != EXPECTED_SIZES:
            raise ValueError(f"Split sizes {sizes} differ from expected {EXPECTED_SIZES}")

    if exclude_unresolved:
        unresolved = load_unresolved(root, set(split_of))
        excluded = unresolved or set()
        print(f"Unresolved-identifier list: "
              f"{'absent' if unresolved is None else f'{len(excluded)} groups excluded'}")
    else:
        excluded = set()
        print("Unresolved-identifier list: not applied (full local dataset)")

    by_split = {split: [] for split in SPLITS}
    for row in rows:
        if row[0] not in excluded:
            (split,) = split_of[row[0]]
            by_split[split].append(row)

    ids = {split: {row[0] for row in subset} for split, subset in by_split.items()}
    for a, b in (("train", "validation"), ("train", "test"), ("validation", "test")):
        if ids[a] & ids[b]:
            raise ValueError(f"{a} and {b} share source IDs: {sorted(ids[a] & ids[b])[:5]}")

    for split, subset in by_split.items():
        counts = {label: sum(row[1] == label for row in subset) for label in LABELS}
        print(f"{split:>10}: {len(ids[split])} eligible sources, {len(subset)} résumés {counts}")
        if not subset:
            raise ValueError(f"{split}: no eligible source groups")
        if len(set(counts.values())) != 1:
            raise ValueError(f"{split}: classes are unbalanced {counts}")
    return by_split, {sid: next(iter(split_of[sid])) for sid in sorted(excluded)}


def dataset_fingerprint(root):
    """SHA-256 over the manifest, the unresolved-identifier list, and every listed text file."""
    paths = [MANIFEST, UNRESOLVED]
    paths += sorted(row["relative_path"] for row in read_csv(root / MANIFEST, ("relative_path",)))
    digest = hashlib.sha256()
    for relative in paths:
        digest.update(relative.encode() + b"\0")
        digest.update(hashlib.sha256((root / relative).read_bytes()).digest())
    return digest.hexdigest()


def require_api_approval(root, review_path):
    """Refuse unless the dataset carries a matching de-identification review and a key.

    Runs before any client is built or any request is sent.
    """
    if not (root / UNRESOLVED).exists():
        raise ValueError(f"{root / UNRESOLVED} is required before sending text to an API")
    fingerprint = dataset_fingerprint(root)
    template = json.dumps({
        "dataset_sha256": fingerprint, "deidentified": True,
        "reviewed_by": "<name>", "reviewed_on": "<YYYY-MM-DD>",
    }, indent=2)
    hint = (f"\nAfter reviewing that every eligible résumé is de-identified, record it in "
            f"{review_path} as:\n{template}")
    try:
        review = json.loads(review_path.read_text(encoding="utf-8"))
    except FileNotFoundError:
        raise ValueError(f"No de-identification review at {review_path}.{hint}") from None
    except (OSError, json.JSONDecodeError) as error:
        raise ValueError(f"Unreadable review file {review_path}: {error}{hint}") from None

    problems = []
    if not isinstance(review, dict):
        review = {}
        problems.append("not a JSON object")
    missing = [f for f in REVIEW_FIELDS if f not in review]
    if missing:
        problems.append(f"missing {missing}")
    if review.get("deidentified") is not True:
        problems.append("deidentified is not true")
    if not str(review.get("reviewed_by", "")).strip() or "<" in str(review.get("reviewed_by")):
        problems.append("reviewed_by is empty")
    try:
        datetime.date.fromisoformat(str(review.get("reviewed_on")))
    except ValueError:
        problems.append("reviewed_on is not a YYYY-MM-DD date")
    if review.get("dataset_sha256") != fingerprint:
        problems.append("dataset_sha256 does not match the current dataset "
                        "(the data changed since review, or the review is for another dataset)")
    if problems:
        raise ValueError(f"Review file {review_path} rejected: {'; '.join(problems)}.{hint}")
    if not os.environ.get("OPENAI_API_KEY", "").strip():
        raise ValueError("OPENAI_API_KEY is not set")
    print(f"De-identification review accepted: {review['reviewed_by']}, {review['reviewed_on']}, "
          f"dataset {fingerprint[:12]}…")
    return {"dataset_sha256": fingerprint, **{f: review[f] for f in REVIEW_FIELDS[1:]}}


TYPOGRAPHY = str.maketrans({
    "‘": "'", "’": "'", "“": '"', "”": '"',
    "–": "-", "—": "-", "−": "-", "…": "...", " ": " ",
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


def make_openai_client():
    """Build the OpenAI client. Only called after require_api_approval has passed."""
    import openai

    return openai.OpenAI(api_key=os.environ["OPENAI_API_KEY"], max_retries=5)


def pool(chunk_vectors):
    """Mean of L2-normalized chunk vectors, then L2-normalized (as in encode_resumes)."""
    vectors = np.asarray(chunk_vectors, dtype=np.float64)
    vectors /= np.linalg.norm(vectors, axis=1, keepdims=True)
    mean = vectors.mean(axis=0)
    return mean / np.linalg.norm(mean)


def plan_batches(payloads, count_tokens, max_inputs=OPENAI_BATCH_MAX_INPUTS,
                 max_tokens=OPENAI_BATCH_MAX_TOKENS, max_input_tokens=OPENAI_MAX_INPUT_TOKENS):
    """Split payloads, in order, into [(batch, batch_tokens)] by cumulative token count.

    A batch closes before adding an input would exceed max_tokens or max_inputs. Every
    input must already be within max_input_tokens (OpenAIEncoder.chunks ensures this).
    """
    if max_input_tokens > max_tokens:
        raise ValueError("Per-input token limit exceeds the per-request token cap")
    batches, batch, batch_tokens = [], [], 0
    for payload in payloads:
        n = count_tokens(payload)
        if not 0 < n <= max_input_tokens:
            raise ValueError(f"Input of {n} tokens is outside 1..{max_input_tokens}")
        if batch and (len(batch) >= max_inputs or batch_tokens + n > max_tokens):
            batches.append((batch, batch_tokens))
            batch, batch_tokens = [], 0
        batch.append(payload)
        batch_tokens += n
    if batch:
        batches.append((batch, batch_tokens))
    for batch, batch_tokens in batches:  # final check of exactly what will be sent
        if len(batch) > max_inputs or batch_tokens > max_tokens:
            raise RuntimeError(f"Batch of {len(batch)} inputs / {batch_tokens} tokens over the cap")
    return batches


class OpenAIEncoder:
    """Embeds résumés with the OpenAI Embeddings API at the model's default dimensions.

    Résumés over the per-input token limit are split into token-limited chunks and
    pooled. Each chunk's vector is cached on disk, keyed by model and exact text, so
    reruns and plot-only changes do not repeat paid requests.
    """

    def __init__(self, model_id, cache_dir, client_factory=make_openai_client):
        import tiktoken

        self.model_id = model_id
        self.cache_dir = cache_dir / model_id
        self.client_factory = client_factory
        self.client = None
        self.encoding = tiktoken.encoding_for_model(model_id)
        self.requests = 0
        self.dimensions = None

    def chunks(self, text):
        tokens = self.encoding.encode(text)
        step = OPENAI_MAX_INPUT_TOKENS
        while True:
            pieces = [self.encoding.decode(tokens[i:i + step]) for i in range(0, len(tokens), step)]
            if all(len(self.encoding.encode(p)) <= OPENAI_MAX_INPUT_TOKENS for p in pieces):
                return pieces
            step -= 256  # decoding at a split can merge differently; back off and retry

    def cache_path(self, chunk):
        key = hashlib.sha256(f"{self.model_id}\n{chunk}".encode()).hexdigest()
        return self.cache_dir / f"{key}.npy"

    def fetch(self, chunks):
        """Request vectors for uncached chunks, in token- and count-limited batches."""
        batches = plan_batches(chunks, lambda chunk: len(self.encoding.encode(chunk)))

        self.cache_dir.mkdir(parents=True, exist_ok=True)
        for number, (batch, batch_tokens) in enumerate(batches, 1):
            if self.client is None:
                self.client = self.client_factory()
            print(f"  {self.model_id}: request {number}/{len(batches)} "
                  f"({len(batch)} inputs, {batch_tokens} tokens)", flush=True)
            response = self.client.embeddings.create(
                model=self.model_id, input=batch, encoding_format="float"
            )
            self.requests += 1
            data = sorted(response.data, key=lambda item: item.index)
            if [item.index for item in data] != list(range(len(batch))):
                raise RuntimeError(f"{self.model_id}: response indices do not match the batch")
            for chunk, item in zip(batch, data):
                vector = np.asarray(item.embedding, dtype=np.float32)
                if self.dimensions is None:
                    self.dimensions = vector.size
                if vector.size != self.dimensions or not np.isfinite(vector).all():
                    raise RuntimeError(f"{self.model_id}: malformed embedding of size {vector.size}")
                np.save(self.cache_path(chunk), vector)

    def encode(self, texts_by_split):
        per_text = {s: [self.chunks(t) for t in texts] for s, texts in texts_by_split.items()}
        unique = dict.fromkeys(c for chunks in per_text.values() for cs in chunks for c in cs)
        missing = [c for c in unique if not self.cache_path(c).exists()]
        print(f"Encoding {sum(map(len, texts_by_split.values()))} résumés with {self.model_id}: "
              f"{len(unique)} chunks, {len(unique) - len(missing)} cached, {len(missing)} to request",
              flush=True)
        if missing:
            self.fetch(missing)
        vectors = {
            s: np.stack([pool([np.load(self.cache_path(c)) for c in cs]) for cs in chunks])
            for s, chunks in per_text.items()
        }
        self.dimensions = vectors["train"].shape[1]
        return vectors


def make_encoder(embedding_names, openai_cache, client_factory=make_openai_client):
    """Encode each split once per embedding model.

    Chunks are cut per model (not shared across models as in run_experiment.py) so an
    encoder's features do not change depending on which other models --models selects.
    """
    if not embedding_names:
        return None
    models = {}
    for name in embedding_names:
        if name in API_EMBEDDING_MODELS:
            models[name] = OpenAIEncoder(API_EMBEDDING_MODELS[name], openai_cache, client_factory)
            continue
        from sentence_transformers import SentenceTransformer

        print(f"Loading {EMBEDDING_MODELS[name]} on CPU", flush=True)
        models[name] = SentenceTransformer(
            EMBEDDING_MODELS[name], device="cpu", trust_remote_code=False
        )

    def encode_all(texts_by_split):
        cache = {}

        def encoders(name):
            if name not in cache:
                model = models[name]
                if name in API_EMBEDDING_MODELS:
                    cache[name] = model.encode(texts_by_split)
                else:
                    print(f"Encoding {sum(map(len, texts_by_split.values()))} résumés with {name}",
                          flush=True)
                    cache[name] = {
                        s: encode_resumes(model, [split_text(t, [model]) for t in texts])
                        for s, texts in texts_by_split.items()
                    }
            return cache[name]

        return encoders

    encode_all.models = models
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


def main(argv=None, client_factory=make_openai_client):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--dataset", type=Path, default=HERE / "dataset",
                        help=f"Directory containing {MANIFEST}, {UNRESOLVED}, and the class folders")
    parser.add_argument("--models", nargs="+", choices=ALL_MODELS, default=None,
                        help=f"Models to run (default: all local models; openai_large "
                             f"[{API_EMBEDDING_MODELS['openai_large']}] only when named)")
    parser.add_argument("--out", type=Path, default=None,
                        help="Output directory (default: results_openai when openai_large is "
                             "selected, else results_all)")
    parser.add_argument("--no-plots", action="store_true", help="Skip all PNG figures")
    parser.add_argument("--seed", type=int, default=42, help="Seed for UMAP and t-SNE")
    parser.add_argument("--any-split-sizes", action="store_true",
                        help=f"Do not require manifest split sizes {EXPECTED_SIZES}")
    parser.add_argument("--deid-review", type=Path, default=None,
                        help="De-identification review JSON required by openai_large "
                             "(default: <dataset>/deidentification_review.json)")
    parser.add_argument("--openai-cache", type=Path, default=HERE / ".openai_embedding_cache",
                        help="Directory caching OpenAI embeddings (holds vectors of résumé text)")
    args = parser.parse_args(argv)
    models = list(dict.fromkeys(args.models or [m for m in ALL_MODELS if m not in API_EMBEDDING_MODELS]))
    api_models = [m for m in models if m in API_EMBEDDING_MODELS]
    plots = not args.no_plots
    out = args.out or HERE / ("results_openai" if api_models else "results_all")
    review_path = args.deid_review or args.dataset / "deidentification_review.json"

    if api_models and out.resolve().name.startswith("results_phase4"):
        parser.error(f"--out {out} is a Phase 4 directory; API results must be saved separately")
    try:
        original, excluded = load_splits(args.dataset, check_sizes=not args.any_split_sizes)
        review = require_api_approval(args.dataset, review_path) if api_models else None
    except (OSError, ValueError) as error:
        parser.exit(1, f"{error}\n")
    datasets = {"original": original, "controlled": control_text(original)}
    labels = {s: [row[1] for row in rows] for s, rows in original.items()}
    for condition, data in datasets.items():  # same résumés, same order, in every condition
        assert all([r[:2] for r in data[s]] == [r[:2] for r in original[s]] for s in SPLITS), condition

    embedding_models = [m for m in models if m in EMBEDDING_MODELS or m in API_EMBEDDING_MODELS]
    encode_all = make_encoder(embedding_models, args.openai_cache, client_factory)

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
            if plots and model in embedding_models:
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
    write_csv(out / "excluded_groups.csv", ("source_id", "manifest_split", "reason"),
              [(sid, split, "unresolved_identifiers") for sid, split in excluded.items()])
    run_info = {
        "models": models,
        "eligible_groups": {s: len({r[0] for r in rows}) for s, rows in original.items()},
        "excluded_groups": len(excluded),
        "deidentification_review": review,
        "api_models": {
            name: {"model": API_EMBEDDING_MODELS[name],
                   "dimensions": encode_all.models[name].dimensions,
                   "requests": encode_all.models[name].requests}
            for name in api_models
        },
    }
    (out / "run_info.json").write_text(json.dumps(run_info, indent=2) + "\n", encoding="utf-8")
    print(f"\nWrote {len(results)} result rows to {out / 'results_table.csv'}")


if __name__ == "__main__":
    main()
