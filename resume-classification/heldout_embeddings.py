"""Shared helpers for analyses of the 80 held-out (test) résumés.

Loads the original-text test résumés in manifest order, embeds them with the local
encoders registered in run_all.EMBEDDING_MODELS (per-model chunking with split_text and
pooling with encode_resumes, exactly as run_all does), caches the vectors per encoder,
and centers embeddings within each source group.

Each encoder's cache file is reused only when its model ID, cached model revision,
embedding method, and the ordered test inputs (source ID, class, text hash) all match;
otherwise only that encoder is recomputed. Everything runs locally: encoders load from
the Hugging Face cache in offline mode and no hosted API is called.
"""

import os

os.environ.setdefault("HF_HUB_OFFLINE", "1")  # local cache only

import hashlib
import json
from pathlib import Path

import numpy as np

from prepare_data import LABELS, read_csv
from run_all import EMBEDDING_MODELS, HERE, MANIFEST, encode_resumes, load_splits, make_encoder, split_text
from run_phase6 import model_revision, protected

PHASE6 = HERE / "results_phase6"
CACHE_DIR = PHASE6 / "test_embedding_cache"
EXPECTED_TEST = {"resumes": 80, "source_groups": 20}
METHOD = "run_experiment.split_text(per-model)+encode_resumes(mean of normalized chunks, L2)"
FOLDER_TO_LABEL = dict(zip(("human", "light_ai", "heavy_ai", "full_ai"), LABELS))
# Fixed per class so every figure uses the same colors (matplotlib's default C0..C3).
CLASS_COLORS = dict(zip(LABELS, ("#1f77b4", "#ff7f0e", "#2ca02c", "#d62728")))


def load_test_resumes(dataset=HERE / "dataset"):
    """[(source_id, label, text)] for the test split, in manifest row order, validated."""
    by_split, _ = load_splits(dataset, check_sizes=True, exclude_unresolved=False)
    text_of = {(sid, label): text for sid, label, text in by_split["test"]}
    order = [(row["source_id"], FOLDER_TO_LABEL[row["class_name"]])
             for row in read_csv(dataset / MANIFEST, ("source_id", "class_name", "split"))
             if row["split"] == "test"]
    if sorted(order) != sorted(text_of):
        raise ValueError("Manifest test rows do not match the loaded test résumés")
    items = [(sid, label, text_of[(sid, label)]) for sid, label in order]
    check_groups(items)
    groups = len({sid for sid, _, _ in items})
    if (len(items), groups) != (EXPECTED_TEST["resumes"], EXPECTED_TEST["source_groups"]):
        raise ValueError(f"Expected {EXPECTED_TEST}, found {len(items)} résumés in {groups} groups")
    return items


def check_groups(items):
    """Every source ID must have exactly one résumé from each of the four classes."""
    labels_of = {}
    for sid, label, _ in items:
        labels_of.setdefault(sid, []).append(label)
    bad = {sid: labels for sid, labels in labels_of.items() if sorted(labels) != sorted(LABELS)}
    if bad:
        raise ValueError(f"Source groups without exactly one résumé per class: {bad}")
    return labels_of


def inputs_digest(items):
    digest = hashlib.sha256()
    for sid, label, text in items:
        digest.update(f"{sid}\t{label}\t{hashlib.sha256(text.encode()).hexdigest()}\n".encode())
    return digest.hexdigest()


def expected_meta(name, items):
    return {
        "encoder": name,
        "model_id": EMBEDDING_MODELS[name],
        "revision": model_revision(name),
        "method": METHOD,
        "keys": [[sid, label] for sid, label, _ in items],
        "inputs_sha256": inputs_digest(items),
    }


def read_cache(path, expected):
    """Cached vectors if the file matches `expected`, else (None, reason)."""
    if not path.exists():
        return None, "no cache"
    try:
        with np.load(path, allow_pickle=False) as data:
            meta, vectors = json.loads(str(data["meta"])), data["vectors"]
    except (OSError, ValueError, KeyError) as error:
        return None, f"unreadable cache ({error})"
    for key in ("model_id", "revision", "method", "keys", "inputs_sha256"):
        if meta.get(key) != expected[key]:
            return None, f"{key} changed"
    if vectors.shape[0] != len(expected["keys"]) or not np.isfinite(vectors).all():
        return None, f"bad vector array {vectors.shape}"
    return vectors, "valid"


def cached_keys(name, cache_dir=CACHE_DIR):
    """Ordered (source_id, label) pairs stored in an encoder's cache file."""
    with np.load(cache_dir / f"{name}.npz", allow_pickle=False) as data:
        return [tuple(key) for key in json.loads(str(data["meta"]))["keys"]]


def test_embeddings(names, items, cache_dir=CACHE_DIR, cached_only=False):
    """{encoder: (80, d) array of L2-normalized test embeddings}, computing only what is stale.

    With cached_only, a missing or stale cache is an error instead of a recomputation.
    """
    unknown = [n for n in names if n not in EMBEDDING_MODELS]
    if unknown:
        raise ValueError(f"Not a registered local encoder: {unknown}")
    vectors = {}
    for name in names:
        path = cache_dir / f"{name}.npz"
        meta = expected_meta(name, items)
        cached, status = read_cache(path, meta)
        if cached is not None:
            print(f"{name}: using cached test embeddings {path}")
            vectors[name] = cached
            continue
        if cached_only:
            raise ValueError(f"{name}: no valid cached test embeddings at {path} ({status}); "
                             f"run without --combined-only to compute them")
        print(f"{name}: computing test embeddings ({status})", flush=True)
        model = make_encoder([name], openai_cache=None).models[name]
        array = encode_resumes(model, [split_text(text, [model]) for _, _, text in items])
        array = np.asarray(array, dtype=np.float32)
        cache_dir.mkdir(parents=True, exist_ok=True)
        tmp = path.with_name(path.stem + ".tmp.npz")
        np.savez(tmp, vectors=array, meta=np.array(json.dumps(meta)))
        tmp.replace(path)
        print(f"{name}: cached {array.shape} at {path}")
        vectors[name] = array
    return vectors


def group_center(vectors, items):
    """Subtract each source group's mean (over its four class versions) from its members."""
    check_groups(items)
    vectors = np.asarray(vectors, dtype=np.float64)
    sids = np.array([sid for sid, _, _ in items])
    centered = np.empty_like(vectors)
    for sid in dict.fromkeys(sids):
        rows = sids == sid
        if rows.sum() != len(LABELS):
            raise ValueError(f"Group {sid} has {rows.sum()} résumés")
        centered[rows] = vectors[rows] - vectors[rows].mean(axis=0)
    return centered


def check_out(parser, out, overwrite, files):
    """Refuse earlier phases' folders, and refuse to replace existing outputs unless asked."""
    out = out.resolve()
    if protected(out):
        parser.error(f"--out {out} is inside {protected(out)}, an earlier phase's results")
    existing = [p for p in files if p.exists()]
    if existing and not overwrite:
        parser.error("Would overwrite existing output (pass --overwrite to replace):\n  "
                     + "\n  ".join(map(str, existing)))
    out.mkdir(parents=True, exist_ok=True)
    return out
