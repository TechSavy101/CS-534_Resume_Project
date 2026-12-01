"""Compare local encoders on the 80 held-out résumés (local only, no hosted API).

For raw and group-centered embeddings, each encoder's 80×80 cosine-similarity matrix
is reduced to its upper triangle (diagonal excluded) and every pair of encoders is
compared with Spearman correlation. Raw similarities are also compared using only pairs
from different source IDs (and, for contrast, only same-source pairs) to show whether
matches within one résumé group drive the agreement. Seeded K-means with four clusters
on the full vectors is scored with ARI against the true class labels.

P-values are not reported: pairwise similarities share résumés and are not independent.
"""

import argparse
import json
from itertools import combinations
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
from scipy.stats import spearmanr
from sklearn.cluster import KMeans
from sklearn.metrics import adjusted_rand_score
from threadpoolctl import threadpool_limits

from heldout_embeddings import (
    CACHE_DIR,
    PHASE6,
    check_out,
    expected_meta,
    group_center,
    load_test_resumes,
    test_embeddings,
)
from prepare_data import LABELS, write_csv
from run_all import EMBEDDING_MODELS, HERE
from run_phase6 import versions

# condition -> (embedding variant, which upper-triangle pairs)
CORRELATIONS = {
    "raw": ("raw", "all"),
    "raw_different_source": ("raw", "different_source"),
    "raw_same_source": ("raw", "same_source"),
    "group_centered": ("group_centered", "all"),
}
N_INIT = 10


def cosine_matrix(vectors):
    norms = np.linalg.norm(vectors, axis=1, keepdims=True)
    if (norms == 0).any():
        raise ValueError("Zero vector; cosine similarity is undefined")
    unit = vectors / norms
    return unit @ unit.T


def pair_mask(items, which):
    """Boolean mask over the strict upper triangle (diagonal excluded)."""
    sids = np.array([sid for sid, _, _ in items])
    upper = np.triu(np.ones((len(items), len(items)), dtype=bool), k=1)
    same = sids[:, None] == sids[None, :]
    return {"all": upper, "same_source": upper & same, "different_source": upper & ~same}[which]


def heatmap(matrix, models, title, path):
    fig, ax = plt.subplots(figsize=(1.6 * len(models) + 2.5, 1.4 * len(models) + 1.8),
                           layout="constrained")
    try:
        image = ax.imshow(matrix, cmap="RdBu_r", vmin=-1, vmax=1)
        for i in range(len(models)):
            for j in range(len(models)):
                ax.text(j, i, f"{matrix[i, j]:.3f}", ha="center", va="center",
                        color="white" if abs(matrix[i, j]) > 0.6 else "black", fontsize=11)
        ax.set(xticks=range(len(models)), yticks=range(len(models)),
               xticklabels=models, yticklabels=models, title=title)
        fig.colorbar(image, ax=ax, label="Spearman ρ")
        fig.savefig(path, dpi=160, format="png")
    finally:
        plt.close(fig)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--models", nargs="+", choices=list(EMBEDDING_MODELS),
                        default=["minilm", "bge", "mpnet"])
    parser.add_argument("--dataset", type=Path, default=HERE / "dataset")
    parser.add_argument("--out", type=Path, default=None,
                        help="Output folder (default: results_phase6/encoder_comparison/<models>)")
    parser.add_argument("--seed", type=int, default=42, help="K-means seed")
    parser.add_argument("--overwrite", action="store_true", help="Replace existing outputs")
    args = parser.parse_args(argv)
    models = list(dict.fromkeys(args.models))
    out = (args.out or PHASE6 / "encoder_comparison" / "+".join(models)).resolve()
    pairwise = len(models) >= 2

    files = {"clustering": out / "clustering_metrics.csv",
             "similarity_summary": out / "similarity_summary.csv",
             "run_info": out / "run_info.json"}
    if pairwise:
        files["correlations"] = out / "encoder_spearman.csv"
        for condition in CORRELATIONS:
            files[f"{condition}_matrix"] = out / f"spearman_matrix_{condition}.csv"
            files[f"{condition}_heatmap"] = out / f"spearman_heatmap_{condition}.png"
    check_out(parser, out, args.overwrite, files.values())

    items = load_test_resumes(args.dataset)
    groups = len({sid for sid, _, _ in items})
    labels = [label for _, label, _ in items]
    raw = test_embeddings(models, items, CACHE_DIR)
    variants = {"raw": raw, "group_centered": {m: group_center(raw[m], items) for m in models}}
    print(f"Comparing {len(models)} encoders on {len(items)} test résumés from {groups} source groups")

    similarities = {v: {m: cosine_matrix(vecs[m]) for m in models} for v, vecs in variants.items()}

    summary_rows = []
    for variant in variants:
        for m in models:
            sim = similarities[variant][m]
            same, diff = (sim[pair_mask(items, w)] for w in ("same_source", "different_source"))
            summary_rows.append((m, variant, f"{same.mean():.6f}", f"{diff.mean():.6f}",
                                 f"{same.mean() - diff.mean():.6f}", same.size, diff.size))
    write_csv(files["similarity_summary"],
              ("model", "embedding", "mean_cosine_same_source", "mean_cosine_different_source",
               "gap", "n_same_source_pairs", "n_different_source_pairs"), summary_rows)

    if pairwise:
        long_rows = []
        for condition, (variant, which) in CORRELATIONS.items():
            mask = pair_mask(items, which)
            matrix = np.eye(len(models))
            for (i, a), (j, b) in combinations(enumerate(models), 2):
                rho = spearmanr(similarities[variant][a][mask], similarities[variant][b][mask]).statistic
                matrix[i, j] = matrix[j, i] = rho
                long_rows.append((condition, variant, which, a, b, f"{rho:.6f}", int(mask.sum())))
            write_csv(files[f"{condition}_matrix"], ("model", *models),
                      [(m, *(f"{v:.6f}" for v in row)) for m, row in zip(models, matrix)])
            heatmap(matrix, models,
                    f"Cosine-similarity agreement: {condition.replace('_', ' ')}\n"
                    f"({int(mask.sum())} résumé pairs, {len(items)} test résumés)",
                    files[f"{condition}_heatmap"])
        write_csv(files["correlations"],
                  ("condition", "embedding", "pairs", "model_a", "model_b", "spearman_rho", "n_pairs"),
                  long_rows)
    else:
        print("One encoder selected: encoder-pair correlations need at least two; skipped.")

    cluster_rows = []
    for variant, vecs in variants.items():
        for m in models:
            with threadpool_limits(limits=1):
                kmeans = KMeans(n_clusters=len(LABELS), random_state=args.seed, n_init=N_INIT)
                assigned = kmeans.fit_predict(vecs[m])
            sizes = np.bincount(assigned, minlength=len(LABELS))
            cluster_rows.append((m, variant, len(LABELS), args.seed, N_INIT, len(items),
                                 vecs[m].shape[1], f"{adjusted_rand_score(labels, assigned):.6f}",
                                 f"{kmeans.inertia_:.6f}", "/".join(map(str, sizes))))
    write_csv(files["clustering"],
              ("model", "embedding", "n_clusters", "seed", "n_init", "n_resumes", "n_dims",
               "ari_vs_class", "inertia", "cluster_sizes"), cluster_rows)

    run_info = {
        "test_resumes": len(items), "source_groups": groups, "text": "original",
        "models": {m: {k: expected_meta(m, items)[k] for k in ("model_id", "revision", "method")}
                   for m in models},
        "inputs_sha256": expected_meta(models[0], items)["inputs_sha256"],
        "embedding_cache": {m: str(CACHE_DIR / f"{m}.npz") for m in models},
        "correlation_pairs": "strict upper triangle of each 80x80 cosine matrix",
        "kmeans": {"n_clusters": len(LABELS), "seed": args.seed, "n_init": N_INIT,
                   "input": "full vectors (raw are L2-normalized; group-centered are not rescaled)"},
        "hosted_api_calls": 0,
        "dependency_versions": versions(),
    }
    files["run_info"].write_text(json.dumps(run_info, indent=2) + "\n", encoding="utf-8")

    for row in cluster_rows:
        print(f"  K-means ARI {row[0]:<7} {row[1]:<15} {row[7]}")
    if pairwise:
        for row in long_rows:
            print(f"  Spearman {row[0]:<21} {row[3]:>6} vs {row[4]:<6} {row[5]}  (n={row[6]})")
    print("\nOutputs:")
    for path in files.values():
        print(f"  {path}")
    return files


if __name__ == "__main__":
    main()
