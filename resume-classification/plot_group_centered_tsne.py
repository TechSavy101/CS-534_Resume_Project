"""Side-by-side t-SNE of raw vs group-centered test embeddings, one figure per encoder.

Uses the 80 original-text test résumés (20 source groups × 4 classes) from
dataset/manifest_all_complete.csv. Group centering subtracts the mean of each source
group's four embeddings, removing what the four versions of one résumé share (its
content) so the remaining spread reflects differences between the versions.
Both panels use the same seed, perplexity, initialization, and class colors.
"""

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
from sklearn.manifold import TSNE
from threadpoolctl import threadpool_limits

from heldout_embeddings import (
    CACHE_DIR,
    CLASS_COLORS,
    PHASE6,
    cached_keys,
    check_out,
    group_center,
    load_test_resumes,
    test_embeddings,
)
from prepare_data import LABELS
from run_all import EMBEDDING_MODELS, HERE


def perplexity_for(n):
    return min(30, max(2, (n - 1) // 3))  # same rule as run_experiment.save_tsne


def project(vectors, seed, perplexity):
    with threadpool_limits(limits=1):
        return TSNE(n_components=2, init="random", random_state=seed,
                    perplexity=perplexity).fit_transform(vectors)


def l2_rows(vectors):
    """L2-normalize each row; all-zero rows stay zero."""
    vectors = np.asarray(vectors, dtype=np.float64)
    norms = np.linalg.norm(vectors, axis=1, keepdims=True)
    return np.divide(vectors, norms, out=np.zeros_like(vectors), where=norms > 0)


def combine(vectors, items, models):
    """Concatenated per-encoder blocks, each L2-normalized so every encoder has equal weight.

    raw:      normalize each encoder's embedding, then concatenate.
    centered: subtract each source group's mean within each encoder, normalize each
              nonzero residual, then concatenate.
    """
    raw = np.hstack([l2_rows(vectors[m]) for m in models])
    centered = np.hstack([l2_rows(group_center(vectors[m], items)) for m in models])
    return raw, centered


def check_same_order(models, items):
    """Every encoder's cache must hold the same ordered (source ID, class) keys as the test set."""
    expected = [(sid, label) for sid, label, _ in items]
    for name in models:
        if cached_keys(name, CACHE_DIR) != expected:
            raise ValueError(f"{name}: cached source IDs/classes differ from the test-set order")
    return expected


def plot(name, raw, centered, items, seed, path, heading=None):
    perplexity = perplexity_for(len(items))
    labels = np.array([label for _, label, _ in items])
    groups = len({sid for sid, _, _ in items})
    fig, axes = plt.subplots(1, 2, figsize=(14, 6.2), layout="constrained")
    try:
        for ax, (title, vectors) in zip(axes, (("Raw embeddings", raw),
                                               ("Group-centered embeddings", centered))):
            xy = project(vectors, seed, perplexity)
            for label in LABELS:
                points = xy[labels == label]
                ax.scatter(points[:, 0], points[:, 1], s=36, alpha=0.85,
                           color=CLASS_COLORS[label], label=label)
            ax.set(title=title, xlabel="t-SNE 1", ylabel="t-SNE 2")
        axes[0].legend(title="True class", loc="best", fontsize=9)
        fig.suptitle(f"{heading or f'{name} ({EMBEDDING_MODELS[name]})'}: {len(items)} test résumés, "
                     f"{groups} source groups; t-SNE seed {seed}, perplexity {perplexity}")
        fig.savefig(path, dpi=160, format="png")
    finally:
        plt.close(fig)
    return perplexity


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--models", nargs="+", choices=list(EMBEDDING_MODELS),
                        default=["minilm", "bge", "mpnet"])
    parser.add_argument("--dataset", type=Path, default=HERE / "dataset")
    parser.add_argument("--out", type=Path,
                        default=PHASE6 / "group_centered_tsne")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--overwrite", action="store_true", help="Replace existing PNGs")
    parser.add_argument("--combined-only", action="store_true",
                        help="Only draw the combined figure (encoders concatenated with equal "
                             "weight) from cached embeddings; per-encoder PNGs are left untouched")
    args = parser.parse_args(argv)
    models = [m for m in EMBEDDING_MODELS if m in set(args.models)]  # registry order
    if args.combined_only and len(models) < 2:
        parser.error("--combined-only needs at least two --models")
    per_model = [] if args.combined_only else models
    paths = {m: args.out.resolve() / f"{m}_raw_vs_group_centered_tsne.png" for m in per_model}
    if len(models) >= 2:
        stem = "combined" if models == ["minilm", "bge", "mpnet"] else "combined_" + "+".join(models)
        paths["combined"] = args.out.resolve() / f"{stem}_raw_vs_group_centered_tsne.png"
    out = check_out(parser, args.out, args.overwrite, paths.values())

    items = load_test_resumes(args.dataset)
    try:
        vectors = test_embeddings(models, items, CACHE_DIR, cached_only=args.combined_only)
        if "combined" in paths:
            check_same_order(models, items)
    except ValueError as error:
        parser.exit(1, f"{error}\n")
    groups = len({sid for sid, _, _ in items})
    for name in per_model:
        centered = group_center(vectors[name], items)
        perplexity = plot(name, vectors[name], centered, items, args.seed, paths[name])
        print(f"{name}: plotted {len(items)} test résumés from {groups} source groups "
              f"(perplexity {perplexity}, seed {args.seed}) -> {paths[name]}")
    if "combined" in paths:
        raw, centered = combine(vectors, items, models)
        dims = "+".join(str(vectors[m].shape[1]) for m in models)
        heading = f"Combined {' + '.join(models)} ({dims} = {raw.shape[1]} dims, equal weight)"
        perplexity = plot("combined", raw, centered, items, args.seed, paths["combined"], heading)
        print(f"combined ({', '.join(models)}; same ordered source IDs and classes; {raw.shape[1]} "
              f"dims): plotted {len(items)} test résumés from {groups} source groups "
              f"(perplexity {perplexity}, seed {args.seed}) -> {paths['combined']}")
    print(f"Figures in {out}")
    return paths


if __name__ == "__main__":
    main()
