"""Can the photo tell us what an object is made of? (An experiment, not wired in.)

Why it matters: friction comes from the material table, which needs a material
name. Only about a third of ABO listings give one, & a real scanned object
gives none. If a small head on the photo embedding could name the material
reliably, `friction_estimate` could be fed for every object.

What this does:
  - Labels: ABO's free-text material field, mapped onto the material table's
    own names with the table's `lookup` (so "Stainless Steel" -> stainless_steel).
    A listing is used only if its material text resolves to exactly ONE table
    material. Classes with fewer than MIN_CLASS examples are left out.
  - Model: a small MLP from the frozen photo embedding to one score per class.
  - Test: 5-fold cross-validation BY FAMILY. The labelled products are cut
    into 5 groups with whole families kept together; each group is predicted
    by a model trained on the other four. Every labelled product is therefore
    scored once, by a model that never saw it or its variants.
  - Reported: top-1 accuracy (the first guess is right), top-3 accuracy (the
    right answer is among the first three), each next to the "always say the
    most common material(s)" baseline, & what the guesses would do to friction.

Usage: uv run python -m physest.estimator.material
"""

import argparse
import collections
import hashlib

import numpy as np
import torch
import torch.nn as nn

from physest.materials import friction_estimate, lookup

MIN_CLASS = 30
FOLDS = 5


def material_label(text):
    """ABO material text -> a material-table name, or None.

    ABO joins several materials with " | ". The label is used only when every
    part that the table recognises points to the same single material.
    """
    names = {m.name for m in (lookup(part.strip()) for part in (text or "").split("|")) if m}
    return next(iter(names)) if len(names) == 1 else None


def fold_of(family_id, folds=FOLDS, seed=0):
    """Which cross-validation group a family belongs to (stable hash)."""
    digest = hashlib.sha256(f"fold:{seed}:{family_id}".encode()).digest()
    return int.from_bytes(digest[:8], "big") % folds


def top_k_accuracy(scores, labels, k):
    """Share of rows whose true class is among the k highest-scoring classes."""
    top = np.argsort(-np.asarray(scores), axis=1)[:, :k]
    return float(np.mean([label in row for label, row in zip(labels, top)]))


def train_classifier(x, y, n_classes, epochs=30, seed=0):
    """Fit the MLP & return a function scores(x) -> [n, n_classes]."""
    torch.manual_seed(seed)
    mean, std = x.mean(0), x.std(0) + 1e-6
    xt = torch.tensor((x - mean) / std, dtype=torch.float32)
    yt = torch.tensor(y)
    model = nn.Sequential(nn.Dropout(0.2), nn.Linear(x.shape[1], 256), nn.GELU(),
                          nn.Dropout(0.2), nn.Linear(256, n_classes))
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-2)
    shuffle = torch.Generator().manual_seed(seed)
    threads = torch.get_num_threads()
    torch.set_num_threads(1)  # tiny model: one thread is fastest (see head.py)
    try:
        for _ in range(epochs):
            model.train()
            perm = torch.randperm(len(xt), generator=shuffle)
            for i in range(0, len(perm), 128):
                idx = perm[i:i + 128]
                loss = nn.functional.cross_entropy(model(xt[idx]), yt[idx])
                opt.zero_grad()
                loss.backward()
                opt.step()
    finally:
        torch.set_num_threads(threads)
    model.eval()

    def scores(new_x):
        with torch.no_grad():
            return model(torch.tensor((new_x - mean) / std, dtype=torch.float32)).numpy()
    return scores


def cross_validate(rows, embeddings, family_of, min_class=MIN_CLASS, folds=FOLDS):
    """Run the experiment. Returns a dict of results (see main for the keys)."""
    labelled = [(r, material_label(r["material"])) for r in rows]
    labelled = [(r, m) for r, m in labelled if m is not None]
    counts = collections.Counter(m for _, m in labelled)
    classes = sorted(c for c, n in counts.items() if n >= min_class)
    index = {c: i for i, c in enumerate(classes)}
    used = [(r, m) for r, m in labelled if m in index]

    x = np.stack([embeddings[r["item_id"]] for r, _ in used]).astype(np.float64)
    y = np.array([index[m] for _, m in used])
    fold = np.array([fold_of(family_of[r["item_id"]], folds) for r, _ in used])
    scores = np.zeros((len(used), len(classes)))
    baseline = np.zeros_like(scores)
    for k in range(folds):
        train, test = fold != k, fold == k
        scores[test] = train_classifier(x[train], y[train], len(classes))(x[test])
        # Baseline: rank classes by how common they are in the training folds.
        baseline[test] = np.bincount(y[train], minlength=len(classes))

    # What would the guesses do to friction? Compare the friction the table
    # gives for the guessed material with the one for the true material.
    friction = np.array([friction_estimate(c).mean for c in classes])
    default = friction_estimate(None).mean
    guess = scores.argmax(1)
    return {
        "listings": len(rows), "with_one_table_material": len(labelled), "used": len(used),
        "classes": classes, "class_counts": [counts[c] for c in classes],
        "top1": top_k_accuracy(scores, y, 1), "top3": top_k_accuracy(scores, y, 3),
        "baseline_top1": top_k_accuracy(baseline, y, 1),
        "baseline_top3": top_k_accuracy(baseline, y, 3),
        # Mean recall over classes: accuracy if every material were equally common.
        "balanced_top1": float(np.mean([np.mean(guess[y == i] == i) for i in range(len(classes))])),
        "per_class_recall": {c: float(np.mean(guess[y == i] == i)) for i, c in enumerate(classes)},
        "friction_error_guess": float(np.mean(np.abs(friction[guess] - friction[y]))),
        "friction_error_default": float(np.mean(np.abs(default - friction[y]))),
        "friction_error_baseline": float(np.mean(np.abs(friction[baseline.argmax(1)] - friction[y]))),
    }


def main():
    from physest.estimator.data import load_sets
    from physest.estimator.embed import cache_path, load_embeddings
    from physest.estimator.families import build_families
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--dir", default="data/abo")
    a = ap.parse_args()
    sets = load_sets(a.dir)
    emb = load_embeddings(cache_path(a.dir))
    rows = [r for r in sets["train"] + sets["val"] if r["item_id"] in emb]
    r = cross_validate(rows, emb, build_families(rows, emb))
    print(f"{r['listings']} non-benchmark products; {r['with_one_table_material']} have material "
          f"text that maps to exactly one table material; {r['used']} of those are in the "
          f"{len(r['classes'])} classes with at least {MIN_CLASS} examples")
    print("\n| | top-1 | top-3 |\n|---|---|---|")
    print(f"| photo head ({FOLDS}-fold, split by family) | {100 * r['top1']:.1f}% | {100 * r['top3']:.1f}% |")
    print(f"| always the most common material(s) | {100 * r['baseline_top1']:.1f}% | {100 * r['baseline_top3']:.1f}% |")
    print(f"\nbalanced top-1 (average over materials, each counted equally): {100 * r['balanced_top1']:.1f}%")
    print("\nmean |friction from guessed material - friction from true material|: "
          f"photo head {r['friction_error_guess']:.3f}; always the most common material "
          f"{r['friction_error_baseline']:.3f}; table's wide default for everything "
          f"{r['friction_error_default']:.3f}")
    print("\n| material | examples | recall |\n|---|---|---|")
    for c, n in sorted(zip(r["classes"], r["class_counts"]), key=lambda t: -t[1]):
        print(f"| {c} | {n} | {100 * r['per_class_recall'][c]:.0f}% |")


if __name__ == "__main__":
    main()
