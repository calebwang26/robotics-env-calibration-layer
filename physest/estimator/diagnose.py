"""Why does the estimator fail on small everyday objects? (tracker item B17)

B15 found that the heads trained on ABO do badly on measured objects outside
ABO (Physics 101, VisPhysQuant). This script tests each suspected cause on its
own, so we know which ones actually explain the error before fixing anything:

  a. Scale mismatch   ABO is mostly kilogram-sized products; the measured
                      objects weigh grams. Does the head pull light objects
                      toward ABO's typical mass?
  b. Framing          ABO photos are tight studio shots; the measured objects
                      sit small in a wider scene. Does cropping help?
  c. Size input       Physics 101 gives a volume, not a bounding box. Is the
                      cube stand-in the problem? Compare with "density from
                      the photo alone, times the measured volume".
  d. In-domain data   How much does a little data from the same dataset buy?
                      Cross-validated inside each dataset, & trained on one
                      dataset & tested on the other. NEVER to be quoted as an
                      "outside ABO" number: the model has seen that dataset.
  e. Simple priors    Does a nearest-neighbour lookup in the ABO training data,
                      or a per-category median, beat the head?

It changes nothing & saves nothing except cached crops & embeddings. Needs the
ABO embeddings (embed.py), the saved heads (run_v2 --save) & the external
photos (external.py fetches them).

Usage: uv run python -m physest.estimator.diagnose
"""

import argparse
import collections
import copy
import hashlib

import numpy as np
import torch

from physest.datasets import phys101, visphysquant
from physest.estimator import crops
from physest.estimator.external import cube_dims, score
from physest.estimator.head import HeadConfig, TrainedHead, train_head
from physest.estimator.predict import DEFAULT_DIR, HEAD_WITH_SIZE, HEAD_WITHOUT_SIZE, Predictor

MASS_BINS = [(0.0, 0.1, "under 100 g"), (0.1, 1.0, "100 g to 1 kg"),
             (1.0, 10.0, "1 to 10 kg"), (10.0, float("inf"), "over 10 kg")]
FOLDS = 5


# ---- the measured objects as rows the heads understand ------------------------
def external_rows(dataset, root=None):
    """The dataset's objects as dict rows like ABO's (item_id, weight_kg, sizes).

    Physics 101 has a measured volume, so its rows carry a cube of that volume
    as the "bounding box" & a density. VisPhysQuant has no size: its rows get
    placeholder sizes of 1 m, which only the photo-only head may be given.
    `category` is the object family in Physics 101 (e.g. "w_block"), "" otherwise.
    """
    rows = []
    if dataset == "phys101":
        for r in phys101.load(root or phys101.DEFAULT_DIR):
            side = cube_dims(r.values["volume_m3"])[0]
            rows.append({"item_id": r.object_id, "product_type": "", "weight_kg": r.values["mass"],
                         "length_m": side, "width_m": side, "height_m": side,
                         "density_kg_m3": r.values["density_kg_m3"],
                         "category": r.object_id.rsplit("_", 1)[0], "has_size": True})
    elif dataset == "visphysquant":
        for r in visphysquant.load(root or visphysquant.DEFAULT_DIR):
            rows.append({"item_id": r.object_id, "product_type": "", "weight_kg": r.values["mass"],
                         "length_m": 1.0, "width_m": 1.0, "height_m": 1.0,
                         "density_kg_m3": r.values["mass"], "category": "", "has_size": False})
    else:
        raise ValueError(f"unknown dataset {dataset!r}")
    return rows


def log_mass(rows):
    return np.log([r["weight_kg"] for r in rows])


def log_volume(rows):
    return np.log([r["length_m"] * r["width_m"] * r["height_m"] for r in rows])


# ---- a. error by true mass --------------------------------------------------------
def by_mass_bin(true_kg, mu, sigma, bins=MASS_BINS):
    """Scores of predictions (mu, sigma of ln mass) within each true-mass bin.
    Returns [(label, n, scores or None)]."""
    true_kg, mu, sigma = (np.asarray(a, float) for a in (true_kg, mu, sigma))
    out = []
    for low, high, label in bins:
        m = (true_kg >= low) & (true_kg < high)
        out.append((label, int(m.sum()), score(mu[m], sigma[m], true_kg[m]) if m.sum() >= 2 else None))
    return out


def slope(x, y):
    """Slope of the best straight line of y against x. For predicted against
    true ln(mass): 1 means predictions track the truth fully; below 1 means
    they are squeezed toward the middle."""
    x, y = np.asarray(x, float), np.asarray(y, float)
    return float(np.cov(x, y)[0, 1] / np.var(x, ddof=1))


# ---- e. nearest neighbours in the training data -------------------------------------
def unit(vectors):
    v = np.asarray(vectors, np.float32)
    return v / np.linalg.norm(v, axis=1, keepdims=True)


def knn_predict(query, reference, values, k=10):
    """For each query embedding, look up its k most similar reference
    embeddings (cosine similarity) & return the median & the spread of their
    values, plus the similarity of the single nearest one."""
    sims = unit(query) @ unit(reference).T
    nearest = np.argsort(-sims, axis=1)[:, :k]
    picked = np.asarray(values, float)[nearest]
    return np.median(picked, axis=1), picked.std(axis=1) + 1e-3, sims.max(axis=1)


# ---- d. learning from a little in-domain data ----------------------------------------
def fold_ids(rows, folds=FOLDS, seed=0, by_category=False):
    """A fold number per row. Random folds use a hash of the object id (stable
    across runs). by_category puts each whole category in its own fold, so a
    model is always tested on a kind of object it has not seen."""
    if by_category:
        names = sorted({r["category"] for r in rows})
        return np.array([names.index(r["category"]) for r in rows])
    return np.array([int.from_bytes(hashlib.sha256(f"{seed}:{r['item_id']}".encode()).digest()[:8],
                                    "big") % folds for r in rows])


def ridge_fit(x, t, alpha):
    """Ridge regression (a straight-line model with a penalty `alpha` on large
    weights, which is what keeps 768 inputs from memorising 100 examples).
    Returns predict(new_x). Solved in the "dual" form, which only needs an
    n-by-n matrix: cheap when there are far fewer examples than inputs."""
    mean, std = x.mean(0), x.std(0) + 1e-6
    z = (x - mean) / std
    t_mean = t.mean()
    coef = np.linalg.solve(z @ z.T + alpha * np.eye(len(z)), t - t_mean)

    def predict(new_x):
        return ((new_x - mean) / std) @ z.T @ coef + t_mean
    return predict


def ridge_cv(x, t, alphas=(30.0, 100.0, 300.0, 1000.0, 3000.0, 10000.0), folds=4):
    """Pick alpha by cross-validation inside the given data, refit on all of
    it, & return (predict, sigma) where sigma is the spread of the held-out
    errors at the chosen alpha: an honest error bar, since a model's errors on
    its own training points are too small."""
    part = np.arange(len(x)) % folds
    best = None
    for alpha in alphas:
        resid = np.zeros(len(x))
        for k in range(folds):
            resid[part == k] = t[part == k] - ridge_fit(x[part != k], t[part != k], alpha)(x[part == k])
        rms = float(np.sqrt(np.mean(resid ** 2)))
        if best is None or rms < best[0]:
            best = (rms, alpha)
    return ridge_fit(x, t, best[1]), best[0]


def fine_tune(head, rows, embeddings, epochs=60, lr=3e-4, seed=0):
    """Continue training a saved ABO head on a few new objects.

    All of the head's weights are updated, gently (a small learning rate & a
    fixed, small number of steps, chosen in advance & not tuned on the test
    folds). Returns a new TrainedHead; the original is not touched."""
    torch.manual_seed(seed)
    model = copy.deepcopy(head.model)
    f = copy.copy(head.featurizer)
    f.embeddings = embeddings
    x, y = f.inputs(rows), f.targets(rows)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=head.config.weight_decay)
    threads = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        model.train()
        for _ in range(epochs):
            mean, logvar = model(*x)
            loss = 0.5 * (logvar + (y - mean) ** 2 / logvar.exp()).mean()
            opt.zero_grad()
            loss.backward()
            opt.step()
    finally:
        torch.set_num_threads(threads)
    return TrainedHead(model.eval(), f, sigma_scale=head.sigma_scale)


def adapt_methods(rows, embeddings, head, use_volume):
    """The ways of using in-domain data that we compare. Each is a function
    (train rows, test rows) -> (mu, sigma) for the test rows' ln(mass).

    use_volume: predict ln(density) & add the measured ln(volume) (Physics 101
    only); otherwise predict ln(mass) directly.
    """
    def offset(some):  # what gets added back to turn the model's target into ln(mass)
        return log_volume(some) if use_volume else np.zeros(len(some))

    def target(some):
        return log_mass(some) - offset(some)

    def emb(some):
        return np.stack([embeddings[r["item_id"]] for r in some]).astype(np.float64)

    def zero_shot(some):
        return head.predict_log_mass(some, embeddings)

    def constant(train, test):
        t = target(train)
        return np.full(len(test), np.median(t)) + offset(test), np.full(len(test), t.std())

    def category_median(train, test):
        t, groups = target(train), collections.defaultdict(list)
        for r, v in zip(train, t):
            groups[r["category"]].append(v)
        mu = np.array([np.median(groups[r["category"]]) if r["category"] in groups else np.median(t)
                       for r in test])
        resid = t - np.array([np.median(groups[r["category"]]) for r in train])
        return mu + offset(test), np.full(len(test), max(resid.std(), 0.05))

    def head_as_is(train, test):
        return zero_shot(test)

    def head_shift(train, test):
        # One number: the head's average error on the training objects.
        resid = log_mass(train) - zero_shot(train)[0]
        return zero_shot(test)[0] + resid.mean(), np.full(len(test), resid.std())

    def head_line(train, test):
        # Two numbers: a straight line from the head's guess to the truth.
        m = zero_shot(train)[0]
        b = slope(m, log_mass(train))
        a = log_mass(train).mean() - b * m.mean()
        resid = log_mass(train) - (a + b * m)
        return a + b * zero_shot(test)[0], np.full(len(test), resid.std(ddof=2))

    def head_fine_tuned(train, test):
        return fine_tune(head, train, embeddings).predict_log_mass(test, embeddings)

    def new_linear_head(train, test):
        predict, sigma = ridge_cv(emb(train), target(train))
        return predict(emb(test)) + offset(test), np.full(len(test), sigma)

    methods = [("constant: median of the training objects", constant)]
    if any(r["category"] for r in rows):
        methods.append(("per-category median of the training objects", category_median))
    methods += [("ABO head as it is (no in-domain data)", head_as_is),
                ("ABO head + one fitted shift", head_shift),
                ("ABO head + a fitted straight line", head_line),
                ("ABO head, fine-tuned", head_fine_tuned),
                ("new linear head on the embeddings (ridge)", new_linear_head)]
    return methods


def cross_validate(rows, methods, fold):
    """Each object is predicted by a model fitted on the other folds.
    Returns [(method name, scores)]."""
    true = np.array([r["weight_kg"] for r in rows])
    out = []
    for name, method in methods:
        mu, sigma = np.zeros(len(rows)), np.ones(len(rows))
        for k in np.unique(fold):
            train = [r for r, f in zip(rows, fold) if f != k]
            test = [r for r, f in zip(rows, fold) if f == k]
            mu[fold == k], sigma[fold == k] = method(train, test)
        out.append((name, score(mu, sigma, true)))
    return out


def transfer(train_rows, test_rows, methods):
    """Fit each method on all of one dataset & score it on another."""
    true = np.array([r["weight_kg"] for r in test_rows])
    return [(name, score(*method(train_rows, test_rows), true)) for name, method in methods]


# ---- printing ----------------------------------------------------------------------
HEADER = ("ADE (kg) | ALDE | MnRE | in 68% band | in 95% band | mean log error | correlation |")


def fmt(s):
    return (f"{s['ADE']:.3f} | {s['ALDE']:.3f} | {s['MnRE']:.3f} | {100 * s['in 68%']:.0f}% | "
            f"{100 * s['in 95%']:.0f}% | {s['bias']:+.2f} | {s['corr']:.2f} |")


def table(title, first_column, results):
    print(f"\n**{title}**\n\n| {first_column} | {HEADER}\n|---|---|---|---|---|---|---|---|")
    for name, s in results:
        print(f"| {name} | {fmt(s)}")


def main():
    from physest.estimator.data import load_sets
    from physest.estimator.embed import cache_path, load_embeddings
    from physest.estimator.external import fetch_phys101_photos, fetch_visphysquant_frames
    from physest.estimator.families import build_families, split_by_family
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--dir", default="data/abo")
    ap.add_argument("--checkpoints", default=DEFAULT_DIR)
    a = ap.parse_args()

    # ABO, split exactly as in run_v2, so "validation" is what the saved heads never trained on.
    sets = load_sets(a.dir)
    abo_emb = load_embeddings(cache_path(a.dir))
    pool = [r for r in sets["train"] + sets["val"] if r["item_id"] in abo_emb]
    bench = [r for r in sets["benchmark"] if r["item_id"] in abo_emb]
    train, val = split_by_family(pool, build_families(pool + bench, abo_emb))
    predictor = Predictor(a.checkpoints)
    with_size, photo_only = predictor.heads[HEAD_WITH_SIZE], predictor.heads[HEAD_WITHOUT_SIZE]

    # The measured objects, their photos & every crop variant's embeddings.
    encoder = [None]
    data = {}
    for name, root, paths, variants in (
            ("phys101", phys101.DEFAULT_DIR, fetch_phys101_photos(), crops.VARIANTS),
            ("visphysquant", visphysquant.DEFAULT_DIR, fetch_visphysquant_frames()[0],
             ("full", "centre60", "centre40"))):
        data[name] = (external_rows(name),
                      {v: crops.embed_variant(paths, root, v, encoder) for v in variants})
    p_rows, p_emb = data["phys101"]
    v_rows, v_emb = data["visphysquant"]
    titles = {"phys101": f"Physics 101 ({len(p_rows)} objects)",
              "visphysquant": f"VisPhysQuant ({len(v_rows)} objects)"}

    # ---------------------------------------------------------------- a. scale
    print("\n## a. Scale mismatch\n")
    kg = np.array([r["weight_kg"] for r in train])
    print(f"ABO training products: {len(train)}. Under 100 g: {np.sum(kg < 0.1)} "
          f"({100 * np.mean(kg < 0.1):.1f}%); under 500 g: {np.sum(kg < 0.5)} "
          f"({100 * np.mean(kg < 0.5):.1f}%); median {np.median(kg):.2f} kg; "
          f"middle 90% from {np.quantile(kg, 0.05):.3f} to {np.quantile(kg, 0.95):.1f} kg.")
    for name, (rows, _) in data.items():
        m = np.array([r["weight_kg"] for r in rows])
        print(f"{titles[name]}: under 100 g: {100 * np.mean(m < 0.1):.0f}%; under 500 g: "
              f"{100 * np.mean(m < 0.5):.0f}%; median {np.median(m):.3f} kg.")
    val_kg = np.array([r["weight_kg"] for r in val])
    abo_preds = {"photo + size": with_size.predict_log_mass(val, abo_emb),
                 "photo only": photo_only.predict_log_mass(val, abo_emb)}
    for label, (mu, sigma) in abo_preds.items():
        print(f"\n**ABO family-held-out validation by TRUE mass, {label} head** "
              f"(slope of predicted against true ln mass: {slope(np.log(val_kg), mu):.2f})\n")
        print(f"| true mass | training products | validation products | {HEADER}\n"
              "|---|---|---|---|---|---|---|---|---|---|")
        for (low, high, name), (_, n, s) in zip(MASS_BINS, by_mass_bin(val_kg, mu, sigma)):
            n_train = int(np.sum((kg >= low) & (kg < high)))
            print(f"| {name} | {n_train} | {n} | {fmt(s) if s else '(too few) |'}")
    # The mirror image: group by what the model SAID. If its guesses are right
    # on average whatever it says, the squeeze above is ordinary noise, not a
    # systematic pull.
    mu, sigma = abo_preds["photo only"]
    print("\n**The same photo-only predictions grouped by PREDICTED mass**\n")
    print("| predicted mass | validation products | mean log error |\n|---|---|---|")
    for low, high, name in MASS_BINS:
        m = (np.exp(mu) >= low) & (np.exp(mu) < high)
        if m.sum():
            print(f"| {name} | {m.sum()} | {np.mean(mu[m] - np.log(val_kg[m])):+.2f} |")
    for name, (rows, emb) in data.items():
        mu, sigma = photo_only.predict_log_mass(rows, emb["full"])
        true = np.array([r["weight_kg"] for r in rows])
        print(f"\n**{titles[name]} by true mass, photo-only head, uncropped** "
              f"(slope {slope(np.log(true), mu):.2f}; predictions range from "
              f"{np.exp(mu.min()):.2f} to {np.exp(mu.max()):.1f} kg, median {np.exp(np.median(mu)):.2f} kg)\n")
        print(f"| true mass | objects | {HEADER}\n|---|---|---|---|---|---|---|---|---|")
        for label, n, s in by_mass_bin(true, mu, sigma):
            if s:
                print(f"| {label} | {n} | {fmt(s)}")

    # The direct test: a photo-only head that has ONLY ever seen light products.
    # If the trouble were ABO's heavy products pulling guesses up, this head
    # would do much better on the measured objects.
    light_train = [r for r in train if r["weight_kg"] < 1.0]
    light_val = [r for r in val if r["weight_kg"] < 1.0]
    light_head = train_head(light_train, light_val, photo_only.config, abo_emb)
    results = []
    for name, (rows, emb) in data.items():
        true = np.array([r["weight_kg"] for r in rows])
        results += [(f"{titles[name]}: saved head (all {len(train)} products)",
                     score(*photo_only.predict_log_mass(rows, emb["full"]), true)),
                    (f"{titles[name]}: head trained on the {len(light_train)} products under 1 kg",
                     score(*light_head.predict_log_mass(rows, emb["full"]), true))]
    table("Photo-only head trained only on light ABO products, uncropped photos", "data & head", results)

    # ---------------------------------------------------------------- b. framing
    print("\n## b. Framing\n")
    abo_train_emb = np.stack([abo_emb[r["item_id"]] for r in train])
    val_sim = knn_predict(np.stack([abo_emb[r["item_id"]] for r in val]), abo_train_emb,
                          np.zeros(len(train)), k=1)[2]
    print(f"Similarity to the nearest ABO training photo (1 = identical): ABO validation "
          f"median {np.median(val_sim):.3f}, lowest 5% below {np.quantile(val_sim, 0.05):.3f}.")
    for name, (rows, emb) in data.items():
        true = np.array([r["weight_kg"] for r in rows])
        results = []
        for variant, e in emb.items():
            sim = knn_predict(np.stack([e[r["item_id"]] for r in rows]), abo_train_emb,
                              np.zeros(len(train)), k=1)[2]
            tag = (f"{variant} (nearest-ABO similarity {np.median(sim):.3f}; "
                   f"{100 * np.mean(sim < np.quantile(val_sim, 0.05)):.0f}% below ABO's lowest 5%)")
            results.append((f"photo only, {tag}", score(*photo_only.predict_log_mass(rows, e), true)))
            if rows[0]["has_size"]:
                results.append((f"photo + size (cube), {tag}",
                                score(*with_size.predict_log_mass(rows, e), true)))
        table(titles[name] + ", saved ABO heads, by crop", "head & crop", sorted(results))

    # ---------------------------------------------------------------- c. size input
    print("\n## c. Size input (Physics 101 only: it has a measured volume)\n")
    side = np.exp(log_volume(p_rows) / 3)
    abo_side = np.exp(log_volume(train) / 3)
    print(f"Cube side of the Physics 101 objects: median {100 * np.median(side):.1f} cm "
          f"(from {100 * side.min():.1f} to {100 * side.max():.1f} cm). ABO training products: median "
          f"{100 * np.median(abo_side):.0f} cm; only {100 * np.mean(abo_side < np.median(side)):.1f}% are "
          f"smaller than the median Physics 101 object, & {100 * np.mean(abo_side < side.max()):.1f}% "
          f"smaller than the largest.")
    # A head that never sees the size: photo -> density. Trained here, same data & settings.
    density_head = train_head(train, val, HeadConfig(use_dims=False, use_type=False, use_image=True,
                                                     target="density"), abo_emb)
    for label, head in (("photo + size", with_size), ("photo -> density, then x volume", density_head)):
        mu, _ = head.predict_log_mass(val, abo_emb)
        print(f"ABO validation, {label}: ALDE {np.mean(np.abs(mu - np.log(val_kg))):.3f}")
    true = np.array([r["weight_kg"] for r in p_rows])
    abo_density = np.log([r["density_kg_m3"] for r in train])
    results = []
    for variant in ("full", "object"):
        e = p_emb[variant]
        results += [
            (f"photo + size head, cube as the box ({variant})", score(*with_size.predict_log_mass(p_rows, e), true)),
            (f"photo -> density, x measured volume ({variant})", score(*density_head.predict_log_mass(p_rows, e), true)),
        ]
    n = len(p_rows)
    results += [
        ("no photo: ABO's median density x measured volume",
         score(np.full(n, np.median(abo_density)) + log_volume(p_rows), np.full(n, abo_density.std()), true)),
        ("no photo: this dataset's own median density x volume (needs the answers)",
         score(np.full(n, np.median(np.log(true) - log_volume(p_rows))) + log_volume(p_rows),
               np.full(n, (np.log(true) - log_volume(p_rows)).std()), true)),
    ]
    table(titles["phys101"] + ", ways of using the measured volume", "method", results)
    print(f"\nABO's median effective density (mass / bounding-box volume): {np.exp(np.median(abo_density)):.0f} kg/m^3. "
          f"Physics 101's median true density: {np.median([r['density_kg_m3'] for r in p_rows]):.0f} kg/m^3.")
    print("\n**Density by Physics 101 category (kg/m^3), object crop**\n")
    print("| category | objects | true median | photo + size head | photo -> density head |\n|---|---|---|---|---|")
    e = p_emb["object"]
    d1 = with_size.predict_log_mass(p_rows, e)[0] - log_volume(p_rows)
    d2 = density_head.predict_log_mass(p_rows, e)[0] - log_volume(p_rows)
    for cat in sorted({r["category"] for r in p_rows}):
        m = np.array([r["category"] == cat for r in p_rows])
        t = np.median([r["density_kg_m3"] for r in p_rows if r["category"] == cat])
        print(f"| {cat} | {m.sum()} | {t:.0f} | {np.exp(np.median(d1[m])):.0f} | {np.exp(np.median(d2[m])):.0f} |")

    # ---------------------------------------------------------------- d. in-domain data
    print("\n## d. What a little in-domain data buys (cross-validated; NOT outside-ABO numbers)\n")
    best = {"phys101": "object", "visphysquant": "centre60"}
    for variant_of in ({"phys101": "full", "visphysquant": "full"}, best):
        e_p, e_v = p_emb[variant_of["phys101"]], v_emb[variant_of["visphysquant"]]
        tag = f"crop: {variant_of['phys101']} / {variant_of['visphysquant']}"
        m_p = adapt_methods(p_rows, e_p, photo_only, use_volume=False)
        table(f"{titles['phys101']}, photo only, {FOLDS} random folds ({tag})", "method",
              cross_validate(p_rows, m_p, fold_ids(p_rows)))
        table(f"{titles['phys101']}, photo only, leave one category out ({tag})", "method",
              cross_validate(p_rows, m_p, fold_ids(p_rows, by_category=True)))
        m_pv = adapt_methods(p_rows, e_p, with_size, use_volume=True)
        table(f"{titles['phys101']}, photo + measured volume, {FOLDS} random folds ({tag})", "method",
              cross_validate(p_rows, m_pv, fold_ids(p_rows)))
        table(f"{titles['phys101']}, photo + measured volume, leave one category out ({tag})", "method",
              cross_validate(p_rows, m_pv, fold_ids(p_rows, by_category=True)))
        m_v = adapt_methods(v_rows, e_v, photo_only, use_volume=False)
        table(f"{titles['visphysquant']}, photo only, {FOLDS} random folds ({tag})", "method",
              cross_validate(v_rows, m_v, fold_ids(v_rows)))
        # One dataset teaches, the other tests. Embeddings of both are needed by the methods.
        both = {**e_p, **e_v}
        cross = [m for m in adapt_methods(v_rows, both, photo_only, use_volume=False)]
        table(f"Fitted on all of Physics 101, tested on VisPhysQuant, photo only ({tag})", "method",
              transfer(p_rows, v_rows, cross))
        table(f"Fitted on all of VisPhysQuant, tested on Physics 101, photo only ({tag})", "method",
              transfer(v_rows, p_rows, cross))

    # ---------------------------------------------------------------- e. simple priors
    print("\n## e. Nearest neighbours in the ABO training data, against the head\n")
    abo_mass, abo_dens = np.log(kg), abo_density
    for name, (rows, emb) in data.items():
        true = np.array([r["weight_kg"] for r in rows])
        results = []
        for variant in ("full", best[name]):
            q = np.stack([emb[variant][r["item_id"]] for r in rows])
            mu, sigma, _ = knn_predict(q, abo_train_emb, abo_mass)
            results += [(f"photo only: ABO head ({variant})", score(*photo_only.predict_log_mass(rows, emb[variant]), true)),
                        (f"photo only: median mass of the 10 nearest ABO products ({variant})", score(mu, sigma, true))]
            if rows[0]["has_size"]:
                mu, sigma, _ = knn_predict(q, abo_train_emb, abo_dens)
                results += [(f"with volume: ABO head ({variant})", score(*with_size.predict_log_mass(rows, emb[variant]), true)),
                            (f"with volume: median density of the 10 nearest ABO products x volume ({variant})",
                             score(mu + log_volume(rows), sigma, true))]
        table(titles[name], "method", sorted(results))


if __name__ == "__main__":
    main()
