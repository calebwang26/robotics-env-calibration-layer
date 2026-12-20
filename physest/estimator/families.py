"""Group products into families, so near-copies never straddle a split.

The problem (found in B7): ABO lists one product many times under different
item ids, as other colours, sizes & marketplaces, often with the same photo &
the same weight. If one copy is in training & another in validation or test,
the model can score well by remembering, & its uncertainty learns to be far
too sure of itself.

The fix: decide which products are "the same thing" first, call each such
group a family, & always keep a whole family on one side of a split.

Two products are put in the same family if ANY of these holds:
    1. they use the same main photo (same ABO image id),
    2. their photo embeddings are almost identical (cosine similarity at or
       above PHOTO_SIMILARITY; 1.0 means the same picture),
    3. their titles start with the same STEM_WORDS words (after lower-casing &
       dropping punctuation). ABO titles lead with the brand & product line &
       end with the colour or size, so a shared beginning marks variants.

Families are then closed under "friend of a friend": if A matches B & B
matches C, all three are one family even if A & C don't match directly. That
makes the grouping err on the side of merging too much. Merging too much is
the safe direction: it can only make the held-out data less like the training
data, never more. The largest families are loose mixtures for that reason.

One exception, placeholder photos: about 730 listings have no real photo, only
a brand logo or an "Image Coming Soon" card, shared by hundreds of unrelated
products (one logo is the main photo of 569 products of 65 product types).
Linking on those would weld unrelated products into one giant family, so a
photo used by at least PLACEHOLDER_PRODUCTS products of at least
PLACEHOLDER_TYPES different product types is treated as "no photo": it creates
no photo links (rules 1 & 2), & neither does any photo nearly identical to it.
Those products can still be linked by title.

ABO has no field that names a product's variants or parent listing, so the
grouping has to be inferred this way.
"""

import collections
import re

import numpy as np

from physest.estimator.data import in_validation

PHOTO_SIMILARITY = 0.95
STEM_WORDS = 6
PLACEHOLDER_PRODUCTS = 10
PLACEHOLDER_TYPES = 4


def title_stem(name, words=STEM_WORDS):
    """The first `words` words of a title, normalised, or None if the title is
    shorter than that (a short title is too little evidence to link on)."""
    tokens = re.sub(r"[^a-z0-9]+", " ", name.lower()).split()
    return " ".join(tokens[:words]) if len(tokens) >= words else None


class _Groups:
    """Union-find: keeps track of which items have been merged into one group.
    Each item points at a parent; following parents leads to the group's
    representative. Merging two groups repoints one representative at the other."""

    def __init__(self, n):
        self.parent = list(range(n))

    def find(self, i):
        while self.parent[i] != i:
            self.parent[i] = self.parent[self.parent[i]]  # shorten the path as we go
            i = self.parent[i]
        return i

    def union(self, i, j):
        i, j = self.find(i), self.find(j)
        if i != j:
            self.parent[j] = i


def _unit(rows, embeddings):
    """The rows' photo embeddings as unit-length vectors (so a dot product of
    two of them is their cosine similarity)."""
    e = np.stack([embeddings[r["item_id"]] for r in rows]).astype(np.float32)
    return e / np.linalg.norm(e, axis=1, keepdims=True)


def placeholder_rows(rows, embeddings, photo_similarity=PHOTO_SIMILARITY,
                     min_products=PLACEHOLDER_PRODUCTS, min_types=PLACEHOLDER_TYPES):
    """One True/False per row: is its main photo a placeholder (a logo or an
    "image coming soon" card) rather than a picture of the product?

    A photo counts as a placeholder if at least min_products products of at
    least min_types product types use it, or if it is nearly identical to one
    that does (the same logo saved under another image id)."""
    users = collections.defaultdict(list)
    for i, r in enumerate(rows):
        if r.get("main_image_id"):
            users[r["main_image_id"]].append(i)
    seeds = [idx[0] for idx in users.values() if len(idx) >= min_products
             and len({rows[i].get("product_type") for i in idx}) >= min_types]
    if not seeds:
        return np.zeros(len(rows), dtype=bool)
    e = _unit(rows, embeddings)
    return (e @ e[seeds].T).max(axis=1) >= photo_similarity


def build_families(rows, embeddings, photo_similarity=PHOTO_SIMILARITY, stem_words=STEM_WORDS,
                   block=2000):
    """Return {item_id: family_id} for every row.

    A family id is the alphabetically smallest item id in the family, so it
    does not depend on the order of the rows. Every row needs an embedding.
    """
    n = len(rows)
    groups = _Groups(n)

    def link_equal(key):
        first = {}
        for i, r in enumerate(rows):
            k = key(r)
            if k is not None:
                groups.union(first.setdefault(k, i), i)

    placeholder = placeholder_rows(rows, embeddings, photo_similarity) if n else []
    real = {r["item_id"] for r, p in zip(rows, placeholder) if not p}

    link_equal(lambda r: (r.get("main_image_id") or None) if r["item_id"] in real else None)  # rule 1
    link_equal(lambda r: title_stem(r.get("name", ""), stem_words))                           # rule 3

    if n:                                                                                     # rule 2
        e = _unit(rows, embeddings)
        e[np.asarray(placeholder)] = 0.0  # a zero vector is similar to nothing
        # Compare in blocks so the similarity table never has to fit in memory
        # all at once (32k x 32k numbers would be 4 GB).
        for start in range(0, n, block):
            sims = e[start:start + block] @ e.T
            for i, j in zip(*np.nonzero(sims >= photo_similarity)):
                if start + i < j:
                    groups.union(start + int(i), int(j))

    members = collections.defaultdict(list)
    for i, r in enumerate(rows):
        members[groups.find(i)].append(r["item_id"])
    return {item_id: min(ids) for ids in members.values() for item_id in ids}


def split_by_family(rows, family_of, val_fraction=0.1, seed=0):
    """(train, validation), with every family wholly on one side. The side is
    chosen from a hash of the family id & the seed, like the per-product split
    in data.py, so it is reproducible without saving anything."""
    if any(r["abo500_split"] for r in rows):
        raise ValueError("benchmark (ABO-500) rows passed to split_by_family; "
                         "filter them out first")
    val = [r for r in rows if in_validation(family_of[r["item_id"]], val_fraction, seed)]
    train = [r for r in rows if not in_validation(family_of[r["item_id"]], val_fraction, seed)]
    return train, val


def drop_families_of(rows, others, family_of):
    """rows minus every row that shares a family with any of `others`."""
    blocked = {family_of[r["item_id"]] for r in others}
    return [r for r in rows if family_of[r["item_id"]] not in blocked]


def family_stats(family_of):
    """Counts for the write-up: families, singletons, largest."""
    sizes = sorted(collections.Counter(family_of.values()).values())
    return {"products": len(family_of), "families": len(sizes),
            "singletons": sum(1 for s in sizes if s == 1),
            "largest": sizes[-1] if sizes else 0,
            "in_families_of_50_plus": sum(s for s in sizes if s >= 50)}
