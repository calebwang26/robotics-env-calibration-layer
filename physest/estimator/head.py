"""The trained part of the estimator: a small network that predicts density.

Input, any mix of three kinds of evidence (switched on & off in HeadConfig, so
one piece of code gives every row of the results table):

    dimensions    the measured length, width & height, as logs
    product type  CHAIR, LAMP, ... as a learned vector per type
    image         the frozen encoder's embedding of the main photo (embed.py)

Output: a bell curve over ln(density): a center `mu` & a spread `sigma`. It is
trained with the Gaussian negative log-likelihood, the same loss as Part A's
editor: being wrong costs less if the model admitted a wide sigma, but claiming
a wide sigma everywhere is also penalised. That is what makes sigma meaningful.

The network is a plain MLP (stacked fully connected layers). It is tiny & the
inputs are precomputed, so training takes seconds on a CPU.
"""

import collections
import copy
from dataclasses import dataclass

import numpy as np
import torch
import torch.nn as nn

OTHER = "<other>"  # stands in for product types too rare to learn a vector for


@dataclass(frozen=True)
class HeadConfig:
    use_dims: bool = True
    use_type: bool = True
    use_image: bool = False
    # "density": predict ln(density); mass then follows from the measured volume.
    # "mass": predict ln(mass) directly, for the ablation that sees no sizes at all.
    target: str = "density"
    hidden: int = 256
    dropout: float = 0.1
    image_dropout: float = 0.2    # extra dropout on the 768 image numbers
    type_dim: int = 16            # size of the learned vector per product type
    min_type_count: int = 20      # rarer product types share the <other> vector
    lr: float = 1e-3
    weight_decay: float = 1e-2
    batch: int = 256
    max_epochs: int = 100
    patience: int = 10            # stop after this many epochs without improvement
    seed: int = 0


def dim_features(rows):
    """Size features, [n, 7]: ln of length, width, height as listed; the same
    three sorted (so the model doesn't depend on which side the seller called
    "length"); & ln of the bounding-box volume."""
    d = np.log(np.array([[r["length_m"], r["width_m"], r["height_m"]] for r in rows], float))
    return np.concatenate([d, np.sort(d, axis=1), d.sum(axis=1, keepdims=True)], axis=1)


def log_volume(rows):
    return np.log([r["length_m"] * r["width_m"] * r["height_m"] for r in rows])


def log_target(rows, target):
    key = {"density": "density_kg_m3", "mass": "weight_kg"}[target]
    return np.log([r[key] for r in rows])


class Featurizer:
    """Turns rows into network inputs. Everything it needs to remember (means,
    spreads, the list of product types) is learned from the TRAINING rows only,
    so nothing about validation or test objects leaks in."""

    def __init__(self, config, train_rows, embeddings=None):
        self.config, self.embeddings = config, embeddings
        x = dim_features(train_rows)
        self.dim_mean, self.dim_std = x.mean(0), x.std(0) + 1e-6
        counts = collections.Counter(r["product_type"] for r in train_rows)
        common = sorted(t for t, n in counts.items() if n >= config.min_type_count)
        self.type_index = {t: i for i, t in enumerate([OTHER] + common)}
        if config.use_image:
            e = self._images(train_rows)
            self.img_mean, self.img_std = e.mean(0), e.std(0) + 1e-6
            self.image_dim = e.shape[1]
        else:
            self.image_dim = 0
        y = log_target(train_rows, config.target)
        self.y_mean, self.y_std = float(y.mean()), float(y.std())

    def _images(self, rows):
        missing = [r["item_id"] for r in rows if r["item_id"] not in self.embeddings]
        if missing:
            raise KeyError(f"{len(missing)} rows have no image embedding, e.g. {missing[:3]}")
        return np.stack([self.embeddings[r["item_id"]] for r in rows]).astype(np.float64)

    def inputs(self, rows):
        """(dims [n, 7], type index [n], image [n, D]) as tensors."""
        dims = (dim_features(rows) - self.dim_mean) / self.dim_std
        types = [self.type_index.get(r["product_type"], 0) for r in rows]
        if self.config.use_image:
            image = (self._images(rows) - self.img_mean) / self.img_std
        else:
            image = np.zeros((len(rows), 0))
        return (torch.tensor(dims, dtype=torch.float32), torch.tensor(types),
                torch.tensor(image, dtype=torch.float32))

    def targets(self, rows):
        """Training targets, rescaled to mean 0 & spread 1 for stable training."""
        y = (log_target(rows, self.config.target) - self.y_mean) / self.y_std
        return torch.tensor(y, dtype=torch.float32)


class DensityHead(nn.Module):
    def __init__(self, config, n_types, image_dim):
        super().__init__()
        self.config = config
        self.type_emb = nn.Embedding(n_types, config.type_dim)
        self.image_drop = nn.Dropout(config.image_dropout)
        n_in = (7 * config.use_dims + config.type_dim * config.use_type
                + image_dim * config.use_image)
        if n_in == 0:
            raise ValueError("the head needs at least one of dims, type or image")
        self.net = nn.Sequential(
            nn.Linear(n_in, config.hidden), nn.GELU(), nn.Dropout(config.dropout),
            nn.Linear(config.hidden, config.hidden), nn.GELU(), nn.Dropout(config.dropout),
            nn.Linear(config.hidden, 2))  # center & log-variance

    def forward(self, dims, types, image):
        parts = []
        if self.config.use_dims:
            parts.append(dims)
        if self.config.use_type:
            parts.append(self.type_emb(types))
        if self.config.use_image:
            parts.append(self.image_drop(image))
        mean, logvar = self.net(torch.cat(parts, dim=-1)).unbind(-1)
        # Keep the variance in a sane range so one odd row can't blow up the loss.
        return mean, logvar.clamp(-8, 4)


def gaussian_nll(mean, logvar, target):
    return 0.5 * (logvar + (target - mean) ** 2 / logvar.exp()).mean()


class TrainedHead:
    """A fitted head plus its featurizer. predict(rows) -> (mu, sigma) arrays."""

    def __init__(self, model, featurizer, history):
        self.model, self.featurizer, self.history = model, featurizer, history
        self.config = featurizer.config

    @torch.no_grad()
    def predict(self, rows):
        """Center & spread of ln(target) in real units (kg/m^3 or kg), with the
        training-time rescaling undone."""
        self.model.eval()
        mean, logvar = self.model(*self.featurizer.inputs(rows))
        f = self.featurizer
        mu = mean.numpy().astype(float) * f.y_std + f.y_mean
        sigma = (0.5 * logvar).exp().numpy().astype(float) * f.y_std
        return mu, sigma

    def predict_log_mass(self, rows):
        """Center & spread of ln(mass in kg), whichever target was trained."""
        mu, sigma = self.predict(rows)
        if self.config.target == "density":
            mu = mu + log_volume(rows)  # mass = density * measured volume
        return mu, sigma


def train_head(train_rows, val_rows, config=HeadConfig(), embeddings=None):
    """Fit a head on train_rows. val_rows decide when to stop: training ends
    once the validation loss has not improved for `patience` epochs, & the
    weights from the best epoch are kept ("early stopping")."""
    # One CPU thread on purpose. The network is so small that splitting each
    # step across cores costs more in coordination than it saves (measured:
    # about 4x slower with the default 6 threads), & it keeps the laptop free.
    threads = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        return _train(train_rows, val_rows, config, embeddings)
    finally:
        torch.set_num_threads(threads)


def _train(train_rows, val_rows, config, embeddings):
    torch.manual_seed(config.seed)
    f = Featurizer(config, train_rows, embeddings)
    model = DensityHead(config, len(f.type_index), f.image_dim)
    opt = torch.optim.AdamW(model.parameters(), lr=config.lr, weight_decay=config.weight_decay)
    x_train, y_train = f.inputs(train_rows), f.targets(train_rows)
    x_val, y_val = f.inputs(val_rows), f.targets(val_rows)
    shuffle = torch.Generator().manual_seed(config.seed)

    best, best_state, since_best, history = float("inf"), None, 0, []
    for _ in range(config.max_epochs):
        model.train()
        perm = torch.randperm(len(train_rows), generator=shuffle)
        for i in range(0, len(perm), config.batch):
            idx = perm[i:i + config.batch]
            loss = gaussian_nll(*model(*(x[idx] for x in x_train)), y_train[idx])
            opt.zero_grad()
            loss.backward()
            opt.step()
        model.eval()
        with torch.no_grad():
            val = gaussian_nll(*model(*x_val), y_val).item()
        history.append(val)
        if val < best - 1e-4:
            best, best_state, since_best = val, copy.deepcopy(model.state_dict()), 0
        else:
            since_best += 1
            if since_best >= config.patience:
                break
    model.load_state_dict(best_state)
    return TrainedHead(model, f, history)
