"""Shared experiment pipeline used by all scripts.

A single run builds the graph features, trains the autoencoder, clusters the users,
fits Algorithm 1 and computes the metrics for one fold. The ``Protocol`` decides which
ratings are used at each step. Its default is a correct 5-fold cross-validation; the
other settings introduce specific evaluation mistakes on purpose, so their effect can
be measured.

The Phase 2 extensions are switched on through the configuration: a TF-IDF genre
condition on the graph (``GraphConfig.cos_threshold``), a VAE instead of the
autoencoder (``ClusterConfig.space='vae'``) and soft clustering
(``ClusterConfig.method='gmm'`` or ``'fcm'``). With the defaults the pipeline is
exactly the Phase 1 model.

Feature matrices, autoencoder codes and SVD++ predictions are cached as .npy files in
``outputs/cache``, so repeated runs only recompute what has changed.
"""

import hashlib
import json
import os
from dataclasses import asdict, dataclass, field, replace
from pathlib import Path

import numpy as np
import pandas as pd

from .autoencoder import AEConfig, encode_users
from .autoencoder_vae import VAEConfig, encode_users_vae
from .clustering import N_INIT, kmeans_clusters, scale_codes
from .clustering_soft import SOFT_METHODS, membership_stats, soft_memberships
from .data import load_item_genres, load_ratings, load_users
from .factorization import SVDppConfig, fit_svdpp, item_features, out_of_fold_predictions, standardize
from .features import build_feature_matrix_fast, co_rating_matrices
from .graph_tfidf import build_feature_matrix_hybrid
from .metrics import all_metrics
from .paths import AUTHORS_FEATURES, OUTPUTS
from .recommender import ClusterRatingModel, RecConfig, membership_matrix

PAPER_TARGETS = {"rmse": 0.887, "rmse_S2": 1.595e-4, "precision": 0.771, "recall": 0.799}
FOLDS_5CV = ("u1", "u2", "u3", "u4", "u5")
# temporal_user: the last 20% of every user's ratings (by time) are the test set.
# temporal_global: the latest 20% of all ratings; in ML-100K most of these come from
# users without earlier ratings, so this split mainly measures cold start.
TEMPORAL_FOLDS = ("temporal_user", "temporal_global")


@dataclass(frozen=True)
class GraphConfig:
    alpha: float = 0.01          # best value for ML-100K in the paper
    tolerance: int = 0           # 0: identical ratings (authors' code), 1: ratings differ by at most 1
    mode: str = "absolute"       # 'absolute' (authors' code) or 'corated'
    cos_threshold: float | None = None   # Phase 2: minimum TF-IDF genre cosine per edge, None = off
    edge_seed: int | None = None         # Phase 2 control: random edges instead of the cosine rule

    def __post_init__(self):
        if self.edge_seed is not None and self.cos_threshold is None:
            raise ValueError("edge_seed needs cos_threshold, which sets how many edges are kept")


# Graph fields added in Phase 2. Left out of the cache key while unset, so Phase 1
# feature files keep their original names.
_PHASE2_GRAPH_FIELDS = ("cos_threshold", "edge_seed")


@dataclass(frozen=True)
class ClusterConfig:
    k: int = 8                   # elbow method, Table 2 of the paper
    space: str = "ae"            # 'ae' (paper), 'vae' (Phase 2) or 'raw' (the 35 features)
    scale: str = "minmax"        # 'minmax' (paper), 'none' or 'standard'
    n_init: int = N_INIT
    method: str = "kmeans"       # 'kmeans' (paper), 'gmm' or 'fcm' (Phase 2)
    fuzziness: float = 2.0       # FCM fuzzifier m
    gmm_covariance: str = "full"
    temperature: float = 1.0     # GMM posterior temperature, 1 = plain posterior
    reg_covar: float = 1e-3      # GMM covariance floor, see ghrs.clustering_soft
    argmax: bool = False         # Phase 2 control: replace soft weights by their largest entry

    def __post_init__(self):
        if self.space not in ("ae", "vae", "raw") or self.method not in ("kmeans", *SOFT_METHODS):
            raise ValueError(f"invalid ClusterConfig {self}")
        if self.fuzziness <= 1 or self.temperature <= 0 or self.reg_covar < 0:
            raise ValueError("fuzziness must be > 1, temperature > 0 and reg_covar >= 0")


@dataclass(frozen=True)
class Protocol:
    """Which ratings each step may use. The defaults avoid any leakage.

    graph_source: 'train', 'full' (train and test ratings) or 'authors_ua' (the
        feature files published by the authors, built once from ua.base).
    ci_source: 'train' or 'full' (test ratings included in the cluster means).
    eval_on: 'test' or 'train' (in-sample evaluation).
    cold_frac, cold_seed, cold_eval: the cold-start experiment of Fig. 13. A fraction
        of the users loses all ratings, and the scored test ratings can be limited
        to 'cold' or 'warm' users.
    fixed_base: e.g. 'ua'. Steps 1-6 run once on ``<fixed_base>.base`` and every
        fold's test file is scored against that model, as the authors' script
        suggests. ua.base contains most of each u_k.test, so this leaks test data.
    """
    graph_source: str = "train"
    ci_source: str = "train"
    eval_on: str = "test"
    cold_frac: float = 0.0
    cold_seed: int = 0
    cold_eval: str = "all"
    fixed_base: str = ""

    @property
    def is_strict(self) -> bool:
        return (self.graph_source, self.ci_source, self.eval_on, self.fixed_base) == ("train", "train", "test", "")


@dataclass(frozen=True)
class RunConfig:
    graph: GraphConfig = field(default_factory=GraphConfig)
    ae: AEConfig = field(default_factory=AEConfig)
    vae: VAEConfig = field(default_factory=VAEConfig)
    cluster: ClusterConfig = field(default_factory=ClusterConfig)
    rec: RecConfig = field(default_factory=RecConfig)
    protocol: Protocol = field(default_factory=Protocol)
    svdpp: SVDppConfig = field(default_factory=SVDppConfig)   # used only with baseline='offset'

    def flat(self) -> dict:
        return {f"{part}.{k}": v for part, d in asdict(self).items() for k, v in d.items()}


def temporal_split(name: str, test_fraction: float = 0.2) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Split all 100K ratings by time: per user ('temporal_user') or globally ('temporal_global')."""
    ratings = load_ratings("u.data").sort_values("time", kind="stable").reset_index(drop=True)
    if name == "temporal_global":
        cut = int((1 - test_fraction) * len(ratings))
        train, test = ratings.iloc[:cut], ratings.iloc[cut:]
    elif name == "temporal_user":
        by_user = ratings.groupby("UID")
        rank = by_user.cumcount() / by_user["UID"].transform("size")
        train, test = ratings[rank < 1 - test_fraction], ratings[rank >= 1 - test_fraction]
    else:
        raise ValueError(f"unknown temporal split {name!r}")
    return train.reset_index(drop=True), test.reset_index(drop=True)


def _frame_hash(df: pd.DataFrame, cols: tuple[str, ...]) -> str:
    return hashlib.sha1(np.ascontiguousarray(df[list(cols)].to_numpy())).hexdigest()


def _key(*parts) -> str:
    return hashlib.sha1(json.dumps(parts, sort_keys=True, default=str).encode()).hexdigest()[:16]


def _atomic_save(path: Path, arr: np.ndarray) -> None:
    """Save via a temporary file, because parallel HPO workers share the cache."""
    tmp = path.with_name(f"{path.stem}.{os.getpid()}.tmp.npy")
    np.save(tmp, arr)
    os.replace(tmp, path)


class Experiment:
    def __init__(self, cache_dir: Path = OUTPUTS / "cache", authors_dir: Path = AUTHORS_FEATURES):
        self.cache = cache_dir
        (self.cache / "features").mkdir(parents=True, exist_ok=True)
        (self.cache / "codes").mkdir(parents=True, exist_ok=True)
        self.authors_dir = authors_dir
        self.users, self.genres = load_users(), load_item_genres()
        self.uids = self.users["UID"].to_numpy()
        self._folds: dict[str, tuple[pd.DataFrame, pd.DataFrame]] = {}

    def fold(self, name: str) -> tuple[pd.DataFrame, pd.DataFrame]:
        """Return (train, test) for 'u1', a temporal split, or a pair such as 'ua.base:ub.test'."""
        if name not in self._folds:
            if name in TEMPORAL_FOLDS:
                self._folds[name] = temporal_split(name)
            else:
                base, test = name.split(":") if ":" in name else (f"{name}.base", f"{name}.test")
                self._folds[name] = (load_ratings(base), load_ratings(test))
        return self._folds[name]

    def cold_users(self, p: Protocol) -> np.ndarray:
        n = int(round(p.cold_frac * len(self.uids)))
        return np.random.default_rng(p.cold_seed).choice(self.uids, n, replace=False) if n else np.array([], int)

    def rating_sources(self, fold: str, p: Protocol):
        """Ratings used for the graph, for the cluster means and for evaluation."""
        train, test = self.fold(fold)
        if p.fixed_base:
            if "full" in (p.graph_source, p.ci_source):
                raise ValueError("fixed_base cannot be combined with a 'full' source (ratings would be counted twice)")
            train = self.fold(p.fixed_base)[0]
        full = pd.concat([train, test], ignore_index=True)
        cold = self.cold_users(p)
        drop = lambda df: df[~df["UID"].isin(cold)] if len(cold) else df  # noqa: E731
        graph = drop(full if p.graph_source == "full" else train)
        ci = drop(full if p.ci_source == "full" else train)
        ev = train if p.eval_on == "train" else test
        if p.eval_on == "train":
            ev = drop(ev)  # cold users have no training ratings left to score
        if p.cold_eval == "cold":
            ev = ev[ev["UID"].isin(cold)]
        elif p.cold_eval == "warm":
            ev = ev[~ev["UID"].isin(cold)]
        return graph, ci, ev

    def features(self, fold: str, g: GraphConfig, p: Protocol) -> np.ndarray:
        if p.graph_source == "authors_ua":
            if g.tolerance or g.mode != "absolute" or g.cos_threshold is not None or p.cold_frac:
                raise ValueError("authors_ua features exist only for the original graph rule")
            path = self.authors_dir / f"x_train_alpha({g.alpha}).pkl"
            return pd.read_pickle(path).to_numpy(float)
        g_key = {k: v for k, v in asdict(g).items() if not (k in _PHASE2_GRAPH_FIELDS and v is None)}
        key = _key("feat-v1", p.fixed_base or fold, g_key, p.graph_source, p.cold_frac, p.cold_seed,
                   *([] if p.graph_source == "train" else [fold]))
        path = self.cache / "features" / f"{key}.npy"
        if path.exists():
            return np.load(path)
        graph_ratings, _, _ = self.rating_sources(fold, p)
        mats = co_rating_matrices(graph_ratings, int(self.uids.max()), g.tolerance)
        if g.cos_threshold is None:
            F = build_feature_matrix_fast(graph_ratings, self.users, g.alpha, g.tolerance, g.mode, mats)
        else:
            F = build_feature_matrix_hybrid(graph_ratings, self.users, self.genres, g.alpha, g.cos_threshold,
                                            g.tolerance, g.mode, mats, edge_seed=g.edge_seed)
        F = F.to_numpy(float)
        _atomic_save(path, F)
        return F

    def codes(self, F_t: np.ndarray, enc: AEConfig | VAEConfig, seed: int) -> tuple[np.ndarray, dict]:
        """User codes from the autoencoder or, for a ``VAEConfig``, the VAE posterior means."""
        if isinstance(enc, VAEConfig):
            prefix, encode = "vae-codes-v1", encode_users_vae
        else:
            prefix, encode = "codes-v1", encode_users
        key = _key(prefix, hashlib.sha1(np.ascontiguousarray(F_t)).hexdigest(), asdict(enc), seed)
        path = self.cache / "codes" / f"{key}.npy"
        meta = path.with_suffix(".json")
        if path.exists() and meta.exists():
            return np.load(path), json.loads(meta.read_text())
        F_e, info = encode(F_t, enc, seed)
        _atomic_save(path, F_e)
        tmp = meta.with_name(f"{meta.stem}.{os.getpid()}.tmp")
        tmp.write_text(json.dumps(info))
        os.replace(tmp, meta)
        return F_e, info

    def labels(self, X: np.ndarray, c: ClusterConfig, seed: int) -> np.ndarray:
        return kmeans_clusters(scale_codes(X, c.scale), c.k, seed, c.n_init)

    def memberships(self, X: np.ndarray, c: ClusterConfig, seed: int) -> np.ndarray:
        """User x cluster matrix UC indexed by UID: one-hot for K-Means, soft weights for GMM/FCM."""
        if c.method == "kmeans":
            return membership_matrix(self.uids, self.labels(X, c, seed), c.k)
        W = soft_memberships(scale_codes(X, c.scale), c.method, c.k, seed, fuzziness=c.fuzziness,
                             covariance_type=c.gmm_covariance, temperature=c.temperature, n_init=c.n_init,
                             reg_covar=c.reg_covar)
        if c.argmax:
            return membership_matrix(self.uids, W.argmax(axis=1), c.k)
        UC = np.zeros((int(self.uids.max()) + 1, c.k))
        UC[self.uids] = W
        return UC

    def svdpp_offsets(self, fold: str, cfg: RunConfig) -> tuple[np.ndarray, np.ndarray]:
        """SVD++ predictions for the cluster-model ratings (out-of-fold) and for the evaluated ratings.

        Both are averaged over ``cfg.svdpp.seeds``. SVD++ always uses the original GHRS
        user features, so every cluster variant is compared on the same baseline.

        With ``ci_source='full'`` (H3) the test ratings leak only into the cluster means:
        SVD++ is still fitted on the training ratings, and the test ratings in the cluster
        model get the predictions of that model, which never saw them.
        """
        p = cfg.protocol
        _, ci, ev = self.rating_sources(fold, p)
        fit_on = ci
        if p.ci_source == "full":
            fit_on = self.rating_sources(fold, replace(p, ci_source="train"))[1]
            if not ci.iloc[:len(fit_on)].reset_index(drop=True).equals(fit_on.reset_index(drop=True)):
                raise RuntimeError("the cluster-model ratings must start with the training ratings")
        F_t = self.features(fold, replace(cfg.graph, cos_threshold=None, edge_seed=None), p)
        key = _key("svdpp-v1", fold, asdict(cfg.svdpp), hashlib.sha1(np.ascontiguousarray(F_t)).hexdigest(),
                   _frame_hash(ci, ("UID", "MID", "rate", "time")), _frame_hash(ev, ("UID", "MID", "time")),
                   *(["fit-on-train"] if p.ci_source == "full" else []))
        path = self.cache / "svdpp" / f"{key}.npz"
        if path.exists():
            with np.load(path) as z:
                return z["train"], z["eval"]
        U = np.zeros((int(self.uids.max()) + 1, F_t.shape[1]), np.float32)
        U[self.uids] = standardize(F_t)
        G = item_features(self.genres, int(max(self.genres.index.max(), ci["MID"].max(), ev["MID"].max())) + 1)
        unseen = ci.iloc[len(fit_on):]   # empty unless ci_source='full'
        train_pred, eval_pred = [], []
        for s in cfg.svdpp.seeds:
            model = fit_svdpp(fit_on, U, G, cfg.svdpp, s)
            eval_pred.append(model.predict(ev))
            oof = out_of_fold_predictions(fit_on, U, G, cfg.svdpp, s)
            train_pred.append(np.concatenate([oof, model.predict(unseen)]) if len(unseen) else oof)
        out = np.mean(train_pred, axis=0), np.mean(eval_pred, axis=0)
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_name(f"{path.stem}.{os.getpid()}.tmp.npz")
        np.savez(tmp, train=out[0], eval=out[1])
        os.replace(tmp, path)
        return out

    def predict_fold(self, fold: str, cfg: RunConfig, seed: int = 42, labels: np.ndarray | None = None
                     ) -> tuple[pd.DataFrame, np.ndarray, dict]:
        """Predictions for the evaluated ratings of one fold, plus run information."""
        p = cfg.protocol
        _, ci_ratings, ev = self.rating_sources(fold, p)
        info: dict = {}
        if labels is None:
            F_t = self.features(fold, cfg.graph, p)
            if cfg.cluster.space == "ae":
                X, info = self.codes(F_t, cfg.ae, seed)
            elif cfg.cluster.space == "vae":
                X, info = self.codes(F_t, cfg.vae, seed)
            else:
                X = F_t
            UC = self.memberships(X, cfg.cluster, seed)
        else:
            UC = membership_matrix(self.uids, labels, cfg.cluster.k)
        train_offset = eval_offset = None
        if cfg.rec.baseline == "offset":
            train_offset, eval_offset = self.svdpp_offsets(fold, cfg)
        model = ClusterRatingModel(cfg.rec).fit(ci_ratings, UC, self.genres, offset=train_offset)
        pred, tiers = model.predict(ev, offset=eval_offset)
        extra = {**membership_stats(UC[self.uids]),
                 **{f"ae_{k}": v for k, v in info.items()},
                 **{f"tier_{k}": int(v) for k, v in tiers.items()}}
        return ev, pred, extra

    def run_fold(self, fold: str, cfg: RunConfig, seed: int = 42, labels: np.ndarray | None = None) -> dict:
        ev, pred, extra = self.predict_fold(fold, cfg, seed, labels)
        return {"fold": fold, "seed": seed, "n_eval": len(ev),
                **all_metrics(ev["UID"].to_numpy(), ev["rate"].to_numpy(), pred), **extra}

    def run(self, cfg: RunConfig, folds=FOLDS_5CV, seeds=(42,)) -> pd.DataFrame:
        return pd.DataFrame([self.run_fold(f, cfg, s) for s in seeds for f in folds])


def summarize(df: pd.DataFrame) -> dict:
    """Average the results over folds and seeds, in the format of the paper's Table 3.

    S^2 is the variance of the per-fold RMSE (each fold is first averaged over seeds).
    ``dist_to_paper`` is the relative distance to the paper's RMSE, precision and recall.
    """
    per_fold = df.groupby("fold").mean(numeric_only=True)
    s = {m: float(per_fold[m].mean()) for m in per_fold.columns if m not in ("seed", "n_eval")}
    s["rmse_S2"] = float(per_fold["rmse"].var(ddof=1)) if len(per_fold) > 1 else float("nan")
    s["n_folds"], s["n_seeds"] = len(per_fold), int(df["seed"].nunique())
    s["dist_to_paper"] = float(np.sqrt(
        ((s["rmse"] - PAPER_TARGETS["rmse"]) / PAPER_TARGETS["rmse"]) ** 2
        + ((s["precision@3.5"] - PAPER_TARGETS["precision"]) / PAPER_TARGETS["precision"]) ** 2
        + ((s["recall@3.5"] - PAPER_TARGETS["recall"]) / PAPER_TARGETS["recall"]) ** 2))
    return s
