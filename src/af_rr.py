"""Classical RR-interval AF detector: irregularity/entropy features per beat + XGBoost or logistic regression."""
from __future__ import annotations

import numpy as np
from numpy.lib.stride_tricks import sliding_window_view

HALF_WINDOWS = (8, 20)          # beats on each side of the current beat
FEATURE_NAMES: list[str] = []


def _win_features(w: np.ndarray, tag: str, names: list[str]) -> list[np.ndarray]:
    mean = w.mean(1)
    std = w.std(1)
    med = np.median(w, 1)
    d = np.diff(w, axis=1)
    rmssd = np.sqrt((d ** 2).mean(1))
    ad = np.abs(d)
    sd1 = np.sqrt(0.5) * d.std(1)
    sd2 = np.sqrt(np.maximum(2 * std ** 2 - sd1 ** 2, 1e-12))
    turn = ((d[:, 1:] * d[:, :-1]) < 0).mean(1)                      # turning-point ratio
    rel = np.clip(w / np.maximum(med[:, None], 1e-3), 0.4, 1.6)
    bins = np.minimum(((rel - 0.4) / 1.2 * 12).astype(np.int64), 11)
    onehot = (bins[:, :, None] == np.arange(12)[None, None, :]).mean(1)
    ent = -(onehot * np.log(np.maximum(onehot, 1e-12))).sum(1)       # Shannon entropy of the RR histogram
    feats = [mean, std, std / np.maximum(mean, 1e-3), rmssd, rmssd / np.maximum(mean, 1e-3),
             (ad > 0.05).mean(1), (ad / np.maximum(mean[:, None], 1e-3) > 0.1).mean(1),
             np.median(np.abs(w - med[:, None]), 1) / np.maximum(med, 1e-3),
             (w.max(1) - w.min(1)) / np.maximum(mean, 1e-3), sd1 / sd2, turn, ent]
    names += [f"{n}_{tag}" for n in ("mean", "std", "cv", "rmssd", "nrmssd", "pnn50", "pnn10pct", "nmad", "nrange",
                                     "sd1sd2", "turn", "entropy")]
    return feats


def rr_feature_matrix(beats_s: np.ndarray) -> np.ndarray:
    """One feature row per beat. Windows are centred on the beat and reflected at the record edges."""
    n = len(beats_s)
    names: list[str] = []
    if n < 3:
        return np.zeros((n, 3 + 12 * len(HALF_WINDOWS)), dtype=np.float32)
    rr = np.diff(beats_s, prepend=beats_s[0] - np.median(np.diff(beats_s)))
    rr = np.clip(rr, 0.2, 3.0)
    cols = []
    med20 = None
    for k in HALF_WINDOWS:
        kk = min(k, n - 1)
        padded = np.pad(rr, (kk, kk), mode="reflect")
        w = sliding_window_view(padded, 2 * kk + 1)
        cols += _win_features(w, f"k{k}", names)
        med20 = np.median(w, 1)
    nxt = np.r_[rr[1:], rr[-1]]
    prv = np.r_[rr[0], rr[:-1]]
    cols += [rr / med20, nxt / med20, (rr - prv) / med20]
    names += ["rr_rel", "next_rel", "drr_rel"]
    if not FEATURE_NAMES:
        FEATURE_NAMES.extend(names)
    return np.nan_to_num(np.stack(cols, axis=1)).astype(np.float32)


def fit_tabular(family: str, cfg: dict, X: np.ndarray, y: np.ndarray, seed: int, use_gpu: bool,
                sample_weight: np.ndarray | None = None):
    """Optional keys (defaults reproduce the first search round). XGBoost: subsample, colsample_bytree,
    min_child_weight, gamma, reg_lambda. Logistic regression: class_weight. sample_weight: one weight per beat."""
    if family == "rr_xgb":
        import xgboost as xgb
        params = dict(n_estimators=cfg["n_estimators"], max_depth=cfg["max_depth"], learning_rate=cfg["learning_rate"],
                      subsample=cfg.get("subsample", 0.8), colsample_bytree=cfg.get("colsample_bytree", 0.8),
                      tree_method="hist", random_state=seed, n_jobs=8, eval_metric="logloss")
        for k in ("min_child_weight", "gamma", "reg_lambda"):
            if k in cfg:
                params[k] = cfg[k]
        if use_gpu:
            params["device"] = "cuda"
        m = xgb.XGBClassifier(**params)
        try:
            m.fit(X, y, sample_weight=sample_weight)
        except Exception as e:                       # GPU build of XGBoost not available: fall back to CPU
            if not use_gpu:
                raise
            print(f"      XGBoost GPU kullanılamadı ({type(e).__name__}); CPU ile devam ediliyor.")
            params.pop("device")
            m = xgb.XGBClassifier(**params)
            m.fit(X, y, sample_weight=sample_weight)
        return m
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    rs = np.random.RandomState(seed)
    if len(X) > 400_000:                             # the scaler and the model are fit on the training fold only
        idx = rs.choice(len(X), 400_000, replace=False)
        X, y = X[idx], y[idx]
        if sample_weight is not None:
            sample_weight = sample_weight[idx]
    m = make_pipeline(StandardScaler(), LogisticRegression(C=cfg["C"], max_iter=300, class_weight=cfg.get("class_weight")))
    if sample_weight is None:
        m.fit(X, y)
    else:
        m.fit(X, y, logisticregression__sample_weight=sample_weight)
    return m


def predict_tabular(m, X: np.ndarray) -> np.ndarray:
    if len(X) == 0:
        return np.zeros(0, dtype=np.float32)
    return m.predict_proba(X)[:, 1].astype(np.float32)
