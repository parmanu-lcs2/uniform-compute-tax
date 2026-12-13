"""Difficulty probes: can a linear read-out of early layers predict, within one task (MATH), whether
the cheap configuration suffices or how much reasoning a request needs, before generation?

Controls: (i) the same probe trained and tested on permuted labels (selectivity = score - control);
(ii) surface baselines that read only the text (prompt length; TF-IDF of words); (iii) the human
difficulty label (MATH level) as a predictor; (iv) generalization to a subject left out of training;
(v) scores within a single MATH level, to ask whether the probe sees more than the level label."""
import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.decomposition import PCA
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import KFold, StratifiedKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler


def _clf(pca=256, C=0.1):
    return make_pipeline(StandardScaler(), PCA(pca, random_state=0), LogisticRegression(C=C, max_iter=3000))


def _reg(pca=256, alpha=100.0):
    return make_pipeline(StandardScaler(), PCA(pca, random_state=0), Ridge(alpha=alpha))


def oof_predict(X, y, kind, make=None, n_splits=5, seed=0):
    """Out-of-fold predictions (probability for classification, value for regression)."""
    make = make or (_clf if kind == "clf" else _reg)
    cv = (StratifiedKFold if kind == "clf" else KFold)(n_splits, shuffle=True, random_state=seed)
    pred = np.zeros(len(y), dtype=float)
    for tr, te in cv.split(X, y if kind == "clf" else None):
        mdl = make()
        mdl.fit(X[tr], y[tr])
        pred[te] = mdl.predict_proba(X[te])[:, 1] if kind == "clf" else mdl.predict(X[te])
    return pred


def score(y, pred, kind):
    if kind == "clf":
        return roc_auc_score(y, pred)
    return spearmanr(y, pred).correlation


def probe_target(H, y, kind, layers, meta, text, seed=0, control=True):
    """H: array [n, n_layers, d]. Returns rows of scores per layer and for the baselines."""
    rows = []
    rng = np.random.default_rng(seed)
    y_perm = rng.permutation(y)
    for j, layer in enumerate(layers):
        X = H[:, j, :].astype(np.float32)
        k = min(256, int(0.8 * len(y)) - 1, X.shape[1])          # 256 components, fewer for small inputs
        make = (lambda: _clf(k)) if kind == "clf" else (lambda: _reg(k))
        p = oof_predict(X, y, kind, make, seed=seed)
        row = dict(predictor=f"layer {layer}", layer=layer, score=score(y, p, kind))
        if control:
            row["control"] = score(y_perm, oof_predict(X, y_perm, kind, make, seed=seed), kind)
            row["selectivity"] = row["score"] - row["control"]
        for lvl in sorted(meta.level.unique()):
            m = (meta.level == lvl).to_numpy()
            if kind == "clf" and len(np.unique(y[m])) < 2:
                continue
            row[f"within_L{lvl}"] = score(y[m], p[m], kind)
        rows.append(row)
    # baselines
    ln = meta.n_prompt_tokens.to_numpy()[:, None].astype(float)
    lv = OneHotEncoder().fit_transform(meta[["level"]]).toarray()
    lvs = np.hstack([lv, OneHotEncoder().fit_transform(meta[["subject"]]).toarray()])
    simple = (lambda: make_pipeline(StandardScaler(), LogisticRegression(max_iter=3000))) if kind == "clf" \
        else (lambda: make_pipeline(StandardScaler(), Ridge(alpha=1.0)))
    for name, X in [("prompt length", ln), ("MATH level", lv), ("MATH level + subject", lvs)]:
        rows.append(dict(predictor=name, layer=np.nan, score=score(y, oof_predict(X, y, kind, simple, seed=seed), kind)))
    tf = TfidfVectorizer(ngram_range=(1, 2), min_df=2, max_features=50000).fit_transform(text)
    txt = (lambda: LogisticRegression(C=1.0, max_iter=3000)) if kind == "clf" else (lambda: Ridge(alpha=10.0))
    p_tf = oof_predict(tf.tocsr(), y, kind, txt, seed=seed)
    row = dict(predictor="TF-IDF of the problem text", layer=np.nan, score=score(y, p_tf, kind))
    for lvl in sorted(meta.level.unique()):
        m = (meta.level == lvl).to_numpy()
        if kind == "clf" and len(np.unique(y[m])) < 2:
            continue
        row[f"within_L{lvl}"] = score(y[m], p_tf[m], kind)
    rows.append(row)
    return pd.DataFrame(rows)


def leave_subject_out(H, y, kind, layers, subjects):
    rows = []
    for j, layer in enumerate(layers):
        X = H[:, j, :].astype(np.float32)
        for s in np.unique(subjects):
            te = subjects == s
            if kind == "clf" and len(np.unique(y[te])) < 2:
                continue
            k = min(256, int((~te).sum()) - 1, X.shape[1])
            mdl = (_clf if kind == "clf" else _reg)(k)
            mdl.fit(X[~te], y[~te])
            p = mdl.predict_proba(X[te])[:, 1] if kind == "clf" else mdl.predict(X[te])
            rows.append(dict(layer=layer, held_out_subject=s, score=score(y[te], p, kind)))
    return pd.DataFrame(rows)


def build_targets(meta):
    """Targets (kind, y, mask) from the labels written by uct.probe_labels."""
    return {
        "cheap path suffices (8B, reasoning off)": ("clf", (meta.pass_off_8b >= 0.75).astype(int).values,
                                                    np.ones(len(meta), bool)),
        "smaller model suffices (4B, reasoning off)": ("clf", (meta.pass_off_4b >= 0.75).astype(int).values,
                                                       np.ones(len(meta), bool)),
        "log thinking tokens (8B, reasoning on)": ("reg", np.log(meta.think_tokens.fillna(1).values + 1),
                                                   (meta.completed_on == True).values),  # noqa: E712
        "MATH level 4-5 vs 1-2": ("clf", (meta.level >= 4).astype(int).values, (meta.level != 3).values),
    }


def load_probe_inputs(probe_dir, model="qwen3-8b"):
    import os
    items = pd.read_csv(os.path.join(probe_dir, "probe_items.csv"), keep_default_na=False)
    z = np.load(os.path.join(probe_dir, f"hidden_{model}.npz"), allow_pickle=True)
    meta = items.copy()
    meta["n_prompt_tokens"] = z["n_prompt_tokens"]
    assert (z["rid"] == meta.rid.values).all()
    l8 = pd.read_csv(os.path.join(probe_dir, "labels_off_qwen3-8b.csv"))
    l4 = pd.read_csv(os.path.join(probe_dir, "labels_off_qwen3-4b.csv"))
    on8 = pd.read_csv(os.path.join(probe_dir, "labels_on_qwen3-8b.csv"))
    meta = meta.merge(l8, on="rid").merge(l4, on="rid", suffixes=("_8b", "_4b")).merge(on8, on="rid", how="left")
    assert (meta.rid.values == z["rid"]).all()
    return meta, z


def main():
    """Fit all difficulty probes and baselines; write probe_scores.csv and leave_subject_out.csv."""
    import argparse, os
    ap = argparse.ArgumentParser()
    ap.add_argument("--probes", required=True, help="folder with probe_items.csv, labels and hidden states")
    args = ap.parse_args()
    meta, z = load_probe_inputs(args.probes)
    layers = z["layers"].tolist()
    targets = build_targets(meta)
    results = []
    for pooling in ["last", "mean"]:
        H = z[pooling]
        for name, (kind, y, m) in targets.items():
            r = probe_target(H[m], y[m], kind, layers, meta[m].reset_index(drop=True), meta.question[m].tolist())
            r["target"], r["pooling"], r["metric"] = name, pooling, "AUROC" if kind == "clf" else "Spearman"
            results.append(r)
            print(pooling, name, "best layer score %.3f" % r[r.layer.notna()].score.max(), flush=True)
    res = pd.concat(results)
    res.to_csv(os.path.join(args.probes, "probe_scores.csv"), index=False)
    lso = []
    for name, (kind, y, m) in targets.items():
        best = res[(res.target == name) & (res.pooling == "last") & res.layer.notna()].sort_values("score").layer.iloc[-1]
        j = layers.index(int(best))
        r = leave_subject_out(z["last"][m][:, [j], :], y[m], kind, [int(best)], meta.subject[m].values)
        r["target"] = name
        lso.append(r)
    pd.concat(lso).to_csv(os.path.join(args.probes, "leave_subject_out.csv"), index=False)
    print("wrote probe_scores.csv and leave_subject_out.csv to", args.probes)


if __name__ == "__main__":
    main()
