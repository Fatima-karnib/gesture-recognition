"""
Unsupervised clustering of the motion windows produced by motion_features.py.

Each method is a scikit-learn Pipeline:  scale -> (PCA) -> cluster
The true movement labels are NOT used for clustering, only afterwards to score
how well the clusters match them.

Scores that use the labels (higher = better):
  accuracy    share of windows whose cluster matches their real movement
  ARI, NMI    agreement between clusters and movements (1 = perfect, ~0 = random)
Scores WITHOUT labels (what you would have with truly unlabelled data):
  silhouette         how well separated the clusters are (-1..1, higher = better)
  davies_bouldin     how much each cluster overlaps its closest neighbour (>= 0, lower = better)
  calinski_harabasz  spread between clusters / spread inside them (>= 0, higher = better)
  stability          same groups when 80 % subsets are re-clustered? (0..1, higher = better)
  inertia            K-means only: how tight the clusters are (lower = tighter)

Before scaling, every feature is z-normalised within its recording session (NORM, --norm), so
day-to-day differences in size and grip count less. With several sessions in features.csv, a
leave-one-session-out test is also run: learn the clusters on the other days, test on a new one.

Run:  python motion_features.py   (creates results/features.csv)
      python clustering.py
      python clustering.py --algo gmm --dims 5 --exclude "_mean$"
      python clustering.py --norm none          # no per-session normalisation (weeks 4-5)
      python clustering.py --help
Outputs (in results/): clustering_results.csv   scores of this run
                        clustering_log.csv       one line per run, kept between runs (your history)
                        plots/8_clustering_3d.png, plots/9_confusion.png

Mixed recordings (UNLABELED in motion_features.py) are clustered ON THEIR OWN: the windows
of the mixed file are split into k groups of similar windows (no names, no training files);
k is chosen from the data (best silhouette) unless --k is given.
Group 1 = the group seen first in the recording. You recognise the movements from the plot.
Outputs: results/unlabeled_groups.csv, results/plots/11_unlabeled_groups.png
With features made by motion_features.py --windowing segment, --drop-idle leaves the windows marked idle
out of the clustering and shows them as group "idle".

To compare many settings at once (window size, filters, algorithms...) use experiments.py.
"""

import argparse
import os
from datetime import datetime

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.optimize import linear_sum_assignment
from sklearn.cluster import KMeans, AgglomerativeClustering, SpectralClustering
from sklearn.decomposition import PCA
from sklearn.metrics import (accuracy_score, adjusted_rand_score, calinski_harabasz_score,
                             classification_report, davies_bouldin_score,
                             normalized_mutual_info_score, silhouette_score,
                             ConfusionMatrixDisplay)
from sklearn.mixture import GaussianMixture
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import MinMaxScaler, RobustScaler, StandardScaler

from motion_features import NON_FEATURES, UNLABELED_CSV, Settings, clean_all
from motion_features import movement_colors

# ----------------------------------------------------------------- CONFIG ---
FEATURES_CSV = "results/features.csv"
RESULTS_CSV = "results/clustering_results.csv"
LOG_CSV = "results/clustering_log.csv"
GROUPS_CSV = "results/unlabeled_groups.csv"
OUT_DIR = "results/plots"
SEED = 42
NORM = "session"     # "session" = z-normalise every feature within each recording session before
                     # the scaler (all sessions together: ARI 0.46 -> 0.79, see reports/week6);
                     # "none" = as in weeks 4-5. With one session both give the same clusters.
STABILITY_RUNS = 20  # stability(): how many random 80 % subsets are re-clustered

# clustering algorithms you can pick with --algo (add your own here)
ALGORITHMS = {
    "kmeans":   lambda k: KMeans(n_clusters=k, n_init=20, random_state=SEED),
    "gmm":      lambda k: GaussianMixture(n_components=k, n_init=5, random_state=SEED),
    "agglo":    lambda k: AgglomerativeClustering(n_clusters=k, linkage="ward"),
    "spectral": lambda k: SpectralClustering(n_clusters=k, affinity="nearest_neighbors",
                                             random_state=SEED),
}
SCALERS = {"standard": StandardScaler,   # standardisation: mean 0, std 1 per feature
           "minmax": MinMaxScaler,       # normalisation: every feature squeezed into 0..1
           "robust": RobustScaler}       # like standard but less sensitive to outliers
BASELINES = [("kmeans", "all", 3), ("kmeans", "pca", 3)]        # always run, for comparison
# ---------------------------------------------------------------------------


def select_features(feat, exclude=(), include=(), norm=None):
    """Split into X (numbers) and y (labels), cleaning bad columns.
    include / exclude are regex patterns on column names, e.g. "_mean$" or "^g".
    norm: "session" / "none" (default: NORM), see normalise_sessions."""
    y = feat["movement"].to_numpy()
    X = feat.drop(columns=NON_FEATURES, errors="ignore").replace([np.inf, -np.inf], np.nan)
    if include:
        X = X.filter(regex="|".join(include))
    if exclude:
        X = X.drop(columns=X.filter(regex="|".join(exclude)).columns)
    X = X.fillna(X.median())                # any NaN left by feature extraction
    X = X.loc[:, X.std() > 0]               # constant columns carry no information
    if X.empty:
        raise ValueError("No features left after include/exclude")
    if (norm or NORM) == "session" and "session" in feat:
        X = normalise_sessions(X, feat["session"])
    return X, y


def normalise_sessions(X, sessions):
    """z-normalise every feature within each session (mean 0, std 1 per recording day), so a
    movement done bigger or with another grip on one day is measured against that day's own
    level. Uses no labels, only which session each window comes from."""
    g = X.groupby(sessions.to_numpy())
    return (X - g.transform("mean")) / g.transform("std").replace(0, 1).fillna(1)


def make_pipeline(algo="kmeans", space="pca", dims=3, scaler="minmax", k=3):
    """scale -> (PCA if space == 'pca') -> cluster"""
    steps = [("scale", SCALERS[scaler]())]
    if space == "pca":
        steps.append(("reduce", PCA(n_components=dims, random_state=SEED)))
    steps.append(("cluster", ALGORITHMS[algo](k)))
    return Pipeline(steps)


def match_clusters(y, labels):
    """Clusters are just numbers (0, 1, 2...). Give each one the name of the movement
    it overlaps most (one movement per cluster), so they can be compared with y."""
    table = pd.crosstab(labels, y)                         # rows = clusters, cols = movements
    rows, cols = linear_sum_assignment(-table.to_numpy())  # best one-to-one matching
    names = dict(zip(table.index[rows], table.columns[cols]))
    return np.array([names.get(c, f"cluster {c}") for c in labels])


def label_free_scores(Z, labels):
    """The scores that need NO labels, in the space the clustering saw. No single one is right
    for every data set (Arbelaitz et al. 2013), so several are shown."""
    if len(set(labels)) < 2:
        return {"silhouette": np.nan, "davies_bouldin": np.nan, "calinski_harabasz": np.nan}
    return {"silhouette": silhouette_score(Z, labels),
            "davies_bouldin": davies_bouldin_score(Z, labels),
            "calinski_harabasz": calinski_harabasz_score(Z, labels)}


def evaluate(feat, algo="kmeans", space="pca", dims=3, scaler="minmax",
             exclude=(), include=(), k=None, norm=None):
    """Run one clustering pipeline on a feature table and score it.
    Returns (scores dict, X, true labels, predicted movement per window)."""
    X, y = select_features(feat, exclude, include, norm)
    k = k or len(np.unique(y))              # default: one cluster per movement
    if k < 2:
        raise ValueError("Clustering needs at least two movements (or set k)")
    pipe = make_pipeline(algo, space, dims, scaler, k)
    labels = pipe.fit_predict(X)
    pred = match_clusters(y, labels)
    Z = pipe[:-1].transform(X)              # the space the clustering saw (for silhouette)
    free = label_free_scores(Z, labels)
    scores = {
        "method": f"{algo} ({'all' if space == 'all' else f'pca-{dims}D'})",
        "n_windows": len(X),
        "n_features": X.shape[1],
        "accuracy": accuracy_score(y, pred),
        "ARI": adjusted_rand_score(y, labels),
        "NMI": normalized_mutual_info_score(y, labels),
        "silhouette": free.pop("silhouette"),
        "inertia": getattr(pipe[-1], "inertia_", np.nan),   # only K-means has it
        **free,
    }
    return scores, X, y, pred


def stability(X, algo="kmeans", space="pca", dims=3, scaler="minmax", k=3, runs=None, frac=0.8):
    """Label-free check that the clusters are real and not luck (Ben-Hur et al. 2002): cluster
    `runs` random subsets of 80 % of the windows and compare each with the clustering of all
    windows (ARI on the windows they share). 1 = the same groups every time.
    A coarse split (small k) is often stable too, so read it together with the other scores."""
    rng = np.random.default_rng(SEED)
    ref = make_pipeline(algo, space, dims, scaler, k).fit_predict(X)
    sims = []
    for _ in range(runs or STABILITY_RUNS):
        idx = rng.choice(len(X), int(frac * len(X)), replace=False)
        labels = make_pipeline(algo, space, dims, scaler, k).fit_predict(X.iloc[idx])
        sims.append(adjusted_rand_score(ref[idx], labels))
    return float(np.mean(sims))


def leave_one_session_out(feat, algo="kmeans", space="pca", dims=3, scaler="minmax",
                          exclude=(), include=(), norm=None):
    """The honest test on a NEW recording day (Hammerla & Ploetz 2015): for each session, learn
    the clusters on all the OTHER sessions, then put every window of the left-out session in the
    nearest cluster centre. A cluster is named after the movement it holds most of in the
    training sessions (labels are used only for that and for scoring). Only movements that also
    occur in training can be scored. Returns one row per left-out session."""
    X, y = select_features(feat, exclude, include, norm)
    session = feat["session"].to_numpy()
    rows = []
    for s in np.unique(session):
        test = session == s
        seen = np.isin(y[test], y[~test])           # movements the training days also have
        k = len(np.unique(y[~test]))
        if k < 2 or not seen.any():
            continue
        pipe = make_pipeline(algo, space, dims, scaler, k)
        labels = pipe.fit_predict(X[~test])
        Z = pipe[:-1].transform(X[~test])
        ids = np.unique(labels)
        centres = np.array([Z[labels == c].mean(axis=0) for c in ids])
        names = dict(zip(labels, match_clusters(y[~test], labels)))
        Zt = pipe[:-1].transform(X[test])
        nearest = ids[np.argmin(((Zt[:, None, :] - centres) ** 2).sum(axis=2), axis=1)]
        pred = np.array([names[c] for c in nearest])
        yt = y[test]
        rows.append({"test_session": s, "train_windows": int((~test).sum()),
                     "test_windows": int(test.sum()), "scored_windows": int(seen.sum()),
                     "not_in_training": ", ".join(sorted(set(yt[~seen]))) or "-",
                     "train_ARI": adjusted_rand_score(y[~test], labels),
                     "test_accuracy": accuracy_score(yt[seen], pred[seen]),
                     "test_ARI": adjusted_rand_score(yt[seen], nearest[seen])})
    return pd.DataFrame(rows)


def log_run(scores, args):
    """Append this run to clustering_log.csv, so you can follow your results over time."""
    row = pd.DataFrame([{"time": datetime.now().strftime("%Y-%m-%d %H:%M"), "features_file": args.features,
                         "scaler": args.scaler, "norm": args.norm, "exclude": " ".join(args.exclude),
                         "include": " ".join(args.include), **scores}])
    if os.path.exists(LOG_CSV):         # older runs get empty cells for scores added later
        row = pd.concat([pd.read_csv(LOG_CSV), row], ignore_index=True)
    row.to_csv(LOG_CSV, index=False)


# ------------------------------------------------------------ PLOTTING ------
def plot_3d(X, y, pred, title, fname):
    """Windows in 3D (PCA of the features): true movement vs cluster, errors marked x."""
    Z = PCA(n_components=3).fit_transform(StandardScaler().fit_transform(X))
    colors = movement_colors(set(y) | set(pred))
    fig = plt.figure(figsize=(13, 6))
    for i, (lab, name) in enumerate([(y, "true movement"), (pred, "cluster")]):
        ax = fig.add_subplot(1, 2, i + 1, projection="3d")
        for m in np.unique(lab):
            k = lab == m
            ax.scatter(*Z[k].T, label=m, c=colors[m], alpha=0.75, edgecolor="k", s=30)
        if i == 1 and (y != pred).any():
            ax.scatter(*Z[y != pred].T, marker="x", c="k", s=60, label="wrong cluster")
        ax.set_title(f"{name} ({title})")
        ax.set_xlabel("PC1"); ax.set_ylabel("PC2"); ax.set_zlabel("PC3")
        ax.legend(fontsize=8)
    fig.tight_layout(); fig.savefig(f"{OUT_DIR}/{fname}", dpi=130); plt.close(fig)


def plot_confusion(y, pred, title, fname):
    fig, ax = plt.subplots(figsize=(6, 5))
    ConfusionMatrixDisplay.from_predictions(y, pred, cmap="Blues", colorbar=False, ax=ax)
    ax.set_xlabel("cluster (matched)"); ax.set_ylabel("true movement"); ax.set_title(title)
    fig.tight_layout(); fig.savefig(f"{OUT_DIR}/{fname}", dpi=130); plt.close(fig)


def choose_k(X, a, ks=range(2, 7)):
    """Number of groups WITHOUT labels: the k whose clusters are best separated (silhouette).
    Returns (best k, {k: silhouette})."""
    scores = {}
    for k in ks:
        if k >= len(X):
            break
        pipe = make_pipeline(a.algo, a.space, min(a.dims, len(X) - 1), a.scaler, k)
        labels = pipe.fit_predict(X)
        scores[k] = silhouette_score(pipe[:-1].transform(X), labels)
    return max(scores, key=scores.get), scores


def k_scores(X, a, ks=range(2, 7)):
    """All the label-free scores for each number of clusters k (choose_k only uses the silhouette)."""
    rows = []
    for k in ks:
        if k >= len(X):
            break
        dims = min(a.dims, len(X) - 1)
        pipe = make_pipeline(a.algo, a.space, dims, a.scaler, k)
        labels = pipe.fit_predict(X)
        rows.append({"k": k, **label_free_scores(pipe[:-1].transform(X), labels),
                     "stability": stability(X, a.algo, a.space, dims, a.scaler, k)})
    return pd.DataFrame(rows)


def cluster_unlabeled(path, a, k=None):
    """Cluster each mixed recording on its own and show where each group occurs.
    k = number of different movements in the recording; None = chosen with choose_k."""
    new = pd.read_csv(path)
    data, _ = clean_all(Settings())         # cleaned signals, only for the plot
    out = []
    print(f"\nMixed recordings ({path}):")
    for rec, g in new.groupby("recording", sort=False):
        # --drop-idle (the reports' option classes do not have it): idle windows are not clustered
        idle = g[g.idle] if getattr(a, "drop_idle", False) and "idle" in g else g.iloc[:0]
        g = g.drop(idle.index)
        if len(g) <= (k or 2):
            print(f"  {rec}: only {len(g)} windows, not enough to split -> skipped")
            continue
        X, _ = select_features(g, a.exclude, a.include)
        n = k
        if n is None:
            n, scores = choose_k(X, a)
            print(f"  {rec}: {n} groups chosen without labels (silhouette per k: "
                  + ", ".join(f"{j}: {v:.2f}" for j, v in scores.items()) + ")")
        pipe = make_pipeline(a.algo, a.space, min(a.dims, len(X) - 1), a.scaler, n)
        labels = pipe.fit_predict(X)
        # number the groups in the order they first appear: group 1 = what you did first
        order = {c: f"group {i + 1}" for i, c in enumerate(pd.unique(labels))}
        g = g[["recording", "t_start"]].assign(group=[order[c] for c in labels])
        if len(idle):       # they still show in the csv and in plot_groups, as their own group
            g = pd.concat([g, idle[["recording", "t_start"]].assign(group="idle")]).sort_values("t_start")
        Z = pipe[:-1].transform(X)
        print(f"  {rec}: silhouette {silhouette_score(Z, labels):.2f} (how clearly the groups differ, -1..1)")
        block = (g.group != g.group.shift()).cumsum()            # consecutive windows, same group
        for _, b in g.groupby(block):
            print(f"    from {b.t_start.iloc[0]:5.1f} s  {b.group.iloc[0]}  ({len(b)} windows)")
        out.append(g)
        plot_groups(rec, g, data.get(rec))
    if out:
        pd.concat(out).to_csv(GROUPS_CSV, index=False)
        print(f"  saved {GROUPS_CSV} and {OUT_DIR}/11_unlabeled_groups*.png")


def plot_groups(rec, g, df):
    """Signals of the mixed recording, background coloured by the group of each window."""
    colors = dict(zip(sorted(g.group.unique()), plt.get_cmap("Set2").colors))
    step = g.t_start.diff().median() if len(g) > 1 else 1.0
    fig, axs = plt.subplots(2, 1, figsize=(14, 6), sharex=True)
    for ax, cols, unit in [(axs[0], ["ax", "ay", "az"], "m/s²"), (axs[1], ["gx", "gy", "gz"], "rad/s")]:
        for t, grp in zip(g.t_start, g.group):
            ax.axvspan(t, t + step, color=colors[grp], alpha=0.5, lw=0)
        if df is not None:
            for c in cols:
                ax.plot(df.index.total_seconds(), df[c], lw=0.8, label=c)
        ax.set_ylabel(unit); ax.grid(alpha=0.3)
    handles = [plt.Rectangle((0, 0), 1, 1, color=colors[grp], alpha=0.5) for grp in colors]
    axs[0].legend(handles + axs[0].get_legend_handles_labels()[0],
                  list(colors) + axs[0].get_legend_handles_labels()[1], loc="upper right", ncol=5, fontsize=8)
    axs[1].legend(loc="upper right", ncol=3, fontsize=8)
    axs[0].set_title(f"{rec} – accelerometer (background = group of each window)")
    axs[1].set_title(f"{rec} – gyroscope"); axs[1].set_xlabel("time since start of recording (s)")
    fig.tight_layout(); fig.savefig(f"{OUT_DIR}/11_unlabeled_groups_{rec}.png", dpi=130); plt.close(fig)


# ---------------------------------------------------------------- MAIN ------
def parse_args():
    p = argparse.ArgumentParser(description="Cluster the window features and score the result.")
    p.add_argument("--features", default=FEATURES_CSV, help="feature CSV from motion_features.py")
    p.add_argument("--algo", default="kmeans", choices=ALGORITHMS, help="clustering algorithm")
    p.add_argument("--space", default="pca", choices=["all", "pca"],
                   help="cluster on all features, or after PCA")
    p.add_argument("--dims", type=int, default=3, help="number of PCA dimensions")
    p.add_argument("--scaler", default="minmax", choices=SCALERS,
                   help="minmax (normalisation, best in week 4) or standard")
    p.add_argument("--k", type=int, default=None,
                   help="number of clusters / different movements (default: number of labelled "
                        "movements; for mixed recordings: chosen from the data)")
    p.add_argument("--norm", default=NORM, choices=["session", "none"],
                   help="z-normalise the features within each recording session first (default) or not")
    p.add_argument("--exclude", nargs="*", default=[], help='regex of features to drop, e.g. "_mean$"')
    p.add_argument("--include", nargs="*", default=[], help='regex of features to keep, e.g. "^g" "corr"')
    p.add_argument("--unlabeled", default=UNLABELED_CSV,
                   help="windows of mixed recordings to split into groups (made by motion_features.py)")
    p.add_argument("--drop-idle", action="store_true",
                   help='mixed recordings: leave the windows marked idle out of the clustering and show them as '
                        'group "idle" (needs features from motion_features.py --windowing segment)')
    return p.parse_args()


def cluster_labelled(feat, a):
    """Cluster the labelled windows and score them against the real movements."""
    # the chosen method first, then the baselines for comparison
    chosen = (a.algo, a.space, a.dims)
    results = []
    for algo, space, dims in [chosen] + [b for b in BASELINES if b != chosen]:
        scores, X, y, pred = evaluate(feat, algo, space, dims, a.scaler, a.exclude, a.include, a.k, a.norm)
        results.append(scores)
        if (algo, space, dims) == chosen:
            best_scores, best_pred = scores, pred

    best_scores["stability"] = stability(X, a.algo, a.space, a.dims, a.scaler, a.k or len(np.unique(y)))
    res = pd.DataFrame(results)
    res.to_csv(RESULTS_CSV, index=False)
    log_run(best_scores, a)

    name = best_scores["method"]
    print(f"{len(X)} windows x {X.shape[1]} features\n")
    print(res.to_string(index=False, float_format="%.3f"))
    print(f"\nAccuracy of {name}: {best_scores['accuracy']:.1%} of windows in the right cluster")
    print(f"Stability of {name}: {best_scores['stability']:.2f} (same groups on 80 % subsets? "
          f"0..1, no labels needed)")
    if "session" in feat and feat.session.nunique() > 1:
        loso = leave_one_session_out(feat, a.algo, a.space, a.dims, a.scaler, a.exclude, a.include, a.norm)
        print("\nLeave one session out (clusters learnt on the other sessions, tested on this one):")
        print(loso.to_string(index=False, float_format="%.2f"))
    print("\nPer movement (recall = share of that movement's windows put in its own cluster):")
    print(classification_report(y, best_pred, digits=3, zero_division=0))

    plot_3d(X, y, best_pred, name, "8_clustering_3d.png")
    plot_confusion(y, best_pred, f"{name} vs true movement", "9_confusion.png")
    print(f"Saved {RESULTS_CSV}, added this run to {LOG_CSV}, plots in ./{OUT_DIR}/")


def main():
    a = parse_args()
    os.makedirs(OUT_DIR, exist_ok=True)
    labelled = os.path.exists(a.features)
    mixed = bool(a.unlabeled) and os.path.exists(a.unlabeled)
    if not labelled and not mixed:
        print("Nothing to cluster: run motion_features.py first")
        return

    if labelled:
        feat = pd.read_csv(a.features)
        cluster_labelled(feat, a)
    if mixed:
        # k = number of different movements you did in the mixed recording
        # (--k; default: chosen per recording from the data, without labels)
        cluster_unlabeled(a.unlabeled, a, a.k)


if __name__ == "__main__":
    main()
