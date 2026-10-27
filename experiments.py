"""
Run a grid of experiments: every combination of cleaning / window settings x
clustering pipelines x feature sets, and score each one.

Edit the GRID below (add / remove values), then run:
    python experiments.py
    python experiments.py --windows 4 5 6          # quick override of the window sizes
Outputs:
    results/experiments.csv              one row per experiment, sorted by ARI
    results/plots/10_window_size.png     ARI vs window size for each method

Note: with many combinations, the best row is partly luck on these few recordings.
Prefer settings that are good across neighbouring values (a flat region of the
plot) over a single lucky peak, and confirm on new recordings.
"""

import argparse
import itertools
import os
import time
import pandas as pd
import matplotlib.pyplot as plt

from motion_features import Settings, build_features
from clustering import evaluate

# ------------------------------------------------------------------ GRID ----
# cleaning + windowing (motion_features.Settings fields)
# (week 4: windows >= one repetition work best; denoising off was never better)
SIGNAL_GRID = {
    "window_sec": [3.0, 4.0, 5.0, 6.0, 8.0],
    "overlap":    [0.5],
    "cutoff_hz":  [3.0, 5.0, 10.0],
}

# clustering pipelines (clustering.evaluate arguments)
PIPELINES = [
    {"algo": "kmeans", "space": "all"},
    {"algo": "kmeans", "space": "pca", "dims": 3},
    {"algo": "gmm",    "space": "pca", "dims": 5},
    {"algo": "agglo",  "space": "pca", "dims": 5},
]
SCALERS = ["minmax", "standard"]   # normalisation vs standardisation

# which features to use: name -> include / exclude regex patterns on column names
TIME = [r"_(mean|std|rms|range|skew|kurt|zcr)$", r"_sma$"]
FEATURE_SETS = {
    "all": {},
    "time": {"include": TIME},
    "time + corr": {"include": TIME + [r"^corr_"]},
    # only |a|, |w| and SMA: the same whatever way the phone is held (week 4 limitation)
    "orientation-free": {"include": [r"^(acc|gyr)_"]},
}
# ---------------------------------------------------------------------------


def grid(d):
    keys = list(d)
    for values in itertools.product(*d.values()):
        yield dict(zip(keys, values))


def run(signal_grid=SIGNAL_GRID, pipelines=PIPELINES, feature_sets=FEATURE_SETS):
    rows = []
    combos = list(grid(signal_grid))
    for i, params in enumerate(combos, 1):
        t0 = time.time()
        try:
            feat = build_features(Settings(**params))
        except ValueError as e:          # e.g. window too short
            print(f"[{i}/{len(combos)}] skip {params}: {e}")
            continue
        for fs_name, fset in feature_sets.items():
            for pipe, scaler in itertools.product(pipelines, SCALERS):
                scores, *_ = evaluate(feat, scaler=scaler, **fset, **pipe)
                rows.append({**params, "features": fs_name, "scaler": scaler, **scores})
        print(f"[{i}/{len(combos)}] {params} -> {len(feat)} windows ({time.time() - t0:.1f}s)")
    return pd.DataFrame(rows).sort_values("ARI", ascending=False)


def plot_window_size(res, fname="results/plots/10_window_size.png"):
    """ARI vs window size, one line per method + feature set (best over other settings)."""
    best = res.groupby(["method", "features", "window_sec"])["ARI"].max().reset_index()
    best = best[best.features.isin(["all", "orientation-free"])]   # keep the plot readable
    fig, ax = plt.subplots(figsize=(9, 5.5))
    for (method, fset), g in best.groupby(["method", "features"]):
        ax.plot(g.window_sec, g.ARI, marker="o", ls="-" if fset == "all" else ":",
                label=f"{method} [{fset}]")
    ax.set_xlabel("window length (s)"); ax.set_ylabel("ARI (1 = clusters match movements)")
    ax.set_title("Clustering quality vs window size")
    ax.grid(alpha=0.3); ax.legend(fontsize=8)
    fig.tight_layout(); fig.savefig(fname, dpi=130); plt.close(fig)


def main():
    p = argparse.ArgumentParser(description="Grid search over pipeline settings.")
    p.add_argument("--windows", type=float, nargs="*", help="override the window sizes (s)")
    p.add_argument("--out", default="results/experiments.csv")
    a = p.parse_args()

    signal_grid = dict(SIGNAL_GRID)
    if a.windows:
        signal_grid["window_sec"] = a.windows

    os.makedirs("results/plots", exist_ok=True)
    res = run(signal_grid)
    res.to_csv(a.out, index=False)
    plot_window_size(res)

    show = list(signal_grid) + ["features", "scaler", "method", "n_windows", "accuracy", "ARI", "NMI", "silhouette"]
    print(f"\n{len(res)} experiments, saved to {a.out}. Top 15:\n")
    print(res[show].head(15).to_string(index=False, float_format="%.3f"))
    print("\nPlot: results/plots/10_window_size.png")


if __name__ == "__main__":
    main()
