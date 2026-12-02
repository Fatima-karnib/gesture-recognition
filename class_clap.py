"""
ClaSS (live change-point detection) and CLaP (offline state detection) from claspy 0.2.8, and how to score
them against a labels file (Model 3).

Times are in samples unless a name ends in _sec. claspy needs Python <= 3.12 (see requirements.txt).
"""

import numpy as np
import pandas as pd
from sklearn.metrics import adjusted_rand_score

PAUSE = "pause"                     # setup and idle are both "not a gesture"
NOT_GESTURE = {"setup", "idle"}


# ------------------------------------------------------------ GROUND TRUTH ---
def read_labels(path):
    """labels CSV -> DataFrame start_s, end_s, gesture (seconds since the start of the raw file)."""
    return pd.read_csv(path)[["start_s", "end_s", "gesture"]]


def sample_truth(labels, t):
    """Label of every sample at times t (s); setup and idle both become 'pause'."""
    t = np.asarray(t, float)
    truth = np.full(len(t), PAUSE, dtype=object)
    for b in labels.itertuples():
        truth[(t >= b.start_s) & (t < b.end_s)] = PAUSE if b.gesture in NOT_GESTURE else b.gesture
    return truth


def change_points(values):
    """Indices where a sequence of labels (or states) changes."""
    values = np.asarray(values)
    return np.flatnonzero(values[1:] != values[:-1]) + 1


def true_boundaries(truth, fs, edge_sec=2.0):
    """change_points(truth) without those closer than edge_sec to either end."""
    cps = change_points(truth)
    edge = edge_sec * fs
    return cps[(cps >= edge) & (cps <= len(truth) - edge)]


# ----------------------------------------------------------------- METHODS ---
def run_class(x, n_timepoints=10_000, n_warmup=3_000):
    """Feed one 1-D signal to ClaSS sample by sample, like a live stream.
    Returns (change points, sample at which each was reported, window size chosen by ClaSS)."""
    from claspy.streaming.segmentation import StreamingClaSPSegmentation     # needs Python <= 3.12
    m = StreamingClaSPSegmentation(n_timepoints=n_timepoints, n_warmup=n_warmup, log_cps=True)
    cps, reported = [], []
    for i, v in enumerate(np.asarray(x, float)):
        m.update(v)
        while len(m.change_points) > len(cps):     # log_cps=True: each boundary found is appended
            cps.append(int(m.change_points[len(cps)]))
            reported.append(i)
    return np.array(cps, int), np.array(reported, int), m.window_size


def vote(per_signal, fs, within_sec=2.0, min_signals=2):
    """Combine ClaSS results of several signals: a boundary counts when at least min_signals signals find
    one within within_sec of each other. per_signal = {signal: (change points, reported_at)}."""
    found = sorted((cp, rep, sig) for sig, (cps, reps) in per_signal.items() for cp, rep in zip(cps, reps))
    out_cp, out_rep, i = [], [], 0
    while i < len(found):
        group = [f for f in found[i:] if f[0] - found[i][0] <= within_sec * fs]   # sorted, so a run from i
        first = {}                                   # each signal counts once
        for cp, rep, sig in group:
            first.setdefault(sig, (cp, rep))
        if len(first) >= min_signals:
            out_cp.append(int(np.median([cp for cp, _ in first.values()])))
            out_rep.append(sorted(rep for _, rep in first.values())[min_signals - 1])
            i += len(group)
        else:
            i += 1
    return np.array(out_cp, int), np.array(out_rep, int)


def run_clap(X, change_points=None, seed=2357):
    """CLaP on a samples x axes array with claspy defaults; given change_points, only the merging step runs.
    Returns (state per sample, final change points, first change points, window size).
    If ClaSP finds no change point: one state and no change points (claspy 0.2.8 raises an error there)."""
    from claspy.state_detection import AgglomerativeCLaPDetection            # needs Python <= 3.12
    clap = AgglomerativeCLaPDetection(random_state=seed)
    cps = None if change_points is None else np.asarray(change_points, int)
    try:
        states = clap.fit_predict(np.asarray(X, float), change_points=cps)
    except ValueError:
        if len(getattr(clap, "change_points", [None])) != 0:                 # a different error: re-raise it
            raise
        none = np.array([], int)
        return np.zeros(len(X), int), none, none, clap.window_size
    return np.asarray(states, int), np.asarray(clap.get_change_points(), int), \
        np.asarray(clap.change_points, int), clap.window_size


# ----------------------------------------------------------------- SCORING ---
def score_boundaries(found, true, truth, fs, tol_sec, edge_sec=2.0):
    """Match found boundaries to true ones (in samples) one-to-one, closest first, within tol_sec.
    Unmatched found boundaries inside a pause or near the ends are not scored. Returns counts_to_scores(...)."""
    found, true = np.asarray(found, int), np.asarray(true, int)
    pairs = sorted((abs(f - t), i, j) for i, t in enumerate(true) for j, f in enumerate(found)
                   if abs(f - t) <= tol_sec * fs)
    used_true, used_found = set(), set()
    for _, i, j in pairs:
        if i not in used_true and j not in used_found:
            used_true.add(i); used_found.add(j)
    edge = edge_sec * fs

    def unscored(f):
        return f < edge or f > len(truth) - edge or truth[min(f, len(truth) - 1)] == PAUSE

    hits = len(used_true)
    false = sum(1 for j, f in enumerate(found) if j not in used_found and not unscored(f))
    return counts_to_scores(len(found), len(true), hits, false)


def random_counts(n_found, true, truth, fs, tol_sec, runs, seed, edge_sec=2.0):
    """Baseline: n_found boundaries placed at random, scored `runs` times. Returns (runs x 2) hits, false alarms."""
    rng = np.random.default_rng(seed)
    out = np.zeros((runs, 2), int)
    for r in range(runs):
        found = np.sort(rng.choice(len(truth), n_found, replace=False))
        s = score_boundaries(found, true, truth, fs, tol_sec, edge_sec)
        out[r] = s["hits"], s["false"]
    return out


def f1_from_counts(hits, false, true):
    """F1 of counts_to_scores for arrays of hits and false alarms (0 where there is no hit)."""
    hits, false = np.asarray(hits, float), np.asarray(false, float)
    with np.errstate(invalid="ignore", divide="ignore"):
        precision, recall = hits / (hits + false), hits / true
        return np.where(hits > 0, 2 * precision * recall / (precision + recall), 0.0)


def counts_to_scores(found, true, hits, false):
    """precision / recall / F1 from counts (also used for the totals over several recordings)."""
    precision = hits / (hits + false) if hits + false else np.nan
    recall = hits / true if true else np.nan
    f1 = 2 * precision * recall / (precision + recall) if hits else 0.0
    return {"found": found, "true": true, "hits": hits, "false": false,
            "precision": precision, "recall": recall, "F1": f1}


def score_states(truth, states):
    """Per-sample states against the labels: ARI and cluster purity on gesture samples, pause states,
    missed gestures and number of states."""
    truth, states = np.asarray(truth), np.asarray(states)
    gesture = truth != PAUSE
    table = pd.crosstab(states[gesture], truth[gesture])
    pause_states = [s for s in np.unique(states) if (truth[states == s] == PAUSE).mean() > 0.5]
    main = table.drop(index=pause_states, errors="ignore").idxmax(axis=1)
    missed = [g for g in sorted(set(truth[gesture])) if g not in set(main)]
    return {"states": len(np.unique(states)), "pause_states": len(pause_states),
            "ARI": adjusted_rand_score(truth[gesture], states[gesture]),
            "cluster_purity": table.max(axis=1).sum() / gesture.sum(),
            "missed": ", ".join(missed) or "-"}


def main_labels(truth, states):
    """{state: (its most common label, that label's share of the state's samples)}, for legends."""
    out = {}
    for s in pd.unique(np.asarray(states)):
        share = pd.Series(np.asarray(truth)[np.asarray(states) == s]).value_counts(normalize=True)
        out[s] = (share.index[0], share.iloc[0])
    return out


# ----------------------------------------------- A GESTURE THAT COMES BACK ---
def blocks(truth, fs, min_sec=1.0):
    """Runs of one gesture (pauses left out) at least min_sec long: DataFrame start, end (samples), gesture."""
    truth = np.asarray(truth)
    edges = np.r_[0, change_points(truth), len(truth)]
    rows = [(a, b, truth[a]) for a, b in zip(edges[:-1], edges[1:]) if truth[a] != PAUSE and b - a >= min_sec * fs]
    return pd.DataFrame(rows, columns=["start", "end", "gesture"])


def block_states(blk, states):
    """blk (from blocks) plus the state covering most of each block and that state's share of the block."""
    states = np.asarray(states)
    share = [pd.Series(states[a:b]).value_counts(normalize=True) for a, b in zip(blk.start, blk.end)]
    return blk.assign(state=[s.index[0] for s in share], state_share=[s.iloc[0] for s in share])


def repeat_summary(bs):
    """{gesture: (state most of its blocks get, blocks with that state, blocks)} for bs = block_states(...)."""
    out = {}
    for g, grp in bs.groupby("gesture"):
        main = grp.state.value_counts().index[0]
        out[g] = (main, int((grp.state == main).sum()), len(grp))
    return out


def nearest_match(F, gestures, files, other_file):
    """For each block (a row of normalised features F), the nearest other block: in the same file, or with
    other_file=True in the other file(s). hit = same gesture; chance = share of candidates with the same gesture."""
    F, g, f = np.asarray(F, float), np.asarray(gestures), np.asarray(files)
    D = np.linalg.norm(F[:, None, :] - F[None, :, :], axis=2)
    rows = []
    for i in range(len(F)):
        cand = (f != f[i]) if other_file else ((f == f[i]) & (np.arange(len(F)) != i))
        j = np.flatnonzero(cand)[D[i, cand].argmin()]
        rows.append({"file": f[i], "gesture": g[i], "nearest": g[j], "nearest_file": f[j], "nearest_index": j,
                     "hit": g[j] == g[i], "chance": (g[cand] == g[i]).mean()})
    return pd.DataFrame(rows)


def shuffle_p(observed, score, labels, runs, seed):
    """Permutation test: share of label shuffles whose score is >= observed."""
    rng = np.random.default_rng(seed)
    labels = np.asarray(labels)
    return np.mean([score(rng.permutation(labels)) >= observed - 1e-12 for _ in range(runs)])
