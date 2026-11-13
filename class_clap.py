"""
ClaSS and CLaP (package claspy 0.2.8) for mixed recordings, and how to score them against a labels file.

  ClaSS  ClaSP for a live stream (Ermshaus, Schaefer & Leser, PVLDB 17(8), 2024): finds the points where the
         recording changes while the data comes in. Takes ONE signal at a time.
  CLaP   state detection (Ermshaus, Schaefer & Leser, PVLDB 19(1), 2025), offline: ClaSP change points on all
         axes, one label per segment, then segments that a classifier (ROCKET) cannot tell apart are merged, so a
         gesture that comes back should get the same label (state). Can also be given the change points.

Methods and scoring only: no plotting, no file paths (reports/week10/make_report.py uses this module).
Times are in samples of the signal that was given (0 = its first sample) unless a name says _sec.
claspy needs Python <= 3.12: run with the gluvn-clasp conda environment (see requirements.txt).
"""

import numpy as np
import pandas as pd
from sklearn.metrics import adjusted_rand_score

PAUSE = "pause"                     # setup and idle in the labels files are both "not a gesture"
NOT_GESTURE = {"setup", "idle"}


# ------------------------------------------------------------ GROUND TRUTH ---
def read_labels(path):
    """labels CSV -> DataFrame start_s, end_s, gesture (seconds since the start of the raw file)."""
    return pd.read_csv(path)[["start_s", "end_s", "gesture"]]


def sample_truth(labels, t):
    """The label of every sample at times t (seconds of the raw file, as in the labels files).
    setup and idle both become 'pause', so two pause blocks next to each other are one pause."""
    t = np.asarray(t, float)
    truth = np.full(len(t), PAUSE, dtype=object)
    for b in labels.itertuples():
        truth[(t >= b.start_s) & (t < b.end_s)] = PAUSE if b.gesture in NOT_GESTURE else b.gesture
    return truth


def change_points(values):
    """Sample indices where a sequence of labels (or states) changes = the first sample of each new value."""
    values = np.asarray(values)
    return np.flatnonzero(values[1:] != values[:-1]) + 1


def true_boundaries(truth, fs, edge_sec=2.0):
    """change_points(truth) without those closer than edge_sec to either end: nothing can be found there
    (e.g. the 0.5 s of set-up left after a 3 s trim)."""
    cps = change_points(truth)
    edge = edge_sec * fs
    return cps[(cps >= edge) & (cps <= len(truth) - edge)]


# ----------------------------------------------------------------- METHODS ---
def run_class(x, n_timepoints=10_000, n_warmup=3_000):
    """Feed one 1-D signal to ClaSS one sample at a time, as a live stream would.
    ClaSS waits n_warmup samples, then replays them, so a boundary inside the warm-up is still found, only late.
    Returns (change points, reported_at, window size): reported_at[i] = the sample that had just arrived when
    change point i was found (delay = (reported_at - cp) / fs); window size = the one ClaSS chose (SuSS)."""
    from claspy.streaming.segmentation import StreamingClaSPSegmentation     # needs Python <= 3.12
    m = StreamingClaSPSegmentation(n_timepoints=n_timepoints, n_warmup=n_warmup, log_cps=True)
    cps, reported = [], []
    for i, v in enumerate(np.asarray(x, float)):
        m.update(v)
        while len(m.change_points) > len(cps):     # log_cps=True: every boundary found is appended here
            cps.append(int(m.change_points[len(cps)]))
            reported.append(i)
    return np.array(cps, int), np.array(reported, int), m.window_size


def vote(per_signal, fs, within_sec=2.0, min_signals=2):
    """Combine ClaSS results of several signals: a boundary counts when at least min_signals different signals
    find one within within_sec of each other. It is placed at the median of their positions and counts as
    reported when the min_signals-th of them was reported.
    per_signal = {signal: (change points, reported_at)}. Returns (change points, reported_at)."""
    found = sorted((cp, rep, sig) for sig, (cps, reps) in per_signal.items() for cp, rep in zip(cps, reps))
    out_cp, out_rep, i = [], [], 0
    while i < len(found):
        group = [f for f in found[i:] if f[0] - found[i][0] <= within_sec * fs]   # sorted -> a run from i
        first = {}                                   # each signal counts once: its first boundary in the group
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
    """CLaP on a samples x axes array, claspy defaults (ROCKET, 5 folds). change_points=None: CLaP finds them
    itself with ClaSP; given change points: only the labelling (merging) step runs.
    Returns (state of every sample, CLaP's final change points (after merging), its first change points
    (from ClaSP, or the ones given), window size).
    If ClaSP finds no change point, the whole recording is one segment, so one state (state 0) and no change
    points are returned: claspy 0.2.8 raises an error in that case instead (its classifier gets only one label)."""
    from claspy.state_detection import AgglomerativeCLaPDetection            # needs Python <= 3.12
    clap = AgglomerativeCLaPDetection(random_state=seed)
    cps = None if change_points is None else np.asarray(change_points, int)
    try:
        states = clap.fit_predict(np.asarray(X, float), change_points=cps)
    except ValueError:
        if len(getattr(clap, "change_points", [None])) != 0:                 # another error: do not hide it
            raise
        none = np.array([], int)
        return np.zeros(len(X), int), none, none, clap.window_size
    return np.asarray(states, int), np.asarray(clap.get_change_points(), int), \
        np.asarray(clap.change_points, int), clap.window_size


# ----------------------------------------------------------------- SCORING ---
def score_boundaries(found, true, truth, fs, tol_sec, edge_sec=2.0):
    """Found boundaries against the true ones (all in samples).
    Matching is one-to-one: all (distance, true, found) pairs within tol_sec, closest first, each true and each
    found boundary used at most once; a match is a hit. An unmatched found boundary is a false alarm, unless it
    lies inside a pause or < edge_sec from the ends: then it is neither right nor wrong (not scored), as week 7
    did not score idle / set-up windows.
    precision = hits / (hits + false alarms) (NaN if both are 0), recall = hits / true, F1 = harmonic mean
    (0 if no hit)."""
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
    """The no-information baseline: n_found boundaries placed uniformly at random in the recording, scored with
    score_boundaries, runs times. Returns an array (runs x 2) of hits and false alarms."""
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
    """States (or clusters) per sample against the labels, as score() in reports/week7/make_report.py does
    per window:
      ARI             on the gesture samples only (pause samples are labelled too, but neither right nor wrong)
      cluster_purity  sum over states of their largest gesture count / all gesture samples
      pause_states    states whose samples are > 50 % pause
      missed          gestures that are not the main gesture of any non-pause state
      states          number of different states"""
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
    """Gesture blocks = runs of one gesture in the per-sample labels (pauses left out) that are at least min_sec
    long (a shorter run is what the trim left of a block). Returns a DataFrame start, end (samples, end not
    included), gesture."""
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
    """Does a gesture get the same state each time it comes back? bs = block_states(...).
    Returns {gesture: (main state = the state most of its blocks get, blocks with that state, blocks)}."""
    out = {}
    for g, grp in bs.groupby("gesture"):
        main = grp.state.value_counts().index[0]
        out[g] = (main, int((grp.state == main).sum()), len(grp))
    return out


def nearest_match(F, gestures, files, other_file):
    """For each block (one row of F = its features, already normalised), the closest block (Euclidean distance)
    among the candidates: other_file=False -> the other blocks of the same file, True -> all blocks of the other
    file(s). A hit = the closest block is the same gesture. chance = the share of candidates that are the same
    gesture (the hit rate of picking a candidate at random). Uses the labels only to score.
    Returns one row per block: file, gesture, nearest (its gesture), nearest_file, nearest_index (its row), hit,
    chance."""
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
    """Permutation test: the share of runs in which score(shuffled labels) >= observed (labels shuffled at random,
    everything else kept). Small p = the result is unlikely to be luck."""
    rng = np.random.default_rng(seed)
    labels = np.asarray(labels)
    return np.mean([score(rng.permutation(labels)) >= observed - 1e-12 for _ in range(runs)])
