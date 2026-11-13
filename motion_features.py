"""
Feature extraction & visualisation for accelerometer + gyroscope recordings
of three movement types: horizontal, vertical, circle.

PIPELINE
--------
  1. load        CSV -> table indexed by time, sorted, no duplicated timestamps
  2. resample    regular 1/fs grid + interpolation (as in the EDA notes)
  3. denoise     median filter (spikes) + low-pass filter (noise)
  4. trim        cut set-up motion, still phone and filter edges at start / end
                 (fixed TRIM_SEC seconds, or automatic: finds where the movement starts and ends)
  5. magnitudes  |a| and |w|, independent of how the phone is held
  6. windows     overlapping slices of WINDOW_SEC seconds
  7. features    one row of numbers per window -> results/features.csv
EDA (from the notes): autocorrelation (ACF) gives the duration of one repetition.

USAGE
-----
1. List your CSV files per movement in FILES below.
2. Edit COLUMNS so the names match the headers in your CSVs.
3. Run:  python motion_features.py
   Plots are saved into ./results/plots/ and features into results/features.csv

ADDING DATA
-----------
- another recording of a movement -> add its path to that movement's list
- a whole folder of recordings    -> use a pattern, e.g. "data/circle/*.csv"
- a new movement                  -> add a new key, e.g. "diagonal": ["data/diag1.csv"]
Every file name must be unique, even across folders (the name without .csv identifies the
recording), e.g. data/session3/s3_circle_01.csv.
Paths are relative to this script's folder. Every file must have the time column
and the six sensor columns of COLUMNS; the sampling rate may differ between files.
Windows never cross from one file into another, and features.csv records which
file each window came from (column "recording").

EXPERIMENTS
-----------
Every setting below can be changed from the command line without editing the file:
    python motion_features.py --window 6 --overlap 0.75 --cutoff 5   # default window: auto
    python motion_features.py --help            # list all options
or from another script (see experiments.py):
    from motion_features import Settings, build_features
    feat = build_features(Settings(window_sec=1.0, cutoff_hz=5))

SEGMENT WINDOWING (off by default, for mixed recordings)
-----------------
    python motion_features.py --windowing segment --period suss --trim 3.5 2
Over a whole mixed recording the repetition period is dominated by the fast gestures (week 7: 2 s, while
the slow ones need about 5 s). With --windowing segment, each mixed recording is cut at its gesture
boundaries (ClaSP, no labels), the period is measured inside each segment, and the longest one, rounded
up to 0.5 s, is the window length for that whole recording. Windows stay inside one segment. Every window
also gets the columns 'segment' (its number) and 'idle' (phone still). Needs claspy (see requirements.txt).

Requires: numpy, pandas, scipy, matplotlib, seaborn, scikit-learn, statsmodels
    pip install numpy pandas scipy matplotlib seaborn scikit-learn statsmodels
"""

import argparse
import glob
import itertools
import os
from dataclasses import dataclass, fields, replace
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib as mpl
import matplotlib.pyplot as plt
import seaborn as sns
from scipy import stats
from scipy.signal import butter, filtfilt, medfilt, find_peaks, welch
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler
from statsmodels.graphics.tsaplots import plot_acf
from statsmodels.tsa.stattools import acf


FILES = {   # empty = only the UNLABELED files below are used; uncomment to bring session 3 back
    # "circle":   ["data/session3/Circles.csv"],
    # "letter_A": ["data/session3/Letter A.csv"],
    # "letter_F": ["data/session3/Letter F.csv"],
    # "letter_T": ["data/session3/Letter T.csv"],
}


UNLABELED = [
    "data/session5/s5_medley_r1.csv",   # session 5 (3 Nov): horizontal / vertical, back and forth ("H and V.csv")
    "data/session5/s5_medley_r3.csv",   # session 5 (3 Nov): vertical / horizontal alternating, 5 blocks each ("V-H.csv")
]
UNLABELED_CSV = "results/unlabeled_features.csv"

COLUMNS = {
    "time": "time",
    "ax": "ax", "ay": "ay", "az": "az",   # accelerometer
    "gx": "wx", "gy": "wy", "gz": "wz",   # gyroscope
}
COMMENT_CHAR = "#"   # lines starting with this are skipped (metadata before the header)

# cleaning
FS = None          # resampling rate in Hz; None = the median rate of the recordings
DENOISE = True     # set False to skip filtering entirely
MED_KERNEL = 5     # median filter size (odd number, 1 = off) - removes spikes
CUTOFF_HZ = 10.0   # low-pass cutoff; hand motion is < 3 Hz, noise is > 10 Hz
FILT_ORDER = 4     # Butterworth filter order
TRIM_SEC = 3.0     # seconds cut from the start and end of each recording (2 s left set-up motion
                   # in verticale_motion and Letter T, week 5). Two numbers (start, end) = different
                   # cuts, e.g. (3.5, 2.0) (week 7: the medley starts need 3.5 s, the ends only 2 s).
                   # None = automatic: cut until the
                   # movement really starts / after it really ends (see find_movement). The automatic
                   # trim needs the phone held still at both ends; without that it misses the phone
                   # being moved into position (20V_20H: 4 groups instead of 2, week 6)
EDGE_RATIO = 1.5   # set-up motion = a burst this many times stronger than the strongest normal
                   # motion of the recording (cut by the automatic trim, warned about otherwise)
STILL_RATIO = 0.35 # automatic trim: motion level below this fraction of the normal level = the phone
                   # is held still (movement not started yet / already over)
MIN_TRIM_SEC = 0.5 # automatic trim: always cut at least this much (filter edge artefacts)
MAX_TRIM_SEC = 6.0 # automatic trim: never cut more than this per side (nor into the middle 60 %)
MAX_GAP_SEC = 0.1  # warn if a recording has holes longer than this (they get interpolated)

# windows
WINDOW_SEC = None  # length of each analysis window in seconds;
                   # None = automatic: the repetition period (ACF) of every recording is measured and
                   #   the longest one, rounded up to 0.5 s, is used for all, so every window holds at
                   #   least one full repetition of whichever movement it contains;
                   # "each" = every recording gets its own repetition period, rounded up to 0.5 s
                   #   (worse clustering: different movements are then measured over different
                   #   durations, e.g. ARI 0.78 vs 0.97 on session 3)
WINDOW_FALLBACK = 4.0   # used when no recording repeats clearly
OVERLAP = 0.5      # 50 % overlap between windows (long windows -> overlap keeps enough windows)
WINDOWING = "fixed"     # "fixed" = slide over the whole recording; "segment" = mixed recordings are first
                        # cut at their gesture boundaries, and windows stay inside one segment (see segments)
PERIOD_METHOD = "acf"   # windowing "segment": how the period of a segment is measured (see period):
                        # "acf" = repetition(), "suss" / "fft" = claspy's estimators
CLASP_SIGNAL = "gyr_mag"  # windowing "segment": what ClaSP looks at: "gyr_mag" = |w| (one signal, no direction),
                          # "axes" = the six sensor axes together (keeps the direction of the movement)

OUT_DIR = "results/plots"
# ---------------------------------------------------------------------------

BASE_DIR = Path(__file__).resolve().parent
AXES = ["ax", "ay", "az", "gx", "gy", "gz"]
CHANNELS = AXES + ["acc_mag", "gyr_mag"]
META = ["movement", "recording", "session", "t_start", "window_sec"]   # non-feature columns of features.csv
# ... plus the columns only windowing "segment" adds (kept apart: the week-4 report drops META without errors="ignore")
NON_FEATURES = META + ["segment", "idle"]
CLASP_SIGNALS = {"gyr_mag": ["gyr_mag"], "axes": AXES}
UNKNOWN = "unlabeled"                          # 'movement' value of the UNLABELED files
COLORS = {"horizontal": "#1f77b4", "vertical": "#d62728", "circle": "#2ca02c"}


def movement_colors(labels):
    """Fixed colours for the known movements, automatic ones for new movements."""
    spare = itertools.cycle(c for c in map(mpl.colors.to_hex, plt.get_cmap("tab10").colors)
                            if c not in COLORS.values())
    return {m: COLORS.get(m) or next(spare) for m in sorted(labels)}


@dataclass(frozen=True)
class Settings:
    """All the knobs of the pipeline in one place. The defaults are the CONFIG
    values above; override any of them per run, e.g. Settings(window_sec=1.0)."""
    window_sec: float | str | None = WINDOW_SEC   # None = automatic, "each" (see window_lengths)
    overlap: float = OVERLAP
    denoise: bool = DENOISE
    trim_sec: float | tuple[float, float] | None = TRIM_SEC   # (start, end); None = automatic (see find_movement)
    med_kernel: int = MED_KERNEL
    cutoff_hz: float = CUTOFF_HZ
    filt_order: int = FILT_ORDER
    fs: float | None = FS
    windowing: str = WINDOWING              # "fixed" or "segment" (see segments)
    period_method: str = PERIOD_METHOD      # "acf", "suss" or "fft" (see period); only used with "segment"
    clasp_signal: str = CLASP_SIGNAL        # "gyr_mag" or "axes" (see segments); only used with "segment"

    def describe(self):
        return ", ".join(f"{f.name}={getattr(self, f.name)}" for f in fields(self))


# ------------------------------------------------------------- CLEANING -----
def load(path):
    """1. CSV -> sensor table indexed by elapsed time, following the EDA notes:
    time column -> index -> sort -> drop duplicated timestamps."""
    df = pd.read_csv(path, comment=COMMENT_CHAR)
    df = df.rename(columns={v: k for k, v in COLUMNS.items()})
    missing = [a for a in ["time"] + AXES if a not in df.columns]
    if missing:
        raise ValueError(f"{path}: missing columns {missing}. Found {list(df.columns)}")

    # ISO strings (2026-09-20T22:12:33.129Z) or numbers in milliseconds
    unit = "ms" if pd.api.types.is_numeric_dtype(df["time"]) else None
    t = pd.to_datetime(df["time"], unit=unit, errors="coerce")
    df.index = t - t.min()                  # elapsed time (Timedelta index)
    df = df[AXES].apply(pd.to_numeric, errors="coerce")
    df = df[df.index.notna()].sort_index()
    return df[~df.index.duplicated()]


def sampling_rate(df):
    return 1 / df.index.to_series().diff().median().total_seconds()


def resample(df, fs):
    """2. Put the samples on a regular grid (the phone timestamps jitter between ~2
    and ~30 ms; filters and FFT features assume constant spacing).
    Same idea as asfreq('h') + interpolate in the notes, at 1/fs instead of 1 hour."""
    return df.resample(pd.Timedelta(seconds=1 / fs)).mean().interpolate("time").dropna()


def denoise(df, fs, cutoff=CUTOFF_HZ, order=FILT_ORDER, med_kernel=MED_KERNEL):
    """3. Median filter (spikes) then zero-phase low-pass, on the WHOLE recording."""
    if cutoff >= fs / 2:
        raise ValueError(f"cutoff={cutoff} Hz must be below Nyquist ({fs / 2:.1f} Hz)")
    if med_kernel > 1 and med_kernel % 2 == 0:
        med_kernel += 1     # medfilt needs an odd kernel
    b, a = butter(order, cutoff / (fs / 2), btype="low")
    df = df.copy()
    for c in AXES:
        x = df[c].to_numpy(float)
        if med_kernel > 1:
            x = medfilt(x, kernel_size=med_kernel)
        df[c] = filtfilt(b, a, x)           # filtfilt = forward + backward, no time shift
    return df


def motion_level(df, fs):
    """How much the phone moves at each sample, relative to the normal level of this recording: std of
    each axis over 0.5 s, summed per sensor, divided by its median in the middle 60 %, then averaged over
    accelerometer and gyroscope. Below STILL_RATIO = the phone is held still."""
    t = (df.index - df.index[0]).total_seconds().to_numpy()
    mid = (t > 0.2 * t[-1]) & (t < 0.8 * t[-1])
    half = int(0.5 * fs)
    level = []
    for axes in (AXES[:3], AXES[3:]):
        lv = sum(df[c].rolling(half, center=True, min_periods=1).std() for c in axes).to_numpy()
        level.append(lv / np.median(lv[mid]))
    return np.mean(level, axis=0)


def find_movement(df, fs):
    """4. Automatic trim: how many seconds to cut at the start and at the end so that only the
    real movement is left. From each end, at most MAX_TRIM_SEC inwards, it looks for
      - set-up motion: a burst EDGE_RATIO x stronger than the strongest normal motion (99th
        percentile of the middle 60 %), measured like check_edges (std of |w| over 0.5 s);
      - still phone: motion level (std of each axis over 0.5 s, accelerometer and gyroscope
        each relative to their middle 60 %) below STILL_RATIO of the normal level,
    and cuts right after the last one it finds (at least MIN_TRIM_SEC).
    Returns (start cut, end cut) in seconds."""
    t = (df.index - df.index[0]).total_seconds().to_numpy()
    mid = (t > 0.2 * t[-1]) & (t < 0.8 * t[-1])
    half = int(0.5 * fs)
    gyr_mag = np.sqrt(df.gx**2 + df.gy**2 + df.gz**2)
    burst = gyr_mag.rolling(half, center=True, min_periods=1).std().to_numpy()
    burst = burst / np.percentile(burst[mid], 99)
    odd = (burst > EDGE_RATIO) | (motion_level(df, fs) < STILL_RATIO)
    zone = min(MAX_TRIM_SEC, 0.2 * t[-1])
    cuts = []
    for since_edge, flags in [(t, odd), (t[-1] - t, odd)]:
        hits = since_edge[flags & (since_edge < zone)]
        # +0.25 s: the 0.5 s rolling window centred on the last hit still reaches that far
        cuts.append(max(hits.max() + 0.25 if len(hits) else 0.0, MIN_TRIM_SEC))
    return tuple(cuts)


def trim_cuts(trim_sec):
    """Seconds cut at (start, end): one number = the same at both ends, a pair = (start, end)."""
    return tuple(trim_sec) if isinstance(trim_sec, (tuple, list)) else (trim_sec, trim_sec)


def trim(df, trim_sec=TRIM_SEC, fs=None):
    start, end = find_movement(df, fs) if trim_sec is None else trim_cuts(trim_sec)
    df = df.loc[df.index[0] + pd.Timedelta(seconds=start): df.index[-1] - pd.Timedelta(seconds=end)]
    if df.empty:
        raise ValueError(f"Recording too short to trim {start:.1f}s / {end:.1f}s from the ends")
    return df


def add_magnitudes(df):
    """5. Magnitude signals are orientation independent -> very useful."""
    df = df.copy()
    df["acc_mag"] = np.sqrt(df.ax**2 + df.ay**2 + df.az**2)
    df["gyr_mag"] = np.sqrt(df.gx**2 + df.gy**2 + df.gz**2)
    return df


# ------------------------------------------------------------------ EDA -----
def repetition(df, fs, max_sec=8.0, min_sec=0.5, min_acf=0.3, with_strength=False):
    """Duration of one repetition, from the autocorrelation (ACF, see the EDA notes):
    the ACF peaks again after one full cycle. All six axes are checked and the one
    with the clearest repetition (highest ACF peak) is kept.
    Peaks before min_sec are ignored (a hand cannot repeat a gesture that fast; short
    lags only show noise), and peaks below min_acf do not count (e.g. holding still).
    Returns (seconds, axis); seconds is NaN when no axis repeats clearly.
    with_strength=True also returns the ACF peak (0..1): below ~0.4 the repetitions are
    irregular and the duration is only a rough estimate.
    A window shorter than this only sees part of the movement."""
    nlags = min(int(max_sec * fs), len(df) - 1)
    best = (np.nan, AXES[0], 0.0)
    for c in AXES:
        r = acf(df[c], nlags=nlags)
        peaks, _ = find_peaks(r, height=min_acf, distance=int(0.3 * fs))
        peaks = peaks[peaks >= min_sec * fs]
        if len(peaks) and r[peaks].max() > best[2]:
            k = peaks[np.argmax(r[peaks])]
            best = (k / fs, c, r[k])
    return best if with_strength else best[:2]


def period(df, fs, method=PERIOD_METHOD):
    """Duration of one repetition in seconds; NaN when there is none.
    "acf": repetition() above (checks all six axes). "suss", "fft": claspy's estimators, which return
    samples, so divided by fs. They take one signal, so they run on gyr_mag (the same however the phone
    is held). When suss finds no answer (its search can run past the end of a short signal) -> NaN."""
    if method == "acf":
        return repetition(df, fs)[0]
    from claspy.window_size import dominant_fourier_frequency, suss    # only needed here (see requirements.txt)
    estimate = {"suss": suss, "fft": dominant_fourier_frequency}[method]
    try:
        return estimate(df.gyr_mag.to_numpy(float)) / fs
    except (ValueError, OverflowError):
        return np.nan


@lru_cache(maxsize=None)
def _change_points(signal, dims, method):
    """ClaSP change points (sample positions) of a signal given as bytes, with `dims` columns. Cached because
    ClaSP is slow and both window_lengths and build_features need them; bytes because an array cannot be a
    cache key."""
    from claspy.segmentation import BinaryClaSPSegmentation            # only needed here (see requirements.txt)
    x = np.frombuffer(signal).reshape(-1, dims).copy()
    return tuple(int(c) for c in BinaryClaSPSegmentation(window_size=method).fit_predict(x))


def segments(df, fs, method=PERIOD_METHOD, signal=CLASP_SIGNAL):
    """Cut one recording at its gesture boundaries with ClaSP, without labels -> [(start_s, end_s), ...] in
    seconds since the start of the raw file, like t_start and the labels. signal = what ClaSP looks at
    (CLASP_SIGNALS). ClaSP uses half of the period from `method` as its window (with several signals: the
    smallest over them), and its shortest segment is 5 x that window, so short idle parts do not get a
    segment of their own (that is what mark_idle is for)."""
    t = df.index.total_seconds().to_numpy()
    x = df[CLASP_SIGNALS[signal]].to_numpy(float)
    cuts = _change_points(x.tobytes(), x.shape[1], method)
    edges = [t[0], *t[list(cuts)], t[-1] + 1 / fs]
    return list(zip(edges[:-1], edges[1:]))


def segment_window(df, fs, method=PERIOD_METHOD, signal=CLASP_SIGNAL):
    """Window length of one mixed recording: the longest period over its segments, rounded up to 0.5 s
    (the same rule as auto_window). One length for the whole recording: --window each showed that
    different lengths hurt. Segments with no clear repetition are ignored; none at all -> WINDOW_FALLBACK."""
    t = df.index.total_seconds().to_numpy()
    reps = [period(df[(t >= a) & (t < b)], fs, method) for a, b in segments(df, fs, method, signal)]
    reps = [r for r in reps if not np.isnan(r)]
    return float(np.ceil(max(reps) * 2) / 2) if reps else WINDOW_FALLBACK


def auto_window(data, fs):
    """2.3 Window length from the repetition period: the longest repetition of all
    recordings, rounded up to 0.5 s, so every window holds one full repetition of any movement
    (the movement of a window is unknown when clustering, so one length must fit all)."""
    reps = [r for r in (repetition(df, fs)[0] for df in data.values()) if not np.isnan(r)]
    return float(np.ceil(max(reps) * 2) / 2) if reps else WINDOW_FALLBACK


def window_lengths(data, fs, window_sec=WINDOW_SEC, windowing=WINDOWING, method=PERIOD_METHOD, signal=CLASP_SIGNAL):
    """2.3 Window length of every recording -> {recording: seconds}.
    window_sec = a number: that length for all; None (automatic): auto_window for all;
    "each": each recording's own repetition period, rounded up to 0.5 s, so every window holds
    at least one full repetition of its movement. Uses no labels (the period comes from the
    signal). Mixed recordings hold several movements, so they get auto_window; so does a
    recording that does not repeat clearly.
    windowing "segment" (with None or "each"): a mixed recording gets segment_window instead."""
    if window_sec not in (None, "each"):
        return {name: float(window_sec) for name in data}
    longest = auto_window(data, fs)
    if window_sec is None and windowing == "fixed":
        return {name: longest for name in data}
    out = {}
    for name, df in data.items():
        mixed = recordings()[name][0] == UNKNOWN
        if mixed and windowing == "segment":
            out[name] = segment_window(df, fs, method, signal)
        elif window_sec is None:
            out[name] = longest
        else:
            rep = repetition(df, fs)[0]
            out[name] = longest if mixed or np.isnan(rep) else float(np.ceil(rep * 2) / 2)
    return out


def check_edges(data, fs, ratio=EDGE_RATIO, edge_sec=1.5):
    """2.2 Is the trimming enough? Compares the motion in the first / last edge_sec seconds
    left after trimming with the strongest normal motion of the recording (99th percentile of
    the middle 60 %). A much stronger burst at an edge = set-up motion that was not cut.
    Returns {recording: (start ratio, end ratio)}."""
    out = {}
    for name, df in data.items():
        lvl = df.gyr_mag.rolling(int(0.5 * fs), center=True, min_periods=1).std().to_numpy()
        t = (df.index - df.index[0]).total_seconds().to_numpy()
        ref = np.percentile(lvl[(t > 0.2 * t[-1]) & (t < 0.8 * t[-1])], 99)
        out[name] = (lvl[t < edge_sec].max() / ref, lvl[t > t[-1] - edge_sec].max() / ref)
        for side, r in zip(["start", "end"], out[name]):
            if r > ratio:
                print(f"  ! {name}: {r:.1f}x stronger motion at the {side} than in the middle "
                      f"-> set-up motion left after trimming, try --trim auto or a longer --trim")
    return out


# ------------------------------------------------------------- FEATURES -----
def window_features(w, fs):
    """7. Compute features for one window (DataFrame slice)."""
    f = {}
    for c in CHANNELS:
        x = w[c].to_numpy()
        xd = x - x.mean()
        f[f"{c}_mean"] = x.mean()
        f[f"{c}_std"] = x.std()             # (energy = std**2, so it is not kept separately)
        f[f"{c}_rms"] = np.sqrt(np.mean(x**2))
        f[f"{c}_range"] = x.max() - x.min()
        f[f"{c}_skew"] = stats.skew(x)
        f[f"{c}_kurt"] = stats.kurtosis(x)
        f[f"{c}_zcr"] = np.mean(np.abs(np.diff(np.sign(xd))) > 0)   # zero-crossing rate

        # frequency domain
        freqs, psd = welch(xd, fs=fs, nperseg=len(xd))
        f[f"{c}_dom_freq"] = freqs[np.argmax(psd[1:]) + 1]
        p = psd / (psd.sum() + 1e-12)
        # divided by its maximum (log2 of the number of frequency bins): 0..1 for any window length
        f[f"{c}_spec_entropy"] = -np.sum(p * np.log2(p + 1e-12)) / np.log2(len(p))

    # cross-axis correlations: key for telling circle (axes out of phase) apart
    # (a flat axis has no defined correlation -> 0 instead of NaN)
    for a, b in [("ax", "ay"), ("ax", "az"), ("ay", "az"), ("gx", "gy"), ("gx", "gz"), ("gy", "gz")]:
        f[f"corr_{a}_{b}"] = np.nan_to_num(w[a].corr(w[b]))

    # signal magnitude area (accelerometer: mean removed to drop gravity / sensor bias)
    acc = w[["ax", "ay", "az"]]
    f["acc_sma"] = (acc - acc.mean()).abs().sum(axis=1).mean()
    f["gyr_sma"] = w[["gx", "gy", "gz"]].abs().sum(axis=1).mean()
    return f


def extract(df, fs, label, window_sec=WINDOW_SEC, overlap=OVERLAP, segments=None):
    """6. Slide a window over the recording, one feature row per window.
    segments = [(start_s, end_s), ...]: slide inside each one separately, so no window crosses a boundary,
    and add the column 'segment' (its number, from 1). A segment shorter than the window gives no window."""
    n = int(round(window_sec * fs))
    if n < 8:
        raise ValueError(f"window_sec={window_sec} gives only {n} samples; use a longer window")
    if not 0 <= overlap < 1:
        raise ValueError(f"overlap={overlap} must be in [0, 1)")
    step = max(1, int(round(n * (1 - overlap))))
    t = df.index.total_seconds().to_numpy()
    spans = [(0, len(df), {})] if segments is None else [
        (np.searchsorted(t, a), np.searchsorted(t, b), {"segment": i + 1}) for i, (a, b) in enumerate(segments)]
    # t_start = when the window starts, in seconds since the start of the recording
    rows = [dict(window_features(df.iloc[start:start + n], fs), t_start=df.index[start].total_seconds(), **extra)
            for first, last, extra in spans for start in range(first, last - n + 1, step)]
    return pd.DataFrame(rows).assign(movement=label) if rows else pd.DataFrame()


def mark_idle(part, df, fs):
    """Add the column 'idle' to the windows of one recording (they need t_start and window_sec): True when
    the phone is still during most of the window (median motion_level below STILL_RATIO). Only low motion
    counts: "no clear repetition" is not idle, because the letters A and F of s4_medley_r1 have none."""
    level = motion_level(df, fs)
    first = np.searchsorted(df.index.total_seconds().to_numpy(), part.t_start.to_numpy())
    n = int(round(part.window_sec.iloc[0] * fs))
    return part.assign(idle=[bool(np.median(level[i:i + n]) < STILL_RATIO) for i in first])


# -------------------------------------------------------------- PIPELINE ----
@lru_cache(maxsize=None)
def recordings():
    """FILES + UNLABELED -> {recording name: (movement, path)}.
    The name is the file name without .csv; unlabeled files get movement = UNKNOWN."""
    recs = {}
    for label, patterns in {**FILES, UNKNOWN: UNLABELED}.items():
        for pattern in [patterns] if isinstance(patterns, str) else patterns:
            full = str(BASE_DIR / pattern)
            paths = sorted(glob.glob(full)) if glob.has_magic(pattern) else [full]
            paths = [p for p in paths if os.path.isfile(p)]
            if not paths:
                raise FileNotFoundError(f"FILES['{label}']: no file found for {pattern!r}")
            for path in paths:
                name = Path(path).stem
                if name in recs:
                    raise ValueError(f"Two recordings are called {name!r}; rename one of the files")
                recs[name] = (label, path)
    return recs


@lru_cache(maxsize=None)
def load_all(fs=None):
    """Load + resample every file once (cached: experiments reuse it).
    Returns ({recording: DataFrame}, fs, quality report)."""
    raw = {name: load(path) for name, (_, path) in recordings().items()}
    report = pd.DataFrame({
        name: {"movement": recordings()[name][0],
               "samples": len(df),
               "seconds": df.index[-1].total_seconds(),
               "rate_hz": sampling_rate(df),
               "gaps": int((df.index.to_series().diff().dt.total_seconds() > MAX_GAP_SEC).sum()),
               "bad_values": int(df.isna().any(axis=1).sum())}
        for name, df in raw.items()}).T.infer_objects()
    fs = fs or round(float(report.rate_hz.median()))
    return {name: resample(df, fs) for name, df in raw.items()}, fs, report


def check_quality(report, fs):
    """Print warnings for recordings that may need a look."""
    for name, r in report.iterrows():
        if abs(r.rate_hz - fs) > 0.1 * fs:
            print(f"  ! {name}: recorded at {r.rate_hz:.0f} Hz, resampled to {fs} Hz")
        if r.gaps:
            print(f"  ! {name}: {r.gaps} hole(s) longer than {MAX_GAP_SEC}s were filled by interpolation")
        if r.bad_values:
            print(f"  ! {name}: {r.bad_values} row(s) with missing / non-numeric values were interpolated")
    counts = report.movement[report.movement != UNKNOWN].value_counts()
    if len(counts) == 1:
        print("  ! only one movement: clustering and feature ranking need at least two")


def clean_all(s: Settings = Settings()):
    """Steps 1-5 for every file -> ({recording: cleaned DataFrame}, fs)."""
    # the window settings do not affect cleaning: drop them so the cache is shared
    return _clean_all(replace(s, window_sec=0, overlap=0, windowing=WINDOWING, period_method=PERIOD_METHOD,
                              clasp_signal=CLASP_SIGNAL))


@lru_cache(maxsize=None)
def _clean_all(s: Settings):
    raw, fs, _ = load_all(s.fs)
    data = {}
    for name, df in raw.items():
        min_cut = 2 * MIN_TRIM_SEC if s.trim_sec is None else sum(trim_cuts(s.trim_sec))
        if len(df) <= 3 * (s.filt_order + 1) + min_cut * fs:   # too short to filter + trim
            print(f"  ! {name}: only {len(df) / fs:.1f}s long -> skipped")
            continue
        if s.denoise:
            df = denoise(df, fs, s.cutoff_hz, s.filt_order, s.med_kernel)
        data[name] = add_magnitudes(trim(df, s.trim_sec, fs))
    return data, fs


def session_of(name):
    """Recording session = the folder the file is in, e.g. data/session2/x.csv -> 'session2'."""
    return Path(recordings()[name][1]).parent.name


def build_features(s: Settings = Settings(), verbose=False, labeled=True):
    """Settings -> one row of features per window, plus the 'movement' label, the
    'recording' (file) it came from, its 'session' (folder) and its start time 't_start'.
    labeled=True: the FILES recordings; labeled=False: the UNLABELED ones.
    Each file is windowed separately. windowing "segment": mixed recordings are windowed inside their
    segments (column 'segment'), and all windows are marked (column 'idle')."""
    data, fs = clean_all(s)
    windows = window_lengths(data, fs, s.window_sec, s.windowing, s.period_method, s.clasp_signal)
    parts = []
    for name, df in data.items():
        mixed = recordings()[name][0] == UNKNOWN
        if mixed == labeled:
            continue
        segs = segments(df, fs, s.period_method, s.clasp_signal) if mixed and s.windowing == "segment" else None
        part = extract(df, fs, recordings()[name][0], windows[name], s.overlap, segs)
        if verbose and segs:
            short = [i + 1 for i, (a, b) in enumerate(segs) if b - a < windows[name]]
            print(f"  {name}: {len(segs)} segment(s), window {windows[name]:g} s"
                  + (f"; ! segment(s) {short} shorter than the window -> no windows there" if short else ""))
        if part.empty:
            if verbose:
                print(f"  ! {name}: shorter than one {windows[name]}s window after trimming -> skipped")
            continue
        part = part.assign(recording=name, session=session_of(name), window_sec=windows[name])
        parts.append(mark_idle(part, df, fs) if s.windowing == "segment" else part)
    if not parts:
        if not labeled or not FILES:        # nothing of that kind listed
            return pd.DataFrame()
        raise ValueError(f"No recording is long enough for window_sec={s.window_sec}")
    return pd.concat(parts, ignore_index=True)


def examples(data):
    """First recording of each movement, used for the signal plots."""
    first = {}
    for name, df in data.items():
        if recordings()[name][0] != UNKNOWN:
            first.setdefault(recordings()[name][0], (name, df))
    return first


def rank_features(feat):
    """ANOVA F-score: how well each feature separates the movements."""
    if feat.movement.nunique() < 2:
        return pd.DataFrame(columns=["feature", "F", "p"])
    num = feat.drop(columns=NON_FEATURES, errors="ignore")
    num = num.loc[:, num.std() > 0]     # constant features give F = NaN
    groups = [num[feat.movement == m] for m in feat.movement.unique()]
    F, p = stats.f_oneway(*groups)
    return pd.DataFrame({"feature": num.columns, "F": F, "p": p}).sort_values("F", ascending=False)


# ------------------------------------------------------------ PLOTTING ------
def save(fig, fname):
    fig.tight_layout(); fig.savefig(f"{OUT_DIR}/{fname}", dpi=130); plt.close(fig)


def plot_raw(ex):
    fig, axs = plt.subplots(len(ex), 2, figsize=(14, 3.2 * len(ex)), squeeze=False)
    for i, (label, (name, df)) in enumerate(ex.items()):
        seg = df[df.index < df.index[0] + pd.Timedelta(seconds=10)]   # first 10 seconds
        t = (seg.index - seg.index[0]).total_seconds()
        for c in ["ax", "ay", "az"]:
            axs[i, 0].plot(t, seg[c], label=c)
        for c in ["gx", "gy", "gz"]:
            axs[i, 1].plot(t, seg[c], label=c)
        axs[i, 0].set_title(f"{label} ({name}) – accelerometer")
        axs[i, 1].set_title(f"{label} ({name}) – gyroscope")
        for a in axs[i]:
            a.legend(loc="upper right", fontsize=8); a.set_xlabel("time (s)")
    save(fig, "1_raw_signals.png")


def plot_cleaning(ex, seconds=10.0):
    """Before vs after cleaning, first seconds of each movement.
    Light thin line = signal as recorded; solid line = after resample + filters + trim
    (it starts later because the start is trimmed)."""
    fig, axs = plt.subplots(len(ex), 2, figsize=(15, 3.4 * len(ex)), sharex=True, squeeze=False)
    for i, (label, (name, df)) in enumerate(ex.items()):
        raw = load(recordings()[name][1])
        raw = raw[raw.index < pd.Timedelta(seconds=seconds)]
        clean = df[df.index < pd.Timedelta(seconds=seconds)]
        for ax, cols, title, unit in [(axs[i, 0], ["ax", "ay", "az"], "accelerometer", "m/s²"),
                                      (axs[i, 1], ["gx", "gy", "gz"], "gyroscope", "rad/s")]:
            for c, color in zip(cols, ["tab:blue", "tab:orange", "tab:green"]):
                ax.plot(raw.index.total_seconds(), raw[c], color=color, lw=0.6, alpha=0.35)
                ax.plot(clean.index.total_seconds(), clean[c], color=color, lw=1.3, label=c)
            ax.set_title(f"{label} ({name}) – {title}"); ax.set_ylabel(unit)
            ax.legend(loc="upper right", fontsize=8); ax.grid(alpha=0.3)
    for ax in axs[-1]:
        ax.set_xlabel("time since start of recording (s)")
    fig.suptitle("Before (light) vs after (solid) cleaning", fontsize=14)
    save(fig, "0_before_after_cleaning.png")


def plot_unlabeled(data):
    """Whole mixed (unlabeled) recordings after cleaning, to see the movements before clustering."""
    recs = [name for name in data if recordings()[name][0] == UNKNOWN]
    if not recs:
        return
    fig, axs = plt.subplots(2 * len(recs), 1, figsize=(14, 3 * 2 * len(recs)), squeeze=False)
    for i, name in enumerate(recs):
        df = data[name]
        t = df.index.total_seconds()
        for ax, cols, title, unit in [(axs[2 * i, 0], ["ax", "ay", "az"], "accelerometer", "m/s²"),
                                      (axs[2 * i + 1, 0], ["gx", "gy", "gz"], "gyroscope", "rad/s")]:
            for c in cols:
                ax.plot(t, df[c], lw=0.8, label=c)
            ax.set_title(f"{name} (mixed recording) – {title}"); ax.set_ylabel(unit)
            ax.set_xlabel("time since start of recording (s)")
            ax.legend(loc="upper right", ncol=3, fontsize=8); ax.grid(alpha=0.3)
    save(fig, "7_unlabeled_signals.png")


def plot_box(feat, features, fname, title):
    ncol = 4
    nrow = int(np.ceil(len(features) / ncol))
    fig, axs = plt.subplots(nrow, ncol, figsize=(4.2 * ncol, 3.2 * nrow))
    for ax, f in zip(axs.flat, features):
        sns.boxplot(data=feat, x="movement", y=f, hue="movement",
                    palette=movement_colors(feat.movement.unique()), ax=ax, legend=False)
        ax.set_title(f, fontsize=10); ax.set_xlabel(""); ax.set_ylabel("")
    for ax in list(axs.flat)[len(features):]:
        ax.axis("off")
    fig.suptitle(title, fontsize=14)
    save(fig, fname)


def plot_acf_all(ex, fs, report, max_sec=8.0):
    """ACF of the axis that repeats most clearly (notes: plot_acf). Peaks = repetitions."""
    colors = movement_colors(ex)
    fig, axs = plt.subplots(len(ex), 1, figsize=(11, 2.8 * len(ex)), squeeze=False)
    for ax, (label, (name, df)) in zip(axs[:, 0], ex.items()):
        lags = min(int(max_sec * fs), len(df) - 1)
        period, c = report.rep_sec[name], report.rep_axis[name]
        plot_acf(df[c], lags=lags, ax=ax, marker=None, vlines_kwargs={"colors": colors[label]})
        if pd.notna(period):
            ax.axvline(period * fs, color="k", ls="--", label=f"one repetition = {period:.1f} s")
            ax.legend(loc="upper right")
        secs = np.arange(0, lags / fs + 1)
        ax.set_xticks(secs * fs, [f"{x:g}" for x in secs])
        ax.set_title(f"{label} ({name}) – autocorrelation of {c}"); ax.set_xlabel("lag (s)")
    save(fig, "4_autocorrelation.png")


def plot_pca(feat):
    X = StandardScaler().fit_transform(feat.drop(columns=NON_FEATURES, errors="ignore").fillna(0))
    pca = PCA(n_components=2).fit(X)
    Z = pca.transform(X)
    colors = movement_colors(feat.movement.unique())
    fig, ax = plt.subplots(figsize=(7, 6))
    for m in feat.movement.unique():
        k = feat.movement == m
        ax.scatter(Z[k, 0], Z[k, 1], label=m, c=colors[m], alpha=0.7, edgecolor="k")
    ev = pca.explained_variance_ratio_ * 100
    ax.set_xlabel(f"PC1 ({ev[0]:.0f}%)"); ax.set_ylabel(f"PC2 ({ev[1]:.0f}%)")
    ax.set_title("All features projected to 2D (PCA)"); ax.legend()
    save(fig, "6_pca.png")


# ---------------------------------------------------------------- MAIN ------
def parse_args():
    d = Settings()
    p = argparse.ArgumentParser(description="Clean the recordings and extract window features.")
    p.add_argument("--window", type=lambda v: None if v == "auto" else v if v == "each" else float(v),
                   default=d.window_sec,
                   help='window length in seconds; "auto" (the default) = the longest repetition of all '
                        'recordings, for every recording; "each" = the repetition period of each recording')
    p.add_argument("--overlap", type=float, default=d.overlap, help="overlap between windows, 0-0.95")
    p.add_argument("--cutoff", type=float, default=d.cutoff_hz, help="low-pass cutoff in Hz")
    p.add_argument("--order", type=int, default=d.filt_order, help="Butterworth filter order")
    p.add_argument("--median", type=int, default=d.med_kernel, help="median filter size (1 = off)")
    p.add_argument("--trim", nargs="+", type=lambda v: None if v == "auto" else float(v), default=d.trim_sec,
                   help='seconds cut at start and end (default 3); two numbers = start and end apart, e.g. '
                        '--trim 3.5 2; or "auto" (= where the movement starts / ends; for recordings with '
                        'the phone held still at both ends)')
    p.add_argument("--windowing", default=d.windowing, choices=["fixed", "segment"],
                   help='"fixed" (the default) = slide over the whole recording; "segment" = mixed recordings '
                        'are first cut at their gesture boundaries (ClaSP, needs claspy) and windows stay '
                        'inside one segment; with --window auto the length comes from the segments')
    p.add_argument("--period", default=d.period_method, choices=["acf", "suss", "fft"],
                   help='with --windowing segment: how the period of a segment is measured and the ClaSP window '
                        'chosen (default acf)')
    p.add_argument("--clasp-signal", default=d.clasp_signal, choices=list(CLASP_SIGNALS),
                   help='with --windowing segment: what ClaSP looks at: "gyr_mag" (the default) = |w|, one signal '
                        'without direction; "axes" = the six sensor axes together')
    p.add_argument("--no-denoise", action="store_true", help="skip median + low-pass filtering")
    p.add_argument("--fs", type=float, default=d.fs, help="force the sampling rate (Hz)")
    p.add_argument("--out", default="results/features.csv", help="where to save the features")
    p.add_argument("--no-plots", action="store_true", help="only save the features")
    a = p.parse_args()
    trim_sec = a.trim
    if isinstance(trim_sec, list):              # given on the command line
        if len(trim_sec) > 2 or (len(trim_sec) == 2 and None in trim_sec):
            p.error('--trim takes "auto", one number, or two numbers (start, end)')
        trim_sec = trim_sec[0] if len(trim_sec) == 1 else tuple(trim_sec)
    s = Settings(window_sec=a.window, overlap=a.overlap, denoise=not a.no_denoise,
                 trim_sec=trim_sec, med_kernel=a.median, cutoff_hz=a.cutoff,
                 filt_order=a.order, fs=a.fs, windowing=a.windowing, period_method=a.period,
                 clasp_signal=a.clasp_signal)
    return s, a


def main():
    s, args = parse_args()
    os.makedirs(OUT_DIR, exist_ok=True)

    _, fs, report = load_all(s.fs)
    data, _ = clean_all(s)
    reps = {name: repetition(df, fs, with_strength=True) for name, df in data.items()}
    report["rep_sec"] = pd.Series({name: r[0] for name, r in reps.items()})
    report["rep_axis"] = pd.Series({name: r[1] for name, r in reps.items()})
    report["rep_acf"] = pd.Series({name: r[2] for name, r in reps.items()})
    # seconds trimmed at each end (the index still counts from the start of the recording)
    report["cut_start"] = pd.Series({name: df.index[0].total_seconds() for name, df in data.items()})
    report["cut_end"] = report.seconds - pd.Series({name: df.index[-1].total_seconds()
                                                    for name, df in data.items()})
    report["window_sec"] = pd.Series(window_lengths(data, fs, s.window_sec, s.windowing, s.period_method, s.clasp_signal))
    print(f"Recordings (all resampled to {fs} Hz; rep_sec = duration of one repetition, "
          f"measured on rep_axis; rep_acf = how regular the repetitions are, 0..1; "
          f"cut_start / cut_end = seconds trimmed at each end; window_sec = window length used):")
    print(report.to_string(float_format=lambda x: f"{x:.2f}"))
    check_quality(report, fs)
    for name, r in report.iterrows():
        if pd.isna(r.rep_sec):
            print(f"  ! {name}: no clear repetition (no ACF peak above 0.3 between 0.5 and 8 s), "
                  f"so this recording cannot set the window length")
        elif r.rep_acf < 0.4:
            print(f"  ! {name}: irregular repetitions (ACF peak {r.rep_acf:.2f}), rep_sec is only a rough estimate")
    check_edges(data, fs)
    if s.windowing == "segment":
        print(f"\nMixed recordings: windows inside ClaSP segments (ClaSP on {s.clasp_signal}), period method "
              f"{s.period_method} (window_sec above = one length per recording)")
    elif s.window_sec is None and report.rep_sec.isna().all():
        print(f"\nNo recording repeats clearly -> fallback window (WINDOW_FALLBACK): "
              f"{WINDOW_FALLBACK:g} s for every recording")
    elif s.window_sec is None:
        print(f"\nWindow chosen automatically = longest repetition, rounded up: "
              f"{report.window_sec.max():g} s for every recording")
    elif s.window_sec == "each":
        print("\nWindow of each recording = its own repetition period, rounded up to 0.5 s "
              "(see window_sec above)")
    print(f"\nSettings: {s.describe()}")
    for name, r in report.iterrows():
        if pd.notna(r.rep_sec) and pd.notna(r.window_sec) and r.window_sec < r.rep_sec:
            print(f"  ! {name}: window {r.window_sec:g} s is shorter than one repetition "
                  f"({r.rep_sec:.2f} s): try --window auto or --window {np.ceil(r.rep_sec * 2) / 2:g}")

    # labelled recordings (FILES) -> features.csv
    feat = build_features(s, verbose=True)
    if len(feat):
        feat.to_csv(args.out, index=False)
        print(f"\n{len(feat)} windows x {feat.drop(columns=NON_FEATURES, errors='ignore').shape[1]} features (saved to {args.out}):\n",
              feat.movement.value_counts().to_string())
        rank = rank_features(feat)
        rank.to_csv("results/feature_ranking.csv", index=False)
        if len(rank):
            print("\nTop 10 discriminative features:\n", rank.head(10).to_string(index=False))
    else:
        print("\nNo labelled recordings in FILES: only the mixed recordings are used")
        for old in [args.out, "results/feature_ranking.csv"]:   # don't leave old results that
            if os.path.exists(old):                     # clustering.py would still use
                os.remove(old)

    # mixed recordings (UNLABELED) -> unlabeled_features.csv
    unlabeled = build_features(s, verbose=True, labeled=False)
    if len(unlabeled):
        unlabeled.to_csv(UNLABELED_CSV, index=False)
        print(f"\n{len(unlabeled)} windows from mixed recordings saved to {UNLABELED_CSV} "
              f"-> run clustering.py to split them into groups")
    elif os.path.exists(UNLABELED_CSV):
        os.remove(UNLABELED_CSV)

    if args.no_plots:
        return
    plot_unlabeled(data)
    ex = examples(data)
    if not len(feat):
        print(f"\nPlots saved in ./{OUT_DIR}/")
        return
    plot_cleaning(ex)
    plot_raw(ex)
    plot_box(feat, [f"{c}_std" for c in CHANNELS],
             "2_boxplot_std_per_axis.png", "Variability (std) per axis")
    plot_box(feat, ["acc_mag_rms", "gyr_mag_rms", "acc_sma", "gyr_sma",
                    "acc_mag_dom_freq", "gyr_mag_dom_freq",
                    "corr_ax_ay", "corr_ax_az", "corr_ay_az", "corr_gx_gy",
                    "acc_mag_spec_entropy", "gyr_mag_zcr"],
             "3_boxplot_key_features.png", "Key features across movements")
    plot_acf_all(ex, fs, report)
    plot_pca(feat)
    print(f"\nPlots saved in ./{OUT_DIR}/ (signal plots show the first recording of each movement)")


if __name__ == "__main__":
    main()
