"""
Token pipeline (pipeline v2). Plan: claude/claude_code_handoff.md (sections 4-5) and claude/token_pipeline_plan.md.

A cleaned recording (motion_features: resample, denoise, trim, add_magnitudes) becomes a sequence of tokens:
every 0.1 s, a 0.5 s piece of signal is squeezed into 8 numbers by an encoder and gets the ID of the nearest of
24 K-means centres (1..24); pieces where the hand is still get token 0. A 5 s window is then described by how
often each token (and each token pair) occurs in it, and those descriptions are clustered like the 80 features.

Steps (numbers = the plan's steps; step 1 = cleaning, done by motion_features):
  2  session_norm               z-score the 8 channels with the mean / std of their session
  3  active_mask, moving_pieces which samples / pieces move (activity gate)
  4  pieces                     0.5 s pieces every 0.1 s: 8 channels x 50 samples
  5  fit_encoder, encode        piece -> 8 numbers (PCA; the autoencoder needs PyTorch and comes later)
  6  fit_tokens, tokenize       8 numbers -> token ID (K-means, K = 24); still pieces -> 0
  7  window_starts, descriptor  token shares (+ token-pair shares) per 5 s window, square root
     fit_reduce                 PCA of the descriptors to 10 numbers
Nothing in this file looks at labels.
"""

import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA

import motion_features as mf

CHANNELS = mf.CHANNELS          # ax ay az gx gy gz acc_mag gyr_mag


# ------------------------------------------------------------ 2. NORMALISE ----
def session_norm(data, sessions):
    """data = {recording: cleaned DataFrame}, sessions = {recording: session}.
    z-score each of the 8 channels with the mean and std of ALL cleaned recordings of its session, so that a day
    where the phone sat differently or the hand moved harder is brought to the same scale. Same idea as week 6's
    per-session normalisation, but on the signal instead of the features. Uses no labels.
    Returns ({recording: normalised 8-channel DataFrame}, {session: (mean, std)})."""
    stats = {}
    for s in sorted(set(sessions.values())):
        both = pd.concat([data[r][CHANNELS] for r in data if sessions[r] == s])
        stats[s] = (both.mean(), both.std())
    out = {r: (df[CHANNELS] - stats[sessions[r]][0]) / stats[sessions[r]][1] for r, df in data.items()}
    return out, stats


# --------------------------------------------------------------- 3. GATE ----
def motion_ratio(df, fs):
    """How much the hand moves at each sample, relative to the recording's normal level: the rolling std of
    gyr_mag over 0.5 s (the plan's rule), divided by its median in the middle 60 % of the recording.
    1 = as busy as usual for this recording, 0 = no rotation change at all."""
    level = df.gyr_mag.rolling(int(0.5 * fs), center=True, min_periods=1).std().to_numpy()
    t = (df.index - df.index[0]).total_seconds().to_numpy()
    mid = (t > 0.2 * t[-1]) & (t < 0.8 * t[-1])
    return level / np.median(level[mid])


def active_mask(df, fs, still_ratio=mf.STILL_RATIO):
    """True where the hand moves: motion_ratio at or above still_ratio (0.35), the threshold of the stillness
    test in motion_features (find_movement, motion_level). The level is relative to the recording itself, so
    this works for recordings that are mostly movement (medleys, gesture files); a file that is all idle would
    need another reference (decide before Phase B). With a hand-held phone, holding still jitters about as much
    as slow letters vary, so idle is often not caught (Phase A step 3)."""
    return motion_ratio(df, fs) >= still_ratio


def _starts(n_samples, fs, length, step):
    """First sample of every piece: a piece of `length` s every `step` s, all inside the recording."""
    return np.arange(0, n_samples - int(round(length * fs)) + 1, int(round(step * fs)))


def moving_pieces(mask, fs, length=0.5, step=0.1):
    """One True / False per piece (same pieces as pieces()): True = more than half of its samples move.
    Still pieces get token 0 and skip the encoder and the K-means."""
    n = int(round(length * fs))
    return np.array([mask[i:i + n].mean() > 0.5 for i in _starts(len(mask), fs, length, step)])


# ------------------------------------------------------------- 4. PIECES ----
def pieces(df, fs, length=0.5, step=0.1):
    """Cut the (normalised) 8-channel signal into pieces of `length` s, a new one every `step` s.
    0.5 s is under half of the fastest repetition (1.6 s), so one piece holds part of one stroke.
    Returns (array pieces x 8 channels x 50 samples, start time of each piece in seconds of the raw file)."""
    n = int(round(length * fs))
    x = df[CHANNELS].to_numpy().T
    starts = _starts(x.shape[1], fs, length, step)
    return np.stack([x[:, i:i + n] for i in starts]), df.index.total_seconds().to_numpy()[starts]


# ------------------------------------------------------------ 5. ENCODER ----
def fit_encoder(P, kind="pca", n_codes=8, seed=0):
    """Learn piece -> n_codes numbers, on the moving pieces of the fit data only.
    kind "pca": PCA on the flattened piece (8 x 50 = 400 numbers), i.e. a linear autoencoder; it keeps the 8
    directions in which the pieces differ most. kind "ae" (denoising autoencoder) needs PyTorch: not yet."""
    if kind != "pca":
        raise NotImplementedError("only the PCA encoder exists so far (the autoencoder needs PyTorch)")
    return PCA(n_components=n_codes, random_state=seed).fit(P.reshape(len(P), -1))


def encode(encoder, P):
    """Pieces -> codes (pieces x n_codes)."""
    return encoder.transform(P.reshape(len(P), -1))


# ------------------------------------------------------------- 6. TOKENS ----
def fit_tokens(codes, k=24, seed=0, n_init=10):
    """K-means with k centres on the codes of the moving pieces: each centre is one kind of short movement
    (a "token"). The centres are then sorted by their first code, so that similar tokens get nearby IDs
    (only a renaming, it changes no assignment; it makes the token plots easier to read)."""
    km = KMeans(n_clusters=k, n_init=n_init, random_state=seed).fit(codes)
    km.cluster_centers_ = km.cluster_centers_[np.argsort(km.cluster_centers_[:, 0])]
    return km


def tokenize(km, codes, moving):
    """Token ID per piece: 1..k = nearest centre (moving pieces), 0 = still."""
    tok = np.zeros(len(codes), dtype=int)
    if moving.any():
        tok[moving] = km.predict(codes[moving]) + 1
    return tok


# --------------------------------------------------------- 7. DESCRIPTOR ----
def window_starts(df, fs, window=5.0, step=1.0):
    """Start times (s of the raw file) of the windows, exactly as motion_features.extract places them, so the
    token rows and the 80-feature row R0 are scored on the same windows."""
    n, hop = int(round(window * fs)), int(round(step * fs))
    return df.index.total_seconds().to_numpy()[np.arange(0, len(df) - n + 1, hop)]


def descriptor(tokens, t_piece, starts, k=24, window=5.0, piece_len=0.5, pairs=True):
    """One row per window [t, t + window): only the pieces that lie fully inside it (start in
    [t, t + window - piece_len]), i.e. the same 5 s of signal that the 80-feature window sees.
      shares: share of each motion token 1..k among ALL pieces of the window. Still pieces (token 0) are left
              out, so a window that is half still has shares summing to 0.5. Does not depend on where the
              window starts inside a repetition.
      pairs:  share of each token pair X -> Y (X != Y) among the pairs of the window, counted after dropping
              still pieces and collapsing repeats (A A A B B C -> A B C), so the order of the strokes counts.
    Square roots of the shares: each block then has length <= 1, so shares and pairs weigh about the same.
    Returns an array windows x (k, or k + k*k with pairs)."""
    rows = []
    for t in starts:
        w = tokens[(t_piece >= t - 1e-9) & (t_piece <= t + window - piece_len + 1e-9)]
        share = np.bincount(w, minlength=k + 1)[1:] / len(w)
        row = [share]
        if pairs:
            seq = w[w > 0]
            seq = seq[np.r_[True, seq[1:] != seq[:-1]]] if len(seq) else seq
            pair = np.zeros(k * k)
            for a, b in zip(seq[:-1], seq[1:]):
                pair[(a - 1) * k + (b - 1)] += 1
            row.append(pair / max(len(seq) - 1, 1))
        rows.append(np.concatenate(row))
    return np.sqrt(np.array(rows))


def fit_reduce(D, n=10, seed=0):
    """PCA of the descriptors (fit data only) to n numbers, before the K-means on windows."""
    return PCA(n_components=n, random_state=seed).fit(D)
