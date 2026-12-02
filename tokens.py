"""
Motion-token pipeline (Model 2).

Every 0.1 s, a 0.5 s piece of the cleaned signal is encoded into 8 numbers and replaced by the ID of its nearest
K-means centre (a "token"); still pieces get token 0. Each 5 s window is described by its token shares and
token-pair shares, and these descriptions are clustered. No labels are used.
"""

import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA

import motion_features as mf

CHANNELS = mf.CHANNELS          # ax ay az gx gy gz acc_mag gyr_mag


# ------------------------------------------------------------- NORMALISE ----
def session_norm(data, sessions):
    """z-score each of the 8 channels with the mean and std of its whole session (no labels).
    Returns ({recording: normalised DataFrame}, {session: (mean, std)})."""
    stats = {}
    for s in sorted(set(sessions.values())):
        both = pd.concat([data[r][CHANNELS] for r in data if sessions[r] == s])
        stats[s] = (both.mean(), both.std())
    out = {r: (df[CHANNELS] - stats[sessions[r]][0]) / stats[sessions[r]][1] for r, df in data.items()}
    return out, stats


# ------------------------------------------------------------------ GATE ----
def motion_ratio(df, fs):
    """Rolling std of gyr_mag over 0.5 s, divided by its median in the middle 60 % of the recording (1 = usual)."""
    level = df.gyr_mag.rolling(int(0.5 * fs), center=True, min_periods=1).std().to_numpy()
    t = (df.index - df.index[0]).total_seconds().to_numpy()
    mid = (t > 0.2 * t[-1]) & (t < 0.8 * t[-1])
    return level / np.median(level[mid])


def active_mask(df, fs, still_ratio=mf.STILL_RATIO):
    """True where the hand moves: motion_ratio >= still_ratio (relative to the recording itself)."""
    return motion_ratio(df, fs) >= still_ratio


def motion_rms(df, fs, window=0.5):
    """RMS over `window` s of gyr_mag (rad/s) and acc_mag (m/s^2)."""
    w = int(round(window * fs))
    rms = lambda x: x.pow(2).rolling(w, center=True, min_periods=1).mean().pow(0.5).to_numpy()
    return rms(df.gyr_mag), rms(df.acc_mag)


def active_mask_abs(df, fs, max_gyr=0.1, max_acc=0.4):
    """True where the hand moves, with fixed limits: still = gyro RMS < max_gyr and acc RMS < max_acc.
    Unlike active_mask, this also works on a recording that is all idle."""
    gyr, acc = motion_rms(df, fs)
    return ~((gyr < max_gyr) & (acc < max_acc))


def _starts(n_samples, fs, length, step):
    """First sample of every piece: a piece of `length` s every `step` s, all inside the recording."""
    return np.arange(0, n_samples - int(round(length * fs)) + 1, int(round(step * fs)))


def moving_pieces(mask, fs, length=0.5, step=0.1):
    """True for each piece (same pieces as pieces()) in which more than half of the samples move."""
    n = int(round(length * fs))
    return np.array([mask[i:i + n].mean() > 0.5 for i in _starts(len(mask), fs, length, step)])


# ---------------------------------------------------------------- PIECES ----
def pieces(df, fs, length=0.5, step=0.1):
    """Cut the 8-channel signal into pieces of `length` s, one every `step` s.
    Returns (pieces x 8 channels x samples, start time of each piece in s)."""
    n = int(round(length * fs))
    x = df[CHANNELS].to_numpy().T
    starts = _starts(x.shape[1], fs, length, step)
    return np.stack([x[:, i:i + n] for i in starts]), df.index.total_seconds().to_numpy()[starts]


# --------------------------------------------------------------- ENCODER ----
def fit_encoder(P, kind="pca", n_codes=8, seed=0, ae=None):
    """Fit piece -> n_codes numbers on the moving pieces: kind "pca" (PCA of the flat piece) or "ae" (autoencoder)."""
    if kind == "pca":
        return PCA(n_components=n_codes, random_state=seed).fit(P.reshape(len(P), -1))
    if kind == "ae":
        return fit_autoencoder(P, n_codes, seed, **(ae or {}))
    raise ValueError(f"unknown encoder {kind!r}")


class AutoEncoder:
    """Trained autoencoder used like a PCA: transform(flattened pieces) -> codes."""

    def __init__(self, encoder, shape):
        self.encoder, self.shape = encoder, shape

    def transform(self, X):
        import torch
        x = torch.from_numpy(np.ascontiguousarray(X, dtype=np.float32).reshape(len(X), *self.shape))
        with torch.no_grad():
            return np.concatenate([self.encoder(b).numpy() for b in torch.split(x, 4096)])


def _augment(x, rng, rot_deg, scale, noise):
    """Augmented pieces for the denoising autoencoder: random rotation (same for both sensors), scale and noise."""
    n = len(x)
    axis = rng.normal(size=(n, 3)); axis /= np.linalg.norm(axis, axis=1, keepdims=True)
    angle = np.deg2rad(rng.uniform(-rot_deg, rot_deg, n))
    K = np.zeros((n, 3, 3))
    K[:, 0, 1], K[:, 0, 2], K[:, 1, 2] = -axis[:, 2], axis[:, 1], -axis[:, 0]
    K = K - K.transpose(0, 2, 1)
    R = np.eye(3) + np.sin(angle)[:, None, None] * K + (1 - np.cos(angle))[:, None, None] * (K @ K)   # Rodrigues' rotation formula
    out = x.copy()
    out[:, 0:3] = R @ x[:, 0:3]
    out[:, 3:6] = R @ x[:, 3:6]
    out *= rng.uniform(*scale, size=(n, 1, 1))
    return (out + rng.normal(0, noise, out.shape)).astype(np.float32)


def fit_autoencoder(P, n_codes=8, seed=0, epochs=100, lr=1e-3, batch=128, rot_deg=15.0, scale=(0.8, 1.2), noise=0.05):
    """Train a small 1D-convolutional denoising autoencoder on the moving pieces P (pieces x 8 x 50).
    Returns an AutoEncoder that keeps only the encoder half."""
    import torch
    import torch.nn as nn
    torch.set_num_threads(1)              # see limu.load_limu
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    C, L = P.shape[1], P.shape[2]
    L1 = (L - 5) // 2 + 1; L2 = (L1 - 5) // 2 + 1                     # lengths after the two strided convolutions
    encoder = nn.Sequential(nn.Conv1d(C, 16, 5, stride=2), nn.ReLU(), nn.Conv1d(16, 32, 5, stride=2), nn.ReLU(),
                            nn.Flatten(), nn.Linear(32 * L2, n_codes))
    decoder = nn.Sequential(nn.Linear(n_codes, 32 * L2), nn.Unflatten(1, (32, L2)),
                            nn.ConvTranspose1d(32, 16, 5, stride=2, output_padding=L1 - ((L2 - 1) * 2 + 5)), nn.ReLU(),
                            nn.ConvTranspose1d(16, C, 5, stride=2, output_padding=L - ((L1 - 1) * 2 + 5)))
    params = list(encoder.parameters()) + list(decoder.parameters())
    opt = torch.optim.Adam(params, lr=lr)
    clean = np.asarray(P, dtype=np.float32)
    for _ in range(epochs):
        order = rng.permutation(len(clean))
        for i in range(0, len(clean), batch):
            xb = clean[order[i:i + batch]]
            xa = torch.from_numpy(_augment(xb, rng, rot_deg, scale, noise))
            loss = nn.functional.mse_loss(decoder(encoder(xa)), torch.from_numpy(xb))
            opt.zero_grad(); loss.backward(); opt.step()
    return AutoEncoder(encoder.eval(), (C, L))


def encode(encoder, P):
    """Pieces -> codes (pieces x n_codes)."""
    return encoder.transform(P.reshape(len(P), -1))


# ---------------------------------------------------------------- TOKENS ----
def fit_tokens(codes, k=24, seed=0, n_init=10):
    """K-means with k centres on the codes of the moving pieces; centres sorted by their first code."""
    km = KMeans(n_clusters=k, n_init=n_init, random_state=seed).fit(codes)
    km.cluster_centers_ = km.cluster_centers_[np.argsort(km.cluster_centers_[:, 0])]
    return km


def tokenize(km, codes, moving):
    """Token ID per piece: 1..k = nearest centre (moving pieces), 0 = still."""
    tok = np.zeros(len(codes), dtype=int)
    if moving.any():
        tok[moving] = km.predict(codes[moving]) + 1
    return tok


# ------------------------------------------------------------ DESCRIPTOR ----
def window_starts(df, fs, window=5.0, step=1.0):
    """Window start times (s), placed exactly as in motion_features.extract."""
    n, hop = int(round(window * fs)), int(round(step * fs))
    return df.index.total_seconds().to_numpy()[np.arange(0, len(df) - n + 1, hop)]


def descriptor(tokens, t_piece, starts, k=24, window=5.0, piece_len=0.5, pairs=True):
    """One row per window: square roots of the token shares (still pieces left out) and, with pairs=True,
    of the token-pair shares X -> Y after collapsing repeats (A A B -> A B).
    Returns an array windows x (k, or k + k*k)."""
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
