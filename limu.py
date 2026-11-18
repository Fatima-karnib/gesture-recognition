"""
Small wrapper around the pretrained IMU encoder LIMU-BERT-X (Xu et al., MobiCom '25), used FROZEN (never trained
here). Plan: claude/claude_code_handoff.md (sections 4-5) and claude/limu_bert_check.md.

The code and weights live OUTSIDE this repo (handoff rule 10): a clone of
https://github.com/WANDS-HKUST/LIMU-BERT_Experience (commit bdfc3d0) in ../external/LIMU-BERT_Experience.

What LIMU-BERT-X expects (limu_bert_check.md, tests A-C): 6 channels acc_x, acc_y, acc_z, gyro_x, gyro_y, gyro_z;
acceleration WITH gravity, divided by 9.8 (so in g); gyroscope in rad/s; pieces of 20 samples at 20 Hz (1 s).
Our phone recorded linear acceleration (gravity removed), so a FIXED fake gravity vector (0, 0, +-9.8) is added
back: on the public HHAR data this worked even better than the real gravity (test C).
  load_limu(repo)               the model + released weights (torch.load with weights_only=True)
  limu_input(df, fs, sign)      cleaned 100 Hz recording -> 1 s pieces at 20 Hz, every 0.1 s
  limu_embed(model, pieces)     piece -> 72 numbers (mean of the transformer output over the 20 positions)
"""

import os
import sys

import numpy as np
import torch

ACC, GYR = ["ax", "ay", "az"], ["gx", "gy", "gz"]
LIMU_FS, PIECE_SAMPLES = 20, 20                       # 20 Hz, 20 samples = 1 s (positional embedding has 20 slots)
DEFAULT_REPO = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "external", "LIMU-BERT_Experience")


def load_limu(repo=DEFAULT_REPO, random_weights=False, seed=0):
    """LIMUBertModel4Pretrain with the published settings and the released weights weights/limu_bert_x.pt, in
    evaluation mode. random_weights=True: the same network with random weights (a control: anything it finds
    comes from the architecture, not from the pretraining)."""
    # one thread: with motion_features / clustering loaded, PyTorch's multi-threaded matrix code crashes the
    # process on this Mac (segmentation fault, two OpenMP libraries); the model is tiny, so one thread is enough
    torch.set_num_threads(1)
    sys.path.insert(0, os.path.abspath(repo))
    from models import LIMUBertModel4Pretrain        # noqa: E402  (code of the external repo)
    from config import PretrainModelConfig           # noqa: E402
    cfg = PretrainModelConfig(hidden=72, hidden_ff=144, feature_num=6, n_layers=4, n_heads=4, seq_len=20)
    torch.manual_seed(seed)
    model = LIMUBertModel4Pretrain(cfg)
    if not random_weights:
        state = torch.load(os.path.join(repo, "weights", "limu_bert_x.pt"), map_location="cpu", weights_only=True)
        model.load_state_dict(state)                 # raises an error if any weight does not fit
    return model.eval()


def limu_input(df, fs, sign=1.0, step=0.1):
    """Cleaned recording (motion_features: 100 Hz, denoised with a 10 Hz low-pass, trimmed) -> LIMU-BERT pieces.
    acc = linear acceleration + fixed fake gravity (0, 0, sign * 9.8), then / 9.8 (in g); gyro unchanged (rad/s).
    Down to 20 Hz by keeping every 5th sample (the signal is already low-passed at 10 Hz = the 20 Hz Nyquist
    limit). No per-session z-score: the pretrained model expects physical units.
    Returns (pieces x 20 samples x 6 channels, float32; start time of each piece in s of the raw file)."""
    hop = int(round(fs / LIMU_FS))
    x = df[ACC + GYR].to_numpy()[::hop].astype(np.float32)
    t = df.index.total_seconds().to_numpy()[::hop]
    x[:, 2] += sign * 9.8
    x[:, :3] /= 9.8
    stride = int(round(step * LIMU_FS))
    starts = np.arange(0, len(x) - PIECE_SAMPLES + 1, stride)
    return np.stack([x[i:i + PIECE_SAMPLES] for i in starts]), t[starts]


def limu_embed(model, pieces, batch=4096):
    """Pieces -> 72 numbers each: the transformer's output, averaged over the 20 time positions."""
    with torch.no_grad():
        return np.concatenate([model.transformer(b).mean(1).numpy()
                               for b in torch.split(torch.from_numpy(pieces), batch)])
