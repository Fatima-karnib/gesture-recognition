"""
Wrapper around the pretrained IMU encoder LIMU-BERT-X (Xu et al., MobiCom 2025), used frozen (not retrained).

Needs a clone of https://github.com/WANDS-HKUST/LIMU-BERT_Experience (commit bdfc3d0) in
../external/LIMU-BERT_Experience. The model expects acceleration with gravity (in g) and gyroscope (rad/s),
in 1 s pieces at 20 Hz. Our phone removed gravity, so a fixed gravity vector is added back.
"""

import os
import sys

import numpy as np
import torch

ACC, GYR = ["ax", "ay", "az"], ["gx", "gy", "gz"]
LIMU_FS, PIECE_SAMPLES = 20, 20                       # 1 s at 20 Hz (the model has 20 positions)
DEFAULT_REPO = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "external", "LIMU-BERT_Experience")


def load_limu(repo=DEFAULT_REPO, random_weights=False, seed=0):
    """Pretrained LIMU-BERT-X in evaluation mode (random_weights=True: same network, untrained, as a control)."""
    # one thread: multi-threaded PyTorch crashes next to scikit-learn on this Mac
    torch.set_num_threads(1)
    sys.path.insert(0, os.path.abspath(repo))
    from models import LIMUBertModel4Pretrain        # noqa: E402  (external repo)
    from config import PretrainModelConfig           # noqa: E402
    cfg = PretrainModelConfig(hidden=72, hidden_ff=144, feature_num=6, n_layers=4, n_heads=4, seq_len=20)
    torch.manual_seed(seed)
    model = LIMUBertModel4Pretrain(cfg)
    if not random_weights:
        state = torch.load(os.path.join(repo, "weights", "limu_bert_x.pt"), map_location="cpu", weights_only=True)
        model.load_state_dict(state)
    return model.eval()


def limu_input(df, fs, sign=1.0, step=0.1):
    """Cleaned 100 Hz recording -> (pieces x 20 samples x 6 channels, start time of each piece in s).
    Adds a fixed gravity (0, 0, sign * 9.8), converts acceleration to g and keeps every 5th sample (20 Hz)."""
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
