# Finding hand gestures without labels

Unsupervised discovery and recognition of hand gestures from motion-sensor data
(accelerometer + gyroscope), for the **GLUVN** glove instrument. VIPP project.

A phone held in the hand stands in for the glove's sensor (M5StickC / MPU-6886). The goal is that each
gesture can later trigger or control a sound, without anyone having to label training data first.

---

## Results at a glance

Share of gesture windows put in the right group (CLaP: share of samples). All three models are unsupervised:
labels are used only to name and score the groups, never to build them.

| Model | Inside one recording | New day | New person (6DMG) |
|---|:---:|:---:|:---:|
| **1. 80 features + per-day normalisation + PCA + K-means** | 0.83 | **0.63** | 0.37 |
| **2. Motion tokens + token order, K-means** | **0.93** | 0.40 | **0.54** |
| **3. CLaP** (segmentation into states) | **0.97** | not tested | no score |

- **Within one session** the gestures are found almost perfectly (ARI 1.00). **Across days** the clusters follow the
  recording day instead of the gesture, until each day is normalised on its own (ARI 0.46 → 0.79).
- **On a new day** (leave one session out) Model 1 reaches 45–83 % depending on the day. A new day is still the
  open problem.
- CLaP finds where gestures start and stop, but recognised **0 of 4** repeated gestures again in another file.

Limits: one person, one phone, one recording per gesture per day, small test sets.

---

## Repository layout

```
├── motion_features.py   load → resample to 100 Hz → denoise → trim → 5 s windows → 80 features
├── clustering.py        scale → (PCA) → cluster; scores with and without labels;
│                        per-session normalisation; leave-one-session-out test (Model 1)
├── experiments.py       sweeps over settings → results/experiments.csv
├── tokens.py            motion-token pipeline (Model 2)
├── class_clap.py        ClaSS / CLaP segmentation and scoring (Model 3)
├── limu.py              wrapper for the pretrained LIMU-BERT-X encoder
├── data/                raw recordings, one CSV per recording (see data/README.md)
└── requirements.txt
```

`results/` is created by the scripts and is not tracked.

## Data

- **Own recordings:** 16 files (16.5 minutes) over 5 days, Physics Toolbox Sensor Suite, about 100 Hz,
  linear acceleration (m/s²) and gyroscope (rad/s). File format, sessions and labels: [`data/README.md`](data/README.md).
  The raw files are never edited; all cleaning happens in `motion_features.py`.
- **Public data: 6DMG** (Chen, AlRegib and Juang, 2012; Zenodo 10471794, CC BY 4.0): 28 people, 20 gestures.
  Not included here; download it to `../external/6DMG/mat` (next to this folder) to use it.

## How to run

Python 3.13 (tested with 3.13.9):

```bash
pip install -r requirements.txt
```

```bash
python motion_features.py
```

```bash
python clustering.py
```

`motion_features.py` writes `results/features.csv`; `clustering.py` groups the windows and prints the scores
(`--help` lists the options). The CLaP / ClaSP parts need `claspy`, which needs Python ≤ 3.12: see the note in
`requirements.txt`.

## References

- M. Chen, G. AlRegib, B.-H. Juang. 6DMG: A New 6D Motion Gesture Database. ACM MMSys, 2012.
- A. Ermshaus, P. Schäfer, U. Leser. ClaSP (DMKD, 2023); ClaSS (PVLDB, 2024); CLaP (PVLDB, 2025).
- A. Dempster, F. Petitjean, G. I. Webb. ROCKET. DMKD, 2020.
- Xu et al. LIMU-BERT. SenSys, 2021; LIMU-BERT-X. MobiCom, 2025.
- M. Zhang, A. A. Sawchuk. Motion primitive-based human activity recognition using a bag-of-features approach. ACM IHI, 2012.
- J. Bakarji. Machine Learning for a Music Glove Instrument. arXiv:2001.09551, 2020.
