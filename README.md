# Unsupervised hand-gesture discovery from IMU data (GLUVN)

VIPP research project, Music Intelligence Lab (Joseph Bakarji), American University of Beirut.

**Goal:** find a performer's hand gestures in motion-sensor data **without labels**, and recognise
them again later, so that each gesture can trigger or control a sound on the
[GLUVN glove instrument](https://www.josephbakarji.com/articles/gluvn/).

The glove's sensor (M5StickC Plus, MPU-6886 IMU) measures 3-axis acceleration and 3-axis rotation
speed. A phone measures the same two things, so for now a phone stands in for the glove.
This project is the "gesture layer" of the instrument: it turns a stream of sensor numbers into
"which gesture is being played right now", instead of hand-coding every gesture
(the "curse of programmability" in [Bakarji 2020](https://arxiv.org/abs/2001.09551)).

## How it works

```
CSV  →  clean  →  cut into windows  →  80 numbers per window  →  normalise  →  PCA  →  cluster
```

1. **Load and resample** (`motion_features.py`): put every recording on an exact 100 Hz time grid.
2. **Filter**: a median filter removes single-sample spikes, then a 10 Hz low-pass filter removes
   sensor noise (hand motion is below about 3 Hz).
3. **Trim** 3 s at each end, where the phone is being picked up or put down.
4. **Windows**: cut each recording into overlapping 5 s slices (50 % overlap). The length comes from
   the data: the longest time one repetition takes (measured with the autocorrelation), rounded up,
   so every window holds at least one full repetition.
5. **Features**: describe each window with 80 numbers: mean, spread, range, shape, rhythm
   (dominant frequency, spectral entropy) of each axis and of the overall acceleration and rotation
   strength, plus how the axes move together (correlations).
6. **Normalise per session** (`clustering.py`): compare each window with the other windows recorded
   on the same day, so differences between days (size of the movement, grip) count less. Then scale
   every feature to 0–1.
7. **PCA** to 3 dimensions, then **K-means** groups the windows into clusters.

The true movement names are **never used to build the clusters**, only afterwards to score them
(accuracy, ARI: 1 = clusters match the movements perfectly, 0 = random).

## Results so far (weeks 4–6)

| Test | Result | Source |
|---|---|---|
| One recording day (session 3: circle, letters A, F, T) | **ARI 1.00**, 70 of 70 windows correct | week 5 |
| All 3 days together, no per-session normalisation | ARI 0.46, accuracy 57 % | week 6 |
| All 3 days together, **with** per-session normalisation | **ARI 0.79, accuracy 91 %** | week 6 |
| **New day**: clusters learnt on 2 days, tested on the 3rd (leave-one-session-out) | **66 %, 78 %, 55 %** accuracy | week 6 |
| New day, with the settings also chosen on the 2 training days only | **45–83 %** | week 6 |

What this means:

- **Clusters follow the recording day, not the movement.** Without per-session normalisation,
  the same movement recorded on two days ends up in two different clusters. Normalising within
  each day fixes most of this (ARI 0.46 → 0.79).
- **The honest number is the new-day test: 45–83 %, not the 100 % within one day.** With only one
  recording per movement per day, the model cannot learn what stays the same about a movement
  from one day to the next.
- **Scores that don't use labels prefer the wrong answer.** Without normalisation the clusters
  look better separated (silhouette 0.64 vs 0.51) but they group by day. Within session 3,
  only the *stability* score follows the real quality (correlation with ARI 0.49; silhouette −0.03).
- **Week 4 settings sweep** (384 combinations of window, filter, scaling, features and algorithm):
  within one day, about half of all settings cluster perfectly; with two days combined, none
  goes above 80 % accuracy (best ARI 0.61).

Full details, figures and tables are in [`reports/`](reports/).

## Install

Python 3.13, with conda:

```bash
conda create -n gluvn python=3.13
conda activate gluvn
pip install -r requirements.txt
```

## Run

Run everything from this folder (all paths are relative to it).

```bash
python motion_features.py     # clean + features → results/features.csv, plots in results/plots/
python clustering.py          # cluster + scores → results/clustering_results.csv, plots
python experiments.py         # optional: try many settings → results/experiments.csv
```

Which recordings are used is set in `FILES` at the top of `motion_features.py` (currently session 3).
Every setting can be changed from the command line; `--help` lists them all. Examples:

```bash
python motion_features.py --window 6 --cutoff 5    # 6 s windows, 5 Hz low-pass
python motion_features.py --trim auto              # find where the movement starts and ends
python clustering.py --norm none                   # without per-session normalisation
python clustering.py --algo gmm --dims 5           # Gaussian mixture on 5 PCA dimensions
```

Each weekly report can be regenerated with its own settings pinned:

```bash
python reports/week4/make_report_figures.py
python reports/week5/make_report.py      # about 45 s
python reports/week6/make_report.py      # about 5 min
```

`notebooks/eda.ipynb` walks through the data exploration step by step, using the same functions.

## Data

10 recordings, 3 sessions (days), 1 person, phone held in the hand, recorded with the
Physics Toolbox Sensor Suite app at about 100 Hz (accelerometer without gravity, in m/s², and
gyroscope, in rad/s).

| Session | Date | Movements |
|---|---|---|
| 1 | 21 Sep 2026 | horizontal, vertical, circle |
| 2 | 6 Oct 2026 | horizontal, vertical, one mixed file (20 vertical then 20 horizontal, unlabelled) |
| 3 | 13 Oct 2026 | circle, letters A, F, T drawn in the air |

One row per recording, with duration and repetitions, is in
[`data/recordings.csv`](data/recordings.csv); how they were recorded is in [`data/README.md`](data/README.md).

## Folder structure

```
├── motion_features.py   load → resample → filter → trim → windows → 80 features
├── clustering.py        normalise → scale → PCA → cluster; scores; leave-one-session-out test
├── experiments.py       settings sweep
├── requirements.txt
├── data/                raw recordings, one folder per session (never edited)
├── notebooks/eda.ipynb  exploratory data analysis
├── reports/weekN/       weekly report (.md, LaTeX), figures/, tables/, make_report.py
└── results/             output of the scripts (not in Git, regenerate it)
```

## Limitations

- Very little data: 10 recordings, **one recording per movement per day**, one person.
- The phone was held in the hand, so the grip changes between days; the glove's sensor sits on
  the back of the hand.
- No gravity signal was recorded, so features cannot tell which way the hand is pointing.
- Each recording holds one movement; a real performance is a continuous stream with pauses.

## Next steps

1. **More data with a fixed protocol:** phone strapped to the back of the hand, 3 takes per gesture
   per day, "idle" recordings (hand at rest), continuous medleys of several gestures, at least
   4 new days.
2. Rerun the current pipeline on the new data (does more data alone close the gap between
   one day and a new day?).
3. Compare other ways of describing a window from the literature (catch22, MiniRocket,
   DTW distance).
4. Find gesture boundaries inside continuous recordings, and tell gestures apart from rest.
5. A real-time demo: live sensor data → recognised gesture → sound (MIDI/OSC).
