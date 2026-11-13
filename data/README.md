# Data

Raw recordings of repeated hand movements, one CSV per recording. **These files are never edited**;
all cleaning happens in `motion_features.py`.

## How they were recorded

- **App:** Physics Toolbox Sensor Suite, "multi record" mode.
- **Sensors:** accelerometer as **linear acceleration** (gravity already removed, m/s²) and
  gyroscope (rad/s), 3 axes each. Gravity was not recorded in sessions 1–3.
- **Rate:** about 100 Hz. The timestamps are not evenly spaced, so the pipeline resamples
  everything to an exact 100 Hz grid.
- **Placement:** sessions 1–3: phone held in the hand (grip not controlled).
- **Person:** one person (P1) in sessions 1–3.

## File format

```
# sensor:multi_record                                  <- comment lines, skipped
# Inertial correction: sensor=linear_acceleration; ...
time,ax,ay,az,wx,wy,wz
2026-10-13T18:42:42.280Z,0.2989,0.2655,0.3056,-0.1300,-0.4207,0.1115
```

| Column | Meaning |
|---|---|
| `time` | UTC timestamp (ISO 8601) |
| `ax, ay, az` | linear acceleration, m/s² |
| `wx, wy, wz` | angular velocity (gyroscope), rad/s; called `gx, gy, gz` in the code |

## Folders = sessions

The folder name is the **session ID** used by the code (per-session normalisation,
leave-one-session-out test). One session = one day.

| Folder | Date | Recordings |
|---|---|---|
| `session1/` | 21 Sep 2026 | horizontal, vertical, circle (20 repetitions each, medium speed) |
| `session2/` | 6 Oct 2026 | horizontal, vertical, and `20V_20H` (mixed: 20 vertical then 20 horizontal, unlabelled) |
| `session3/` | 13 Oct 2026 | circle, letters A, F, T (drawn in the air) |
| `session4/` | 27 Oct 2026 | 4 medleys (several gestures in one file), with hand-written `.labels.csv` |
| `session5/` | 3 Nov 2026 | 2 mixed files where the two movements switch back and forth several times: `s5_medley_r1` (horizontal and vertical) with a `.labels.csv`; `s5_medley_r3` (vertical / horizontal alternating, 5 blocks each, original name `V-H.csv`) with a `.labels.csv`. (A third file, `s5_medley_r2`, diagonal and horizontal, unlabelled, was removed.) |

**`recordings.csv`** has one row per file: session, date, gesture, duration, repetitions and notes.
Its `id` column gives each file a clean name (`s3_letterA_r1`). The original file names are
kept because the code and the weekly reports refer to them.

## Adding a new session

1. Make a new folder `sessionN/` and name every file `sN_<gesture>_r<take>.csv`, lowercase,
   no spaces, e.g. `s4_circle_r1.csv`, `s4_letterA_r2.csv`, `s4_idle_r1.csv`, `s4_medley_r1.csv`.
   File names must be unique across all folders.
2. Add one row per file to `recordings.csv`.
3. For a medley (several gestures in one file), save the gesture order next to it as
   `s4_medley_r1.script.txt`.
4. Hold the phone still for 3 s at the start and end of every file.
