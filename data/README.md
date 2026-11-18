# Data

Raw recordings of repeated hand movements, one CSV per recording. **These files are never edited**;
all cleaning happens in `motion_features.py`.

## How they were recorded

- **App:** Physics Toolbox Sensor Suite, "multi record" mode.
- **Sensors:** accelerometer as **linear acceleration** (gravity already removed, m/s²) and
  gyroscope (rad/s), 3 axes each. Gravity was not recorded in sessions 1–5 nor in the pilot.
- **Rate:** about 100 Hz. The timestamps are not evenly spaced, so the pipeline resamples
  everything to an exact 100 Hz grid.
- **Placement:** sessions 1–3 and the pilot gestures: phone held in the hand (grip not controlled).
  Pilot idle files and sessions 6–9: phone strapped to the back of the hand.
- **Person:** one person (P1) in all sessions so far.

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
| `pilot/` | 14 + 17 Nov 2026 | **Not one day, not a session for training or testing.** 14 Nov, hand-held: vertical, horizontal, circle, diagonal, letters A and L (1 take each, about 45 s) and `pilot_letterL_once` (a single L, 5.3 s, too short for the 3 s trims). 17 Nov, strapped: 2 idle files (about 50 s). Used to check the new file format and edges before sessions 6–9. |
| `session6/`–`session9/` | to record | New protocol (below), 4 different days. **`session9/` is the test day**: not loaded, plotted or scored until the student says "final run". |

**`recordings.csv`** has one row per file: session, date, gesture, duration, repetitions and notes.
Its `id` column gives each file a clean name (`s3_letterA_r1`). The original file names are
kept because the code and the weekly reports refer to them.

## Adding a new session (protocol for sessions 6–9)

One session = one day, all files recorded that day, phone strapped to the back of the hand
(screen up, top towards the fingers, same position every day), Physics Toolbox recording **linear acceleration +
gyroscope + gravity** at 100 Hz, metronome at 60 BPM. Full plan: `claude/claude_code_handoff.md`, section 3.

| Files | Count | Length | Content |
|---|---|---|---|
| `sN_<gesture>_r1..r3.csv` | 8 gestures × 3 takes = 24 | 40 s | one gesture repeated |
| `sN_idle_r1.csv`, `sN_idle_r2.csv` | 2 | 45 s | rest, fidget, reach; no gesture |
| `sN_medley_r1..r3.csv` + `.labels.csv` | 3 + 3 | 90 s | several gestures one after another |

Gestures (file-name spelling): `vertical`, `horizontal`, `circle`, `diagonal`, `letterA`, `letterF`,
`letterM`, `letterL`.

1. Make a new folder `sessionN/` and name every file `sN_<gesture>_r<take>.csv`, lowercase,
   no spaces, e.g. `s6_circle_r1.csv`, `s6_letterA_r2.csv`, `s6_idle_r1.csv`, `s6_medley_r1.csv`.
   File names must be unique across all folders; don't put copies of older files in the folder.
2. Hold the phone still for 3 s at the start and end of every file (the pipeline cuts exactly 3 s).
3. For each medley write `sN_medley_rK.labels.csv` with columns `start_s,end_s,gesture` (seconds
   from the start of the raw file). Use `setup` for the set-up at the start and `idle` for pauses;
   gesture names as in the older label files (`vertical`, `circle`, `letter_A`, `letter_F`, ...).
   Writing the planned order first (`sN_medley_rK.script.txt`) makes labelling easier.
4. Add one row per file to `recordings.csv`.
5. Before the first session with gravity, record one short pilot file and check the gravity column names,
   units (m/s² or g) and sign (screen up = +z or −z): gravity columns called `gx, gy, gz` would clash with the
   gyroscope names used in the code.
