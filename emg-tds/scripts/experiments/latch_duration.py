"""Does latch duration tell a 1 s hold from a 2 s hold?

A grammar where a long hold opens a command and a short hold closes it needs
the band to read hold length from its own latches. This replays the October
phone sessions through the band's fitter and reject spine and measures, per
cue, how long the first latch inside the cue's hit zone stayed active.

Run from emg-tds/scripts:

    python3 experiments/latch_duration.py
"""

import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import demo_replay as replay  # noqa: E402

TAU = 0.7
WINDOW_MILLISECONDS = 250
THRESHOLDS_MILLISECONDS = (500, 750, 1000, 1250)


def hold_lengths(session):
    """Each kept cue's hold, in the order `Session` builds its cues."""
    events = [json.loads(line) for line in (replay.SESSIONS / session.name / "events.jsonl").read_text().splitlines() if line.strip()]
    cues = [event for event in events if event["type"] == "cue" and not event.get("interrupted")]
    return [1000 if "one_second" in cue["class_id"] else 2000 for cue in cues]


def latches(actives):
    """(onset window, length in windows) for each run of active windows."""
    runs, start = [], None
    for index, active in enumerate(list(actives) + [False]):
        if active and start is None:
            start = index
        elif not active and start is not None:
            runs.append((start, index - start))
            start = None
    return runs


def measure(sessions, kind):
    durations = {(hold, right): [] for hold in (1000, 2000) for right in (True, False)}
    stray = []
    for person in replay.PEOPLE:
        for calibration, tests in replay.within_splits(person):
            rows, labels = replay.calibration_rows(sessions[calibration], kind)
            replay.NO_OP_CLASS_SCALE = 0.4
            model = replay.BandFit(rows, labels, penalty=1e-2, passes=200, learning_rate=1.0)
            for name in tests:
                session = sessions[name]
                commands, actives = replay.reject(model(session.features[kind]), TAU)
                runs = latches(actives)
                cue_zone = np.zeros(len(session), bool)
                for (target, _, hit, _), hold in zip(session.cues, hold_lengths(session)):
                    cue_zone |= hit
                    inside = [(onset, length) for onset, length in runs if hit[onset]]
                    if inside:
                        onset, length = inside[0]
                        durations[(hold, commands[onset] == target)].append(length * WINDOW_MILLISECONDS)
                stray += [length * WINDOW_MILLISECONDS for onset, length in runs if session.negative[onset] and not cue_zone[onset]]
    return durations, np.array(stray)


def main():
    sessions = replay.load_sessions()
    for kind in ("band", "covariance"):
        durations, stray = measure(sessions, kind)
        print(f"== {kind} features, tau {TAU}")
        for (hold, right), values in durations.items():
            if values:
                values = np.array(values)
                print(f"{hold} ms cue, {'right' if right else 'wrong'} atom: n={len(values)}, latch ms "
                      f"p10 {np.percentile(values, 10):.0f} p50 {np.median(values):.0f} p90 {np.percentile(values, 90):.0f}")
        short, long = np.array(durations[(1000, True)]), np.array(durations[(2000, True)])
        for threshold in THRESHOLDS_MILLISECONDS:
            print(f"  threshold {threshold} ms: 1 s cues read long {np.mean(short >= threshold) * 100:.0f}%, "
                  f"2 s cues read short {np.mean(long < threshold) * 100:.0f}%, "
                  f"stray latches long {np.mean(stray >= threshold) * 100:.0f}% of {len(stray)}")


if __name__ == "__main__":
    main()
