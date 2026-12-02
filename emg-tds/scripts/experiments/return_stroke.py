"""Does the return to neutral after a gesture latch the other gesture?

Testers saw a second, different gesture detected right after the first. The
suspect is the return stroke: on-band calibration drops every window outside
a cue, so the model never sees the wrist coming back from a held deviation.

This replays the October phone sessions through the band's fitter (labels as
the band assigns them: 300 ms after cue start to 50 ms before its end, rest
blocks negative, every class weighted the same) and the reject spine, and
counts, per cue whose first latch was right, a later latch of the other atom
before the next cue. It then tries three remedies:

- model: label the windows from 250 ms to 1750 ms after each release negative;
- decaying threshold: after a latch ends, the other atom needs
  tau + boost * exp(-elapsed / decay) to latch;
- lockout: the other atom cannot latch for a fixed time after a latch ends.

Run from emg-tds/scripts:

    python3 experiments/return_stroke.py
"""

import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import demo_replay as replay  # noqa: E402
from band_learnability import time_map  # noqa: E402

WINDOW_SAMPLES = 500
WINDOW_MILLISECONDS = 250
SAMPLES_PER_MILLISECOND = 2
CUE_LEAD_TRIM = 300 * SAMPLES_PER_MILLISECOND
CUE_TAIL_TRIM = 50 * SAMPLES_PER_MILLISECOND
RETURN_FROM = 250 * SAMPLES_PER_MILLISECOND
RETURN_TO = 1750 * SAMPLES_PER_MILLISECOND
ZONE_AFTER_RELEASE = 3000 * SAMPLES_PER_MILLISECOND
DOUBLE_WINDOW_MILLISECONDS = 2000


def cue_times(session):
    """(target, onset, release) in samples, in the order `Session` keeps cues."""
    directory = replay.SESSIONS / session.name
    events = [json.loads(line) for line in (directory / "events.jsonl").read_text().splitlines() if line.strip()]
    windows = [event for event in events if event["type"] == "emg_window"]
    host = np.array([event["at"] for event in windows], float)
    device = np.array([event["t0_us"] for event in windows], float)
    to_sample, _ = time_map(host, device, len(session))
    cues = [event for event in events if event["type"] == "cue" and not event.get("interrupted")]
    return [(0 if cue["class_id"].startswith("radial") else 1, to_sample(cue["at"]), to_sample(cue["release"])) for cue in cues]


def calibration_rows(session, kind, return_negatives):
    features = session.features[kind]
    count = len(session)
    end = (np.arange(count) + 1) * WINDOW_SAMPLES
    start = end - WINDOW_SAMPLES
    times = cue_times(session)
    onsets = [onset for _, onset, _ in times] + [np.inf]
    labels = np.full(count, -1)
    for target, onset, release in times:
        labels[(start >= onset + CUE_LEAD_TRIM) & (end + CUE_TAIL_TRIM <= release)] = target
    labels[session.static | session.moving] = replay.NEGATIVE
    if return_negatives:
        for index, (_, _, release) in enumerate(times):
            following = min(o for o in onsets if o > release)
            stroke = (start >= release + RETURN_FROM) & (end <= min(release + RETURN_TO, following))
            labels[stroke & (labels == -1)] = replay.NEGATIVE
    kept = labels >= 0
    return features[kept], labels[kept]


def spine(probabilities, tau, boost=0.0, decay_milliseconds=1.0, lockout_milliseconds=0.0):
    """The firmware's reject spine with an optional threshold on the other atom
    that rises after a latch ends and decays back, or a hard lockout."""
    state, command, streak = "idle", 0, 0
    last_atom, last_active = None, -np.inf
    commands, actives = [], []
    for index, row in enumerate(probabilities):
        now = (index + 1) * WINDOW_MILLISECONDS
        candidate = int(np.argmax(row[: replay.NEGATIVE]))
        threshold = tau
        other = last_atom is not None and candidate != last_atom
        if other:
            elapsed = now - last_active
            threshold = min(0.99, tau + boost * np.exp(-elapsed / decay_milliseconds))
            if elapsed < lockout_milliseconds:
                threshold = np.inf
        if row[candidate] < threshold:
            state, streak = "idle", 0
        elif state == "idle":
            state, command, streak = "arming", candidate, 1
        elif state == "arming" and command == candidate:
            streak += 1
            if streak >= replay.COMMIT_STREAK:
                state = "active"
        elif state == "active" and command == candidate:
            pass
        else:
            state, command, streak = "arming", candidate, 1
        if state == "active":
            last_atom, last_active = command, now
        commands.append(candidate)
        actives.append(state == "active")
    return np.array(commands), np.array(actives)


def neutral_rearm(probabilities, tau, low, windows):
    """After a latch ends, the other atom may latch only once the model has
    read neutral (no command above `low`) for `windows` windows in a row."""
    state, command, streak = "idle", 0, 0
    last_atom, neutral = None, 0
    commands, actives = [], []
    for row in probabilities:
        candidate = int(np.argmax(row[: replay.NEGATIVE]))
        neutral = neutral + 1 if row[candidate] < low else 0
        if last_atom is not None and neutral >= windows:
            last_atom = None
        blocked = last_atom is not None and candidate != last_atom
        if row[candidate] < tau or blocked:
            state, streak = "idle", 0
        elif state == "idle":
            state, command, streak = "arming", candidate, 1
        elif state == "arming" and command == candidate:
            streak += 1
            if streak >= replay.COMMIT_STREAK:
                state = "active"
        elif state == "active" and command == candidate:
            pass
        else:
            state, command, streak = "arming", candidate, 1
        if state == "active":
            last_atom, neutral = command, 0
        commands.append(candidate)
        actives.append(state == "active")
    return np.array(commands), np.array(actives)


def offset_spine(probabilities, tau, headroom, decay_per_window, neutral_below):
    """The firmware's offset form: a latch raises the other atom's threshold by
    `headroom` of (1 - tau), multiplied by `decay_per_window` each window and
    cleared by a window with no command above `neutral_below` (None: never)."""
    state, command, streak = "idle", 0, 0
    offsets = np.zeros(replay.NEGATIVE)
    commands, actives = [], []
    for row in probabilities:
        offsets *= decay_per_window
        candidate = int(np.argmax(row[: replay.NEGATIVE]))
        if neutral_below is not None and row[candidate] < neutral_below:
            offsets[:] = 0
        threshold = tau + min(offsets[candidate], 0.8) * (1 - tau)
        was_active = state == "active"
        if row[candidate] < threshold:
            state, streak = "idle", 0
        elif state == "idle":
            state, command, streak = "arming", candidate, 1
        elif state == "arming" and command == candidate:
            streak += 1
            if streak >= replay.COMMIT_STREAK:
                state = "active"
        elif state == "active" and command == candidate:
            pass
        else:
            state, command, streak = "arming", candidate, 1
        if state == "active":
            offsets[[atom for atom in range(replay.NEGATIVE) if atom != command]] = headroom
        commands.append(candidate)
        actives.append(state == "active")
    return np.array(commands), np.array(actives)


def eased_spine(probabilities, tau, other_share, same_tau, same_streak):
    """The shipped offset spine, plus a second tip of the same atom inside the
    2 s command window that needs only `same_tau` and `same_streak` windows."""
    state, command, streak = "idle", 0, 0
    offsets = np.zeros(replay.NEGATIVE)
    last_atom, since = None, np.inf
    commands, actives = [], []
    for row in probabilities:
        offsets *= 0.88
        since += WINDOW_MILLISECONDS
        candidate = int(np.argmax(row[: replay.NEGATIVE]))
        eased = candidate == last_atom and since <= DOUBLE_WINDOW_MILLISECONDS
        threshold = same_tau if eased else tau + min(offsets[candidate], 0.8) * (1 - tau)
        needed = same_streak if eased else replay.COMMIT_STREAK
        if row[candidate] < threshold:
            state, streak = "idle", 0
        elif state == "idle":
            state, command, streak = "arming", candidate, 1
            if streak >= needed:
                state = "active"
        elif state == "arming" and command == candidate:
            streak += 1
            if streak >= needed:
                state = "active"
        elif state == "active" and command == candidate:
            pass
        else:
            state, command, streak = "arming", candidate, 1
        if state == "active" and not (actives and actives[-1]):
            offsets[[a for a in range(replay.NEGATIVE) if a != command]] = other_share
            if not eased:
                last_atom, since = command, 0
        commands.append(candidate)
        actives.append(state == "active")
    return np.array(commands), np.array(actives)


def measure(probabilities, session, decide):
    commands, actives = decide(probabilities)
    onsets = np.flatnonzero(np.diff(np.r_[0, actives.astype(int)]) == 1)
    end = (np.arange(len(session)) + 1) * WINDOW_SAMPLES
    times = cue_times(session)
    totals = dict(cues=0, right=0, wrong=0, opposite=0, false_double=0, stray=0, minutes=0.0)
    delays = []
    zone = np.zeros(len(session), bool)
    for index, (target, onset, release) in enumerate(times):
        following = times[index + 1][1] if index + 1 < len(times) else np.inf
        hit = (end > onset) & (end <= min(release + ZONE_AFTER_RELEASE, following))
        zone |= hit
        inside = [o for o in onsets if hit[o]]
        totals["cues"] += 1
        if not inside:
            continue
        if commands[inside[0]] != target:
            totals["wrong"] += 1
            continue
        totals["right"] += 1
        later = inside[1:]
        opposite = [o for o in later if commands[o] != target]
        if opposite:
            totals["opposite"] += 1
            delays.append((end[opposite[0]] - release) / SAMPLES_PER_MILLISECOND)
        if any(commands[o] == target and (o - inside[0]) * WINDOW_MILLISECONDS <= DOUBLE_WINDOW_MILLISECONDS for o in later):
            totals["false_double"] += 1
    negative = (session.static | session.moving) & ~zone
    totals["stray"] = sum(1 for o in onsets if negative[o])
    totals["minutes"] = negative.sum() / replay.WINDOWS_PER_MINUTE
    return totals, delays


def run(sessions, kind, return_negatives, decide):
    pooled = dict(cues=0, right=0, wrong=0, opposite=0, false_double=0, stray=0, minutes=0.0)
    delays = []
    for person in replay.PEOPLE:
        for calibration, tests in replay.within_splits(person):
            rows, labels = calibration_rows(sessions[calibration], kind, return_negatives)
            replay.NO_OP_CLASS_SCALE = 1.0
            model = replay.BandFit(rows, labels, penalty=1e-2, passes=200, learning_rate=1.0)
            for name in tests:
                session = sessions[name]
                totals, found = measure(model(session.features[kind]), session, decide)
                for key in pooled:
                    pooled[key] += totals[key]
                delays += found
    return pooled, delays


def line(label, pooled, delays):
    cues, right = pooled["cues"], pooled["right"]
    timing = f"median {np.median(delays):+.0f} ms from release" if delays else "none"
    return (f"{label:<44} right {right / cues * 100:5.1f}%  wrong {pooled['wrong'] / cues * 100:4.1f}%  "
            f"other atom after a right latch {pooled['opposite'] / max(right, 1) * 100:5.1f}% ({timing})  "
            f"false double {pooled['false_double'] / max(right, 1) * 100:4.1f}%  "
            f"strays/10 min {pooled['stray'] / pooled['minutes'] * 10:5.1f}")


def main():
    sessions = replay.load_sessions()
    if "--double" in sys.argv:
        for label, decide in [
            ("tau 0.6, offsets", lambda p: eased_spine(p, 0.6, 0.5, 0.6, 3)),
            ("tau 0.7, offsets (shipped)", lambda p: eased_spine(p, 0.7, 0.5, 0.7, 3)),
            ("tau 0.7, second tip 0.6", lambda p: eased_spine(p, 0.7, 0.5, 0.6, 3)),
            ("tau 0.7, second tip 0.5", lambda p: eased_spine(p, 0.7, 0.5, 0.5, 3)),
            ("tau 0.7, second tip 0.6 in 2 windows", lambda p: eased_spine(p, 0.7, 0.5, 0.6, 2)),
            ("tau 0.7, second tip 0.7 in 2 windows", lambda p: eased_spine(p, 0.7, 0.5, 0.7, 2)),
        ]:
            print(line(label, *run(sessions, "covariance", False, decide)))
        return
    if "--offset" in sys.argv:
        tau = 0.6
        print(line("spine", *run(sessions, "covariance", False, lambda p: spine(p, tau))))
        for headroom in (0.5, 0.75):
            for neutral in (None, 0.5, tau):
                print(line(f"offset {headroom} headroom, 2 s decay, neutral {neutral}", *run(
                    sessions, "covariance", False, lambda p, h=headroom, n=neutral: offset_spine(p, tau, h, 0.8825, n))))
        return
    if "--neutral" in sys.argv:
        tau = 0.6
        print(line("spine", *run(sessions, "covariance", False, lambda p: spine(p, tau))))
        for low in (0.3, 0.4, 0.5):
            for windows in (1, 2):
                print(line(f"re-arm on neutral < {low} for {windows} window(s)", *run(
                    sessions, "covariance", False, lambda p, l=low, w=windows: neutral_rearm(p, tau, l, w))))
        return
    for kind in ("covariance", "band"):
        for tau in (0.6, 0.7):
            print(f"== {kind} features, tau {tau}")
            arms = [("spine", False, lambda p: spine(p, tau)),
                    ("model: return stroke labeled negative", True, lambda p: spine(p, tau))]
            for boost in (0.2, 0.35):
                for decay in (500, 1000, 2000):
                    arms.append((f"decaying tau +{boost} over {decay} ms", False,
                                 lambda p, b=boost, d=decay: spine(p, tau, b, d)))
            for lockout in (1000, 1500, 2000):
                arms.append((f"lockout {lockout} ms", False, lambda p, l=lockout: spine(p, tau, lockout_milliseconds=l)))
            arms.append(("model + decaying tau +0.2 over 1000 ms", True, lambda p: spine(p, tau, 0.2, 1000)))
            for label, return_negatives, decide in arms:
                print(line(label, *run(sessions, kind, return_negatives, decide)))


if __name__ == "__main__":
    main()
