#!/usr/bin/env python3
"""Turn a battery-test log into a voltage-to-percent table.

The log is what the battery-test firmware prints between its two
"battery log" marker lines; pasting the whole monitor capture is fine, the
script finds the markers. The run covers the top of the discharge curve; the
rest comes from a standard LiPo resting curve, shifted down by the voltage the
load costs, so the joined table reads the way the band measures: under load.

There is no multimeter, so two assumptions stand in for one:

- The run starts from a full charge, so the median of the first three rows is
  taken as --assume-start-millivolts (4200 by default when the flag is given),
  and every voltage in the log is scaled by that one gain.
- Current is constant, so the charge falls linearly in time from 100% to the
  percent the standard curve gives for the rested reading taken after the stop.

Standard library only; the plot needs matplotlib and is skipped without it.

    python battery_curve.py analyze log.csv --assume-start-millivolts 4200
"""

import argparse
import math
import pathlib
import statistics
import sys

BEGIN_MARKER = "===== battery log begin ====="
END_MARKER = "===== battery log end ====="
RESTED_PREFIX = "# rested_cell_millivolts="

# Approximate generic LiPo resting curve, (millivolts, percent), highest first.
# Cell-dependent: it is the same table as DISCHARGE_CURVE in
# opal-firmware/src/battery.rs, and only stands in where the run did not reach.
STANDARD_RESTING_CURVE = [
    (4200, 100),
    (4150, 95),
    (4110, 90),
    (4080, 85),
    (4020, 80),
    (3980, 75),
    (3950, 70),
    (3910, 65),
    (3870, 60),
    (3850, 55),
    (3840, 50),
    (3820, 45),
    (3800, 40),
    (3790, 35),
    (3770, 30),
    (3750, 25),
    (3730, 20),
    (3710, 15),
    (3690, 10),
    (3610, 5),
    (3270, 0),
]

MEASURED_PERCENT_STEP = 5
SMOOTHING_WINDOW = 9
CALIBRATION_ROWS = 3


class Row:
    def __init__(self, seconds, cell_millivolts, paired, stopped):
        self.seconds = seconds
        self.cell_millivolts = cell_millivolts
        self.paired = paired
        self.stopped = stopped


def read_log(path):
    """The rows, the rested reading the firmware stored (or None), and every
    warning line the firmware printed."""
    lines = pathlib.Path(path).read_text(encoding="utf-8", errors="replace").splitlines()
    lines = [line.strip() for line in lines]
    if BEGIN_MARKER in lines:
        start = len(lines) - 1 - lines[::-1].index(BEGIN_MARKER)
        end = next(
            (index for index in range(start, len(lines)) if lines[index] == END_MARKER),
            len(lines),
        )
        lines = lines[start + 1 : end]

    rows = []
    rested_millivolts = None
    notes = []
    header = None
    for line in lines:
        if line.startswith(RESTED_PREFIX):
            rested_millivolts = int(line[len(RESTED_PREFIX) :].split()[0])
        if line.startswith("#"):
            if "WARNING" in line or "INCOMPLETE" in line or "no rested" in line:
                notes.append(line)
            continue
        if line.startswith("seconds,"):
            header = line.split(",")
            continue
        if header is None or not line[:1].isdigit():
            continue
        values = dict(zip(header, line.split(",")))
        rows.append(
            Row(
                seconds=float(values["seconds"]),
                cell_millivolts=int(values["cell_millivolts"]),
                paired=values.get("paired") == "1",
                stopped=values.get("stopped") == "1",
            )
        )
    return rows, rested_millivolts, notes


def interpolate(x_values, y_values, x):
    """Linear interpolation along points whose x values run in either
    direction; clamps outside them."""
    pairs = list(zip(x_values, y_values))
    if pairs[0][0] > pairs[-1][0]:
        pairs.reverse()
    if x <= pairs[0][0]:
        return pairs[0][1]
    if x >= pairs[-1][0]:
        return pairs[-1][1]
    for (lower_x, lower_y), (upper_x, upper_y) in zip(pairs, pairs[1:]):
        if lower_x <= x <= upper_x:
            if upper_x == lower_x:
                return lower_y
            return lower_y + (upper_y - lower_y) * (x - lower_x) / (upper_x - lower_x)
    return pairs[-1][1]


def standard_percent_at(millivolts):
    return interpolate(
        [point[0] for point in STANDARD_RESTING_CURVE],
        [point[1] for point in STANDARD_RESTING_CURVE],
        millivolts,
    )


def moving_median(values, window):
    half = window // 2
    return [
        statistics.median(values[max(0, index - half) : index + half + 1])
        for index in range(len(values))
    ]


def clock(seconds):
    seconds = int(round(seconds))
    return f"{seconds // 3600}:{seconds // 60 % 60:02}:{seconds % 60:02}"


def is_strictly_falling(table):
    return all(
        lower[0] < upper[0] and lower[1] < upper[1] for upper, lower in zip(table, table[1:])
    )


def analyze(arguments):
    rows, rested_from_log, notes = read_log(arguments.log)
    if len(rows) < CALIBRATION_ROWS + 1:
        sys.exit(f"only {len(rows)} readings in {arguments.log}; nothing to fit")
    for note in notes:
        print(f"firmware note: {note}")

    first_rows = statistics.median(row.cell_millivolts for row in rows[:CALIBRATION_ROWS])
    if arguments.assume_start_millivolts is None:
        gain = 1.0
        print("gain: 1 (no --assume-start-millivolts, so the log is uncorrected)")
    else:
        gain = arguments.assume_start_millivolts / first_rows
        print(
            f"gain: {gain:.4f} (median of the first {CALIBRATION_ROWS} rows, {first_rows:.0f} mV, "
            f"taken as {arguments.assume_start_millivolts} mV)"
        )

    rested_raw = arguments.rested_millivolts or rested_from_log
    if rested_raw is None:
        sys.exit("no rested reading in the log; pass --rested-millivolts")
    rested_millivolts = rested_raw * gain

    times = [row.seconds - rows[0].seconds for row in rows]
    voltages = [row.cell_millivolts * gain for row in rows]
    smoothed = moving_median(voltages, SMOOTHING_WINDOW)
    runtime = times[-1]
    stopped_rows = [index for index, row in enumerate(rows) if row.stopped]

    print(f"readings: {len(rows)}, runtime {clock(runtime)}")
    print(f"start: {voltages[0]:.0f} mV, end: {voltages[-1]:.0f} mV (smoothed {smoothed[-1]:.0f} mV)")
    if stopped_rows:
        print(f"stop: at {clock(times[stopped_rows[-1]])}")
    else:
        print("stop: not marked in the log (the run was cut short, or is still going)")

    end_percent = standard_percent_at(rested_millivolts)
    used_milliamp_hours = (100 - end_percent) / 100 * arguments.usable_milliamp_hours
    print(
        f"rested reading: {rested_raw} mV raw, {rested_millivolts:.0f} mV corrected, "
        f"{end_percent:.1f}% on the standard curve"
    )
    print(
        f"charge used: {used_milliamp_hours:.0f} mAh of {arguments.usable_milliamp_hours:.0f} usable, "
        f"about {used_milliamp_hours / (runtime / 3600):.0f} mA average"
        if runtime > 0
        else ""
    )
    if end_percent >= 100 - MEASURED_PERCENT_STEP:
        sys.exit("the rested reading is still near full, so the run measured too little of the curve")

    # Constant current: percent falls linearly in time to the end percent.
    percents = [100 - (100 - end_percent) * time / runtime for time in times]
    last_loaded_millivolts = smoothed[-1]
    delta = last_loaded_millivolts - rested_millivolts

    lowest_measured = math.ceil(end_percent)
    steps = list(range(100, lowest_measured, -MEASURED_PERCENT_STEP))
    if steps[-1] != lowest_measured:
        steps.append(lowest_measured)
    measured = []
    for percent in steps:
        millivolts = interpolate(percents, smoothed, percent)
        if measured:
            millivolts = min(millivolts, measured[-1][0] - 1)
        measured.append((round(millivolts), percent))
    standard = [
        (round(millivolts + delta), percent)
        for millivolts, percent in STANDARD_RESTING_CURVE
        if percent < lowest_measured
    ]
    table = measured + standard

    print(f"P_end: {end_percent:.1f}%  V_end (last loaded, smoothed): {last_loaded_millivolts:.0f} mV")
    print(f"rested: {rested_millivolts:.0f} mV  delta (load drop): {delta:+.0f} mV")
    if not is_strictly_falling(table):
        print("WARNING: the joined table is not strictly falling; check the join below")
    table_voltages = [point[0] for point in table]
    table_percents = [point[1] for point in table]
    for percent in (20, 10):
        print(f"{percent}% at {interpolate(table_percents, table_voltages, percent):.0f} mV (loaded)")

    source = pathlib.Path(arguments.log).name
    print()
    print(
        f"/// From {source}: points down to {lowest_measured}% measured under load, gain {gain:.4f};"
    )
    print(f"/// below that the standard resting curve shifted by {delta:+.0f} mV (approximate).")
    print(f"const DISCHARGE_CURVE: [(u32, u8); {len(table)}] = [")
    for index, (millivolts, percent) in enumerate(table):
        kind = "measured" if index < len(measured) else "standard"
        print(f"    ({millivolts}, {percent}), // {kind}")
    print("];")
    print()
    print(
        f"// From {source}: points down to {lowest_measured}% measured under load; below that the"
    )
    print(f"// standard resting curve shifted by {delta:+.0f} mV (approximate).")
    print("export const DISCHARGE_CURVE = [")
    for index, (millivolts, percent) in enumerate(table):
        kind = "measured" if index < len(measured) else "standard"
        print(f"  [{millivolts}, {percent}], // {kind}")
    print("];")

    plot(arguments.log, times, voltages, smoothed, stopped_rows)


def plot(log, times, voltages, smoothed, stopped_rows):
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as pyplot
    except ImportError:
        print("\n(matplotlib not installed; no plot)")
        return
    hours = [time / 3600 for time in times]
    figure, axes = pyplot.subplots(figsize=(9, 5))
    axes.plot(hours, voltages, ".", markersize=3, alpha=0.4, label="reading")
    axes.plot(hours, smoothed, label="moving median")
    for index in stopped_rows:
        axes.axvline(hours[index], color="red", linestyle="--", label="stop")
    axes.set_xlabel("hours")
    axes.set_ylabel("cell millivolts (corrected)")
    axes.legend()
    axes.grid(True, alpha=0.3)
    output = pathlib.Path(log).with_name(pathlib.Path(log).stem + "-curve.png")
    figure.savefig(output, dpi=120, bbox_inches="tight")
    print(f"\nplot: {output}")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    commands = parser.add_subparsers(dest="command", required=True)
    analyze_parser = commands.add_parser("analyze", help="build the table from a log")
    analyze_parser.add_argument("log", help="the CSV, or a whole monitor capture")
    analyze_parser.add_argument(
        "--rested-millivolts",
        type=int,
        help="the rested reading, uncorrected; defaults to the one the firmware printed",
    )
    analyze_parser.add_argument(
        "--assume-start-millivolts",
        type=int,
        help="what the median of the first three rows really was (4200 for a full charge)",
    )
    analyze_parser.add_argument("--usable-milliamp-hours", type=float, default=900.0)
    arguments = parser.parse_args()
    if arguments.command == "analyze":
        analyze(arguments)


if __name__ == "__main__":
    main()
