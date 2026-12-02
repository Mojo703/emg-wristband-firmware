export interface GestureClass {
  readonly id: string;
  readonly label: string;
  readonly direction: 'forward' | 'back';
  readonly holdMs: number;
  readonly color: string;
}

export const GESTURE_CLASSES: readonly GestureClass[] = [
  { id: 'radial_deviation_held_one_second', label: 'Pole tip forward 1 s', direction: 'forward', holdMs: 1000, color: '#2ea043' },
  { id: 'radial_deviation_held_two_seconds', label: 'Pole tip forward 2 s', direction: 'forward', holdMs: 2000, color: '#1b7a8c' },
  { id: 'ulnar_deviation_held_one_second', label: 'Pole tip back 1 s', direction: 'back', holdMs: 1000, color: '#8957e5' },
  { id: 'ulnar_deviation_held_two_seconds', label: 'Pole tip back 2 s', direction: 'back', holdMs: 2000, color: '#bf3989' },
];

/** A movement's rhythm through a block. Each repetition rests, rises, holds
 * and falls; the three shares are of one repetition's length and the rest is
 * whatever they leave. */
export interface Pace {
  readonly repetitions: number;
  readonly riseShare: number;
  readonly holdShare: number;
  readonly fallShare: number;
}

export interface NegativeKind {
  readonly label: string;
  readonly instruction: string;
  /** Drawn for the wearer to follow; `null` for a block with no rhythm to it. */
  readonly pace: Pace | null;
  /** The CSS custom property holding this kind's block colour. */
  readonly colorProperty: string;
}

export const NEGATIVE_KINDS: readonly NegativeKind[] = [
  { label: 'static', instruction: 'Relax, hold pole comfortably.', pace: null, colorProperty: '--negative-static' },
  { label: 'grip', instruction: 'Squeeze about 5 times.', pace: { repetitions: 5, riseShare: 0.2, holdShare: 0.45, fallShare: 0.2 }, colorProperty: '--negative-grip' },
  { label: 'pole_plant', instruction: 'Pole plant about 5 times.', pace: { repetitions: 5, riseShare: 0.1, holdShare: 0, fallShare: 0.5 }, colorProperty: '--negative-pole-plant' },
  { label: 'arm_swing', instruction: 'Swing your arm about 15 times.', pace: { repetitions: 15, riseShare: 0.5, holdShare: 0, fallShare: 0.5 }, colorProperty: '--negative-arm-swing' },
  { label: 'grip_adjust', instruction: 'Adjust your grip about 10 times.', pace: null, colorProperty: '--negative-grip-adjust' },
];

/** What a direction's lane is called under the line, when each direction has one lane. */
export function laneLabel(direction: 'forward' | 'back'): string {
  return direction === 'forward' ? 'Forward gesture' : 'Back gesture';
}

/** A direction's arrow under the line, as an SVG path in a 24 by 24 box. */
export function laneArrow(direction: 'forward' | 'back'): string {
  return direction === 'forward' ? 'M12 20V4M5.5 10.5 12 4l6.5 6.5' : 'M12 4v16M5.5 13.5 12 20l6.5-6.5';
}

/** The colour a direction's lane and blocks are drawn in. */
export function laneColor(direction: 'forward' | 'back'): string {
  return GESTURE_CLASSES.find((gesture) => gesture.direction === direction)!.color;
}

export interface MapNote {
  readonly time_ms: number;
}

export interface Cue {
  readonly index: number;
  readonly classIndex: number;
  readonly startMs: number;
  readonly releaseMs: number;
}

export interface NegativeBlock {
  readonly kindIndex: number;
  readonly startMs: number;
  readonly endMs: number;
}

export interface Schedule {
  readonly cues: readonly Cue[];
  readonly negatives: readonly NegativeBlock[];
}

/** The longest repetition in a block is this many times its shortest. */
const LONGEST_TO_SHORTEST = 2.5;

const repetitionEnds = new WeakMap<NegativeBlock, readonly number[]>();

/** When each of the block's repetitions ends. Their lengths step evenly from
 * the shortest to the longest, in an order that is the same every time for
 * the same block. */
function endsOf(block: NegativeBlock, repetitions: number): readonly number[] {
  const known = repetitionEnds.get(block);
  if (known !== undefined) return known;
  const lengths = shuffled(
    Array.from({ length: repetitions }, (_, index) => 1 + (index / Math.max(1, repetitions - 1)) * (LONGEST_TO_SHORTEST - 1)),
    seededRandom(block.startMs + block.kindIndex),
  );
  const total = lengths.reduce((sum, length) => sum + length, 0);
  let end = block.startMs;
  const ends = lengths.map((length) => (end += (length / total) * (block.endMs - block.startMs)));
  repetitionEnds.set(block, ends);
  return ends;
}

const eased = (fraction: number): number => 0.5 - 0.5 * Math.cos(Math.PI * fraction);

/** How far into its movement the wearer should be at `atMs`, from 0 at rest
 * to 1 at the peak. Always 0 for a block without a pace. */
export function effortAt(block: NegativeBlock, atMs: number): number {
  const { pace } = NEGATIVE_KINDS[block.kindIndex]!;
  if (pace === null || atMs < block.startMs || atMs >= block.endMs) return 0;
  const ends = endsOf(block, pace.repetitions);
  const index = ends.findIndex((end) => atMs < end);
  if (index === -1) return 0;
  const startMs = ends[index - 1] ?? block.startMs;
  const share = (atMs - startMs) / (ends[index]! - startMs);
  const fallStarts = 1 - pace.fallShare;
  const holdStarts = fallStarts - pace.holdShare;
  const riseStarts = holdStarts - pace.riseShare;
  if (share < riseStarts) return 0;
  if (share < holdStarts) return eased((share - riseStarts) / pace.riseShare);
  if (share < fallStarts) return 1;
  return eased((1 - share) / pace.fallShare);
}

export interface SchedulePlan {
  readonly cueSegmentMs: number;
  readonly negativeBlockMs: number;
  readonly gapAfterReleaseMs: number;
  /** Rest after a negative block before the next cue may start. */
  readonly gapAfterNegativeMs: number;
  readonly firstCueNotBeforeMs: number;
}

export const DEFAULT_PLAN: SchedulePlan = {
  cueSegmentMs: 30_000,
  negativeBlockMs: 20_000,
  gapAfterReleaseMs: 1_000,
  gapAfterNegativeMs: 0,
  firstCueNotBeforeMs: 3_000,
};

export function seededRandom(seed: number): () => number {
  let state = seed >>> 0;
  return () => {
    state = (state + 0x6d2b79f5) >>> 0;
    let mixed = state;
    mixed = Math.imul(mixed ^ (mixed >>> 15), mixed | 1);
    mixed ^= mixed + Math.imul(mixed ^ (mixed >>> 7), mixed | 61);
    return ((mixed ^ (mixed >>> 14)) >>> 0) / 4_294_967_296;
  };
}

function shuffled<T>(items: readonly T[], random: () => number): T[] {
  const out = [...items];
  for (let index = out.length - 1; index > 0; index -= 1) {
    const other = Math.floor(random() * (index + 1));
    [out[index], out[other]] = [out[other]!, out[index]!];
  }
  return out;
}

export function buildSchedule(
  notes: readonly MapNote[],
  durationMs: number,
  seed: number,
  plan: SchedulePlan = DEFAULT_PLAN,
): Schedule {
  const random = seededRandom(seed);
  const kindOrder = shuffled(
    NEGATIVE_KINDS.map((_, index) => index),
    random,
  );
  const period = plan.cueSegmentMs + plan.negativeBlockMs;

  const negatives: NegativeBlock[] = [];
  for (let start = plan.cueSegmentMs; start < durationMs; start += period) {
    negatives.push({
      kindIndex: kindOrder[negatives.length % kindOrder.length]!,
      startMs: start,
      endMs: Math.min(start + plan.negativeBlockMs, durationMs),
    });
  }

  const cues: Cue[] = [];
  let cursor = plan.firstCueNotBeforeMs;
  for (const note of [...notes].sort((a, b) => a.time_ms - b.time_ms)) {
    if (note.time_ms < cursor) continue;
    const classIndex = Math.floor(random() * GESTURE_CLASSES.length);
    const releaseMs = note.time_ms + GESTURE_CLASSES[classIndex]!.holdMs;
    const segmentStart = Math.floor(note.time_ms / period) * period;
    const segmentEnd = segmentStart + plan.cueSegmentMs;
    if (segmentStart > 0 && note.time_ms < segmentStart + plan.gapAfterNegativeMs) continue;
    if (note.time_ms >= segmentEnd || releaseMs + plan.gapAfterReleaseMs > segmentEnd) continue;
    if (releaseMs > durationMs) continue;
    cues.push({ index: cues.length, classIndex, startMs: note.time_ms, releaseMs });
    cursor = releaseMs + plan.gapAfterReleaseMs;
  }
  return { cues, negatives };
}
