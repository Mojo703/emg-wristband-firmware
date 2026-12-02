<script lang="ts">
  import { onMount } from 'svelte';
  import { GESTURE_CLASSES, NEGATIVE_KINDS, effortAt, laneColor, laneLabel, type NegativeBlock, type Schedule } from './schedule.ts';

  interface Props {
    schedule: Schedule;
    position: () => number | null;
    onFrame: () => void;
    /** One lane per direction, every hold length in it, rather than one per class. */
    lanesByDirection?: boolean;
    /** Draw the rhythm of a negative block that has one, for the wearer to follow. */
    paced?: boolean;
    /** A small playfield, as a picture of the game and not the game. */
    compact?: boolean;
  }

  interface Lane {
    readonly direction: 'forward' | 'back';
    readonly label: string;
    readonly color: string;
  }

  let { schedule, position, onFrame, lanesByDirection = false, paced = false, compact = false }: Props = $props();

  const DIRECTION_LANES: readonly Lane[] = (['forward', 'back'] as const).map((direction) => ({
    direction,
    label: laneLabel(direction),
    color: laneColor(direction),
  }));
  const laneList = $derived<readonly Lane[]>(lanesByDirection ? DIRECTION_LANES : GESTURE_CLASSES);
  /** How many blocks came before each cue in its own lane. */
  const placeInLane = $derived.by(() => {
    const seen = new Map<number, number>();
    return new Map(
      schedule.cues.map((cue) => {
        const lane = laneOf(cue.classIndex);
        const before = seen.get(lane) ?? 0;
        seen.set(lane, before + 1);
        return [cue.index, before];
      }),
    );
  });
  const laneOf = (classIndex: number): number =>
    lanesByDirection ? (GESTURE_CLASSES[classIndex]!.direction === 'forward' ? 0 : 1) : classIndex;
  let canvas: HTMLCanvasElement;

  const LOOKAHEAD_MS = 3000;
  /** How far down the playfield the line sits. The small one leaves more room under it for its labels. */
  const HIT_LINE = 0.78;
  const COMPACT_HIT_LINE = 0.7;
  const PACE_PAST_MS = 1500;
  const PACE_AHEAD_MS = 4500;
  /** How long a negative block's instruction takes to come to full size once the block reaches the line, and to fade as it ends. */
  const FADE_MS = 300;
  /** How much of the pace line's width fades out at each end. */
  const PACE_EDGE = 0.2;

  /** 0 to 1 with a soft start and finish, from a fraction held to that range. */
  function smooth(fraction: number): number {
    const held = Math.min(1, Math.max(0, fraction));
    return held * held * (3 - 2 * held);
  }

  /** Break `text` into lines no wider than `maxWidth` in the context's font. */
  function wrap(context: CanvasRenderingContext2D, text: string, maxWidth: number): string[] {
    const lines: string[] = [];
    let current = '';
    for (const word of text.split(' ')) {
      const longer = current === '' ? word : `${current} ${word}`;
      if (current !== '' && context.measureText(longer).width > maxWidth) {
        lines.push(current);
        current = word;
      } else {
        current = longer;
      }
    }
    lines.push(current);
    return lines;
  }

  /** `color` at `alpha`, as a gradient stop. The canvas hands an opaque colour back as #rrggbb; any other is used as it is. */
  function faded(context: CanvasRenderingContext2D, color: string, alpha: number): string {
    context.fillStyle = color;
    const hex = String(context.fillStyle);
    if (!/^#[0-9a-f]{6}$/i.test(hex)) return color;
    const [red, green, blue] = [1, 3, 5].map((start) => parseInt(hex.slice(start, start + 2), 16));
    return `rgba(${red}, ${green}, ${blue}, ${alpha})`;
  }

  /** The block's movement as a line scrolling under a dot: the dot leaves its
   * rest as the wearer makes the movement and returns as they let go. The line fades
   * in at the right and out at the left, and is fainter once it has passed the dot. */
  function drawPace(
    context: CanvasRenderingContext2D,
    block: NegativeBlock,
    at: number,
    width: number,
    hitY: number,
    color: string,
    strength: number,
  ): void {
    const left = width * 0.08;
    const right = width * 0.92;
    const pixelsPerMs = (right - left) / (PACE_PAST_MS + PACE_AHEAD_MS);
    const nowX = left + PACE_PAST_MS * pixelsPerMs;
    const low = hitY * 0.9;
    const span = hitY * 0.18;
    const downward = NEGATIVE_KINDS[block.kindIndex]!.pace?.downward ?? false;
    const yAt = (atMs: number) => (downward ? low - span + effortAt(block, atMs) * span : low - effortAt(block, atMs) * span);
    const passed = PACE_PAST_MS / (PACE_PAST_MS + PACE_AHEAD_MS);
    context.save();
    const fade = context.createLinearGradient(left, 0, right, 0);
    fade.addColorStop(0, faded(context, color, 0));
    fade.addColorStop(Math.min(PACE_EDGE, passed), faded(context, color, 0.3 * strength));
    fade.addColorStop(passed, faded(context, color, 0.3 * strength));
    fade.addColorStop(passed, faded(context, color, strength));
    fade.addColorStop(1 - PACE_EDGE, faded(context, color, strength));
    fade.addColorStop(1, faded(context, color, 0));
    context.strokeStyle = fade;
    context.lineWidth = 3;
    context.lineJoin = 'round';
    context.beginPath();
    for (let x = left; x <= right; x += 2) context.lineTo(x, yAt(at + (x - nowX) / pixelsPerMs));
    context.stroke();
    context.fillStyle = color;
    context.globalAlpha = strength;
    context.beginPath();
    context.arc(nowX, yAt(at), 9, 0, 2 * Math.PI);
    context.fill();
    context.restore();
  }

  /** A lane's arrow in a 24 by 24 box: a swipe from the first point to the
   * last, bent toward the middle one. It is the path the fingertips take
   * about the wrist, seen from the side with the hand pointing right: up and
   * back for forward, down and back for back. */
  const SWIPES = {
    forward: [13, 21, 18, 13, 13, 6],
    back: [13, 3, 18, 11, 13, 18],
  } as const;
  /** How long the arrow on a gesture block takes to swipe, hold and fade. */
  const SWIPE_MS = 2000;
  /** The arrow on a block is a reminder: faint on a lane's first blocks, and fainter still after them. */
  const SWIPE_STRENGTH = 0.5;
  const SWIPE_FAINTEST = 0.1;
  const SWIPE_FULL_BLOCKS = 2;

  /** `direction`'s swipe, `size` across and centred on the point, drawn as far
   * along its curve as `drawn` with its head at the tip. */
  function drawSwipe(
    context: CanvasRenderingContext2D,
    direction: 'forward' | 'back',
    centreX: number,
    centreY: number,
    size: number,
    drawn = 1,
    weight = 2.5,
  ): void {
    const [fromX, fromY, towardX, towardY, toX, toY] = SWIPES[direction];
    const part = (from: number, to: number) => from + (to - from) * drawn;
    const bendX = part(fromX, towardX);
    const bendY = part(fromY, towardY);
    const tipX = part(bendX, part(towardX, toX));
    const tipY = part(bendY, part(towardY, toY));
    const heading = Math.atan2(tipY - bendY, tipX - bendX);
    context.save();
    context.translate(centreX - size / 2, centreY - size / 2);
    context.scale(size / 24, size / 24);
    const aheadX = Math.cos(heading);
    const aheadY = Math.sin(heading);
    context.lineWidth = weight;
    context.beginPath();
    context.moveTo(fromX, fromY);
    context.quadraticCurveTo(bendX, bendY, tipX, tipY);
    context.stroke();
    // A solid head carries on from where the line stops.
    context.fillStyle = context.strokeStyle;
    context.beginPath();
    context.moveTo(tipX + 5 * aheadX, tipY + 5 * aheadY);
    context.lineTo(tipX - 3.4 * aheadY, tipY + 3.4 * aheadX);
    context.lineTo(tipX + 3.4 * aheadY, tipY - 3.4 * aheadX);
    context.fill();
    context.restore();
  }

  function draw(context: CanvasRenderingContext2D, width: number, height: number, at: number | null): void {
    const style = getComputedStyle(canvas);
    const text = style.getPropertyValue('--text').trim() || '#000';
    const muted = style.getPropertyValue('--muted').trim() || '#666';
    const line = style.getPropertyValue('--line').trim() || '#ccc';
    context.clearRect(0, 0, width, height);
    const lanes = laneList.length;
    const laneWidth = width / lanes;
    const hitY = height * (compact ? COMPACT_HIT_LINE : HIT_LINE);
    const pixelsPerMs = hitY / LOOKAHEAD_MS;
    const yOf = (ms: number) => hitY - (ms - (at ?? 0)) * pixelsPerMs;

    context.strokeStyle = line;
    context.lineWidth = 1;
    for (let lane = 1; lane < lanes; lane += 1) {
      context.beginPath();
      context.moveTo(lane * laneWidth, 0);
      context.lineTo(lane * laneWidth, hitY);
      context.stroke();
    }

    if (at !== null) {
      for (const block of schedule.negatives) {
        if (block.endMs < at - 500 || block.startMs > at + LOOKAHEAD_MS) continue;
        const top = Math.max(0, yOf(block.endMs));
        const bottom = Math.min(hitY, yOf(block.startMs));
        if (bottom <= top) continue;
        context.fillStyle = style.getPropertyValue(NEGATIVE_KINDS[block.kindIndex]!.colorProperty).trim() || line;
        context.fillRect(0, top, width, bottom - top);
      }
      for (const cue of schedule.cues) {
        if (cue.releaseMs < at - 300 || cue.startMs > at + LOOKAHEAD_MS) continue;
        const lane = laneList[laneOf(cue.classIndex)]!;
        const top = yOf(cue.releaseMs);
        const bottom = Math.min(yOf(cue.startMs), hitY);
        const active = cue.startMs <= at && at < cue.releaseMs;
        context.fillStyle = lane.color;
        context.globalAlpha = active ? 1 : 0.8;
        context.fillRect(laneOf(cue.classIndex) * laneWidth + 6, top, laneWidth - 12, Math.max(0, bottom - top));
        // The block's arrow swipes the way to move, holds, fades, and swipes again.
        const shownTop = Math.max(0, top);
        const size = Math.min((bottom - shownTop) * 0.7, laneWidth * 0.28, 44);
        if (size >= 14) {
          const cycle = (at % SWIPE_MS) / SWIPE_MS;
          context.strokeStyle = '#ffffff';
          const strength = (placeInLane.get(cue.index) ?? 0) < SWIPE_FULL_BLOCKS ? SWIPE_STRENGTH : SWIPE_FAINTEST;
          context.globalAlpha = strength * smooth((1 - cycle) / 0.3);
          drawSwipe(context, lane.direction, laneOf(cue.classIndex) * laneWidth + laneWidth / 2, (shownTop + bottom) / 2, size, 0.25 + 0.75 * smooth(cycle / 0.45), 2);
        }
        context.globalAlpha = 1;
      }
    }

    context.fillStyle = text;
    context.fillRect(0, hitY - 2, width, 4);

    context.textAlign = 'center';
    context.textBaseline = 'middle';
    const under = height - hitY;
    laneList.forEach((gesture, lane) => {
      const centre = lane * laneWidth + laneWidth / 2;
      context.strokeStyle = gesture.color;
      drawSwipe(context, gesture.direction, centre, hitY + under * 0.35, Math.min(laneWidth * 0.3, 40, under * 0.5));
      context.fillStyle = text;
      context.font = `${Math.round(Math.min(laneWidth * 0.13, 16, under * 0.34))}px system-ui`;
      context.fillText(gesture.label, centre, hitY + under * 0.75);
    });

    // A negative block's instruction rides in on the block's leading edge,
    // stops where it will rest, and comes to full size when the block reaches
    // the line. The countdown and the pace come in with it, and all three
    // fade as the block ends.
    const block = at === null ? undefined : schedule.negatives.find((each) => at < each.endMs && each.startMs <= at + LOOKAHEAD_MS);
    if (block !== undefined && at !== null) {
      const kind = NEGATIVE_KINDS[block.kindIndex]!;
      const arrived = smooth((at - block.startMs) / FADE_MS);
      const staying = smooth((block.endMs - at) / FADE_MS);
      context.font = `bold ${Math.round(width * 0.075)}px system-ui`;
      const lines = wrap(context, kind.instruction, width * 0.9);
      const size = width * (0.06 + 0.015 * arrived);
      const lastLineY = Math.min(yOf(block.startMs) - 10 - size / 2, hitY * 0.4);
      context.fillStyle = text;
      context.font = `bold ${size}px system-ui`;
      context.globalAlpha = (0.55 + 0.45 * arrived) * staying;
      lines.forEach((words, index) => {
        context.fillText(words, width / 2, lastLineY - (lines.length - 1 - index) * size * 1.25);
      });
      context.globalAlpha = arrived * staying;
      context.font = `${Math.round(width * 0.06)}px system-ui`;
      context.fillText(`${Math.ceil((block.endMs - at) / 1000)} s`, width / 2, hitY * 0.55);
      context.globalAlpha = 1;
      if (paced && kind.pace !== null && arrived > 0) {
        drawPace(context, block, at, width, hitY, text, arrived * staying);
      }
    } else if (at === null) {
      context.fillStyle = muted;
      context.font = `${Math.round(width * 0.06)}px system-ui`;
      context.fillText('Get ready', width / 2, hitY * 0.45);
    }
  }

  onMount(() => {
    const context = canvas.getContext('2d')!;
    let frame = 0;
    const loop = () => {
      onFrame();
      const ratio = window.devicePixelRatio || 1;
      const width = canvas.clientWidth;
      const height = canvas.clientHeight;
      if (canvas.width !== Math.round(width * ratio) || canvas.height !== Math.round(height * ratio)) {
        canvas.width = Math.round(width * ratio);
        canvas.height = Math.round(height * ratio);
      }
      context.setTransform(ratio, 0, 0, ratio, 0, 0);
      draw(context, width, height, position());
      frame = requestAnimationFrame(loop);
    };
    frame = requestAnimationFrame(loop);
    return () => cancelAnimationFrame(frame);
  });
</script>

<canvas bind:this={canvas} class:compact></canvas>

<style>
  canvas {
    display: block;
    width: 100%;
    height: var(--playfield-height, 70vh);
    background: var(--surface);
    border: 1px solid var(--line);
    border-radius: 10px;
  }
  canvas.compact {
    height: 100px;
  }
</style>
