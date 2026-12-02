<script lang="ts">
  import { onMount } from 'svelte';
  import { GESTURE_CLASSES, NEGATIVE_KINDS, effortAt, laneArrow, laneColor, laneLabel, type NegativeBlock, type Schedule } from './schedule.ts';

  interface Props {
    schedule: Schedule;
    position: () => number | null;
    onFrame: () => void;
    /** One lane per direction, every hold length in it, rather than one per class. */
    lanesByDirection?: boolean;
    /** Draw the rhythm of a negative block that has one, for the wearer to follow. */
    paced?: boolean;
  }

  interface Lane {
    readonly direction: 'forward' | 'back';
    readonly label: string;
    readonly color: string;
  }

  let { schedule, position, onFrame, lanesByDirection = false, paced = false }: Props = $props();

  const DIRECTION_LANES: readonly Lane[] = (['forward', 'back'] as const).map((direction) => ({
    direction,
    label: laneLabel(direction),
    color: laneColor(direction),
  }));
  const laneList = $derived<readonly Lane[]>(lanesByDirection ? DIRECTION_LANES : GESTURE_CLASSES);
  const laneOf = (classIndex: number): number =>
    lanesByDirection ? (GESTURE_CLASSES[classIndex]!.direction === 'forward' ? 0 : 1) : classIndex;
  let canvas: HTMLCanvasElement;

  const LOOKAHEAD_MS = 3000;
  const HIT_LINE = 0.78;
  const PACE_PAST_MS = 1500;
  const PACE_AHEAD_MS = 4500;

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

  /** The block's movement as a line scrolling under a dot: the dot rises as
   * the wearer makes the movement and settles as they let go. */
  function drawPace(context: CanvasRenderingContext2D, block: NegativeBlock, at: number, width: number, hitY: number): void {
    const left = width * 0.08;
    const right = width * 0.92;
    const pixelsPerMs = (right - left) / (PACE_PAST_MS + PACE_AHEAD_MS);
    const nowX = left + PACE_PAST_MS * pixelsPerMs;
    const rest = hitY * 0.9;
    const rise = hitY * 0.18;
    const yAt = (atMs: number) => rest - effortAt(block, atMs) * rise;
    const trace = (from: number, to: number) => {
      context.beginPath();
      for (let x = from; x <= to; x += 2) context.lineTo(x, yAt(at + (x - nowX) / pixelsPerMs));
      context.stroke();
    };
    context.save();
    context.lineWidth = 3;
    context.lineJoin = 'round';
    context.globalAlpha = 0.3;
    trace(left, nowX);
    context.globalAlpha = 1;
    trace(nowX, right);
    context.beginPath();
    context.arc(nowX, yAt(at), 9, 0, 2 * Math.PI);
    context.fill();
    context.restore();
  }

  const ARROWS = { forward: new Path2D(laneArrow('forward')), back: new Path2D(laneArrow('back')) };

  /** A lane's arrow, `size` across and centred on the point. */
  function drawArrow(context: CanvasRenderingContext2D, direction: 'forward' | 'back', centreX: number, centreY: number, size: number): void {
    context.save();
    context.translate(centreX - size / 2, centreY - size / 2);
    context.scale(size / 24, size / 24);
    context.lineWidth = 2.5;
    context.lineCap = 'round';
    context.lineJoin = 'round';
    context.stroke(ARROWS[direction]);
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
    const hitY = height * HIT_LINE;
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
        const kind = NEGATIVE_KINDS[block.kindIndex]!;
        context.fillStyle = style.getPropertyValue(kind.colorProperty).trim() || line;
        context.fillRect(0, top, width, bottom - top);
        if (block.startMs > at) {
          context.fillStyle = text;
          context.textAlign = 'center';
          context.textBaseline = 'bottom';
          const size = Math.round(width * 0.06);
          context.font = `bold ${size}px system-ui`;
          const lines = wrap(context, kind.instruction, width * 0.9);
          lines.forEach((words, index) => {
            context.fillText(words, width / 2, bottom - 10 - (lines.length - 1 - index) * size * 1.25);
          });
        }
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
        context.globalAlpha = 1;
      }
    }

    context.fillStyle = text;
    context.fillRect(0, hitY - 2, width, 4);

    context.textAlign = 'center';
    context.textBaseline = 'middle';
    laneList.forEach((gesture, lane) => {
      const centre = lane * laneWidth + laneWidth / 2;
      context.strokeStyle = gesture.color;
      drawArrow(context, gesture.direction, centre, hitY + (height - hitY) * 0.35, Math.min(laneWidth * 0.3, 40));
      context.fillStyle = text;
      context.font = `${Math.round(Math.min(laneWidth * 0.13, 16))}px system-ui`;
      context.fillText(gesture.label, centre, hitY + (height - hitY) * 0.75);
    });

    const current = at === null ? undefined : schedule.negatives.find((block) => block.startMs <= at && at < block.endMs);
    if (current !== undefined && at !== null) {
      context.fillStyle = text;
      const size = Math.round(width * 0.075);
      context.font = `bold ${size}px system-ui`;
      const lines = wrap(context, NEGATIVE_KINDS[current.kindIndex]!.instruction, width * 0.9);
      lines.forEach((words, index) => {
        context.fillText(words, width / 2, hitY * 0.4 - (lines.length - 1 - index) * size * 1.25);
      });
      context.font = `${Math.round(width * 0.06)}px system-ui`;
      context.fillText(`${Math.ceil((current.endMs - at) / 1000)} s`, width / 2, hitY * 0.55);
      if (paced && NEGATIVE_KINDS[current.kindIndex]!.pace !== null) {
        context.strokeStyle = text;
        drawPace(context, current, at, width, hitY);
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

<canvas bind:this={canvas}></canvas>

<style>
  canvas {
    display: block;
    width: 100%;
    height: 70vh;
    background: var(--surface);
    border: 1px solid var(--line);
    border-radius: 10px;
  }
</style>
