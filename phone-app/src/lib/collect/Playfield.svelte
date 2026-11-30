<script lang="ts">
  import { onMount } from 'svelte';
  import { TIP_BACK, TIP_FORWARD, gestureLabel } from '../band/protocol.ts';
  import { GESTURE_CLASSES, NEGATIVE_KINDS, laneColor, type Schedule } from './schedule.ts';

  interface Props {
    schedule: Schedule;
    position: () => number | null;
    onFrame: () => void;
    /** One lane per direction, every hold length in it, rather than one per class. */
    lanesByDirection?: boolean;
  }

  interface Lane {
    readonly direction: 'forward' | 'back';
    readonly label: string;
    readonly color: string;
  }

  let { schedule, position, onFrame, lanesByDirection = false }: Props = $props();

  const DIRECTION_LANES: readonly Lane[] = (['forward', 'back'] as const).map((direction) => ({
    direction,
    label: gestureLabel(direction === 'forward' ? TIP_FORWARD : TIP_BACK),
    color: laneColor(direction),
  }));
  const laneList = $derived<readonly Lane[]>(lanesByDirection ? DIRECTION_LANES : GESTURE_CLASSES);
  const laneOf = (classIndex: number): number =>
    lanesByDirection ? (GESTURE_CLASSES[classIndex]!.direction === 'forward' ? 0 : 1) : classIndex;
  let canvas: HTMLCanvasElement;

  const LOOKAHEAD_MS = 3000;
  const HIT_LINE = 0.78;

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
      context.fillStyle = gesture.color;
      context.font = `bold ${Math.round(laneWidth * 0.32)}px system-ui`;
      context.fillText(gesture.direction === 'forward' ? '↑' : '↓', centre, hitY + (height - hitY) * 0.35);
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
