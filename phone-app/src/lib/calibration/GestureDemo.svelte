<script lang="ts">
  import { TIP_FORWARD } from '../band/protocol.ts';
  import forwardFrames from '../../assets/gestures/pole-tip-forward.png';
  import backFrames from '../../assets/gestures/pole-tip-back.png';
  import { FRAME_COUNT, LAST_FRAME, playMs, playPose, stepPose, type DemoPose, type Step, type StepKind } from './steps.ts';

  const {
    gesture,
    steps,
    only = null,
    delayMs = 0,
    success = null,
    onSteps = null,
  }: {
    gesture: number;
    steps: readonly Step[];
    /** Play this one step, instead of them all. */
    only?: number | null;
    /** How long that one step waits before it starts. */
    delayMs?: number;
    /** Shown over the picture with a tick once the band has it right. */
    success?: string | null;
    /** Offered over the picture once the movement has played. */
    onSteps?: (() => void) | null;
  } = $props();

  /** How wide each step is drawn. The quick ones stay readable. */
  const WIDTH: Record<StepKind, number> = { move: 4, out: 3, wait: 5, in: 2, neutral: 5 };
  const reducedMotion = matchMedia('(prefers-reduced-motion: reduce)').matches;
  let elapsed = $state(0);
  let replays = $state(0);

  // A string, so the animation restarts when what it shows changes and not
  // each time the parent re-renders with the same values.
  const showing = $derived(`${gesture} ${steps.length} ${only}`);
  // The whole movement plays once and stops, so nobody tries to keep time with it.
  const lastsMs = $derived(only === null ? playMs(steps) : delayMs + steps[only]!.durationMs);
  $effect(() => {
    void showing;
    void replays;
    const lasts = lastsMs;
    elapsed = 0;
    if (reducedMotion) return;
    const began = performance.now();
    let request = requestAnimationFrame(function advance(now) {
      elapsed = now - began;
      if (elapsed < lasts) request = requestAnimationFrame(advance);
    });
    return () => cancelAnimationFrame(request);
  });

  const pose: DemoPose = $derived.by(() => {
    if (only !== null) return { step: only, ...stepPose(steps[only]!, reducedMotion ? Infinity : elapsed - delayMs) };
    // Without motion, show the pose that matters: tilted, fingers out.
    return reducedMotion ? { step: 2, fraction: 1, frame: LAST_FRAME } : playPose(steps, elapsed);
  });
  const played = $derived(pose.step === steps.length);
  const offersSteps = $derived(onSteps !== null && (played || (reducedMotion && only === null)));

  const playhead = $derived.by(() => {
    const widths = steps.map((step) => WIDTH[step.kind]);
    const before = widths.slice(0, Math.max(0, pose.step)).reduce((sum, width) => sum + width, 0);
    return (before + (widths[pose.step] ?? 0) * pose.fraction) / widths.reduce((sum, width) => sum + width, 0);
  });
</script>

<div class="picture">
  <div
    class="frames"
    role="img"
    aria-label="A skier from the side, with a close-up of the hand on the pole"
    style:background-image={`url(${gesture === TIP_FORWARD ? forwardFrames : backFrames})`}
    style:background-position-y={`${(pose.frame / (FRAME_COUNT - 1)) * 100}%`}
  ></div>
  {#if success !== null}
    <p class="over success">
      <svg viewBox="0 0 24 24" aria-hidden="true"><circle cx="12" cy="12" r="10" /><path d="M7 12.5l3.5 3.5L17 9" /></svg>
      {success}
    </p>
  {:else if played || offersSteps}
    <div class="over again">
      {#if played}
        <button onclick={() => (replays += 1)}>Play again</button>
      {/if}
      {#if offersSteps}
        <button onclick={onSteps}>Step by step</button>
      {/if}
    </div>
  {/if}
</div>
<!-- The whole gesture is one strip: a double is both halves, joined. -->
<ol class:twice={steps.length > 5}>
  {#each steps as step, index (index)}
    <li
      class:wait={step.kind === 'wait'}
      class:current={pose.step === index}
      class:passed={only === null && index < pose.step && !played}
      class:second={index === steps.length / 2 && steps.length > 5}
      style:flex-grow={WIDTH[step.kind]}
    >
      {step.short}
    </li>
  {/each}
  <li class="playhead" aria-hidden="true" class:away={played} style:left={`calc(${playhead} * (100% - 4px))`}></li>
</ol>

<style>
  .picture {
    position: relative;
  }
  /* One frame tall; the sheet stacks FRAME_COUNT of them. */
  .frames {
    aspect-ratio: 786 / 440;
    border: 1px solid var(--line);
    border-radius: 10px;
    background: #ffffff 0 0 / 100% 2600% no-repeat;
  }
  .over {
    position: absolute;
    inset: 0;
    display: grid;
    place-content: center;
    justify-items: center;
    gap: 4px;
    margin: 0;
  }
  /* Along the bottom edge, so the picture stays in view. */
  .again {
    grid-auto-flow: column;
    place-content: end center;
    gap: 8px;
    padding-bottom: 8px;
  }
  .again button {
    min-height: 36px;
    padding: 6px 12px;
    font-size: 0.9rem;
  }
  .success {
    border-radius: 10px;
    background: var(--surface);
    color: var(--good);
    font-size: 1.1rem;
    font-weight: 600;
  }
  .success svg {
    width: 96px;
    fill: currentColor;
  }
  .success path {
    stroke: var(--surface);
    stroke-width: 2.5;
    stroke-linecap: round;
    stroke-linejoin: round;
  }
  /* The step under way is solid, and the playhead is the hit line of the
     calibration game. */
  ol {
    position: relative;
    display: flex;
    margin: 0;
    padding: 0;
    list-style: none;
    border: 1px solid var(--line);
    border-radius: 10px;
    font-size: 0.75rem;
    white-space: nowrap;
  }
  ol.twice {
    font-size: 0.62rem;
  }
  li {
    flex-basis: 0;
    min-width: 0;
    padding: 10px 0;
  }
  li + li {
    border-left: 1px solid var(--line);
  }
  li.second {
    border-left: 3px solid var(--muted);
  }
  li:first-child {
    border-radius: 9px 0 0 9px;
  }
  li:nth-last-child(2) {
    border-radius: 0 9px 9px 0;
  }
  li.wait {
    color: var(--navy);
    font-weight: 600;
  }
  li.passed {
    background: var(--navy-tint);
  }
  li.current {
    background: var(--navy);
    color: #ffffff;
    font-weight: 600;
  }
  /* A marker on the top edge, clear of the labels. */
  li.playhead {
    position: absolute;
    top: -5px;
    height: 13px;
    width: 4px;
    padding: 0;
    border: 0;
    border-radius: 2px;
    background: var(--text);
  }
  @media (prefers-color-scheme: dark) {
    .frames {
      filter: invert(0.88);
    }
  }
</style>
