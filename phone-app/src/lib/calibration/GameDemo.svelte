<script lang="ts">
  // The game in small above the skier who plays it: blocks fall to the line
  // and the hand makes each one's gesture while the block is on it. It holds
  // still until the wearer asks to watch, then plays once.
  import forwardFrames from '../../assets/gestures/pole-tip-forward.png';
  import backFrames from '../../assets/gestures/pole-tip-back.png';
  import Playfield from '../collect/Playfield.svelte';
  import { DEMO_MS, DEMO_SCHEDULE, handPose } from './gameDemo.ts';
  import { FRAME_COUNT } from './steps.ts';

  const reducedMotion = matchMedia('(prefers-reduced-motion: reduce)').matches;
  let playedFrom = $state<number | null>(null);
  let watched = $state(false);
  let at = $state(0);
  const pose = $derived(handPose(DEMO_SCHEDULE, at));

  function advance(): void {
    if (playedFrom === null) return;
    const elapsed = performance.now() - playedFrom;
    if (elapsed < DEMO_MS) {
      at = elapsed;
      return;
    }
    playedFrom = null;
    at = 0;
  }

  function watch(): void {
    watched = true;
    playedFrom = performance.now();
  }
</script>

<!-- Faded while it waits, so the button over it is the thing to see. -->
<div class="demo">
  <div class="example" class:waiting={playedFrom === null && !reducedMotion}>
    <Playfield schedule={DEMO_SCHEDULE} position={() => at} onFrame={advance} lanesByDirection compact />
    <div
      class="hand"
      role="img"
      aria-label="A skier from the side with a close-up of the hand, making each block's gesture as the block reaches the line"
      style:background-image={`url(${pose.direction === 'forward' ? forwardFrames : backFrames})`}
      style:background-position-y={`${(pose.frame / (FRAME_COUNT - 1)) * 100}%`}
    ></div>
  </div>
  {#if playedFrom === null && !reducedMotion}
    <button class="watch" onclick={watch}>{watched ? 'Play again' : 'Watch an example'}</button>
  {/if}
</div>

<style>
  .demo {
    display: grid;
    place-items: center;
  }
  .demo > * {
    grid-area: 1 / 1;
  }
  .example {
    display: grid;
    gap: 8px;
    width: 100%;
    transition: opacity 200ms;
  }
  .example.waiting {
    opacity: 0.35;
  }
  /* One frame tall; the sheet stacks FRAME_COUNT of them. */
  .hand {
    width: 56%;
    aspect-ratio: 786 / 440;
    justify-self: center;
    border: 1px solid var(--line);
    border-radius: 10px;
    background: #ffffff 0 0 / 100% 2600% no-repeat;
  }
  /* Filled like the app's main buttons, and drawn above the faded example. */
  .watch {
    position: relative;
    z-index: 1;
    padding: 10px 20px;
    border-radius: 999px;
    border-color: var(--navy);
    background: var(--navy);
    color: #ffffff;
    font-weight: 500;
    box-shadow: 0 4px 12px rgba(0, 0, 0, 0.25);
  }
  @media (prefers-color-scheme: dark) {
    .hand {
      filter: invert(0.88);
    }
  }
</style>
