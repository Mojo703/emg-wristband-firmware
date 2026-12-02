<script lang="ts">
  // The game in small above the skier who plays it: blocks fall to the line
  // and the hand makes each one's gesture while the block is on it.
  import forwardFrames from '../../assets/gestures/pole-tip-forward.png';
  import backFrames from '../../assets/gestures/pole-tip-back.png';
  import Playfield from '../collect/Playfield.svelte';
  import { DEMO_MS, DEMO_SCHEDULE, handPose } from './gameDemo.ts';
  import { LAST_FRAME } from './steps.ts';

  /** Without motion: a block on the line and the hand making its gesture. */
  const STILL_AT_MS = DEMO_SCHEDULE.cues[0]!.startMs + 800;

  const reducedMotion = matchMedia('(prefers-reduced-motion: reduce)').matches;
  const began = performance.now();
  let at = $state(reducedMotion ? STILL_AT_MS : 0);
  const pose = $derived(handPose(DEMO_SCHEDULE, at));

  function advance(): void {
    if (!reducedMotion) at = (performance.now() - began) % DEMO_MS;
  }
</script>

<div class="demo">
  <Playfield schedule={DEMO_SCHEDULE} position={() => at} onFrame={advance} lanesByDirection compact />
  <div
    class="hand"
    role="img"
    aria-label="A skier from the side with a close-up of the hand, making each block's gesture as the block reaches the line"
    style:background-image={`url(${pose.direction === 'forward' ? forwardFrames : backFrames})`}
    style:background-position-y={`${(pose.frame / LAST_FRAME) * 100}%`}
  ></div>
</div>

<style>
  .demo {
    display: grid;
    gap: 8px;
  }
  /* One frame tall; the sheet stacks LAST_FRAME + 1 of them. */
  .hand {
    width: 66%;
    aspect-ratio: 786 / 440;
    justify-self: center;
    border: 1px solid var(--line);
    border-radius: 10px;
    background: #ffffff 0 0 / 100% 1300% no-repeat;
  }
  @media (prefers-color-scheme: dark) {
    .hand {
      filter: invert(0.88);
    }
  }
</style>
