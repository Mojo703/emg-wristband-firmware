<script lang="ts">
  import { onDestroy } from 'svelte';
  import GestureDemo from './GestureDemo.svelte';
  import { commandLabel, type PracticeCommand } from './practice.ts';
  import { REACTION_MS, gestureSteps } from './steps.ts';

  const {
    command,
    doneLabel,
    note = '',
    onDone,
    onPress = () => undefined,
  }: {
    command: PracticeCommand;
    /** What the last step's button says. */
    doneLabel: string;
    /** Shown after the last step's hint. */
    note?: string;
    onDone: () => void;
    /** Called on every button press, before it takes effect. */
    onPress?: () => void;
  } = $props();

  const TICK_MILLIS = 50;
  const steps = $derived(gestureSteps(command));
  let index = $state(0);
  let shownAt = $state(performance.now());
  let now = $state(performance.now());
  const timer = setInterval(() => (now = performance.now()), TICK_MILLIS);
  onDestroy(() => clearInterval(timer));

  const step = $derived(steps[index]!);
  const last = $derived(index === steps.length - 1);
  // How much of the wait is over; the button opens at 1. It runs on the same
  // clock as the timeline's playhead: both start once the reaction time is up.
  const waited = $derived(step.kind === 'wait' ? Math.min(1, Math.max(0, now - shownAt - REACTION_MS) / step.durationMs) : 1);

  function show(next: number): void {
    onPress();
    if (next === steps.length) {
      onDone();
      return;
    }
    index = next;
    shownAt = performance.now();
  }
</script>

<div class="guide">
  <p class="muted">{commandLabel(command)}</p>
  <div class="stack instruction">
    {#each steps as each, at (at)}
      <p class:away={at !== index}>{each.label}</p>
    {/each}
  </div>
  <GestureDemo gesture={command.gesture} {steps} only={index} delayMs={step.kind === 'wait' ? REACTION_MS : 0} />
  <div class="stack">
    {#each steps as each, at (at)}
      <p class:away={at !== index}>
        {each.hint}
        {#if at === steps.length - 1 && note !== ''}<span class="muted">{note}</span>{/if}
      </p>
    {/each}
  </div>
  <div class="pager">
    <button class="back" aria-label="Previous step" disabled={index === 0} onclick={() => show(index - 1)}>
      <svg viewBox="0 0 24 24" width="24" height="24" aria-hidden="true"><path d="M15.5 5l-7 7 7 7" /></svg>
    </button>
    <button class="oval-button fills next" style:--filled={`${waited * 100}%`} disabled={waited < 1} onclick={() => show(index + 1)}>
      {last ? doneLabel : 'Next'}
    </button>
  </div>
</div>

<style>
  .guide {
    display: flex;
    flex-direction: column;
    gap: 10px;
    text-align: center;
  }
  /* Narrower than the card, so the hint under it clears the buttons. */
  .guide :global(.picture) {
    width: 86%;
    align-self: center;
  }
  p {
    margin: 0;
    text-wrap: balance;
  }
  /* Previous and Next sit low on the screen, under the thumb and clear of the palm. */
  .pager {
    position: fixed;
    inset: auto 0 calc(var(--palm) + 8px);
    display: flex;
    gap: 8px;
    width: min(100% - 32px, 388px);
    margin: 0 auto;
  }
  .back {
    display: grid;
    place-items: center;
    flex: none;
    width: 64px;
    height: 64px;
    padding: 0;
    border-radius: 50%;
  }
  .next {
    flex: 1;
  }
  svg {
    fill: none;
    stroke: currentColor;
    stroke-width: 2.5;
    stroke-linecap: round;
    stroke-linejoin: round;
  }
</style>
