<script lang="ts">
  import { onDestroy, onMount } from 'svelte';
  import { connection } from '../band/connection.svelte.ts';
  import { TIP_BACK, TIP_FORWARD, gestureLabel } from '../band/protocol.ts';
  import radialDeviationAnimation from '../../assets/gestures/radial-deviation.gif';
  import ulnarDeviationAnimation from '../../assets/gestures/ulnar-deviation.gif';
  import { COMMAND_WINDOW_MS, Practice, STILLNESS_MS, type Feedback, type PracticeCommand } from './practice.ts';

  const { onDone, onRecalibrate }: { onDone: () => void; onRecalibrate: () => void } = $props();

  const TICK_MILLIS = 50;
  const GESTURES = [TIP_FORWARD, TIP_BACK];
  const ANIMATIONS: Record<number, string> = { [TIP_FORWARD]: radialDeviationAnimation, [TIP_BACK]: ulnarDeviationAnimation };
  const label = gestureLabel;
  const commandLabel = (command: PracticeCommand): string => `${label(command.gesture)}${command.double ? ' twice' : ''}`;
  const lower = (text: string): string => text.toLowerCase();

  const practice = new Practice(GESTURES, performance.now());
  let version = $state(0);
  let now = $state(performance.now());
  let timer: ReturnType<typeof setInterval> | null = null;

  const view = $derived.by(() => {
    void version;
    return {
      stage: practice.stage,
      prompt: practice.prompt,
      feedback: practice.feedback,
      progress: practice.progress,
      openedAt: practice.openedAt,
      struggling: practice.struggling,
      stillnessStartedAt: practice.stillnessStartedAt,
      waitUntil: practice.waitUntil,
      falseCommands: practice.falseCommands,
      heldBack: practice.heldBackWhileStill,
    };
  });

  function refresh(): void {
    version += 1;
  }

  const unsubscribe = connection.band.subscribe((event) => {
    if (event.kind !== 'gesture') return;
    practice.receive(event.event, performance.now());
    refresh();
  });

  function send(kind: 'practiceStart' | 'practiceEnd'): void {
    void connection.band.sendCalibration({ kind }).catch(() => undefined);
  }

  onMount(() => {
    send('practiceStart');
    timer = setInterval(() => {
      now = performance.now();
      practice.tick(now);
      refresh();
    }, TICK_MILLIS);
  });

  onDestroy(() => {
    if (timer !== null) clearInterval(timer);
    unsubscribe();
    send('practiceEnd');
  });

  function proceed(): void {
    practice.proceed(performance.now());
    refresh();
  }

  function keepTrying(): void {
    practice.keepTrying(performance.now());
    refresh();
  }

  function feedbackText(feedback: Feedback): string {
    switch (feedback.kind) {
      case 'right':
        return `Detected ${lower(commandLabel(feedback.detected))}`;
      case 'wrong':
        return `Detected ${lower(commandLabel(feedback.detected))}, expected ${lower(commandLabel(feedback.expected))}`;
      case 'moving':
        return 'Keep steady, your arm is moving too much.';
      case 'nothing':
        return 'Nothing detected';
    }
  }

  const tallies = $derived.by(() => {
    void version;
    return [false, true].flatMap((double) =>
      GESTURES.map((gesture) => ({ label: commandLabel({ gesture, double }), ...practice.tally({ gesture, double }) })),
    );
  });

  const windowFraction = $derived(view.openedAt === null ? 0 : Math.min(1, (now - view.openedAt) / COMMAND_WINDOW_MS));
</script>

<section class="practice">
  {#if view.struggling && view.prompt !== null}
    <p class="instruction">{commandLabel(view.prompt)}</p>
    <p>This one isn't registering reliably. Recalibrating may help.</p>
    <div class="row">
      <button class="oval-button" onclick={onRecalibrate}>Recalibrate</button>
      <button onclick={keepTrying}>Keep trying</button>
    </div>
  {:else if (view.stage === 'singles' || view.stage === 'doubles') && view.prompt !== null}
    {@render dots(view.progress.done, view.progress.total)}
    <p class="instruction">{commandLabel(view.prompt)}</p>
    {#if view.prompt.double}
      <div class="pair">
        <img class="animation" src={ANIMATIONS[view.prompt.gesture]} alt={label(view.prompt.gesture)} />
        <img class="animation" src={ANIMATIONS[view.prompt.gesture]} alt={label(view.prompt.gesture)} />
      </div>
    {:else}
      <img class="animation" src={ANIMATIONS[view.prompt.gesture]} alt={label(view.prompt.gesture)} />
    {/if}
    {#if view.waitUntil !== null}
      <p class="waiting">Wait {Math.max(1, Math.ceil((view.waitUntil - now) / 1000))} s before trying again</p>
    {:else if view.openedAt === null}
      {@render waiting()}
    {:else}
      <div class="window">
        <div class="window-fill" style={`width:${windowFraction * 100}%`}></div>
      </div>
    {/if}
  {:else if view.stage === 'doublesIntro'}
    <p class="instruction">Twice in a row</p>
    <p>
      A movement done twice is a different command. Make the second one within 2 seconds of the first, and close
      your hand on the pole in between. A bar shows the time left after the first one registers.
    </p>
    <button class="oval-button" onclick={proceed}>Continue</button>
  {:else if view.stage === 'stillnessIntro'}
    <p class="instruction">Stillness check</p>
    <p>
      For 30 seconds, move as you would while skiing: plant the pole, shift your grip, swing your arm. Make no
      commands. This only measures how often the band fires by mistake.
    </p>
    <button class="oval-button" onclick={proceed}>Start</button>
  {:else if view.stage === 'stillness' && view.stillnessStartedAt !== null}
    <p class="instruction">Keep moving, no commands</p>
    <p class="muted">{Math.max(0, Math.ceil((STILLNESS_MS - (now - view.stillnessStartedAt)) / 1000))} s left</p>
    <progress max={STILLNESS_MS} value={now - view.stillnessStartedAt}></progress>
  {:else if view.stage === 'done'}
    <p class="instruction">Practice complete</p>
    <table>
      <tbody>
        {#each tallies as row (row.label)}
          <tr>
            <td>{row.label}</td>
            <td>{row.right} of {row.attempts} tries</td>
          </tr>
        {/each}
        <tr>
          <td>Commands fired while moving</td>
          <td>{view.falseCommands}</td>
        </tr>
        {#if view.heldBack > 0}
          <tr>
            <td>Held back by the motion check</td>
            <td>{view.heldBack}</td>
          </tr>
        {/if}
      </tbody>
    </table>
    <button class="oval-button" onclick={onDone}>Done</button>
  {/if}

  {#if view.feedback !== null && !view.struggling && (view.stage === 'singles' || view.stage === 'doubles')}
    <p class="feedback" class:good={view.feedback.kind === 'right'} class:bad={view.feedback.kind !== 'right'}>
      <span class="icon" aria-hidden="true">{view.feedback.kind === 'right' ? '✓' : '✗'}</span>
      {feedbackText(view.feedback)}
    </p>
  {/if}
</section>

{#snippet waiting()}
  <p class="waiting"><span class="pulse" aria-hidden="true"></span>Waiting for your movement</p>
{/snippet}

{#snippet dots(done: number, total: number)}
  <div class="dots" role="progressbar" aria-valuemin="0" aria-valuemax={total} aria-valuenow={done}>
    {#each Array.from({ length: total }, (_, index) => index) as index (index)}
      <span class="dot" class:filled={index < done}></span>
    {/each}
  </div>
{/snippet}

<style>
  .practice {
    display: flex;
    flex-direction: column;
    gap: 8px;
  }
  .instruction {
    font-size: 1.6rem;
    font-weight: 600;
    text-align: center;
    margin: 0.5rem 0;
  }
  .animation {
    display: block;
    width: min(60vw, 220px);
    aspect-ratio: 1;
    object-fit: cover;
    border-radius: 14px;
    margin: 0 auto;
  }
  .pair {
    display: flex;
    gap: 8px;
    justify-content: center;
  }
  .pair .animation {
    width: min(42vw, 180px);
    margin: 0;
  }
  .window {
    position: relative;
    height: 12px;
    border-radius: 6px;
    background: var(--line);
    overflow: hidden;
    margin: 10px 0;
  }
  .waiting {
    display: flex;
    align-items: center;
    justify-content: center;
    gap: 10px;
    margin: 4px 0;
    font-weight: 500;
    color: var(--navy);
  }
  .pulse {
    width: 12px;
    height: 12px;
    border-radius: 50%;
    background: var(--navy);
    animation: pulse 1.2s ease-in-out infinite;
  }
  @keyframes pulse {
    0%,
    100% {
      transform: scale(0.7);
      opacity: 0.4;
    }
    50% {
      transform: scale(1.2);
      opacity: 1;
    }
  }
  .window-fill {
    height: 100%;
    background: var(--navy);
  }
  .good {
    color: var(--good);
  }
  .feedback {
    display: flex;
    align-items: center;
    gap: 8px;
    font-weight: 500;
  }
  .icon {
    font-size: 1.4rem;
    line-height: 1;
  }
  .dots {
    display: flex;
    justify-content: center;
    gap: 8px;
    margin-top: 4px;
  }
  .dot {
    width: 12px;
    height: 12px;
    border-radius: 50%;
    border: 2px solid var(--navy);
  }
  .dot.filled {
    background: var(--navy);
  }
  progress {
    width: 100%;
  }
  table {
    border-collapse: collapse;
  }
  td {
    padding: 0.25rem 0.75rem 0.25rem 0;
  }
</style>
