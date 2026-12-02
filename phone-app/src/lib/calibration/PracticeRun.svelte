<script lang="ts">
  import { onDestroy, onMount } from 'svelte';
  import { connection } from '../band/connection.svelte.ts';
  import { TIP_BACK, TIP_FORWARD, type GestureEvent } from '../band/protocol.ts';
  import GestureDemo from './GestureDemo.svelte';
  import { COMMAND_WINDOW_MS, HINTS, Practice, STILLNESS_MS, commandLabel, commandPrompt, missFor, targetFor, type Feedback, type PracticeCommand } from './practice.ts';
  import StepsGuide from './StepsGuide.svelte';
  import { TONES, play } from '../sound.ts';
  import { gestureSteps } from './steps.ts';

  const {
    onDone,
    onRecalibrate,
    singlesGuided = false,
  }: {
    onDone: () => void;
    onRecalibrate: () => void;
    /** The wearer has just been through the steps guide before calibrating. */
    singlesGuided?: boolean;
  } = $props();

  const TICK_MILLIS = 50;
  const lower = (text: string): string => text.toLowerCase();
  const forward = (command: PracticeCommand): boolean => command.gesture === TIP_FORWARD;
  const tabLabel = (command: PracticeCommand): string => `${forward(command) ? 'Up' : 'Down'}${command.double ? ' twice' : ''}`;

  // svelte-ignore state_referenced_locally
  const practice = new Practice([TIP_FORWARD, TIP_BACK], singlesGuided);
  let version = $state(0);
  let now = $state(performance.now());
  let timer: ReturnType<typeof setInterval> | null = null;
  let unsubscribe = (): void => undefined;

  const view = $derived.by(() => {
    void version;
    const command = practice.command;
    const steps = gestureSteps(command);
    const hint = practice.hint;
    return {
      stage: practice.stage,
      index: practice.index,
      command,
      steps,
      feedback: practice.feedback,
      latchedAt: practice.latchedAt,
      succeeded: practice.succeededAt !== null,
      hint,
      offersRecalibration: practice.offersRecalibration,
      tallies: practice.commands.map((each, index) => ({ command: each, target: targetFor(each), ...practice.tally(index) })),
      stillnessStartedAt: practice.stillnessStartedAt,
      falseCommands: practice.falseCommands,
      heldBack: practice.heldBackWhileStill,
    };
  });

  /** Every way a try at this command can miss, each with the hint it would bring.
   * All of them sit in one stack, so the one that shows never changes the layout. */
  const misses = $derived<readonly { feedback: Feedback; hint: string | null }[]>([
    ...practice.commands
      .filter((detected) => detected !== view.command)
      .map((detected) => ({
        feedback: { kind: 'wrong' as const, detected, expected: view.command },
        hint: HINTS[missFor(view.command, detected)],
      })),
    { feedback: { kind: 'moving' }, hint: HINTS.moving },
    { feedback: { kind: 'nothing' }, hint: HINTS.nothing },
  ]);
  const current = $derived(view.tallies[view.index]!);
  const shows = (feedback: Feedback): boolean =>
    view.feedback !== null && !view.succeeded && feedbackText(feedback) === feedbackText(view.feedback);

  function act(change: () => void): void {
    change();
    version += 1;
  }

  let heard = { right: 0, attempts: 0 };

  /** Plays the sound for whatever the last event or tick decided. */
  function soundOutcome(): void {
    const tallies = practice.commands.map((_, index) => practice.tally(index));
    const right = tallies.reduce((sum, tally) => sum + tally.right, 0);
    const attempts = tallies.reduce((sum, tally) => sum + tally.attempts, 0);
    if (right > heard.right) {
      play(practice.tally(practice.index).right >= targetFor(practice.command) ? TONES.complete : TONES.right);
    } else if (attempts > heard.attempts) {
      play(TONES.miss);
    }
    heard = { right, attempts };
  }

  function receive(event: GestureEvent): void {
    practice.receive(event, performance.now());
    soundOutcome();
    version += 1;
  }

  function send(kind: 'practiceStart' | 'practiceEnd'): void {
    void connection.band.sendCalibration({ kind }).catch(() => undefined);
  }

  onMount(() => {
    unsubscribe = connection.band.subscribe((event) => {
      if (event.kind === 'gesture') receive(event.event);
    });
    send('practiceStart');
    timer = setInterval(() => {
      now = performance.now();
      practice.tick(now);
      soundOutcome();
      version += 1;
    }, TICK_MILLIS);
  });

  onDestroy(() => {
    if (timer !== null) clearInterval(timer);
    unsubscribe();
    send('practiceEnd');
  });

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
</script>

<section class="practice">
  {#if view.stage === 'guide'}
    {#key view.index}
      <StepsGuide command={view.command} doneLabel="Your turn" onPress={() => act(() => undefined)} onDone={() => act(() => practice.finishGuide())} />
    {/key}
  {:else if view.stage === 'turn'}
    <!-- The whole list, quietly; progress is shown for the current one only. -->
    <nav class="commands">
      {#each view.tallies as tally, index (index)}
        <button class:current={index === view.index} onclick={() => act(() => practice.choose(index))}>{tabLabel(tally.command)}</button>
      {/each}
    </nav>
    <div class="stack instruction">
      {#each practice.commands as command, index (index)}
        <p class:away={index !== view.index}>{commandPrompt(command)}</p>
      {/each}
    </div>
    <div class="dots" role="progressbar" aria-valuemin="0" aria-valuemax={current.target} aria-valuenow={current.right}>
      {#each { length: current.target }, done (done)}
        <span class="progress-dot" class:filled={done < current.right}></span>
      {/each}
    </div>
    <GestureDemo
      gesture={view.command.gesture}
      steps={view.steps}
      success={view.succeeded && view.feedback !== null ? feedbackText(view.feedback) : null}
      onSteps={() => act(() => practice.showSteps())}
    />
    <!-- Keeps its place whether or not it is offered. -->
    <div class="more">
      <button class:away={!view.offersRecalibration} onclick={onRecalibrate}>Recalibrate</button>
    </div>
    <div class="stack status">
      <p class="muted" class:away={view.feedback !== null || view.latchedAt !== null}>Copy the movement when you are ready.</p>
      <label class:away={view.latchedAt === null}>
        Gesture seen
        <progress max={COMMAND_WINDOW_MS} value={view.latchedAt === null ? 0 : now - view.latchedAt}></progress>
      </label>
      {#each misses as miss (feedbackText(miss.feedback))}
        <div class="miss" class:away={!shows(miss.feedback) || view.latchedAt !== null}>
          <p>{feedbackText(miss.feedback)}</p>
          {#if miss.hint !== null}
            <p class:away={view.hint === null}>{miss.hint}</p>
          {/if}
        </div>
      {/each}
    </div>
  {:else if view.stage === 'stillnessIntro'}
    <p class="instruction">Stillness check</p>
    <p>
      For 30 seconds, move as you would while skiing: plant the pole, shift your grip, swing your arm. Make no
      commands. This only measures how often the band fires by mistake.
    </p>
    <button class="oval-button" onclick={() => act(() => practice.proceed(performance.now()))}>Start</button>
  {:else if view.stage === 'stillness' && view.stillnessStartedAt !== null}
    <p class="instruction">Keep moving, no commands</p>
    <p class="muted">{Math.max(0, Math.ceil((STILLNESS_MS - (now - view.stillnessStartedAt)) / 1000))} s left</p>
    <progress max={STILLNESS_MS} value={now - view.stillnessStartedAt}></progress>
  {:else if view.stage === 'done'}
    <p class="instruction">Practice complete</p>
    <table>
      <tbody>
        {#each view.tallies as tally (tally.command)}
          <tr>
            <td>{commandLabel(tally.command)}</td>
            <td>{tally.right} of {tally.attempts} tries</td>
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
</section>

<style>
  .practice {
    display: flex;
    flex-direction: column;
    gap: 10px;
    text-align: center;
  }
  p {
    margin: 0;
    text-wrap: balance;
  }
  /* A miss is quieter than a success: amber, at normal weight. */
  .status {
    align-items: center;
  }
  .miss {
    display: grid;
    gap: 6px;
  }
  .miss > :first-child {
    color: var(--fair);
  }
  .more {
    display: flex;
  }
  .more button {
    min-height: 36px;
    padding: 6px 12px;
    font-size: 0.9rem;
  }
  .commands {
    display: flex;
  }
  .commands button {
    flex: 1;
    padding: 0;
    border: 0;
    border-bottom: 2px solid var(--line);
    border-radius: 0;
    background: none;
    color: var(--muted);
    font-size: clamp(0.62rem, 3vw, 0.75rem);
    white-space: nowrap;
  }
  .commands .current {
    border-color: var(--navy);
    color: var(--text);
    font-weight: 600;
  }
  .dots {
    display: flex;
    justify-content: center;
    gap: 12px;
  }
  .dots .progress-dot {
    width: 22px;
    height: 22px;
    border-width: 3px;
  }
  label {
    display: grid;
    gap: 4px;
    color: var(--text);
    font-weight: 500;
  }
  progress {
    width: 100%;
    height: 10px;
    accent-color: var(--navy);
  }
  table {
    text-align: left;
  }
  td {
    padding: 0.25rem 0.75rem 0.25rem 0;
  }
  td:last-child {
    white-space: nowrap;
  }
</style>
