<script lang="ts">
  import { onDestroy } from 'svelte';
  import { connection } from '../band/connection.svelte.ts';
  import GestureDemo from '../calibration/GestureDemo.svelte';
  import { COMMAND_WINDOW_MS, commandLabel, type PracticeCommand } from '../calibration/practice.ts';
  import { gestureSteps } from '../calibration/steps.ts';
  import {
    PASS_FRACTION,
    VERIFY_COMMANDS,
    VERIFY_SEED,
    Verification,
    loadRuns,
    sameCommand,
    saveRun,
    score,
    type Feedback,
    type VerifyRecord,
  } from '../calibration/verify.ts';

  const { back }: { back: () => void } = $props();

  const TICK_MILLIS = 50;
  const lower = (text: string): string => text.toLowerCase();
  const percent = (fraction: number | null): string => (fraction === null ? '--' : `${Math.round(fraction * 100)}%`);

  let wearer = $state('');
  let runs = $state(loadRuns());
  let shown = $state<VerifyRecord | null>(null);
  let verification: Verification | null = null;
  let record: VerifyRecord | null = null;
  let version = $state(0);
  let now = $state(performance.now());
  let timer: ReturnType<typeof setInterval> | null = null;
  let unsubscribe = (): void => undefined;
  let sound: AudioContext | null = null;
  let lastFeedback: Feedback | null = null;

  const view = $derived.by(() => {
    void version;
    if (verification === null) return null;
    const expected = verification.expected;
    return {
      index: verification.index,
      total: verification.schedule.length,
      expected,
      steps: gestureSteps(expected),
      feedback: verification.feedback,
      latchedAt: verification.latchedAt,
    };
  });

  const missTexts = (expected: PracticeCommand): string[] => [
    ...VERIFY_COMMANDS.filter((detected) => !sameCommand(detected, expected)).map((detected) =>
      feedbackText({ kind: 'wrong', detected, expected }),
    ),
    feedbackText({ kind: 'moving' }),
    feedbackText({ kind: 'nothing' }),
  ];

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

  function play(notes: readonly number[], loudness: number): void {
    if (sound === null) return;
    for (const [index, hertz] of notes.entries()) {
      const starts = sound.currentTime + index * 0.11;
      const oscillator = sound.createOscillator();
      const gain = sound.createGain();
      oscillator.frequency.value = hertz;
      gain.gain.setValueAtTime(0, starts);
      gain.gain.linearRampToValueAtTime(loudness, starts + 0.02);
      gain.gain.exponentialRampToValueAtTime(0.001, starts + 0.5);
      oscillator.connect(gain).connect(sound.destination);
      oscillator.start(starts);
      oscillator.stop(starts + 0.5);
    }
  }

  function afterChange(): void {
    if (verification === null || record === null) return;
    const feedback = verification.feedback;
    if (feedback !== null && feedback !== lastFeedback) {
      if (feedback.kind === 'right') play([523.25, 783.99], 0.12);
      else play([196], 0.06);
    }
    lastFeedback = feedback;
    const changed = verification.attempts.length !== record.attempts.length || verification.strays !== record.strays;
    if (changed || (verification.finished && !record.finished)) {
      record = { ...record, attempts: [...verification.attempts], strays: verification.strays, finished: verification.finished };
      saveRun(record);
      runs = loadRuns();
    }
    if (verification.finished) {
      shown = record;
      stop();
    }
    version += 1;
  }

  function sendPractice(kind: 'practiceStart' | 'practiceEnd'): void {
    void connection.band.sendCalibration({ kind }).catch(() => undefined);
  }

  function start(): void {
    sound ??= new AudioContext();
    const startedAt = new Date();
    verification = new Verification(performance.now());
    lastFeedback = null;
    record = {
      id: startedAt.toISOString(),
      wearer: wearer.trim(),
      startedAt: startedAt.toISOString(),
      sensitivity: connection.settings?.sensitivity ?? null,
      seed: VERIFY_SEED,
      finished: false,
      attempts: [],
      strays: 0,
    };
    saveRun(record);
    runs = loadRuns();
    unsubscribe = connection.band.subscribe((event) => {
      if (event.kind === 'gesture' && verification !== null) {
        verification.receive(event.event, performance.now());
        afterChange();
      }
    });
    sendPractice('practiceStart');
    timer = setInterval(() => {
      if (verification === null) return;
      now = performance.now();
      verification.tick(now);
      afterChange();
    }, TICK_MILLIS);
    version += 1;
  }

  function stop(): void {
    if (timer !== null) clearInterval(timer);
    timer = null;
    if (verification !== null) {
      unsubscribe();
      unsubscribe = () => undefined;
      sendPractice('practiceEnd');
    }
    verification = null;
    record = null;
    version += 1;
  }

  function leave(): void {
    if (verification !== null) stop();
    else if (shown !== null) shown = null;
    else back();
  }

  onDestroy(stop);

  function when(iso: string): string {
    return new Date(iso).toLocaleString(undefined, { month: 'short', day: 'numeric', hour: '2-digit', minute: '2-digit' });
  }
</script>

<main class="shell">
  <div class="screen-header">
    <button onclick={leave}>Back</button>
    <h1 class="title">Verify</h1>
  </div>

  {#if view !== null}
    <div class="dots" role="progressbar" aria-valuemin="0" aria-valuemax={view.total} aria-valuenow={view.index}>
      {#each { length: view.total }, done (done)}
        <span class="progress-dot" class:filled={done < view.index}></span>
      {/each}
    </div>
    <div class="stack instruction">
      {#each VERIFY_COMMANDS as command (commandLabel(command))}
        <p class:away={!sameCommand(command, view.expected)}>{commandLabel(command)}</p>
      {/each}
    </div>
    <GestureDemo
      gesture={view.expected.gesture}
      steps={view.steps}
      success={view.feedback?.kind === 'right' ? feedbackText(view.feedback) : null}
    />
    <div class="stack status">
      <p class="muted" class:away={view.feedback !== null || view.latchedAt !== null}>Make the movement when you are ready.</p>
      <label class:away={view.latchedAt === null}>
        Gesture seen
        <progress max={COMMAND_WINDOW_MS} value={view.latchedAt === null ? 0 : now - view.latchedAt}></progress>
      </label>
      {#each missTexts(view.expected) as text (text)}
        <p class="miss" class:away={view.latchedAt !== null || view.feedback === null || view.feedback.kind === 'right' || feedbackText(view.feedback) !== text}>
          {text}
        </p>
      {/each}
    </div>
  {:else if shown !== null}
    {@const total = score(shown.attempts)}
    <p class="instruction">{shown.wearer}</p>
    <p class="muted">{when(shown.startedAt)}{shown.finished ? '' : ', stopped early'}</p>
    <table>
      <tbody>
        {#each VERIFY_COMMANDS as command (commandLabel(command))}
          {@const each = score(shown.attempts, command)}
          <tr>
            <td>{commandLabel(command)}</td>
            <td>{each.right} of {each.right + each.wrong} right</td>
          </tr>
        {/each}
        <tr class="total">
          <td>Total</td>
          <td>{total.right} of {total.right + total.wrong} right, {percent(total.fraction)}</td>
        </tr>
        <tr>
          <td>R1 at {percent(PASS_FRACTION)}</td>
          <td class:good={total.passes} class:fair={!total.passes}>{total.passes ? 'Pass' : 'Not met'}</td>
        </tr>
        <tr>
          <td>Nothing detected, tried again</td>
          <td>{shown.attempts.reduce((sum, attempt) => sum + attempt.nothingDetected, 0)}</td>
        </tr>
        <tr>
          <td>Held back by the motion check</td>
          <td>{shown.attempts.reduce((sum, attempt) => sum + attempt.heldBack, 0)}</td>
        </tr>
        <tr>
          <td>Commands between attempts</td>
          <td>{shown.strays}</td>
        </tr>
      </tbody>
    </table>
  {:else}
    <label class="wearer">
      Wearer
      <input type="text" bind:value={wearer} autocomplete="off" />
    </label>
    <p class="muted">Calibrate first. Then make each movement the screen asks for, 40 in all.</p>
    <button class="oval-button" disabled={!connection.connected || wearer.trim() === ''} onclick={start}>Start</button>
    {#if runs.length > 0}
      <ul class="runs">
        {#each runs as run (run.id)}
          {@const total = score(run.attempts)}
          <li>
            <button onclick={() => (shown = run)}>
              <span>{run.wearer}</span>
              <span class="muted">{when(run.startedAt)}</span>
              <span>{percent(total.fraction)}</span>
            </button>
          </li>
        {/each}
      </ul>
    {/if}
  {/if}
</main>

<style>
  p {
    margin: 0;
    text-wrap: balance;
  }
  .instruction,
  .status {
    text-align: center;
    justify-items: center;
  }
  .miss {
    color: var(--fair);
  }
  .dots {
    display: grid;
    grid-template-columns: repeat(10, auto);
    justify-content: center;
    gap: 6px;
  }
  .status label {
    display: grid;
    gap: 4px;
    width: 100%;
    color: var(--text);
    font-weight: 500;
  }
  progress {
    width: 100%;
    height: 10px;
    accent-color: var(--navy);
  }
  .wearer {
    display: grid;
    gap: 4px;
  }
  .wearer input {
    min-height: 44px;
    padding: 0 12px;
    font: inherit;
  }
  table {
    border-collapse: collapse;
    text-align: left;
  }
  td {
    padding: 0.25rem 0.75rem 0.25rem 0;
  }
  td:last-child {
    white-space: nowrap;
  }
  .total td {
    font-weight: 600;
  }
  .good {
    color: var(--good);
  }
  .fair {
    color: var(--fair);
  }
  .runs {
    display: grid;
    gap: 6px;
    margin: 0;
    padding: 0;
    list-style: none;
  }
  .runs button {
    display: grid;
    grid-template-columns: 1fr auto auto;
    gap: 12px;
    width: 100%;
    text-align: left;
  }
</style>
