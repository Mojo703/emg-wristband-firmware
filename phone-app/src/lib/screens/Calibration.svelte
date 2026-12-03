<script lang="ts">
  import { onDestroy } from 'svelte';
  import { connection } from '../band/connection.svelte.ts';
  import {
    TIP_FORWARD,
    CALIBRATION_CLASS_LABELS,
    type CalibrationCommand,
    type CalibrationFailure,
    type CalibrationStatus,
  } from '../band/protocol.ts';
  import {
    CALIBRATION_DURATION_MS,
    CALIBRATION_SEED,
    EdgeCursor,
    calibrationSchedule,
    cueEdges,
    instructionAt,
  } from '../calibration/cues.ts';
  import ContactCheck from '../calibration/ContactCheck.svelte';
  import GameDemo from '../calibration/GameDemo.svelte';
  import { contactFromSnapshot, type Contact } from '../calibration/contact.ts';
  import StepsGuide from '../calibration/StepsGuide.svelte';
  import { calibrationView } from '../calibration/view.ts';
  import ScreenHeader from './ScreenHeader.svelte';
  import Playfield from '../collect/Playfield.svelte';
  import type { Schedule } from '../collect/schedule.ts';
  import { ScreenAwake } from '../collect/screenAwake.ts';

  const {
    back,
    onCalibrated,
  }: {
    back: () => void;
    /** A calibration made on this visit is saved. `guided`: the wearer went through the steps guide for it. */
    onCalibrated: (guided: boolean) => void;
  } = $props();

  const TICK_MILLIS = 50;
  /** The band runs the excitation for 2 s and pauses the stream around it. */
  const CHECK_EXPECTED_MILLIS = 3500;
  const CHECK_LIMIT_MILLIS = 10_000;
  const ANSWER_LIMIT_MILLIS = 10_000;
  /** A fit that recognizes any movement less often than this is a weak one. */
  const RELIABLE_PERCENT = 95;
  /** A fit that recognizes any movement less often than this cannot be saved. */
  const SAVABLE_PERCENT = 90;
  const FAILURES: Record<CalibrationFailure, string> = {
    none: '',
    tooFewRows: 'Not enough of each movement was recorded.',
    noFrontEnd: "The band's sensors are not running. Restart the band and try again.",
    noMemory: 'The band has no memory free for calibration.',
    fitFailed: 'The fit did not produce a usable model. Retry Calibration.',
    saveFailed: 'The band could not store the model.',
    outOfOrder: 'The band lost track of the session. Retry Calibration.',
  };

  const screen = new ScreenAwake();
  let schedule = $state.raw<Schedule | null>(null);
  let positionMs = $state<number | null>(null);
  let error = $state('');
  /** Set when Save is pressed, so a calibration the band already held on arrival does not count as this visit's. */
  let savedHere = $state(false);
  /** Remembered on this phone, so the guide opens by itself only the first time. */
  const GUIDE_SEEN_KEY = 'opal-steps-guide-seen';
  let guideSeen = $state(localStorage.getItem(GUIDE_SEEN_KEY) !== null);
  let guiding = $state(false);
  /** Whether the wearer went through the guide on this visit, so practice need not repeat it. */
  let guidedNow = $state(false);
  /** Set once a run's cues have all gone out, until the next session. */
  let cuesFinished = $state(false);
  /** Set from Cancel until the next session, so the screen does not wait on the band to leave the old one. */
  let cancelled = $state(false);
  let arrived = false;
  /** A command the band has yet to answer. The screen shows where it leads, not the phase it leaves. */
  let asked = $state<'begin' | 'fit' | 'save' | null>(null);
  let statusWhenAsked: CalibrationStatus | null = null;
  let askedTimer: ReturnType<typeof setTimeout> | null = null;
  let timer: ReturnType<typeof setInterval> | null = null;

  let contact = $state.raw<Contact[]>(Array(16).fill(null));
  let checkProgress = $state<number | null>(null);
  let checkTimer: ReturnType<typeof setInterval> | null = null;
  let snapshotBeforeCheck: unknown = null;
  let checkedOnce = false;

  const status = $derived(connection.calibration);
  const phase = $derived(status?.phase ?? 'idle');
  const running = $derived(schedule !== null);
  const ready = $derived(connection.connected && connection.band.calibrates);
  const view = $derived(
    calibrationView({
      connected: connection.connected,
      calibrates: connection.band.calibrates,
      phase,
      failure: status?.failure ?? 'none',
      running,
      cuesFinished,
      cancelled,
      asked,
      savedHere,
      guiding,
    }),
  );
  const settling = $derived(view === 'settling');
  const unreliable = (percent: number | null | undefined): boolean => percent != null && percent < RELIABLE_PERCENT;
  const worthRepeating = $derived(status?.accuracyPercent.some(unreliable) ?? false);
  const unsavable = (percent: number | null | undefined): boolean => percent != null && percent < SAVABLE_PERCENT;
  const tooWeak = $derived(status?.accuracyPercent.some(unsavable) ?? false);

  function send(command: CalibrationCommand): void {
    void connection.band.sendCalibration(command).catch((failure: unknown) => {
      asked = null;
      error = failure instanceof Error ? failure.message : String(failure);
    });
  }

  function ask(kind: 'begin' | 'fit' | 'save'): void {
    asked = kind;
    statusWhenAsked = status;
    if (askedTimer !== null) clearTimeout(askedTimer);
    askedTimer = setTimeout(() => (asked = null), ANSWER_LIMIT_MILLIS);
    send({ kind });
  }

  function save(): void {
    savedHere = true;
    ask('save');
  }

  // Practice is where a fresh calibration goes next.
  $effect(() => {
    if (savedHere && phase === 'saved') onCalibrated(guidedNow);
  });

  $effect(() => {
    if (asked === null || status === statusWhenAsked) return;
    // A cancel sent just before a begin is answered first, with idle.
    if (asked === 'begin' && phase !== 'settling' && phase !== 'failed') return;
    asked = null;
  });

  function finishGuide(): void {
    localStorage.setItem(GUIDE_SEEN_KEY, '1');
    guideSeen = true;
    guidedNow = true;
    begin();
  }

  function begin(): void {
    guiding = false;
    savedHere = false;
    error = '';
    stopCues();
    cuesFinished = false;
    cancelled = false;
    screen.hold();
    ask('begin');
  }

  function startCues(): void {
    const run = calibrationSchedule(CALIBRATION_SEED);
    const cursor = new EdgeCursor(cueEdges(run));
    let tickedAt = performance.now();
    let at = 0;
    schedule = run;
    positionMs = 0;
    timer = setInterval(() => {
      const now = performance.now();
      at += (now - tickedAt) * connection.band.clockRate;
      tickedAt = now;
      positionMs = at;
      for (const edge of cursor.due(at)) send(edge.command);
      if (cursor.done && at >= CALIBRATION_DURATION_MS) {
        cuesFinished = true;
        stopCues();
        ask('fit');
      }
    }, TICK_MILLIS);
  }

  function stopCues(): void {
    if (timer !== null) clearInterval(timer);
    timer = null;
    schedule = null;
    positionMs = null;
  }

  function cancel(): void {
    stopCues();
    cancelled = true;
    asked = null;
    send({ kind: 'cancel' });
  }

  // A session an earlier visit left on the band has no cues coming, so it ends here.
  $effect(() => {
    if (!ready || status === null || arrived) return;
    arrived = true;
    if (phase === 'settling' || phase === 'collecting') cancel();
  });

  function leave(): void {
    if (running || phase === 'settling' || phase === 'collecting' || phase === 'fitted') cancel();
    back();
  }

  // The band answers a check with a new lead-off snapshot.
  function runCheck(): void {
    if (checkProgress !== null || !connection.band.takesLeadOffSnapshots) return;
    checkedOnce = true;
    error = '';
    snapshotBeforeCheck = connection.leadOff;
    const startedAt = performance.now();
    checkProgress = 0;
    checkTimer = setInterval(() => {
      const elapsed = performance.now() - startedAt;
      checkProgress = Math.min(0.95, elapsed / CHECK_EXPECTED_MILLIS);
      if (elapsed > CHECK_LIMIT_MILLIS) {
        stopCheck();
        error = "The band didn't answer the contact check. Tap to try again.";
      }
    }, TICK_MILLIS);
    void connection.band.requestLeadOffSnapshot().catch((failure: unknown) => {
      stopCheck();
      error = failure instanceof Error ? failure.message : String(failure);
    });
  }

  $effect(() => {
    const snapshot = connection.leadOff;
    if (checkProgress !== null && snapshot !== null && snapshot !== snapshotBeforeCheck) {
      contact = contactFromSnapshot(snapshot);
      stopCheck();
    }
  });

  function stopCheck(): void {
    if (checkTimer !== null) clearInterval(checkTimer);
    checkTimer = null;
    checkProgress = null;
  }

  // Check contact as soon as the screen can, before anyone presses Start.
  $effect(() => {
    if (ready && !checkedOnce && (phase === 'idle' || phase === 'failed' || phase === 'saved')) runCheck();
  });

  onDestroy(() => {
    stopCues();
    stopCheck();
    if (askedTimer !== null) clearTimeout(askedTimer);
  });
</script>

<main class="shell">
  <ScreenHeader title="Calibration" onBack={leave}>
    {#snippet action()}
      {#if view === 'contact' && guideSeen}
        <button onclick={() => (guiding = true)}>Step by step</button>
      {/if}
    {/snippet}
  </ScreenHeader>

  {#if view === 'disconnected'}
    <p class="muted">Connect the band from the menu first.</p>
  {:else if view === 'unsupported'}
    <p class="muted">This band's firmware cannot calibrate.</p>
  {:else if view === 'game' && schedule !== null}
    <p class="instruction">{positionMs === null ? '' : instructionAt(schedule, positionMs)}</p>
    <Playfield {schedule} position={() => positionMs} onFrame={() => undefined} lanesByDirection paced />
    <div class="row">
      <span class="muted">{Math.round((positionMs ?? 0) / 1000)} of {CALIBRATION_DURATION_MS / 1000} s</span>
      <button onclick={cancel}>Cancel</button>
    </div>
  {:else if view === 'settling' || view === 'ready'}
    <!-- The band settles first; the example plays only when asked. Once settled, it waits here for the first cue. -->
    <div class="stack instruction">
      <p class:away={!settling}>Hold still</p>
      <p class:away={settling}>Ready</p>
    </div>
    <progress max="100" value={!settling ? 100 : phase === 'settling' ? (status?.progressPercent ?? 0) : 0}></progress>
    <p class="muted" class:away={!settling}>Rest your arm, hand relaxed on the pole, until the bar fills.</p>
    <GameDemo />
    <div class="row">
      <button class="oval-button start" disabled={settling} onclick={startCues}>Start</button>
      <button onclick={cancel}>Cancel</button>
    </div>
  {:else if view === 'fitting'}
    <p class="instruction">Fitting your model</p>
    <progress max="100" value={phase === 'fitting' ? (status?.progressPercent ?? 0) : 0}></progress>
  {:else if view === 'tooFewRows'}
    <p>{FAILURES.tooFewRows}</p>
    <div class="row">
      <button class="oval-button" onclick={startCues}>Record more</button>
      <button onclick={cancel}>Cancel</button>
    </div>
  {:else if view === 'fitUnanswered'}
    <p>The band did not start fitting.</p>
    <div class="row">
      <button class="oval-button" onclick={() => ask('fit')}>Try again</button>
      <button onclick={cancel}>Cancel</button>
    </div>
  {:else if view === 'results' && status !== null}
    <p class="instruction verdict" class:weak={worthRepeating} class:refused={tooWeak}>
      {tooWeak ? 'Needs Recalibration' : worthRepeating ? 'Weak calibration' : 'Good calibration'}
    </p>
    <table>
      <tbody>
        {#each CALIBRATION_CLASS_LABELS as label, index (label)}
          <tr>
            <td>{label}</td>
            <td class:unreliable={unreliable(status.accuracyPercent[index])} class:unsavable={unsavable(status.accuracyPercent[index])}>
              {status.accuracyPercent[index] ?? '–'}%
            </td>
            <td class="muted">{status.rows[index] ?? 0} windows</td>
          </tr>
        {/each}
      </tbody>
    </table>
    <!-- Always takes its line, so the buttons sit in one place for either verdict. -->
    <div class="stack">
      <p class:away={!worthRepeating || tooWeak}>Retry for more reliable commands.</p>
      <p class:away={!tooWeak}>A movement scored under {SAVABLE_PERCENT}%. Retry.</p>
    </div>
    <div class="row">
      <button class="oval-button" disabled={tooWeak || asked === 'save'} onclick={save}>Save</button>
      <button onclick={begin}>Retry</button>
    </div>
  {:else if view === 'saved'}
    <p>Saved. The band now uses your calibration.</p>
  {:else if view === 'guide'}
    <section>
      <StepsGuide
        command={{ gesture: TIP_FORWARD, double: false }}
        doneLabel="Start calibration"
        note="The Down Gesture is the same movement, the other way."
        onDone={finishGuide}
      />
    </section>
  {:else if view === 'contact'}
    {#if phase === 'failed' && status !== null}
      <p class="bad">{FAILURES[status.failure]}</p>
    {/if}
    <ContactCheck {contact} progress={checkProgress} onStart={() => (guideSeen ? begin() : (guiding = true))} onCheck={runCheck} />
  {/if}

  {#if error !== ''}
    <p class="bad">{error}</p>
  {/if}
</main>

<style>
  /* The game's playfield fills what the header, its instruction, its buttons and the palm leave. */
  main {
    --playfield-height: max(240px, calc(100dvh - 182px - var(--palm)));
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
  .unreliable {
    color: var(--fair);
    font-weight: 600;
  }
  .verdict {
    color: var(--good);
  }
  .verdict.weak {
    color: var(--fair);
  }
  /* Red is for what cannot be used, as on the contact check. */
  .verdict.refused,
  .unsavable {
    color: var(--bad);
  }
  .start {
    flex: 1;
  }
  .stack p {
    margin: 0;
  }
</style>
