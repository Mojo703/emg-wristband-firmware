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
  import { contactFromSnapshot, type Contact } from '../calibration/contact.ts';
  import PracticeRun from '../calibration/PracticeRun.svelte';
  import SoundCheck from '../calibration/SoundCheck.svelte';
  import StepsGuide from '../calibration/StepsGuide.svelte';
  import Playfield from '../collect/Playfield.svelte';
  import { laneArrow, laneColor, laneLabel, type Schedule } from '../collect/schedule.ts';
  import { ScreenAwake } from '../collect/screenAwake.ts';
  import poleTipForwardAnimation from '../../assets/gestures/pole-tip-forward.gif';
  import poleTipBackAnimation from '../../assets/gestures/pole-tip-back.gif';

  const { back }: { back: () => void } = $props();

  const TICK_MILLIS = 50;
  /** The band runs the excitation for 2 s and pauses the stream around it. */
  const CHECK_EXPECTED_MILLIS = 3500;
  const CHECK_LIMIT_MILLIS = 10_000;
  const ANSWER_LIMIT_MILLIS = 10_000;
  /** A fit that recognizes any movement less often than this is a weak one. */
  const RELIABLE_PERCENT = 95;
  const FAILURES: Record<CalibrationFailure, string> = {
    none: '',
    tooFewRows: 'Not enough of each movement was recorded.',
    noFrontEnd: "The band's sensors are not running. Restart the band and try again.",
    noMemory: 'The band has no memory free for calibration.',
    fitFailed: 'The fit did not produce a usable model. Start again.',
    saveFailed: 'The band could not store the model.',
    outOfOrder: 'The band lost track of the session. Start again.',
  };

  /** The game's two lanes, left to right, each with its gesture. */
  const LANES = [
    { direction: 'forward', animation: poleTipForwardAnimation },
    { direction: 'back', animation: poleTipBackAnimation },
  ] as const;

  const screen = new ScreenAwake();
  let schedule = $state.raw<Schedule | null>(null);
  let positionMs = $state<number | null>(null);
  let error = $state('');
  let practising = $state(false);
  let soundChecked = $state(false);
  /** Remembered on this phone, so the guide opens by itself only the first time. */
  const GUIDE_SEEN_KEY = 'opal-steps-guide-seen';
  let guideSeen = $state(localStorage.getItem(GUIDE_SEEN_KEY) !== null);
  let guiding = $state(false);
  /** Back at the contact check while the band still holds a saved calibration. */
  let recalibrating = $state(false);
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
  const collecting = $derived(phase === 'collecting' && !cancelled && asked !== 'begin');
  const settling = $derived((phase === 'settling' || asked === 'begin') && !cancelled);
  const ready = $derived(connection.connected && connection.band.calibrates);
  const unreliable = (percent: number | null | undefined): boolean => percent != null && percent < RELIABLE_PERCENT;
  const worthRepeating = $derived(status?.accuracyPercent.some(unreliable) ?? false);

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
    recalibrating = false;
    practising = false;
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
    const startedAt = performance.now();
    schedule = run;
    positionMs = 0;
    timer = setInterval(() => {
      const at = performance.now() - startedAt;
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
  <div class="screen-header">
    <button onclick={leave}>Back</button>
    <h1 class="title">Calibration</h1>
  </div>

  {#if !connection.connected}
    <p class="muted">Connect the band from the menu first.</p>
  {:else if !connection.band.calibrates}
    <p class="muted">This band's firmware cannot calibrate.</p>
  {:else if running && schedule !== null}
    <p class="instruction">{positionMs === null ? '' : instructionAt(schedule, positionMs)}</p>
    <Playfield {schedule} position={() => positionMs} onFrame={() => undefined} lanesByDirection paced />
    <div class="row">
      <span class="muted">{Math.round((positionMs ?? 0) / 1000)} of {CALIBRATION_DURATION_MS / 1000} s</span>
      <button onclick={cancel}>Cancel</button>
    </div>
  {:else if settling || (collecting && status?.failure === 'none' && !cuesFinished)}
    <!-- The lanes are read while the band settles. Once it has, it waits here for the first cue. -->
    <div class="stack instruction">
      <p class:away={!settling}>Hold still and read on</p>
      <p class:away={settling}>Ready</p>
    </div>
    <progress max="100" value={settling ? (status?.progressPercent ?? 0) : 100}></progress>
    <p class="muted">Rest your arm, hand relaxed on the pole, while the band settles.</p>
    <!-- The playfield in small: each lane's block is its gesture, resting on the line. -->
    <div class="lanes">
      {#each LANES as lane (lane.direction)}
        <div class="lane" style:--lane={laneColor(lane.direction)}>
          <div class="falling"><img src={lane.animation} alt="" /></div>
          <div class="under">
            <svg viewBox="0 0 24 24" width="28" height="28" aria-hidden="true"><path d={laneArrow(lane.direction)} /></svg>
            {laneLabel(lane.direction)}
          </div>
        </div>
      {/each}
    </div>
    <p>Follow the blocks, and keep your arm in a neutral pose when none are active.</p>
    <div class="row">
      <button class="oval-button start" disabled={settling} onclick={startCues}>Start</button>
      <button onclick={cancel}>Cancel</button>
    </div>
  {:else if phase === 'fitting' || asked === 'fit'}
    <p class="instruction">Fitting your model</p>
    <progress max="100" value={phase === 'fitting' ? (status?.progressPercent ?? 0) : 0}></progress>
  {:else if collecting && status?.failure === 'tooFewRows'}
    <p>{FAILURES.tooFewRows}</p>
    <div class="row">
      <button class="oval-button" onclick={startCues}>Record more</button>
      <button onclick={cancel}>Cancel</button>
    </div>
  {:else if collecting}
    <p>The band did not start fitting.</p>
    <div class="row">
      <button class="oval-button" onclick={() => ask('fit')}>Try again</button>
      <button onclick={cancel}>Cancel</button>
    </div>
  {:else if phase === 'fitted' && status !== null}
    <p class="instruction verdict" class:weak={worthRepeating}>{worthRepeating ? 'Weak calibration' : 'Good calibration'}</p>
    <table>
      <tbody>
        {#each CALIBRATION_CLASS_LABELS as label, index (label)}
          <tr>
            <td>{label}</td>
            <td class:unreliable={unreliable(status.accuracyPercent[index])}>{status.accuracyPercent[index] ?? '–'}%</td>
            <td class="muted">{status.rows[index] ?? 0} windows</td>
          </tr>
        {/each}
      </tbody>
    </table>
    <!-- Always takes its line, so the buttons sit in one place for either verdict. -->
    <p class:away={!worthRepeating}>Start over for more reliable commands.</p>
    <div class="row">
      <button class="oval-button" disabled={asked === 'save'} onclick={() => ask('save')}>Save</button>
      <button onclick={begin}>Start over</button>
    </div>
  {:else if phase === 'saved' && practising && !soundChecked}
    <SoundCheck onHeard={() => (soundChecked = true)} />
  {:else if phase === 'saved' && practising}
    <PracticeRun onDone={back} onRecalibrate={begin} singlesGuided={guidedNow} />
  {:else if phase === 'saved' && !recalibrating}
    <p>Saved. The band now uses your calibration.</p>
    <div class="row">
      <button class="oval-button" onclick={() => (practising = true)}>Practice</button>
      <button onclick={() => (recalibrating = true)}>Recalibrate</button>
    </div>
  {:else if guiding}
    <section>
      <StepsGuide
        command={{ gesture: TIP_FORWARD, double: false }}
        doneLabel="Start calibration"
        note="Pole tip back is the same movement, the other way."
        onDone={finishGuide}
      />
    </section>
  {:else}
    {#if phase === 'failed' && status !== null}
      <p class="bad">{FAILURES[status.failure]}</p>
    {/if}
    <ContactCheck {contact} progress={checkProgress} onStart={() => (guideSeen ? begin() : (guiding = true))} onCheck={runCheck} />
    {#if guideSeen}
      <button onclick={() => (guiding = true)}>Step by step</button>
    {/if}
    <p class="muted">
      Hold still for 30 seconds while the band settles, then follow the cues: move the pole tip forward or
      back when a cue reaches the line, and hold until it ends. Between rounds, the screen asks for other movements.
      It takes just over three minutes.
    </p>
  {/if}

  {#if error !== ''}
    <p class="bad">{error}</p>
  {/if}
</main>

<style>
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
  .start {
    flex: 1;
  }
  .stack p {
    margin: 0;
  }
  .lanes {
    display: grid;
    grid-template-columns: 1fr 1fr;
    border: 1px solid var(--line);
    border-radius: 10px;
    background: var(--surface);
  }
  .falling {
    padding: 10px 10px 0;
  }
  .lane + .lane .falling {
    border-left: 1px solid var(--line);
  }
  .lanes img {
    display: block;
    width: min(100%, 116px);
    aspect-ratio: 1;
    margin: 0 auto;
    object-fit: cover;
    border: 4px solid var(--lane);
    border-bottom: 0;
    border-radius: 6px 6px 0 0;
  }
  .under {
    display: grid;
    justify-items: center;
    gap: 2px;
    padding: 6px 0 10px;
    border-top: 4px solid var(--text);
    font-size: 0.9rem;
  }
  .under svg {
    fill: none;
    stroke: var(--lane);
    stroke-width: 2.5;
    stroke-linecap: round;
    stroke-linejoin: round;
  }
</style>
