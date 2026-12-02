<script lang="ts" module>
  /** Whether the wearer has confirmed they hear the app's tones, on this visit to the app. */
  let soundHeard = false;
</script>

<script lang="ts">
  import { connection } from '../band/connection.svelte.ts';
  import PracticeRun from '../calibration/PracticeRun.svelte';
  import SoundCheck from '../calibration/SoundCheck.svelte';
  import ScreenHeader from './ScreenHeader.svelte';
  import Verify from './Verify.svelte';

  const {
    back,
    onCalibrate,
    singlesGuided = false,
    justCalibrated = false,
  }: {
    back: () => void;
    onCalibrate: () => void;
    /** Arrived here straight from saving a calibration. */
    justCalibrated?: boolean;
    /** The wearer has just been through the steps guide before calibrating. */
    singlesGuided?: boolean;
  } = $props();

  /** Which practice is under way, once one is chosen. */
  let length = $state<'short' | 'long' | null>(null);
  let checkingSound = $state(false);

  function choose(chosen: 'short' | 'long'): void {
    length = chosen;
    checkingSound = !soundHeard;
  }

  function heard(): void {
    soundHeard = true;
    checkingSound = false;
  }
</script>

{#if length === 'long' && !checkingSound && connection.connected}
  <Verify back={() => (length = null)} />
{:else}
  <main class="shell">
    <ScreenHeader title={length === 'short' ? 'Short Practice' : length === 'long' ? 'Long Practice' : 'Practice'} onBack={length === null ? back : () => (length = null)} />

    {#if !connection.connected}
      <p class="muted">Connect the band from the menu first.</p>
    {:else if length === null}
      {#if justCalibrated}
        <p>Calibration saved.</p>
      {/if}
      <nav class="menu-buttons">
        <button class="oval-button" onclick={() => choose('short')}>Short Practice</button>
        <button class="oval-button" onclick={() => choose('long')}>Long Practice (40x)</button>
      </nav>
    {:else if checkingSound}
      <SoundCheck onHeard={heard} />
    {:else}
      <PracticeRun onDone={() => (length = null)} onRecalibrate={onCalibrate} {singlesGuided} />
    {/if}
  </main>
{/if}
