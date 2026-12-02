<script lang="ts">
  import BandRender from './BandRender.svelte';
  import RadialCheck from './RadialCheck.svelte';
  import { contactSuggestion, fineToStart, type Contact } from './contact.ts';

  const {
    contact,
    progress,
    onStart,
    onCheck,
  }: {
    contact: readonly Contact[];
    /** How far through a running check, or null when none is running. */
    progress: number | null;
    onStart: () => void;
    onCheck: () => void;
  } = $props();

  const checking = $derived(progress !== null);
  const tooManyBad = $derived(!fineToStart(contact));
</script>

<p class="muted">Wear the band with the pod on the back of your wrist. Rest your arm while the signal is checked.</p>

<BandRender {contact} />

<!-- Room for the longest advice, so the buttons under it stay put. -->
<div class="stack advice">
  <p class="muted" class:away={!checking}>Rest your arm and keep still for a few seconds.</p>
  <p class:bad={tooManyBad} class:away={checking}>{contactSuggestion(contact)}</p>
</div>

<div class="row">
  {#if tooManyBad && !checking}
    <button class="start" onclick={onStart}>Start anyway</button>
  {:else}
    <button class="oval-button start" disabled={checking} onclick={onStart}>Start calibration</button>
  {/if}
  <RadialCheck {progress} {onCheck} />
</div>

<style>
  .advice {
    min-height: 4.2em;
  }
  .advice p {
    margin: 0;
  }
  .row {
    flex-wrap: nowrap;
  }
  .start {
    flex: 1;
    min-height: 64px;
  }
</style>
