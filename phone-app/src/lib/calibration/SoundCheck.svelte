<script lang="ts">
  import { onMount } from 'svelte';
  import { TONES, play, unlockSound } from '../sound.ts';

  const { onHeard }: { onHeard: () => void } = $props();

  // The page cannot read the phone's silent switch or volume, so it asks.
  onMount(() => play(TONES.complete));

  function playAgain(): void {
    unlockSound();
    play(TONES.complete);
  }
</script>

<p class="instruction">Did you hear the tone?</p>
<p class="muted">If not, turn off silent mode and turn the volume up.</p>
<div class="row">
  <button class="oval-button" onclick={onHeard}>Yes</button>
  <button onclick={playAgain}>Play again</button>
</div>

<style>
  p {
    text-align: center;
  }
  .oval-button {
    flex: 1;
  }
</style>
