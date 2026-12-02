<script lang="ts">
  // A screen's way back and its name, kept quiet so what the screen is for stands out.
  import type { Snippet } from 'svelte';

  const { title, onBack, action }: { title: string; onBack: () => void; action?: Snippet } = $props();
</script>

<div class="screen-header">
  <button aria-label="Back" onclick={onBack}>
    <svg viewBox="0 0 24 24" width="22" height="22" aria-hidden="true"><path d="M15.5 5l-7 7 7 7" /></svg>
  </button>
  <h1>{title}</h1>
  {#if action}
    <span class="action">{@render action()}</span>
  {/if}
</div>

<style>
  button {
    display: grid;
    place-items: center;
    flex: none;
    width: 44px;
    height: 44px;
    padding: 0;
    border: 0;
    background: none;
    color: var(--muted);
  }
  svg {
    fill: none;
    stroke: currentColor;
    stroke-width: 2.5;
    stroke-linecap: round;
    stroke-linejoin: round;
  }
  h1 {
    font-size: 1rem;
    font-weight: 500;
    color: var(--muted);
  }
  .action {
    margin-left: auto;
  }
</style>
