<script lang="ts">
  // Drives the simulated band from the strip of screen the palm covers, which
  // the app itself leaves empty.
  import { TIP_BACK, TIP_FORWARD } from './protocol.ts';
  import type { ContactState, Fit, SimulatedBand } from './simulatedBand.ts';

  const { band }: { band: SimulatedBand } = $props();

  const FIT_LABELS: Record<Fit, string> = { good: 'Good', weak: 'Weak', refused: 'Under 90', tooFewRows: 'Few rows', fitFailed: 'Fit fails', lostTrack: 'Lost track' };
  const CONTACT_LABELS: Record<ContactState, string> = { clean: 'Clean', noisy: '3 off', bad: '5 off' };

  let shown = $state(true);
  // svelte-ignore state_referenced_locally
  let fit = $state(band.fit);
  // svelte-ignore state_referenced_locally
  let contact = $state(band.contact);
  // svelte-ignore state_referenced_locally
  let fast = $state(band.fast);

  $effect(() => {
    band.fit = fit;
    band.contact = contact;
    band.fast = fast;
  });
</script>

{#if shown}
  <aside>
    <div>
      <button onclick={() => band.tip(TIP_FORWARD)}>Up</button>
      <button onclick={() => band.tip(TIP_BACK)}>Down</button>
      <button onclick={() => band.tipTwice(TIP_FORWARD)}>Up x2</button>
      <button onclick={() => band.tipTwice(TIP_BACK)}>Down x2</button>
      <button onclick={() => band.holdBack(TIP_FORWARD)}>Held back</button>
    </div>
    <div>
      <label>
        Fit
        <select bind:value={fit} aria-label="The next fit">
          {#each Object.entries(FIT_LABELS) as [value, label] (value)}
            <option {value}>{label}</option>
          {/each}
        </select>
      </label>
      <label>
        Pads
        <select bind:value={contact} aria-label="The next contact check">
          {#each Object.entries(CONTACT_LABELS) as [value, label] (value)}
            <option {value}>{label}</option>
          {/each}
        </select>
      </label>
      <label><input type="checkbox" bind:checked={fast} />Fast</label>
      <button onclick={() => band.disconnect()}>Drop</button>
      <button onclick={() => (shown = false)}>Hide</button>
    </div>
  </aside>
{:else}
  <button class="tab" onclick={() => (shown = true)}>Simulated band</button>
{/if}

<style>
  aside {
    position: fixed;
    inset: auto 0 0;
    z-index: 20;
    display: grid;
    gap: 6px;
    width: min(100%, 420px);
    margin: 0 auto;
    padding: 6px 8px max(6px, env(safe-area-inset-bottom));
    border-top: 1px solid var(--line);
    background: var(--surface);
    font-size: 0.72rem;
  }
  div {
    display: flex;
    gap: 4px;
  }
  button,
  select {
    flex: 1;
    width: auto;
    min-width: 0;
    min-height: 32px;
    padding: 4px 2px;
    font-size: inherit;
    white-space: nowrap;
  }
  label {
    flex: none;
    gap: 3px;
  }
  label:has(select) {
    flex: 1.6;
    min-width: 0;
  }
  .tab {
    position: fixed;
    right: 8px;
    bottom: max(8px, env(safe-area-inset-bottom));
    z-index: 20;
    flex: none;
    padding: 4px 10px;
    font-size: 0.72rem;
    opacity: 0.7;
  }
</style>
