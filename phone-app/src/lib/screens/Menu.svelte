<script lang="ts">
  import { connection } from '../band/connection.svelte.ts';
  import { browserWithBluetooth } from '../band/link.ts';

  const {
    onCalibration,
    onPractice,
    onGestureConfig,
  }: { onCalibration: () => void; onPractice: () => void; onGestureConfig: () => void } = $props();

  // The band's battery service. Hidden until connected; empty until it reports.
  const batteryPercent = $derived(connection.batteryPercent);

  function statusLabel(): string {
    if (connection.busy === 'connect') return 'Connecting…';
    if (connection.connected) return `Connected to ${connection.deviceName || 'band'}`;
    return 'Not connected, tap to connect';
  }

  const elsewhere = window.isSecureContext
    ? `Open this page in ${browserWithBluetooth(navigator.userAgent, navigator.maxTouchPoints)} to connect.`
    : 'Open this page over HTTPS to connect.';

  function tapStatus(): void {
    if (!connection.connected && connection.busy === null) {
      void connection.connect();
    }
  }
</script>

<main class="shell">
  <h1 class="title brand-title">Opal</h1>

  {#if connection.available}
    <button
      class="status-pill"
      class:connected={connection.connected}
      class:disconnected={!connection.connected}
      onclick={tapStatus}
      disabled={connection.connected || connection.busy !== null}
    >
      <span class="dot"></span>
      {statusLabel()}
    </button>
  {:else}
    <p class="status-pill"><span class="dot"></span>No Bluetooth in this browser</p>
    <p class="elsewhere">{elsewhere}</p>
  {/if}

  {#if connection.connected}
    <p
      class="battery-level"
      class:unknown={batteryPercent === null}
      aria-label={batteryPercent === null ? 'Battery level unknown' : `Battery ${batteryPercent} percent`}
    >
      <span class="battery-fill" style={`clip-path: inset(0 ${100 - (batteryPercent ?? 0)}% 0 0)`}></span>
      <span class="battery-text">{batteryPercent === null ? '--' : `${batteryPercent}%`}</span>
    </p>
  {/if}

  <nav class="menu-buttons">
    <button class="oval-button" disabled={!connection.connected} onclick={onCalibration}>Calibration</button>
    <button class="oval-button" disabled={!connection.connected} onclick={onGestureConfig}>Gesture Configuration</button>
    <button class="practice" disabled={!connection.connected} onclick={onPractice}>Practice</button>
  </nav>
</main>

<style>
  p.status-pill {
    margin: 0;
  }
  /* Set apart from the two setup screens, and quieter than them. */
  .practice {
    min-height: 56px;
    margin-top: 24px;
    border-radius: 999px;
  }
  .elsewhere {
    margin: 0;
    text-align: center;
  }
</style>
