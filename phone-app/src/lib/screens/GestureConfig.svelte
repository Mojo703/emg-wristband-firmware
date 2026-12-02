<script lang="ts">
  import { connection } from '../band/connection.svelte.ts';
  import { DEFAULT_VOLUME_STEPS, MAX_VOLUME_STEPS, TIP_BACK, TIP_FORWARD, gestureLabel, type Binding } from '../band/protocol.ts';
  import { MEDIA_KEYS } from '../bench/protocol.ts';
  import ScreenHeader from './ScreenHeader.svelte';
  import poleTipForwardAnimation from '../../assets/gestures/pole-tip-forward.gif';
  import poleTipBackAnimation from '../../assets/gestures/pole-tip-back.gif';

  interface Tile {
    readonly id: string;
    readonly label: string;
    readonly usage: number;
  }

  const { back }: { back: () => void } = $props();

  const TILE_LABELS: Record<string, string> = {
    play_pause: 'Play/Pause',
    next_track: 'Next Track',
    prev_track: 'Previous Track',
    volume_up: 'Volume up',
    volume_down: 'Volume down',
  };

  const TILES: readonly Tile[] = MEDIA_KEYS.filter((key) => key.id in TILE_LABELS).map((key) => ({
    id: key.id,
    label: TILE_LABELS[key.id] ?? key.label,
    usage: key.usage,
  }));

  interface Command {
    readonly id: string;
    readonly gesture: number;
    readonly double: boolean;
  }

  // A command is one gesture or the same gesture twice. The band scores the
  // gestures in `calibration-flow::ACTIVE_CALIBRATION_GESTURES` and ignores any
  // other.
  const ATOMS = [TIP_FORWARD, TIP_BACK];
  const commandId = (gesture: number, double: boolean): string => `${gesture}-${double ? 2 : 1}`;
  const COMMANDS: readonly Command[] = [false, true].flatMap((double) =>
    ATOMS.map((gesture) => ({ id: commandId(gesture, double), gesture, double })),
  );
  const commandById = (id: string): Command | undefined => COMMANDS.find((command) => command.id === id);

  // A gesture without an animation, or whose animation fails to load, shows its
  // name instead.
  const GESTURE_ANIMATIONS: Record<number, string> = {
    [TIP_FORWARD]: poleTipForwardAnimation,
    [TIP_BACK]: poleTipBackAnimation,
  };

  let assignment = $state<Record<string, string | null>>(Object.fromEntries(TILES.map((tile) => [tile.id, null])));
  let volumeSteps = $state(DEFAULT_VOLUME_STEPS);
  let dragging = $state<{ command: string; fromTile: string | null; x: number; y: number } | null>(null);
  let hoverTileId = $state<string | null>(null);
  let overTray = $state(false);
  // Gestures whose animation failed to load; they fall back to their name.
  let brokenAnimations = $state<readonly number[]>([]);

  const tray = $derived(COMMANDS.filter((command) => !Object.values(assignment).includes(command.id)).map((command) => command.id));

  // The band publishes its current settings on connect and after every
  // write; reflect whatever it reports rather than a local draft.
  $effect(() => {
    const settings = connection.settings;
    if (settings === null) return;
    const next: Record<string, string | null> = Object.fromEntries(TILES.map((tile) => [tile.id, null]));
    for (const binding of settings.bindings) {
      const tile = TILES.find((candidate) => candidate.usage === binding.usage);
      const id = commandId(binding.gesture, binding.double);
      if (tile && commandById(id) && !Object.values(next).includes(id)) next[tile.id] = id;
    }
    assignment = next;
    volumeSteps = settings.volumeSteps;
  });

  function tileUnderPoint(x: number, y: number): string | null {
    const element = document.elementFromPoint(x, y);
    return element?.closest<HTMLElement>('[data-tile-id]')?.dataset['tileId'] ?? null;
  }

  function startDrag(event: PointerEvent, command: string, fromTile: string | null = null): void {
    event.preventDefault();
    dragging = { command, fromTile, x: event.clientX, y: event.clientY };
    window.addEventListener('pointermove', onMove);
    window.addEventListener('pointerup', onUp);
    window.addEventListener('pointercancel', cancelDrag);
  }

  /** Picking a gesture up off a filled box empties it immediately, so
   *  dropping it anywhere invalid (or on the tray) just leaves it unassigned
   *  — which puts it back in the tray on its own, via `tray` above. */
  function startDragFromTile(event: PointerEvent, tileId: string): void {
    const command = assignment[tileId];
    if (command == null) return;
    assignment = { ...assignment, [tileId]: null };
    startDrag(event, command, tileId);
  }

  function onMove(event: PointerEvent): void {
    if (dragging === null) return;
    dragging = { ...dragging, x: event.clientX, y: event.clientY };
    hoverTileId = tileUnderPoint(event.clientX, event.clientY);
    overTray = document.elementFromPoint(event.clientX, event.clientY)?.closest('.gesture-tray') != null;
  }

  function onUp(event: PointerEvent): void {
    const target = tileUnderPoint(event.clientX, event.clientY);
    if (dragging !== null && target !== null && assignment[target] == null) {
      assignment = { ...assignment, [target]: dragging.command };
    }
    endDrag();
  }

  /** A drag the browser took away puts the gesture back in the box it left. */
  function cancelDrag(): void {
    if (dragging !== null && dragging.fromTile !== null) {
      assignment = { ...assignment, [dragging.fromTile]: dragging.command };
    }
    endDrag();
  }

  function endDrag(): void {
    window.removeEventListener('pointermove', onMove);
    window.removeEventListener('pointerup', onUp);
    window.removeEventListener('pointercancel', cancelDrag);
    dragging = null;
    hoverTileId = null;
    overTray = false;
  }

  function clearTile(tileId: string): void {
    if (assignment[tileId] == null) return;
    assignment = { ...assignment, [tileId]: null };
  }

  function clearAll(): void {
    assignment = Object.fromEntries(TILES.map((tile) => [tile.id, null]));
  }

  function save(): Promise<void> {
    const bindings: Binding[] = TILES.flatMap((tile) => {
      const command = commandById(assignment[tile.id] ?? '');
      return command ? [{ gesture: command.gesture, double: command.double, usage: tile.usage }] : [];
    });
    return connection.writeSettings({ sensitivity: connection.settings?.sensitivity ?? 1, bindings, volumeSteps });
  }
</script>

<main class="shell">
  <ScreenHeader title="Gesture Configuration" onBack={back} />

  {#if !connection.connected}
    <p class="muted">Connect from the menu first to load or save a mapping.</p>
  {/if}

  <div class="gesture-grid">
    {#each TILES as tile (tile.id)}
      {@const command = assignment[tile.id]}
      <div class="gesture-tile">
        {#if command != null}
          <div
            class="gesture-box filled"
            class:hover-target={dragging !== null && hoverTileId === tile.id}
            data-tile-id={tile.id}
            role="button"
            tabindex="0"
            onpointerdown={(event) => startDragFromTile(event, tile.id)}
            onkeydown={(event) => (event.key === 'Enter' || event.key === ' ') && clearTile(tile.id)}
          >
            {@render commandFace(command)}
          </div>
        {:else}
          <div class="gesture-box" class:hover-target={dragging !== null && hoverTileId === tile.id} data-tile-id={tile.id}></div>
        {/if}
        <p class="gesture-tile-label">{tile.label}</p>
      </div>
    {/each}
  </div>

  <div class="gesture-tray-area">
    <p class="gesture-tray-title">Unused gestures</p>
    <div class="gesture-tray" class:hover-target={overTray && dragging !== null && dragging.fromTile !== null}>
      {#each tray as command (command)}
        <button type="button" class="gesture-chip" class:lifted={dragging?.command === command} onpointerdown={(event) => startDrag(event, command)}>{@render commandFace(command)}</button>
      {/each}
      {#if tray.every((command) => dragging?.fromTile != null && dragging.command === command)}
        <p class="gesture-tray-empty">Drag a gesture here to remove it</p>
      {/if}
    </div>
  </div>

  <div class="row" style="justify-content: space-between">
    <label>
      Volume steps
      <select class="steps" bind:value={volumeSteps}>
        {#each Array.from({ length: MAX_VOLUME_STEPS }, (_, index) => index + 1) as steps (steps)}
          <option value={steps}>{steps}</option>
        {/each}
      </select>
    </label>
    <span class="row">
      <button onclick={clearAll}>Clear</button>
      <button class="primary" onclick={save} disabled={!connection.connected || connection.busy !== null}>Save</button>
    </span>
  </div>

  {#if connection.log.length > 0}
    <p class="muted">{connection.log[connection.log.length - 1]}</p>
  {/if}
</main>

{#if dragging}
  <div class="drag-ghost" style={`left:${dragging.x}px; top:${dragging.y}px;`}>{@render commandFace(dragging.command)}</div>
{/if}

{#snippet commandFace(id: string)}
  {@const command = commandById(id)}
  {#if command}
    {#if command.double}
      <span class="gesture-double">
        <span class="gesture-double-half">{@render gestureFace(command.gesture)}</span>
        <span class="gesture-double-half">{@render gestureFace(command.gesture)}</span>
      </span>
    {:else}
      {@render gestureFace(command.gesture)}
    {/if}
  {/if}
{/snippet}

{#snippet gestureFace(gesture: number)}
  {#if GESTURE_ANIMATIONS[gesture] && !brokenAnimations.includes(gesture)}
    <img
      class="gesture-animation"
      src={GESTURE_ANIMATIONS[gesture]}
      alt={gestureLabel(gesture)}
      draggable="false"
      onerror={() => (brokenAnimations = [...brokenAnimations, gesture])}
    />
  {:else}
    <span class="gesture-name">{gestureLabel(gesture)}</span>
  {/if}
{/snippet}

<style>
  .steps {
    width: 4em;
  }
</style>
