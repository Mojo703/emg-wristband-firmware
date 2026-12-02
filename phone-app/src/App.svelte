<script lang="ts">
  import Bench from '$lib/bench/Bench.svelte';
  import Splash from './lib/screens/Splash.svelte';
  import Menu from './lib/screens/Menu.svelte';
  import Calibration from './lib/screens/Calibration.svelte';
  import GestureConfig from './lib/screens/GestureConfig.svelte';
  import Practice from './lib/screens/Practice.svelte';
  import { connection } from './lib/band/connection.svelte.ts';
  import SimulatorPanel from './lib/band/SimulatorPanel.svelte';
  import { TONES, play, unlockSound } from './lib/sound.ts';

  type Screen = 'splash' | 'menu' | 'calibration' | 'practice' | 'gesture-config';

  // The link bench stays reachable at #bench for the ble-gatt-bench firmware.
  const hash = typeof location !== 'undefined' ? location.hash : '';

  let screen = $state<Screen>('splash');
  /** Whether practice was reached by saving a calibration, and whether that calibration took the wearer through the steps guide. */
  let fromCalibration = $state(false);
  let guided = $state(false);

  function go(next: Screen): void {
    screen = next;
  }

  function backToMenu(): void {
    screen = 'menu';
  }

  // Practice plays its own outcome sounds; every screen hears the window open.
  $effect(() => {
    document.addEventListener('pointerdown', unlockSound);
    document.addEventListener('pointerup', unlockSound);
    const unsubscribe = connection.band.subscribe((event) => {
      if (event.kind !== 'gesture') return;
      const { kind } = event.event;
      if (kind === 'atom') play(TONES.windowOpen);
      else if (screen === 'menu' || screen === 'gesture-config') play(kind === 'command' ? TONES.right : TONES.miss);
    });
    return () => {
      document.removeEventListener('pointerdown', unlockSound);
      document.removeEventListener('pointerup', unlockSound);
      unsubscribe();
    };
  });
</script>

{#if hash === '#bench'}
  <Bench />
{:else if screen === 'splash'}
  <Splash onDone={() => go('menu')} />
{:else if screen === 'menu'}
  <Menu
    onCalibration={() => go('calibration')}
    onPractice={() => {
      fromCalibration = false;
      guided = false;
      go('practice');
    }}
    onGestureConfig={() => go('gesture-config')}
  />
{:else if screen === 'calibration'}
  <Calibration
    back={backToMenu}
    onCalibrated={(wasGuided) => {
      fromCalibration = true;
      guided = wasGuided;
      go('practice');
    }}
  />
{:else if screen === 'practice'}
  <Practice back={backToMenu} onCalibrate={() => go('calibration')} singlesGuided={guided} justCalibrated={fromCalibration} />
{:else}
  <GestureConfig back={backToMenu} />
{/if}

{#if connection.simulator !== null && connection.showsSimulatorPanel}
  <SimulatorPanel band={connection.simulator} />
{/if}
