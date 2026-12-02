<script lang="ts">
  import Bench from '$lib/bench/Bench.svelte';
  import Collect from '$lib/collect/Collect.svelte';
  import Splash from './lib/screens/Splash.svelte';
  import Menu from './lib/screens/Menu.svelte';
  import Calibration from './lib/screens/Calibration.svelte';
  import GestureConfig from './lib/screens/GestureConfig.svelte';
  import Verify from './lib/screens/Verify.svelte';
  import { connection } from './lib/band/connection.svelte.ts';
  import { TONES, play, unlockSound } from './lib/sound.ts';

  type Screen = 'splash' | 'menu' | 'calibration' | 'gesture-config' | 'verify' | 'collect';

  // The link bench stays reachable at #bench for the ble-gatt-bench firmware.
  const hash = typeof location !== 'undefined' ? location.hash : '';

  let screen = $state<Screen>(hash === '#collect' ? 'collect' : 'splash');

  function go(next: Screen): void {
    screen = next;
  }

  function backToMenu(): void {
    screen = 'menu';
  }

  // Practice and Verify play their own outcome sounds; every screen hears the window open.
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
    onGestureConfig={() => go('gesture-config')}
    onVerify={() => go('verify')}
    onCollect={() => go('collect')}
  />
{:else if screen === 'calibration'}
  <Calibration back={backToMenu} />
{:else if screen === 'verify'}
  <Verify back={backToMenu} />
{:else if screen === 'gesture-config'}
  <GestureConfig back={backToMenu} />
{:else}
  <Collect back={backToMenu} />
{/if}
