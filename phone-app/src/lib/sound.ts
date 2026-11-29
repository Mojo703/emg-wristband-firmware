// Short tones through whatever the phone plays audio on, earbuds included.
// The page asks iOS to mix them with other apps' audio, so music keeps playing.

interface Tone {
  readonly notes: readonly number[];
  readonly loudness: number;
}

export const TONES = {
  /** The band latched a first tip: its command window is open. */
  windowOpen: { notes: [1318.5], loudness: 0.08 },
  right: { notes: [523.25, 783.99], loudness: 0.12 },
  complete: { notes: [523.25, 659.25, 783.99, 1046.5], loudness: 0.14 },
  miss: { notes: [196], loudness: 0.06 },
} satisfies Record<string, Tone>;

let context: AudioContext | null = null;

interface AudioSessionNavigator {
  audioSession?: { type: string };
}

/** Starts audio on a tap, which iOS requires before a page may play sound. */
export function unlockSound(): void {
  const session = (navigator as AudioSessionNavigator).audioSession;
  if (session !== undefined) session.type = 'ambient';
  context ??= new AudioContext();
  if (context.state === 'suspended') void context.resume();
}

export function play({ notes, loudness }: Tone): void {
  if (context === null) return;
  for (const [index, hertz] of notes.entries()) {
    const starts = context.currentTime + index * 0.11;
    const oscillator = context.createOscillator();
    const gain = context.createGain();
    oscillator.frequency.value = hertz;
    gain.gain.setValueAtTime(0, starts);
    gain.gain.linearRampToValueAtTime(loudness, starts + 0.02);
    gain.gain.exponentialRampToValueAtTime(0.001, starts + 0.5);
    oscillator.connect(gain).connect(context.destination);
    oscillator.start(starts);
    oscillator.stop(starts + 0.5);
  }
}
