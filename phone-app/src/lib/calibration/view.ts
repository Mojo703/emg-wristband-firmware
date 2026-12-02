// Which of the calibration screen's views shows, from what the band last
// reported and what the wearer has done on this visit.

import type { CalibrationFailure, CalibrationPhase } from '../band/protocol.ts';

export type CalibrationView =
  | 'disconnected'
  | 'unsupported'
  | 'contact'
  | 'guide'
  | 'settling'
  | 'ready'
  | 'game'
  | 'fitting'
  | 'tooFewRows'
  | 'fitUnanswered'
  | 'results'
  | 'saved';

export interface CalibrationMoment {
  readonly connected: boolean;
  readonly calibrates: boolean;
  readonly phase: CalibrationPhase;
  readonly failure: CalibrationFailure;
  /** The game's cues are going out. */
  readonly running: boolean;
  /** A run's cues have all gone out since the session began. */
  readonly cuesFinished: boolean;
  /** Cancel was pressed and no session has begun since. */
  readonly cancelled: boolean;
  /** A command the band has yet to answer. */
  readonly asked: 'begin' | 'fit' | 'save' | null;
  /** Save was pressed on this visit. */
  readonly savedHere: boolean;
  /** The steps guide is open. */
  readonly guiding: boolean;
}

/** A command still out shows the view it leads to, and a cancel shows the
 * contact check at once: neither waits for the band to leave the phase it is in. */
export function calibrationView(moment: CalibrationMoment): CalibrationView {
  if (!moment.connected) return 'disconnected';
  if (!moment.calibrates) return 'unsupported';
  if (moment.running) return 'game';
  if (!moment.cancelled && (moment.phase === 'settling' || moment.asked === 'begin')) return 'settling';
  const collecting = moment.phase === 'collecting' && !moment.cancelled;
  if (collecting && moment.failure === 'none' && !moment.cuesFinished) return 'ready';
  if (moment.phase === 'fitting' || moment.asked === 'fit') return 'fitting';
  if (collecting) return moment.failure === 'tooFewRows' ? 'tooFewRows' : 'fitUnanswered';
  if (moment.phase === 'fitted') return 'results';
  if (moment.phase === 'saved' && moment.savedHere) return 'saved';
  return moment.guiding ? 'guide' : 'contact';
}
