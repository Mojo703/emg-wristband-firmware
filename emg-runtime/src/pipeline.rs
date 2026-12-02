//! The reject spine: a confidence threshold, 3-of-3 vote smoothing, and the
//! wake-gate state machine. Model-free, so it lives beside the inference rather
//! than inside it. The 3-of-3 smoothing is a deliberate decision spine, not an
//! accuracy patch (see the repo's root guidance).

use alloc::vec;
use alloc::vec::Vec;
use protocol::WakeState;

/// Softmax over one window's logits, max-subtracted for numeric stability. Lives
/// beside the pipeline because [`RejectPipeline::step`] consumes its output.
pub fn softmax<const N: usize>(logits: &[f32; N]) -> [f32; N] {
    let max = logits.iter().copied().fold(f32::MIN, f32::max);
    let mut out = [0.0f32; N];
    for (exp, &logit) in out.iter_mut().zip(logits) {
        *exp = libm::expf(logit - max);
    }
    let sum: f32 = out.iter().sum();
    for exp in &mut out {
        *exp /= sum;
    }
    out
}

/// One window's decision after smoothing.
pub struct Decision {
    pub argmax: u8,
    pub reject_score: f32,
    pub wake_state: WakeState,
    /// `argmax` cleared τ for a full vote but not the threshold every command
    /// was raised to, so the latch it would have made was held back. Set once
    /// per held-back vote. A return-stroke offset holds back silently.
    pub held_back: bool,
}

/// Reject pipeline. Commands are classes `0..num_commands`; the reject score is the
/// max softmax over those. A command must clear its threshold for `needed`
/// consecutive windows before it latches (Active); a miss drops back to Idle.
///
/// A command's threshold is τ plus an offset that events raise with
/// [`RejectPipeline::raise`] and that fades every window. An offset is a share
/// of the headroom above τ, so it means the same at every sensitivity, and it
/// is capped so a clear enough score always gets through.
pub struct RejectPipeline {
    pub tau: f32,
    needed: usize,
    vote: VoteState,
    /// Per command, from the return stroke.
    offsets: Vec<f32>,
    /// Every command, from [`RejectPipeline::raise`] with no exception.
    raised: f32,
    /// The command whose threshold [`RejectPipeline::ease`] lowered for the
    /// next window.
    eased: Option<u8>,
    /// The command scoring above τ but under `raised`, and for how many
    /// windows in a row.
    held: Option<(u8, usize)>,
}

/// The vote's command identity and progress move together. Keeping these as a
/// command option, a count, and a latch flag allowed contradictory states such
/// as "latched with no command" and made an active streak grow without bound.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum VoteState {
    Idle,
    Arming { command: u8, streak: usize },
    Active { command: u8 },
}

impl RejectPipeline {
    /// Consecutive above-threshold windows a command must hold to latch.
    pub const NEEDED: usize = 3;
    /// What a latch raises every other command by, since the return to neutral
    /// after a gesture reads as the opposite one. Chosen by
    /// `emg-tds/scripts/experiments/return_stroke.py`.
    pub const RETURN_STROKE: f32 = 0.5;
    /// The most any offset can raise a threshold, as a share of the headroom.
    pub const OFFSET_CAP: f32 = 0.8;
    /// Per 250 ms window: offsets fade with a time constant of about 2 s.
    pub const OFFSET_FADE: f32 = 0.88;
    /// How far [`RejectPipeline::ease`] lowers a threshold, as a share of τ:
    /// τ 0.7 becomes 0.6. Replayed by `return_stroke.py --double` with no rise
    /// in accidental doubles.
    pub const EASE: f32 = 0.15;

    pub fn new(num_commands: usize, tau: f32) -> Self {
        Self {
            tau,
            needed: Self::NEEDED,
            vote: VoteState::Idle,
            offsets: vec![0.0; num_commands],
            raised: 0.0,
            eased: None,
            held: None,
        }
    }

    /// Drop any vote in progress, as after a stretch of data the model never saw.
    /// Offsets stay: whatever raised them still applies.
    pub fn reset(&mut self) {
        self.vote = VoteState::Idle;
        self.held = None;
    }

    /// Raise every command's threshold but `except`'s to at least `share` of the
    /// headroom above τ.
    pub fn raise(&mut self, except: Option<u8>, share: f32) {
        let share = share.min(Self::OFFSET_CAP);
        match except {
            None => self.raised = self.raised.max(share),
            Some(except) => {
                for (command, offset) in self.offsets.iter_mut().enumerate() {
                    if command != usize::from(except) {
                        *offset = offset.max(share);
                    }
                }
            }
        }
    }

    /// Lower `command`'s threshold for the next window only, as for the second
    /// tip of a double while its command window is open.
    pub fn ease(&mut self, command: u8) {
        self.eased = Some(command);
    }

    pub fn step(&mut self, softmax: &[f32]) -> Decision {
        for offset in &mut self.offsets {
            *offset *= Self::OFFSET_FADE;
        }
        self.raised *= Self::OFFSET_FADE;
        let commands = &softmax[..self.offsets.len().min(softmax.len())];
        let (argmax, reject_score) = commands.iter().copied().enumerate().fold(
            (0usize, f32::MIN),
            |(best_index, best), (index, value)| {
                if value > best {
                    (index, value)
                } else {
                    (best_index, best)
                }
            },
        );
        let headroom = 1.0 - self.tau;
        let command = argmax as u8;
        let threshold = if self.eased.take() == Some(command) {
            self.tau * (1.0 - Self::EASE)
        } else {
            self.tau + self.offsets[argmax].max(self.raised) * headroom
        };
        let above = reject_score >= threshold;

        let blocked_by_raise = reject_score < self.tau + self.raised * headroom;
        self.held = (blocked_by_raise && reject_score >= self.tau).then(|| match self.held {
            Some((held, count)) if held == command => (command, count + 1),
            _ => (command, 1),
        });
        let held_back = self.held.is_some_and(|(_, count)| count == self.needed);

        let was_active = matches!(self.vote, VoteState::Active { .. });
        self.vote = if !above {
            VoteState::Idle
        } else {
            match self.vote {
                VoteState::Idle => VoteState::Arming { command, streak: 1 },
                VoteState::Arming {
                    command: previous,
                    streak,
                } if previous == command && streak + 1 >= self.needed => {
                    VoteState::Active { command }
                }
                VoteState::Arming {
                    command: previous,
                    streak,
                } if previous == command => VoteState::Arming {
                    command,
                    streak: streak + 1,
                },
                VoteState::Active { command: active } if active == command => {
                    VoteState::Active { command }
                }
                VoteState::Arming { .. } | VoteState::Active { .. } => {
                    VoteState::Arming { command, streak: 1 }
                }
            }
        };

        let wake_state = match self.vote {
            VoteState::Idle => WakeState::Idle,
            VoteState::Arming { .. } => WakeState::Arming,
            VoteState::Active { command } => {
                if !was_active {
                    self.raise(Some(command), Self::RETURN_STROKE);
                }
                WakeState::Active
            }
        };

        Decision {
            argmax: command,
            reject_score,
            wake_state,
            held_back,
        }
    }
}

/// What the front end reports about one window, for [`CommitGate::trusts`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct WindowHealth {
    pub first_step_us: u64,
    /// Any sample in the window is an aligner placeholder rather than data.
    pub any_missing: bool,
    /// Front-end recoveries since boot, cumulative.
    pub recoveries: u32,
}

/// Names the windows the model cannot trust: one with placeholder samples, a
/// front-end recovery, a hole in the timeline, or the first window after boot.
/// The caller drops the vote on such a window and raises every threshold, so
/// the feature filters settle before a vote can start on what they produce.
pub struct CommitGate {
    window_period_us: u64,
    step_period_us: u64,
    expected_first_step_us: Option<u64>,
    recoveries_seen: Option<u32>,
}

impl CommitGate {
    /// What an untrusted window raises every threshold by.
    pub const SETTLE: f32 = RejectPipeline::OFFSET_CAP;

    pub fn new(window_period_us: u64, step_period_us: u64) -> Self {
        Self {
            window_period_us,
            step_period_us,
            expected_first_step_us: None,
            recoveries_seen: None,
        }
    }

    pub fn trusts(&mut self, health: WindowHealth) -> bool {
        let contiguous = self
            .expected_first_step_us
            .is_some_and(|expected| health.first_step_us.abs_diff(expected) < self.step_period_us);
        let recovered = self.recoveries_seen != Some(health.recoveries);
        self.expected_first_step_us =
            Some(health.first_step_us.saturating_add(self.window_period_us));
        self.recoveries_seen = Some(health.recoveries);
        contiguous && !recovered && !health.any_missing
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const TAU: f32 = 0.6;

    fn step(pipeline: &mut RejectPipeline, command: usize, score: f32) -> Decision {
        let mut scores = [0.0; 3];
        scores[command] = score;
        pipeline.step(&scores)
    }

    fn latch(pipeline: &mut RejectPipeline, command: usize, score: f32) -> Decision {
        step(pipeline, command, score);
        step(pipeline, command, score);
        step(pipeline, command, score)
    }

    fn rest(pipeline: &mut RejectPipeline, windows: usize) {
        for _ in 0..windows {
            step(pipeline, 0, 0.1);
        }
    }

    #[test]
    fn three_windows_above_tau_latch_and_stay_latched() {
        let mut pipeline = RejectPipeline::new(2, TAU);
        assert_eq!(step(&mut pipeline, 1, 0.9).wake_state, WakeState::Arming);
        assert_eq!(step(&mut pipeline, 1, 0.9).wake_state, WakeState::Arming);
        for _ in 0..1_000 {
            assert_eq!(step(&mut pipeline, 1, 0.9).wake_state, WakeState::Active);
        }
    }

    #[test]
    fn command_change_and_rejection_each_leave_active() {
        let mut pipeline = RejectPipeline::new(3, TAU);
        latch(&mut pipeline, 1, 0.99);
        let changed = step(&mut pipeline, 2, 0.99);
        assert_eq!((changed.argmax, changed.wake_state), (2, WakeState::Arming));
        assert_eq!(step(&mut pipeline, 2, 0.5).wake_state, WakeState::Idle);
    }

    #[test]
    fn reset_drops_a_latched_vote() {
        let mut pipeline = RejectPipeline::new(2, TAU);
        latch(&mut pipeline, 1, 0.9);
        pipeline.reset();
        assert_eq!(step(&mut pipeline, 1, 0.9).wake_state, WakeState::Arming);
    }

    #[test]
    fn a_latch_quietly_holds_back_the_other_command() {
        let mut pipeline = RejectPipeline::new(2, TAU);
        latch(&mut pipeline, 0, 0.9);
        rest(&mut pipeline, 1);
        let held: Vec<Decision> = (0..4).map(|_| step(&mut pipeline, 1, 0.7)).collect();
        assert!(held
            .iter()
            .all(|decision| decision.wake_state == WakeState::Idle));
        assert!(held.iter().all(|decision| !decision.held_back));
    }

    #[test]
    fn a_raise_on_every_command_reports_one_held_back_vote() {
        let mut pipeline = RejectPipeline::new(2, TAU);
        pipeline.raise(None, CommitGate::SETTLE);
        let held: Vec<Decision> = (0..4).map(|_| step(&mut pipeline, 1, 0.75)).collect();
        assert!(held
            .iter()
            .all(|decision| decision.wake_state == WakeState::Idle));
        assert_eq!(held.iter().filter(|decision| decision.held_back).count(), 1);
        assert!(held[2].held_back);
    }

    #[test]
    fn a_clear_score_gets_through_a_raised_threshold() {
        let mut pipeline = RejectPipeline::new(2, TAU);
        latch(&mut pipeline, 0, 0.9);
        assert_eq!(latch(&mut pipeline, 1, 0.95).wake_state, WakeState::Active);
    }

    #[test]
    fn the_command_that_latched_is_not_raised_so_doubles_stay_easy() {
        let mut pipeline = RejectPipeline::new(2, TAU);
        latch(&mut pipeline, 0, 0.9);
        rest(&mut pipeline, 1);
        assert_eq!(latch(&mut pipeline, 0, 0.65).wake_state, WakeState::Active);
    }

    #[test]
    fn an_eased_command_latches_below_tau_for_one_window_at_a_time() {
        let mut pipeline = RejectPipeline::new(2, 0.7);
        for _ in 0..3 {
            pipeline.ease(0);
            step(&mut pipeline, 0, 0.62);
        }
        assert_eq!(pipeline.vote, VoteState::Active { command: 0 });
        assert_eq!(step(&mut pipeline, 0, 0.62).wake_state, WakeState::Idle);
        pipeline.ease(0);
        assert_eq!(step(&mut pipeline, 1, 0.62).wake_state, WakeState::Idle);
    }

    #[test]
    fn offsets_fade_back_to_tau() {
        let mut pipeline = RejectPipeline::new(2, TAU);
        latch(&mut pipeline, 0, 0.9);
        rest(&mut pipeline, 30);
        assert_eq!(latch(&mut pipeline, 1, 0.65).wake_state, WakeState::Active);
    }

    #[test]
    fn raising_every_command_holds_back_both() {
        let mut pipeline = RejectPipeline::new(2, TAU);
        pipeline.raise(None, CommitGate::SETTLE);
        assert_ne!(latch(&mut pipeline, 0, 0.75).wake_state, WakeState::Active);
        assert_ne!(latch(&mut pipeline, 1, 0.75).wake_state, WakeState::Active);
    }

    const WINDOW_US: u64 = 250_000;
    const STEP_US: u64 = 500;

    fn clean(window: u64) -> WindowHealth {
        WindowHealth {
            first_step_us: 1_000_000 + window * WINDOW_US,
            any_missing: false,
            recoveries: 0,
        }
    }

    fn settled_gate() -> CommitGate {
        let mut gate = CommitGate::new(WINDOW_US, STEP_US);
        assert!(!gate.trusts(clean(0)), "the first window after boot");
        assert!(gate.trusts(clean(1)));
        gate
    }

    #[test]
    fn a_window_with_placeholder_samples_is_not_trusted() {
        let mut gate = settled_gate();
        assert!(!gate.trusts(WindowHealth {
            any_missing: true,
            ..clean(2)
        }));
        assert!(gate.trusts(clean(3)));
    }

    #[test]
    fn a_front_end_recovery_is_not_trusted() {
        let mut gate = settled_gate();
        let recovered = |window| WindowHealth {
            recoveries: 1,
            ..clean(window)
        };
        assert!(!gate.trusts(recovered(2)));
        assert!(gate.trusts(recovered(3)));
    }

    #[test]
    fn a_dropped_window_is_not_trusted() {
        let mut gate = settled_gate();
        assert!(!gate.trusts(clean(3)));
        assert!(gate.trusts(clean(4)));
    }

    #[test]
    fn grid_jitter_under_one_step_is_not_a_gap() {
        let mut gate = settled_gate();
        let next = clean(2);
        assert!(gate.trusts(WindowHealth {
            first_step_us: next.first_step_us + STEP_US - 1,
            ..next
        }));
    }
}
