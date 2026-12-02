//! Commands are one atom or the same atom twice. An atom is a latch from the
//! reject spine. A latch opens a [`CommandGrammar::WINDOW_US`] window: the same
//! atom latching again inside it is a double, and a window that closes with
//! nothing else is a single. A different atom inside the window settles the
//! first as a single and opens its own window.
//!
//! A single is one latch, so a stray latch is enough to fire one. It therefore
//! needs a stricter threshold than the spine's: the open atom's highest score
//! while latched must reach `single_tau`, or the window closes on nothing.

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Command {
    Single(u8),
    Double(u8),
}

#[derive(Debug, Clone, Copy, PartialEq)]
struct Open {
    atom: u8,
    onset_us: u64,
    peak_score: f32,
}

pub struct CommandGrammar {
    open: Option<Open>,
    pub single_tau: f32,
}

impl CommandGrammar {
    /// From the first latch's onset to the second's.
    pub const WINDOW_US: u64 = 3_000_000;

    pub const fn new(single_tau: f32) -> Self {
        Self {
            open: None,
            single_tau,
        }
    }

    /// Forget an open window, as after data the model could not trust.
    pub fn reset(&mut self) {
        self.open = None;
    }

    /// The atom whose window is open, if any.
    pub fn open_atom(&self) -> Option<u8> {
        self.open.map(|open| open.atom)
    }

    /// An atom latched at `onset_us` with reject score `score`. Returns a
    /// command this settles: the double it completes, or the single a different
    /// atom ends.
    pub fn latch(&mut self, atom: u8, onset_us: u64, score: f32) -> Option<Command> {
        let settled = match self.open.take() {
            Some(open) if onset_us.saturating_sub(open.onset_us) > Self::WINDOW_US => {
                self.single(open)
            }
            Some(open) if open.atom == atom => return Some(Command::Double(atom)),
            Some(open) => self.single(open),
            None => None,
        };
        self.open = Some(Open {
            atom,
            onset_us,
            peak_score: score,
        });
        settled
    }

    /// The open atom is still latched, scoring `score` this window.
    pub fn hold(&mut self, score: f32) {
        if let Some(open) = self.open.as_mut() {
            open.peak_score = open.peak_score.max(score);
        }
    }

    /// Closes the window once it has run out at `now_us`, settling a single.
    pub fn expire(&mut self, now_us: u64) -> Option<Command> {
        let open = self.open?;
        if now_us.saturating_sub(open.onset_us) <= Self::WINDOW_US {
            return None;
        }
        self.open = None;
        self.single(open)
    }

    fn single(&self, open: Open) -> Option<Command> {
        (open.peak_score >= self.single_tau).then_some(Command::Single(open.atom))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const SECOND: u64 = 1_000_000;
    const WINDOW: u64 = CommandGrammar::WINDOW_US;
    const FORWARD: u8 = 0;
    const BACK: u8 = 1;
    const SURE: f32 = 0.95;
    const UNSURE: f32 = 0.75;

    fn grammar() -> CommandGrammar {
        CommandGrammar::new(0.9)
    }

    #[test]
    fn one_latch_is_a_single_once_the_window_closes() {
        let mut grammar = grammar();
        assert_eq!(grammar.latch(FORWARD, 0, SURE), None);
        assert_eq!(grammar.expire(WINDOW), None);
        assert_eq!(grammar.expire(WINDOW + 1), Some(Command::Single(FORWARD)));
        assert_eq!(grammar.expire(WINDOW + 2), None);
    }

    #[test]
    fn the_same_atom_twice_inside_the_window_is_a_double_at_once() {
        for atom in [FORWARD, BACK] {
            let mut grammar = grammar();
            grammar.latch(atom, 0, UNSURE);
            assert_eq!(
                grammar.latch(atom, SECOND, UNSURE),
                Some(Command::Double(atom))
            );
            assert_eq!(grammar.expire(10 * SECOND), None);
        }
    }

    #[test]
    fn a_different_atom_settles_the_first_as_a_single_and_opens_its_own() {
        let mut grammar = grammar();
        grammar.latch(FORWARD, 0, SURE);
        assert_eq!(
            grammar.latch(BACK, SECOND, SURE),
            Some(Command::Single(FORWARD))
        );
        assert_eq!(grammar.open_atom(), Some(BACK));
        assert_eq!(
            grammar.expire(SECOND + WINDOW + 1),
            Some(Command::Single(BACK))
        );
    }

    #[test]
    fn the_same_atom_after_the_window_is_two_singles() {
        let mut grammar = grammar();
        grammar.latch(FORWARD, 0, SURE);
        assert_eq!(
            grammar.latch(FORWARD, WINDOW + 1, SURE),
            Some(Command::Single(FORWARD))
        );
        assert_eq!(
            grammar.expire(2 * WINDOW + 2),
            Some(Command::Single(FORWARD))
        );
    }

    #[test]
    fn an_unsure_single_closes_on_nothing() {
        let mut grammar = grammar();
        grammar.latch(FORWARD, 0, UNSURE);
        assert_eq!(grammar.expire(WINDOW + 1), None);
        assert_eq!(grammar.open_atom(), None);
    }

    #[test]
    fn a_score_that_rises_while_latched_counts() {
        let mut grammar = grammar();
        grammar.latch(FORWARD, 0, UNSURE);
        grammar.hold(SURE);
        assert_eq!(grammar.expire(WINDOW + 1), Some(Command::Single(FORWARD)));
    }

    #[test]
    fn doubles_ignore_the_single_threshold() {
        let mut grammar = grammar();
        grammar.latch(BACK, 0, UNSURE);
        assert_eq!(
            grammar.latch(BACK, SECOND, UNSURE),
            Some(Command::Double(BACK))
        );
    }

    #[test]
    fn reset_drops_the_open_window() {
        let mut grammar = grammar();
        grammar.latch(FORWARD, 0, SURE);
        grammar.reset();
        assert_eq!(grammar.expire(WINDOW + 1), None);
        assert_eq!(grammar.latch(FORWARD, SECOND, SURE), None);
    }
}
