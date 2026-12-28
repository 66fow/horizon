//! A13 FIFO pacing. No sleeps, main-thread polling, or waits for callbacks.
//! Decisions use the same synchronous acquisition path during and outside capture.
use std::time::{Duration, Instant};

// This is a *floor* relative to the previous actual presentation, not an
// absolute deadline. Leave ~1.67 ms of margin on a 60 Hz panel so small
// variations in the scan interval cannot turn 60 Hz into a 30 FPS target.
pub(super) const FLOOR: Duration = Duration::from_millis(15);
const STEADY: u8 = 6;

#[derive(Default)]
pub(super) struct Cadence {
    allowed: bool,
    last: Option<Instant>,
    steady: u8,
    // Associate a slow drawable with the hint TWO presents back, not the
    // current decision. Three misses in the last 32 hints latch a fallback.
    flight: u8,
    misses: u32,
    pressure: u8,
}

impl Cadence {
    pub(super) fn pause(&mut self) {
        self.allowed = false;
        self.last = None;
        self.steady = 0;
        self.flight = 0;
        self.pressure = 0;
    }

    pub(super) fn enable(&mut self, playing: bool, hz: Option<u32>) {
        if playing && matches!(hz, Some(59_000..=61_000)) {
            self.allowed = true;
        } else {
            self.pause();
        }
    }

    pub(super) fn backed_off(&self) -> bool {
        self.misses.count_ones() >= 3
    }

    // Only queued, automatic uploads use this limit. Ease off the cap as
    // the queue grows; under sustained load let the existing time budget
    // drain it. A single oversized nearest mesh must always make progress.
    pub(super) fn upload_bytes(&self, arriving: bool, pending: usize) -> u64 {
        if !arriving && !self.under_pressure() {
            return 0;
        }
        match pending {
            0..=255 => 4 << 20,
            256..=511 => 8 << 20,
            512..=1023 => 16 << 20,
            _ => 0,
        }
    }

    pub(super) fn under_pressure(&self) -> bool {
        self.pressure != 0
    }

    // Called immediately before presenting a staged copy, never on a failed
    // acquisition. A late or nearly free drawable should catch up immediately.
    pub(super) fn present(
        &mut self,
        now: Instant,
        wait: Option<Duration>,
        held: Duration,
    ) -> bool {
        self.pressure = self.pressure.saturating_sub(1);
        if !self.allowed {
            return false;
        }
        let gap = self.last.replace(now).map(|at| now.saturating_duration_since(at));
        let Some((gap, wait)) = gap.zip(wait) else {
            self.steady = 0;
            self.flight = 0;
            return false;
        };
        let ms = Duration::from_millis;
        let delayed = gap >= ms(24) || wait >= ms(22);
        if delayed {
            self.pressure = 8;
        }
        if self.flight & 2 != 0 && !self.backed_off() {
            let miss = delayed && wait >= ms(20) && wait >= gap * 3 / 4;
            self.misses = (self.misses << 1) | u32::from(miss);
        }
        if (ms(13)..=ms(20)).contains(&gap) && wait >= ms(2) && held < ms(2) {
            self.steady = self.steady.saturating_add(1);
        } else {
            self.steady = 0;
        }
        let pace = self.steady >= STEADY && !self.under_pressure() && !self.backed_off();
        self.flight = ((self.flight & 1) << 1) | u8::from(pace);
        pace
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::time::Duration as D;

    struct Replay {
        clock: Instant,
        cadence: Cadence,
    }

    impl Replay {
        fn open() -> Self {
            let mut cadence = Cadence::default();
            cadence.enable(true, Some(60_000));
            Self { clock: Instant::now(), cadence }
        }

        fn frame(&mut self, gap_us: u64, wait_us: u64) -> bool {
            self.clock += D::from_micros(gap_us);
            self.cadence.present(self.clock, Some(D::from_micros(wait_us)), D::from_micros(170))
        }

        fn stable(&mut self) {
            for _ in 0..10 {
                self.frame(16_667, 13_300);
            }
            assert!(self.frame(16_667, 13_300));
        }
    }

    #[test]
    fn unknown_rate_menus_and_output_changes_do_not_inherit_a_hint() {
        let mut r = Replay::open();
        assert!(FLOOR < D::from_secs_f64(1.0 / 61.0));
        for (playing, hz) in [(false, Some(60_000)), (true, None), (true, Some(120_000))] {
            r.stable();
            r.cadence.enable(playing, hz);
            for _ in 0..20 {
                assert!(!r.frame(16_667, 13_300));
            }
            r.cadence.enable(true, Some(59_940));
            assert!(!r.frame(16_667, 13_300));
        }
        r.stable();
        assert!(!r.frame(50_194, 46_552));
        assert!(r.cadence.under_pressure());
        r.cadence.pause();
        assert!(!r.cadence.under_pressure());
        assert!(!r.frame(16_667, 13_300));
    }

    #[test]
    fn late_wake_is_not_a_drawable_miss() {
        let mut r = Replay::open();
        for _ in 0..5 {
            r.stable();
            // Test 2, frame 14970: most of the gap was before submission.
            assert!(!r.frame(29_610, 17));
            assert!(!r.frame(3_860, 30));
        }
        r.stable();
    }

    #[test]
    fn a_single_late_drawable_recovers_but_persistent_half_rate_backs_off() {
        let mut r = Replay::open();
        r.stable();
        assert!(!r.frame(33_509, 30_207)); // test 1, #8189
        assert!(r.cadence.under_pressure());
        r.stable();
        assert!(!r.cadence.under_pressure());
        for _ in 0..64 {
            assert!(r.frame(16_667, 13_100));
        }
        // A bad implementation of minimum duration would turn each paced
        // submission into a missed scan two presents later. It must stop.
        let mut hints = [true, true];
        for i in 0..48 {
            hints[i % 2] = if hints[i % 2] {
                r.frame(33_333, 30_000)
            } else {
                r.frame(16_667, 13_300)
            };
        }
        assert!(r.cadence.backed_off());
        r.cadence.pause();
        r.cadence.enable(true, Some(60_000));
        for _ in 0..90 {
            assert!(!r.frame(16_667, 13_300));
        }
    }

    #[test]
    fn mesh_bursts_have_an_escape_for_large_queues() {
        let mut r = Replay::open();
        assert_eq!(r.cadence.upload_bytes(false, 100), 0);
        assert!(r.cadence.upload_bytes(true, 100) > 0);
        r.stable();
        r.frame(50_194, 46_552);
        let small = r.cadence.upload_bytes(false, 100);
        assert!(small > 0 && small < r.cadence.upload_bytes(false, 700));
        assert_eq!(r.cadence.upload_bytes(true, 1024), 0);
        r.stable();
        assert_eq!(r.cadence.upload_bytes(false, 100), 0);
    }
}
