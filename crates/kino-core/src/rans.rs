//! §4.2: the zero-start 32-bit rANS16 stream primitive and the signed symbols coded on it.

use crate::Error;
use crate::tables::TailCdf;
use alloc::vec::Vec;

/// Largest magnitude the encoder accepts. The format has no limit, but every 14 units cost an
/// event, so this bounds the memory a nonsensical value can take.
pub(crate) const MAX_RECORDED: u64 = 1 << 24;

/// The range `[cum, cum + freq)` of a coded event, out of 4096.
#[derive(Clone, Copy)]
pub(crate) struct Event {
    freq: u16,
    cum: u16,
}

/// The distribution of a signed integer around zero: a zero/below/above choice, then a
/// geometric magnitude with escapes.
#[derive(Clone, Copy)]
pub(crate) struct Signed<'a> {
    pub(crate) below: u16,
    pub(crate) above: u16,
    pub(crate) tail: &'a TailCdf,
}

impl Signed<'_> {
    fn zero(&self) -> Event {
        Event {
            freq: 4096 - self.below - self.above,
            cum: 0,
        }
    }

    fn below(&self) -> Event {
        Event {
            freq: self.below,
            cum: self.zero().freq,
        }
    }

    fn above(&self) -> Event {
        Event {
            freq: self.above,
            cum: self.zero().freq + self.below,
        }
    }

    fn magnitude(&self, k: usize) -> Event {
        Event {
            freq: self.tail[k + 1] - self.tail[k],
            cum: self.tail[k],
        }
    }

    /// Appends the events that code `value`, in decoding order.
    pub(crate) fn record(&self, value: i64, events: &mut Vec<Event>) {
        if value == 0 {
            return events.push(self.zero());
        }
        events.push(if value < 0 {
            self.below()
        } else {
            self.above()
        });
        let mut mag = value.unsigned_abs();
        while mag > 14 {
            events.push(self.magnitude(14));
            mag -= 14;
        }
        events.push(self.magnitude(mag as usize - 1));
    }

    /// Code length of `value`, where `bits(freq)` is the length of an event. Used to choose scales.
    pub(crate) fn cost(&self, value: i32, bits: impl Fn(u16) -> f64) -> f64 {
        let sign = match value {
            0 => return bits(self.zero().freq),
            ..0 => self.below,
            _ => self.above,
        };
        let mag = value.unsigned_abs() - 1;
        bits(sign)
            + f64::from(mag / 14) * bits(self.magnitude(14).freq)
            + bits(self.magnitude(mag as usize % 14).freq)
    }
}

/// Codes `events` (given in decoding order) into an initial state and its words.
pub(crate) fn encode(events: &[Event]) -> (u32, Vec<u16>) {
    let mut st = 0u32;
    let mut words = Vec::new();
    for e in events.iter().rev() {
        let (freq, cum) = (u32::from(e.freq), u32::from(e.cum));
        if st >= freq << 20 {
            words.push(st as u16);
            st >>= 16;
        }
        st = ((st / freq) << 12) + st % freq + cum;
    }
    words.reverse();
    (st, words)
}

/// One decoder state and the run of words it still has to consume.
#[derive(Clone, Copy)]
pub(crate) struct Lane {
    pub(crate) st: u32,
    pub(crate) pos: usize,
    pub(crate) end: usize,
}

impl Lane {
    /// The 12 bits that select the next event.
    fn peek(&self) -> u16 {
        (self.st & 4095) as u16
    }

    /// Consumes `e`, which must contain `self.peek()`. `words` holds little-endian `u16`s.
    fn advance(&mut self, words: &[u8], e: Event) {
        self.st = u32::from(e.freq) * (self.st >> 12) + (self.st & 4095) - u32::from(e.cum);
        if self.st < 1 << 16 && self.pos < self.end {
            if let Some(&[lo, hi]) = words.get(2 * self.pos..2 * self.pos + 2) {
                self.st = self.st << 16 | u32::from(u16::from_le_bytes([lo, hi]));
            }
            self.pos += 1;
        }
    }

    /// Decodes one signed value.
    ///
    /// Terminates on any input: an escape strictly lowers the state unless it consumes a word.
    pub(crate) fn signed(&mut self, words: &[u8], dist: Signed<'_>) -> i64 {
        let c = self.peek();
        let zero = dist.zero();
        if c < zero.freq {
            self.advance(words, zero);
            return 0;
        }
        let negative = c < dist.above().cum;
        self.advance(words, if negative { dist.below() } else { dist.above() });
        let mut mag = 0;
        loop {
            let c = self.peek();
            let k = dist.tail[1..15].iter().take_while(|&&cum| cum <= c).count();
            self.advance(words, dist.magnitude(k));
            if k < 14 {
                mag += k as i64 + 1;
                return if negative { -mag } else { mag };
            }
            mag += 14;
        }
    }

    /// A valid stream ends at state zero with every word consumed.
    pub(crate) fn finish(&self) -> Result<(), Error> {
        if self.st == 0 && self.pos == self.end {
            Ok(())
        } else {
            Err(Error::CorruptStream)
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::tables::Tables;

    fn round_trip(values: &[i64], dist: impl Fn(usize) -> Signed<'static>) -> usize {
        let mut events = Vec::new();
        for (i, &v) in values.iter().enumerate() {
            dist(i).record(v, &mut events);
        }
        let (st, words) = encode(&events);
        let bytes: Vec<u8> = words.iter().flat_map(|w| w.to_le_bytes()).collect();
        let mut lane = Lane {
            st,
            pos: 0,
            end: words.len(),
        };
        for (i, &v) in values.iter().enumerate() {
            assert_eq!(lane.signed(&bytes, dist(i)), v, "value {i}");
        }
        assert_eq!(lane.finish(), Ok(()));
        words.len()
    }

    fn tables() -> &'static Tables {
        alloc::boxed::Box::leak(alloc::boxed::Box::new(Tables::new()))
    }

    #[test]
    fn signed_values_round_trip_at_every_scale() {
        let t = tables();
        let values: Vec<i64> = (0..4000)
            .map(|i: i64| match i % 97 {
                0 => 1000 - i,
                1..=20 => i % 31 - 15,
                21 => 14,
                22 => -15,
                23 => 28,
                24 => 100_003,
                _ => 0,
            })
            .collect();
        round_trip(&values, |i| Signed {
            below: t.below[i % 59][i % 32],
            above: t.above[i % 59][i % 32],
            tail: &t.tail[i % 96],
        });
    }

    #[test]
    fn empty_and_all_zero_streams_cost_nothing() {
        let t = tables();
        let dist = |_| Signed {
            below: t.weight[0],
            above: t.weight[0],
            tail: &t.tail[0],
        };
        assert_eq!(round_trip(&[], dist), 0);
        assert_eq!(round_trip(&[0; 100_000], dist), 0);
        assert_eq!(encode(&[]).0, 0);
    }

    #[test]
    fn a_damaged_stream_does_not_finish_cleanly() {
        let t = tables();
        let dist = Signed {
            below: t.weight[40],
            above: t.weight[40],
            tail: &t.tail[40],
        };
        let mut events = Vec::new();
        (-40..40).for_each(|v| dist.record(v, &mut events));
        let (st, words) = encode(&events);
        let bytes: Vec<u8> = words.iter().flat_map(|w| w.to_le_bytes()).collect();
        let mut lane = Lane {
            st: st ^ 0x10000,
            pos: 0,
            end: words.len(),
        };
        (0..80).for_each(|_| _ = lane.signed(&bytes, dist));
        assert_eq!(lane.finish(), Err(Error::CorruptStream));
    }
}
