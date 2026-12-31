//! §6: the latent planes and the three stage chunks that carry them.

use crate::arm::{ArmRange, Batch, Coder, Context, Dist, Model, Tiles};
use crate::bytes::{Reader, filled};
use crate::header::Geometry;
use crate::rans::{Event, Lane, MAX_RECORDED, encode};
use crate::{Error, par};
use alloc::vec::Vec;

/// The quantized latent planes `D1, D2, D3, LL` and the coarse pyramid, indexed by plane.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Latents {
    pub(crate) planes: Vec<Vec<i32>>,
}

impl Latents {
    /// Wraps planes `0..P`, each row-major with the dimensions `geometry` gives it.
    pub fn new(geometry: &Geometry, planes: Vec<Vec<i32>>) -> Result<Self, Error> {
        let latents = Self { planes };
        latents.check(geometry)?;
        Ok(latents)
    }

    pub(crate) fn check(&self, geometry: &Geometry) -> Result<(), Error> {
        let fits = |(p, plane): (usize, &Vec<i32>)| {
            let (w, h) = geometry.plane_dims(p);
            plane.len() == w * h
        };
        let complete = self.planes.len() == geometry.planes();
        if complete && self.planes.iter().enumerate().all(fits) {
            Ok(())
        } else {
            Err(Error::InvalidInput)
        }
    }

    /// Plane `p` in row-major order.
    pub fn plane(&self, p: usize) -> &[i32] {
        &self.planes[p]
    }

    /// All planes, `D1` first.
    pub fn planes(&self) -> &[Vec<i32>] {
        &self.planes
    }
}

/// The parsed framing of one stage chunk.
pub(crate) struct Chunk<'a> {
    pub(crate) skip: u16,
    pub(crate) lanes: Vec<Lane>,
    /// Little-endian `u16` words of all lanes.
    pub(crate) words: &'a [u8],
}

impl<'a> Chunk<'a> {
    /// Parses a chunk that must fill `bytes` exactly and carry `planes` planes.
    pub(crate) fn parse(bytes: &'a [u8], planes: usize) -> Result<Self, Error> {
        let mut r = Reader::at(bytes, 0);
        let (count, skip, mean) = (r.u16()?, r.u16()?, r.u16()?);
        if count == 0 || skip >> planes != 0 {
            return Err(Error::InvalidChunk);
        }
        let states = r.take(4 * usize::from(count))?;
        let mut lanes = Vec::with_capacity(count.into());
        // At most 65535 runs of 65535 words, which just fits 32 bits. Twice that does not.
        let mut pos = 0;
        for st in states.chunks_exact(4) {
            let len = match r.u8()? as i8 {
                i8::MIN => r.u16()?,
                delta => mean
                    .checked_add_signed(delta.into())
                    .ok_or(Error::InvalidChunk)?,
            };
            let end = pos + usize::from(len);
            let st = u32::from_le_bytes([st[0], st[1], st[2], st[3]]);
            lanes.push(Lane { st, pos, end });
            pos = end;
        }
        let words = r.take(pos.checked_mul(2).ok_or(Error::Truncated)?)?;
        if r.is_empty() {
            Ok(Self { skip, lanes, words })
        } else {
            Err(Error::InvalidChunk)
        }
    }
}

/// Frames the lanes' events as a chunk.
fn write_chunk(skip: u16, lanes: &[Vec<Event>]) -> Result<Vec<u8>, Error> {
    let coded: Vec<_> = lanes.iter().map(|events| encode(events)).collect();
    let words: usize = coded.iter().map(|(_, words)| words.len()).sum();
    let mean = ((words + coded.len() / 2) / coded.len()).min(u16::MAX.into()) as u16;

    let mut out = Vec::new();
    out.extend((coded.len() as u16).to_le_bytes());
    out.extend(skip.to_le_bytes());
    out.extend(mean.to_le_bytes());
    out.extend(coded.iter().flat_map(|(st, _)| st.to_le_bytes()));
    for (_, words) in &coded {
        let len = u16::try_from(words.len()).map_err(|_| Error::InvalidChunk)?;
        match i8::try_from(i32::from(len) - i32::from(mean)) {
            Ok(delta) if delta != i8::MIN => out.push(delta as u8),
            _ => {
                out.push(i8::MIN as u8);
                out.extend(len.to_le_bytes());
            }
        }
    }
    out.extend(
        coded
            .iter()
            .flat_map(|(_, words)| words)
            .flat_map(|w| w.to_le_bytes()),
    );
    Ok(out)
}

/// Reads values from the lanes of a tile or of a group of interleaved states.
struct Decoder<'a> {
    lanes: &'a mut [Lane],
    words: &'a [u8],
}

impl Coder for Decoder<'_> {
    fn code(&mut self, lane: usize, _: usize, dist: Dist<'_>) -> Result<i32, Error> {
        let residual = self.lanes[lane].signed(self.words, dist.residual);
        (dist.mean + residual)
            .try_into()
            .map_err(|_| Error::SymbolRange)
    }
}

/// Decodes the planes of `stage` from its chunk into `latents` and `context`.
pub(crate) fn decode_stage(
    model: &Model,
    stage: u8,
    bytes: &[u8],
    threads: usize,
    latents: &mut Latents,
    context: &mut Context,
) -> Result<(), Error> {
    let geometry = &model.geometry;
    let planes = geometry.stage_planes(stage);
    let Chunk {
        skip,
        mut lanes,
        words,
    } = Chunk::parse(bytes, planes.len())?;
    for (k, p) in planes.enumerate() {
        let (w, h) = geometry.plane_dims(p);
        let plane = &mut latents.planes[p];
        if skip >> k & 1 == 1 {
            *plane = filled(0, w * h)?;
        } else if p >= 3 {
            *plane = filled(0, w * h)?;
            let tiles = &Tiles::new(model, p);
            let share = tiles.lanes(lanes.len()).ok_or(Error::InvalidChunk)?;
            let jobs = lanes.chunks_mut(share).take(tiles.count()).enumerate();
            let coded = par::map(threads, jobs, |(ti, lanes)| {
                let mut coder = Decoder { lanes, words };
                model.code_tile(context, p, tiles, ti, share, &mut coder)
            })?;
            for (ti, values) in coded.iter().enumerate() {
                tiles.scatter(ti, values, plane);
            }
        } else {
            let states = lanes.len();
            let group = states.div_ceil(threads.max(1));
            let jobs = lanes.chunks_mut(group).enumerate();
            let mut coded = par::map(threads, jobs, |(g, lanes)| {
                let range = g * group..g * group + lanes.len();
                let mut coder = Decoder { lanes, words };
                model.code_detail(context, p, range, states, &mut coder)
            })?;
            if coded.len() == 1 {
                *plane = coded.swap_remove(0);
            } else {
                *plane = filled(0, w * h)?;
                for (g, values) in coded.iter().enumerate() {
                    let width = group.min(states - g * group);
                    for (turn, run) in values.chunks(width).enumerate() {
                        plane[turn * states + g * group..][..run.len()].copy_from_slice(run);
                    }
                }
            }
        }
        context.set(p, geometry.scale_of(p), plane);
    }
    lanes.iter().try_for_each(Lane::finish)
}

/// Records the events that code known values. Fails with [`Error::ArmRange`] as soon as shader
/// decoders could not reproduce a prediction.
struct Recorder<'a> {
    lanes: &'a mut [Vec<Event>],
    plane: &'a [i32],
    range: &'a mut ArmRange,
}

impl Coder for Recorder<'_> {
    fn code(&mut self, lane: usize, cell: usize, dist: Dist<'_>) -> Result<i32, Error> {
        // Checked per cell, because the predictions of a model out of range can be so far off that
        // recording their residuals would exhaust memory.
        if !self.range.is_exact() {
            return Err(Error::ArmRange);
        }
        let value = self.plane[cell];
        let residual = i64::from(value) - dist.mean;
        if residual.unsigned_abs() > MAX_RECORDED {
            return Err(Error::SymbolRange);
        }
        dist.residual.record(residual, &mut self.lanes[lane]);
        Ok(value)
    }

    fn audit(&mut self, model: &Model, context: &Context, batch: &Batch) {
        self.range.include(model, context, batch);
    }
}

/// Context values of every plane, from known latents.
pub(crate) fn full_context(geometry: &Geometry, latents: &Latents) -> Context {
    let mut context = Context::new(geometry);
    for (p, plane) in latents.planes.iter().enumerate() {
        context.set(p, geometry.scale_of(p), plane);
    }
    context
}

/// Encodes the planes of `stage` as a chunk with `states` rANS states (`0` picks a number).
pub(crate) fn encode_stage(
    model: &Model,
    stage: u8,
    latents: &Latents,
    context: &Context,
    states: u16,
    range: &mut ArmRange,
) -> Result<Vec<u8>, Error> {
    let planes = model.geometry.stage_planes(stage);
    let mut skip = 0;
    let (mut cells, mut units) = (0, 1);
    for (k, p) in planes.clone().enumerate() {
        let plane = latents.plane(p);
        if plane.iter().all(|&q| q == 0) {
            skip |= 1 << k;
        } else {
            cells += plane.len();
            if p >= 3 {
                units = units.max(Tiles::new(model, p).count());
            }
        }
    }
    let states = match states {
        // About 1024 cells per state keeps the per-state overhead near one percent.
        0 => match (cells / (1024 * units)).max(1) {
            share if stage < 3 => units * (1 << share.min(128).ilog2()),
            share => share,
        }
        .min(u16::MAX.into()),
        n => n.into(),
    };
    let mut lanes: Vec<_> = (0..states).map(|_| Vec::new()).collect();
    for (_, p) in planes.enumerate().filter(|(k, _)| skip >> k & 1 == 0) {
        let plane = latents.plane(p);
        if p >= 3 {
            let tiles = Tiles::new(model, p);
            let share = tiles.lanes(states).ok_or(Error::InvalidChunk)?;
            for (ti, lanes) in lanes.chunks_mut(share).take(tiles.count()).enumerate() {
                let mut coder = Recorder {
                    lanes,
                    plane,
                    range,
                };
                model.code_tile(context, p, &tiles, ti, share, &mut coder)?;
            }
        } else {
            let mut coder = Recorder {
                lanes: &mut lanes,
                plane,
                range,
            };
            model.code_detail(context, p, 0..states, states, &mut coder)?;
        }
    }
    write_chunk(skip, &lanes)
}

/// Visits every cell a stage codes, only to measure the range of the integer model.
struct Auditor<'a> {
    plane: &'a [i32],
    range: &'a mut ArmRange,
}

impl Coder for Auditor<'_> {
    fn code(&mut self, _: usize, cell: usize, _: Dist<'_>) -> Result<i32, Error> {
        Ok(self.plane[cell])
    }

    fn audit(&mut self, model: &Model, context: &Context, batch: &Batch) {
        self.range.include(model, context, batch);
    }
}

/// The range of the integer model over all planes that are not entirely zero.
pub(crate) fn audit(model: &Model, latents: &Latents) -> Result<ArmRange, Error> {
    let context = &full_context(&model.geometry, latents);
    let mut range = ArmRange::default();
    for p in 0..model.geometry.planes() {
        let plane = latents.plane(p);
        if plane.iter().all(|&q| q == 0) {
            continue;
        }
        let mut coder = Auditor {
            plane,
            range: &mut range,
        };
        if p >= 3 {
            let tiles = Tiles::new(model, p);
            for ti in 0..tiles.count() {
                model.code_tile(context, p, &tiles, ti, 1, &mut coder)?;
            }
        } else {
            model.code_detail(context, p, 0..1, 1, &mut coder)?;
        }
    }
    Ok(range)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::rans::Signed;
    use crate::tables::Tables;

    #[test]
    fn chunk_framing_round_trips_uneven_lanes() {
        let tables = Tables::new();
        let dist = Signed {
            below: 700,
            above: 700,
            tail: &tables.tail[50],
        };
        // Lane lengths from empty to far beyond what a one-byte delta can express.
        let lanes: Vec<Vec<Event>> = [0, 1, 3000, 40, 0]
            .iter()
            .map(|&n| {
                let mut events = Vec::new();
                (0..n).for_each(|i| dist.record(i % 200 - 100, &mut events));
                events
            })
            .collect();
        let bytes = write_chunk(0b10, &lanes).unwrap();
        let chunk = Chunk::parse(&bytes, 3).unwrap();
        assert_eq!((chunk.skip, chunk.lanes.len()), (0b10, 5));
        for (lane, events) in chunk.lanes.iter().zip(&lanes) {
            let (st, words) = encode(events);
            let run = &chunk.words[2 * lane.pos..2 * lane.end];
            assert_eq!(lane.st, st);
            assert!(
                run.iter()
                    .copied()
                    .eq(words.iter().flat_map(|w| w.to_le_bytes()))
            );
        }
        assert_eq!(Chunk::parse(&bytes, 1).err(), Some(Error::InvalidChunk));
        for n in 0..bytes.len() {
            assert_eq!(Chunk::parse(&bytes[..n], 3).err(), Some(Error::Truncated));
        }
        let longer = [&bytes[..], &[0]].concat();
        assert_eq!(Chunk::parse(&longer, 3).err(), Some(Error::InvalidChunk));
    }
}
