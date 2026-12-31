//! Reading and writing neural files (modes 0 and 2) as a whole.

use crate::arm::{ArmRange, Context, Model};
use crate::bytes::{Reader, filled};
use crate::header::HEADER_LEN;
use crate::latents::{self, Latents};
use crate::synth::Synthesis;
use crate::tables::Tables;
use crate::weights::Weights;
use crate::{Error, Header, Mode};
use alloc::vec::Vec;

/// A neural file whose header and weights have been read.
///
/// Only the bytes up to the end of the requested stage need to be present, so a decoder can be
/// created from the first kilobytes of a stream.
pub struct NeuralDecoder<'a> {
    bytes: &'a [u8],
    header: Header,
    weights: Weights,
    weights_end: usize,
    model: Model,
}

impl<'a> NeuralDecoder<'a> {
    /// Parses the header and the WeightBlock.
    pub fn new(bytes: &'a [u8]) -> Result<Self, Error> {
        let header = Header::parse(bytes)?;
        match header.mode {
            Mode::Flat => return Err(Error::WrongMode),
            Mode::Neural if bytes.len() > header.stage_end[2] as usize => {
                return Err(Error::InvalidStageOffsets);
            }
            _ => {}
        }
        let tables = Tables::new();
        let mut r = Reader::at(bytes, HEADER_LEN);
        let weights = Weights::read(&header, &tables, &mut r)?;
        let model = Model::new(&header, &weights, tables);
        Ok(Self {
            bytes,
            header,
            weights,
            weights_end: r.pos(),
            model,
        })
    }

    /// The file's header.
    pub fn header(&self) -> &Header {
        &self.header
    }

    /// The file's weights.
    pub fn weights(&self) -> &Weights {
        &self.weights
    }

    /// Byte range of the chunk that carries `stage`.
    fn chunk(&self, stage: u8) -> Result<&'a [u8], Error> {
        let end = |stage: u8| self.header.stage_end[usize::from(stage) - 1] as usize;
        let start = if stage == 1 {
            self.weights_end
        } else {
            end(stage - 1)
        };
        if start > end(stage) {
            return Err(Error::InvalidStageOffsets);
        }
        self.bytes.get(start..end(stage)).ok_or(Error::Truncated)
    }

    /// Bytes of the WeightBlock, and the number of rANS states and skipped-plane mask of each stage.
    pub fn layout(&self) -> Result<Layout, Error> {
        let mut stages = [(0, 0); 3];
        for (stage, info) in (1..=3).zip(&mut stages) {
            let mut r = Reader::at(self.chunk(stage)?, 0);
            *info = (r.u16()?, r.u16()?);
        }
        Ok(Layout {
            weight_bytes: self.weights_end - HEADER_LEN,
            states: stages.map(|(states, _)| states),
            skipped: stages.map(|(_, skipped)| skipped),
        })
    }

    /// Decodes the latents of stages `1..=max_stage`; planes of later stages are zero.
    ///
    /// `threads` above 1 needs the `parallel` feature and does not change the result.
    pub fn latents(&self, max_stage: u8, threads: usize) -> Result<Latents, Error> {
        if !(1..=3).contains(&max_stage) {
            return Err(Error::InvalidStage);
        }
        let geometry = &self.model.geometry;
        // Checks that every chunk is present before allocating anything for the image.
        (1..=max_stage).try_for_each(|stage| self.chunk(stage).map(drop))?;
        let mut planes = Vec::new();
        for p in 0..geometry.planes() {
            let (w, h) = geometry.plane_dims(p);
            // Decoding replaces the planes of the requested stages.
            let later = geometry.stage_of(p) > max_stage;
            planes.push(filled(0, if later { w * h } else { 0 })?);
        }
        let mut latents = Latents { planes };
        let mut context = Context::new(geometry);
        for stage in 1..=max_stage {
            let chunk = self.chunk(stage)?;
            latents::decode_stage(
                &self.model,
                stage,
                chunk,
                threads,
                &mut latents,
                &mut context,
            )?;
        }
        Ok(latents)
    }

    /// Renders `latents` as opaque RGBA8 into `out` (`width * height * 4` bytes).
    ///
    /// Stage 1 uses the preview head if the file has one; every other case runs the full network.
    pub fn render(
        &self,
        latents: &Latents,
        stage: u8,
        threads: usize,
        out: &mut [u8],
    ) -> Result<(), Error> {
        if out.len() != self.header.pixels() * 4 {
            return Err(Error::InvalidInput);
        }
        Synthesis::new(&self.header, &self.weights).render(latents, stage, threads, out)
    }

    /// Measures how close the integer model comes to the limits of shader arithmetic.
    pub fn arm_range(&self, latents: &Latents) -> Result<ArmRange, Error> {
        latents.check(&self.model.geometry)?;
        latents::audit(&self.model, latents)
    }
}

/// Section sizes and entropy-coder parameters of a neural file.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Layout {
    /// Size of the WeightBlock.
    pub weight_bytes: usize,
    /// Number of rANS states per stage.
    pub states: [u16; 3],
    /// `skip_mask` per stage.
    pub skipped: [u16; 3],
}

/// Everything a neural file stores, before entropy coding.
#[derive(Clone, Debug, PartialEq)]
pub struct NeuralImage {
    /// The header; its mode must be [`Mode::Neural`] and its stage offsets are ignored.
    pub header: Header,
    /// Weights matching [`crate::tensor_layout`] of the header.
    pub weights: Weights,
    /// The latent planes.
    pub latents: Latents,
    /// Number of rANS states per stage; `0` picks one.
    pub states: [u16; 3],
}

impl NeuralImage {
    /// Encodes the file.
    ///
    /// Fails with [`Error::ArmRange`] if shader decoders could not reproduce the entropy model.
    pub fn encode(&self) -> Result<Vec<u8>, Error> {
        let Self {
            header,
            weights,
            latents,
            states,
        } = self;
        let mut header = *header;
        header.validate()?;
        if header.mode != Mode::Neural {
            return Err(Error::WrongMode);
        }
        let geometry = &header.geometry();
        latents.check(geometry)?;
        let mut out = header.to_bytes().to_vec();
        out.extend(weights.to_bytes(&header)?);

        let model = &Model::new(&header, weights, Tables::new());
        let context = &latents::full_context(geometry, latents);
        let mut range = ArmRange::default();
        for (stage, (&states, end)) in (1..).zip(states.iter().zip(&mut header.stage_end)) {
            let chunk = latents::encode_stage(model, stage, latents, context, states, &mut range)?;
            out.extend(chunk);
            *end = out
                .len()
                .try_into()
                .map_err(|_| Error::InvalidStageOffsets)?;
        }
        out[..HEADER_LEN].copy_from_slice(&header.to_bytes());
        Ok(out)
    }
}
