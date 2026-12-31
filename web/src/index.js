// Public ESM entry point for the .kino (KNP3 v1) Full-GPU WebGPU + Progressive Web SDK.

export { KinoDecoder } from "./decoder.js";
export {
  HEADER_SIZE,
  MODE_NEURAL,
  MODE_FLAT,
  MODE_NEURAL_ALPHA,
  FLAG_PREVIEW_HEAD,
  FLAG_DITHER,
  FLAG_FULL_CROSS_GATE,
  FLAG_HALF_OWN_ONLY,
  TILE_H,
  computeGeometry,
  tileWidthForPlane,
  tileGrid,
  statesPerTile,
  parseHeader,
  parseWeightBlock,
  parseStageChunk,
} from "./parser.js";
export {
  decodeFlatIndices,
  decodeFlatPayload,
  decodeAlphaPayload,
  smoothSoftAlpha,
} from "./flat.js";
export {
  M_PROB,
  LBMIN,
  LBN,
  WLBN,
  DN,
  FTN,
  GTN,
  FGN,
  buildEntropyTables,
  getEntropyTables,
  buildGpuTables,
  getGpuTables,
  buildFlatTables,
  getFlatTables,
} from "./tables.js";
export {
  toFloat16Array,
  packArmWeights,
  makeEntropyUniform,
  extWGSL,
  waveWGSL,
  coarseWGSL,
  detailWGSL,
  ransWGSL,
} from "./wgsl-entropy.js";
export {
  stageSpec,
  stageLayout,
  packStageWeights,
  stageWGSL,
  packCoarseWGSL,
  packOwnWGSL,
  upHWGSL,
  upVWGSL,
  packPreviewWeights,
  previewQWGSL,
  previewUpWGSL,
  alphaCompositeWGSL,
  blitCanvasWGSL,
} from "./wgsl-synth.js";
