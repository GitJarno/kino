"""Feed quantized tensors straight to the codec's native entropy coder and verifier."""
import json
import math
from pathlib import Path
import struct
import subprocess
import tempfile

from trainer import spec_codec as spec


def _web_states(model, profile="balanced"):
    """Spend more rANS lanes on causal waves and fewer on independent detail.

    Start from the native encoder's 1024 active cells per state. Double the
    power-of-two share per causal tile to shorten serial work at each barrier.
    Halve global detail states, rounding up to full 64-thread WebGPU groups.
    Zero requests the native default for skipped, small or capped stages.
    Compact minimizes causal states and uses one detail workgroup. Fewer
    states can impose more serial work and lengthen the decode.
    File size can increase and the fastest balance depends on the client.
    The native packer still rejects runs longer than 65535 words.
    """
    if profile not in ("balanced", "compact"):
        raise ValueError(f'unknown web lane profile {profile!r}')
    cfg = model.cfg
    counts = []
    for stage in (1, 2, 3):
        active = [p for p in cfg.stage_planes(stage) if model.planes[p].any()]
        budget = sum(model.planes[p].size for p in active) // 1024
        if stage < 3:
            tiles = max((math.prod(cfg.tile_grid(p)) for p in active), default=1)
            if tiles > 65535:
                raise ValueError(f'stage {stage} needs more than 65535 rANS states')
            share = budget // tiles
            # The next power of two doubles the native floor power of two.
            count = tiles << share.bit_length() if 2 <= share < spec.TILE_H else 0
            if profile == "compact":
                count = tiles
        else:
            count = 64 if profile == "compact" else (64 * ((budget + 127) // 128) if budget > 64 else 0)
        counts.append(count if count <= 65535 else 0)
    return tuple(counts)


def pack(model, out, cli, alpha=None, *, web_lanes=None):
    """Write and verify KNP3, optionally balancing rANS lanes for WebGPU."""
    cfg = model.cfg
    counts = _web_states(model, web_lanes) if web_lanes is not None else (0, 0, 0)
    mode = spec.MODE_NEURAL_ALPHA if alpha is not None else spec.MODE_NEURAL
    with tempfile.NamedTemporaryFile(suffix='.kstate', delete=False) as tmp:
        state = Path(tmp.name)
    try:
        with state.open('wb') as stream:
            stream.write(b'KST1' + spec.pack_header(mode, cfg, cfg.width, cfg.height, (32, 32, 32)))
            stream.write(struct.pack('<3H3f4i', *counts, *model.b3, *model.bo.flatten()))
            for plane in model.cal:
                stream.write(struct.pack('<BbB', *plane))
            if cfg.preview:
                stream.write(struct.pack('<3f', *model.r4b))
            for tensor in spec.tensor_specs(cfg):
                stream.write(bytes([model.q_idx[tensor.name], 254]))
                stream.write(model.q[tensor.name].astype('<i4', copy=False).tobytes())
            for plane in model.planes:
                stream.write(plane.astype('<i4', copy=False).tobytes())
            if alpha is not None:
                stream.write(bytes([len(alpha.levels), alpha.smooth]))
                stream.write(alpha.levels.astype('u1').tobytes())
                stream.write(alpha.index.astype('u1').tobytes())
        # pack-state compares source weights and latents, then decodes once with
        # one thread and once with all threads. The CLI fails on any mismatch.
        check = json.loads(subprocess.check_output([cli, 'pack-state', state, out], timeout=180))
    finally:
        state.unlink(missing_ok=True)
    if (check['symbol_errors'] or check['symbol_differences'] or check['pixel_differences']
            or not check['clean_termination'] or check['arm_peak_sum'] >= 2**24):
        raise ValueError('native verification failed')
    data = out.read_bytes()
    header = spec.parse_header(data)
    if header.cfg != cfg or header.mode != mode or len(data) != check['bytes']:
        raise ValueError('native header mismatch')
    return dict(total_bytes=len(data), first_paint_bytes=header.ends[0], clean_end=check['clean_termination'],
                wrong_symbols=check['symbol_errors'], verify=check)


def encode(model, alpha, cli, *, web_lanes=None):
    """Report exact wire sizes without packing the same tensors again in Python."""
    with tempfile.TemporaryDirectory() as tmp:
        out = Path(tmp)/'image.kino'
        check = pack(model, out, cli, alpha, web_lanes=web_lanes)['verify']
        data = out.read_bytes()
    first, second, end = spec.parse_header(data).ends
    weights = check['weight_bytes']
    stages = (first - spec.HEADER_BYTES - weights, second - first, end - second)
    if min(stages) < 0:
        raise ValueError('inconsistent native stage sizes')
    return spec.Packed(data, weights, stages, len(data) - end, None, check['arm_peak_sum'])


def self_test(root, cli):
    import numpy as np
    with tempfile.TemporaryDirectory() as tmp:
        out = Path(tmp)/'test.kino'
        for vector in ('u2_67x53', 'u3_64x48', 'alpha_64x48'):
            original = spec.decode((root/'tests/vectors'/(vector+'.kino')).read_bytes())
            pack(original.model, out, cli, original.alpha)
            check = spec.check_roundtrip(out.read_bytes(), original.model, original.alpha)
            if check['wrong_symbols'] or check['max_pixel_diff']:
                raise ValueError('reference decode mismatch')
            np.testing.assert_array_equal(spec.decode(out.read_bytes()).pixels(),
                                          original.pixels())
