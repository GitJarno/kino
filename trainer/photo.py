"""Resumable U3+ Max photo recipe. The caller owns an input-specific job directory."""
import torch


def save_fit(state, path, seconds):
    """Save only the inputs needed by the deterministic post-training search."""
    def weights(params):
        return params.flat.detach().cpu(), {s.name: s.q_idx for s in params.coded}

    tmp = path.with_suffix('.tmp')
    torch.save(dict(net=weights(state.net), ctx=weights(state.ctx), lat=state.lat.detach().cpu(),
                    floors=list(map(int, state.floors)), seconds=seconds), tmp)
    tmp.replace(path)


def restore_fit(state, path):
    fit = torch.load(path, map_location='cpu', weights_only=True)
    for name in ('net', 'ctx'):
        params = getattr(state, name)
        flat, indices = fit[name]
        if flat.shape != params.flat.shape or set(indices) != {slot.name for slot in params.coded}:
            raise ValueError('incompatible fit checkpoint')
        params.flat.copy_(flat)
        for key, index in indices.items():
            params.set_q(key, index)
    if fit['lat'].shape != state.lat.shape or len(fit['floors']) != len(state.floors):
        raise ValueError('incompatible latent checkpoint')
    state.lat.copy_(fit['lat'])
    state.floors = fit['floors']
    return fit['seconds']


def train_photo(source, output, budget, reference=False, *, bounded=False, cli):
    """Pinned v4 RGB recipe, with separate synchronized stage measurements."""
    import time
    import numpy as np
    from trainer import train
    from . import native_pack, metal_encoder
    # Each arm runs in a fresh child so the reference has no patched operations.
    if bounded and reference:
        raise ValueError('the reference recipe must stay unchanged')
    reuse = not reference and metal_encoder.install().get('coarsen', False)
    start = time.perf_counter()
    options = train.Options(mode='neural', profile='u3+max', device='mps', lam=0.0018,
                            psy_train=1., bcn_rounds=3, max_bytes=budget)
    pixels, primaries = train.load_pixels(source)
    height, width, channels = pixels.shape
    if channels != 3:
        raise ValueError('only opaque RGB photos are supported')
    cfg = train.make_config(width, height, options, primaries)
    target = torch.from_numpy(pixels.astype(np.float32)/255).permute(2, 0, 1)[None].contiguous().to('mps')
    torch.manual_seed(options.seed)
    terms = train.Terms(ssim=options.ssim, s2=0.014*options.lam, xcn=7*options.lam,
                        xcn_peak=2.5*options.lam, hf_sharp=0.12, chroma=0.7)
    state = train.State(cfg, target, options.lam, terms, seed=options.seed)
    torch.mps.synchronize()
    fit = time.perf_counter()
    checkpoint = output.with_suffix('.short-fit-v1' if bounded else '.fit-v1')
    resumed = checkpoint.exists()
    if resumed:
        try:
            training = restore_fit(state, checkpoint)
        except Exception:
            checkpoint.unlink(missing_ok=True)
            raise
    else:
        train.fit(state, train.Recipe(steps=640 if bounded else 1200, reuse=reuse))
        torch.mps.synchronize()
        training = time.perf_counter() - fit
        save_fit(state, checkpoint, training)
    torch.mps.synchronize()
    refine = time.perf_counter()
    if bounded:
        train.bounded_search(state, options.ssim)
    else:
        train.optimise(state, options, lambda *_: None)
    torch.mps.synchronize()
    packing = time.perf_counter()
    model = state.export()
    if reference:
        from trainer import spec_codec as spec
        data = spec.encode_neural(model).data
        rows = height if height * width <= 600_000 else 64
        result = spec.check_roundtrip(data, model, rows=rows)
        output.write_bytes(data)
        report = dict(total_bytes=len(data), first_paint_bytes=spec.parse_header(data).ends[0],
                      clean_end=result['clean_end'], wrong_symbols=result['wrong_symbols'])
    else:
        report = native_pack.pack(model, output, cli)
    end = time.perf_counter()
    report.update(bounded=bounded, resumed=resumed, setup_seconds=fit-start, train_seconds=training,
                  refine_seconds=packing-refine,
                  pack_seconds=end-packing)
    return report
