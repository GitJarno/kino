"""Compare the real v4 operations, including their derivatives, on the same GPU."""
import time
import torch
from . import metal_encoder as fast, photo
from trainer import models, psy


def sample(shape):
    return torch.rand(shape, device="mps", requires_grad=True)


def evaluate(fn, inputs):
    out = fn()
    return [out.detach(), *torch.autograd.grad(out.sum(), inputs)]


def compare(name, expected, actual, atol, rtol):
    for a,b in zip(expected,actual):
        torch.testing.assert_close(a,b,rtol=rtol,atol=atol)
    print(name, "max absolute errors", [(a-b).abs().max().item() for a,b in zip(expected,actual)])


def detail_case(w, h):
    from trainer import optimize, spec_codec
    cfg = spec_codec.Config(w, h, 4, f_ch=16)
    state = optimize.State(cfg, sample((1, 3, h, w)).detach(), 0.0018)
    search = optimize.Rdoq(state, state.dist, 0.0018)
    search.load(torch.randint(-64, 65, (search.ly.total,), device='mps').float())
    search.cal[:3] = [(87, -7, 1), (255, -104, 0), (1, 12, 3)]
    def evaluate(fn):
        result = []
        for p in range(3):
            sym, cost = fn(search, p, search.q[search.span(p)], search.f[p])
            result.extend([*sym, cost])
        return result
    return evaluate


def check_resume():
    """Compare every field that feeds the post-training search, without fitting."""
    import tempfile
    from pathlib import Path
    from trainer import optimize, spec_codec

    cfg = spec_codec.Config(67, 53, 4, f_ch=16)
    target = torch.rand(1, 3, 53, 67)
    original, restored = (optimize.State(cfg, target, 0.0018) for _ in range(2))
    original.lat.random_(-32, 32)
    original.floors[0] = 3
    for params in (original.ctx, original.net):
        params.flat.mul_(0.75)
        slot = params.coded[0]
        params.set_q(slot.name, slot.q_idx - 2)
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp)/'image.fit-v1'
        photo.save_fit(original, path, 12.5)
        if photo.restore_fit(restored, path) != 12.5 or original.floors != restored.floors:
            raise ValueError('bad checkpoint metadata')
    for a, b in ((original.net, restored.net), (original.ctx, restored.ctx)):
        for attr in ('flat', 'step', 'lo', 'hi', 'safe_step', 'rounded'):
            torch.testing.assert_close(getattr(a, attr), getattr(b, attr), rtol=0, atol=0)
        torch.testing.assert_close(a.quantised(), b.quantised(), rtol=0, atol=0)
    torch.testing.assert_close(original.lat, restored.lat, rtol=0, atol=0)


def check_coarsen(device):
    from trainer import optimize, train
    cfg = train.make_config(67, 53, train.Options(profile='u3+max'))
    target = torch.rand((1, 3, 53, 67), device=device)
    a, b = [optimize.State(cfg, target, 0.0018) for _ in range(2)]
    a.lat.random_(-9, 10)
    b.lat.copy_(a.lat)
    expected, actual = optimize.coarsen_steps(a, reuse=False), optimize.coarsen_steps(b)
    if expected != actual:
        raise ValueError('quantizer search changed a slot')
    for ref, new in ((a.net, b.net), (a.ctx, b.ctx)):
        for attr in ('flat', 'step', 'lo', 'hi', 'safe_step', 'rounded'):
            torch.testing.assert_close(getattr(ref, attr), getattr(new, attr), rtol=0, atol=0)
        torch.testing.assert_close(ref.quantised(), new.quantised(), rtol=0, atol=0)


def check_readers():
    """Large planes can produce incorrect rate estimates even when scatter succeeds."""
    from trainer import optimize, train

    def maps(cfg, device):
        target = torch.zeros((1, 3, cfg.height, cfg.width), device=device)
        state = optimize.State(cfg, target, 0.0018)
        search = optimize.Rdoq(state, state.dist, state.lam)
        search.load(state.lat)
        return [search.readers_of(p).cpu() for p in range(3, cfg.planes)]

    for w, h in ((720, 720), (1440, 480)):
        cfg = train.make_config(w, h, train.Options(profile='u3+max'))
        for ref, actual in zip(maps(cfg, 'cpu'), maps(cfg, 'mps'), strict=True):
            torch.testing.assert_close(ref, actual, rtol=0, atol=0)


def tile_case(w, h):
    ref = sample((1, 3, h, w)).detach()
    x = (ref + 0.08 * (sample(ref.shape) - 0.5)).detach().requires_grad_()
    ops = psy.Opsin(ref)

    def run(fn):
        return evaluate(lambda: fn(ops, x, 0.014, 7., 2.5), [x])
    return run


def time_tiles(run):
    import statistics
    # Compare against the previous optimized path with the same reduction,
    # input, gradients and six scales. Never compare a cold run with a warm one.
    samples = {'previous': [], 'tiled': []}
    for i in range(7):
        order = [('previous', fast.measure), ('tiled', fast.tiled_measure)]
        for label, fn in order[::(-1 if i % 2 else 1)]:
            torch.mps.synchronize()
            start = time.perf_counter()
            for _ in range(4):
                run(fn)
            torch.mps.synchronize()
            samples[label].append((time.perf_counter() - start) * 250)
    speedup = statistics.median(samples['previous']) / statistics.median(samples['tiled'])
    return dict(runs_ms=samples, speedup=speedup)


def benchmark_tiles():
    if fast.gpu.tile_reduce.thread_execution_width != 32:
        raise ValueError('unexpected SIMD width')
    measured = {}
    for w, h in ((9, 8), (33, 17), (135, 111), (320, 457), (1280, 720)):
        run = tile_case(w, h)
        compare('tiles', run(fast.measure), run(fast.tiled_measure), 2e-5, 0.002)
        if w >= 320:
            measured[str(w)] = time_tiles(run)
    return dict(by_width=measured, enabled=all(v['speedup'] >= 1.05 for v in measured.values()))


def optional_checks():
    # Keep the original operation if a device fails its numerical or speed test.
    def coarsening():
        check_coarsen('mps')
        return dict(enabled=True)

    result = {}
    for name, run in (('coarsen', coarsening), ('tiles', benchmark_tiles)):
        try:
            result[name] = run()
        except (AssertionError, ValueError, RuntimeError) as error:
            result[name] = dict(enabled=False, error=str(error)[:400])
    return result


def check():
    torch.manual_seed(127)
    y, mu, lb, lat = [sample(12701)*12-6 for _ in range(4)]
    fn = lambda: models.LaplaceBits.apply(y, mu, lb, lat, -3.25)
    inputs = [mu, lb, lat]
    bits = evaluate(fn, inputs)
    ref = sample((1,3,111,135)).detach()
    x = (ref + 0.03*sample(ref.shape)).detach().requires_grad_()
    ops = psy.Opsin(ref)
    score = lambda: ops.measure(x, 0.014, 7., 2.5)
    scores = evaluate(score,[x])
    a = sample((1,12,17,33))
    gauss = lambda: psy._Blur.apply(a, ops.taps)
    old = evaluate(gauss,[a])
    fast.install(validating=True)
    run = detail_case(135, 111)
    compare('detail', run(fast.REFERENCE_EVALUATE), run(fast.evaluate), 0, 0)
    compare("blur",old,evaluate(gauss,[a]),2e-6,1e-5)
    compare("rate",bits,evaluate(fn,inputs),3e-5,2e-5)
    compare("loss",scores,evaluate(score,[x]),2e-5,0.002)


def benchmark(report):
    import json
    import statistics
    from pathlib import Path

    def write(path, data):
        tmp = path.with_suffix('.tmp')
        tmp.write_text(json.dumps(data, sort_keys=True))
        tmp.replace(path)

    run = detail_case(1280, 720)
    ref, new = fast.REFERENCE_EVALUATE, fast.evaluate
    compare('720p detail', run(ref), run(new), 0, 0)
    timings = {'reference': [], 'metal': []}
    for i in range(7):
        order = [('reference', ref), ('metal', new)]
        for label, fn in order[::(-1 if i % 2 else 1)]:
            torch.mps.synchronize()
            start = time.perf_counter()
            for _ in range(4):
                run(fn)
            torch.mps.synchronize()
            timings[label].append((time.perf_counter() - start) * 250)
    result = {k + '_ms': statistics.median(v) for k, v in timings.items()}
    result['detail_speedup'] = result['reference_ms'] / result['metal_ms']
    result['runs_ms'] = timings
    fit = optional_checks()
    result.update(fit)
    write(fast.HERE/'fit.json', {key: value['enabled'] for key, value in fit.items()})
    print(json.dumps(result), flush=True)
    write(Path(report), result)


if __name__ == "__main__":
    import argparse
    from . import native_pack
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--cli', required=True, help='path to the release-fast kino binary')
    parser.add_argument('--report', default='benchmark.json')
    args = parser.parse_args()
    (fast.HERE/'fit.json').unlink(missing_ok=True)
    native_pack.self_test(fast.HERE.parent, args.cli)
    check_resume()
    check_readers()
    check()
    benchmark(args.report)
