"""End-to-end checks on tiny pictures. CPU only; runs the checks side by side in a few processes.

    python -m trainer.test_smoke        (or: pytest trainer/test_smoke.py)

Files are also decoded by the Rust tool when target/ holds a build of it, or KINO_CLI names one.
"""

from __future__ import annotations

import json
import os
import shutil
import struct
import subprocess
import sys
import tempfile
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import torch
from torch.utils._python_dispatch import TorchDispatchMode

from . import spec_codec as spec
from .models import KinoArm, KinoSynth
from .optimize import State
from .spec_codec import PROFILES, Alpha, Config, IntModel, KinoError, Synthesis
from .train import Options, Recipe, encode_image, fit

QUICK = Recipe(steps=30)


def photo(width: int, height: int, seed: int = 0) -> np.ndarray:
    """Shading, an edge, a texture, clipped white and black."""
    y, x = np.mgrid[0:height, 0:width] / max(width, height)
    a = np.stack([0.3 + 0.5 * x + 0.1 * np.sin(20 * y), 0.4 + 0.3 * np.sin(6 * x + 4 * y), 0.6 - 0.4 * y], -1)
    a[(x - 0.4) ** 2 + (y - 0.3) ** 2 < 0.03] = 0.9, 0.5, 0.2
    a += 0.06 * np.sin(60 * x + 40 * y)[..., None] * (x > 0.6)[..., None]
    a[: height // 6, : width // 5] = 1.0
    a[-height // 8 :, -width // 4 :] = 0.0
    return np.clip(np.rint((a + np.random.default_rng(seed).normal(0, 0.01, a.shape)) * 255), 0, 255).astype(np.uint8)


def random_model(cfg: Config, seed: int = 0) -> spec.Model:
    """Weights and latents that no training would produce, one plane and one tensor all zero."""
    r, q, steps = np.random.default_rng(seed), {}, {}
    for s in spec.tensor_specs(cfg):
        steps[s.name] = int(r.integers(6, 17)) if s.frac is None else 2 * int(r.integers(3, s.frac + 1))
        limit = 31000 if s.frac is None else 2047 >> (s.frac - steps[s.name] // 2)
        q[s.name] = (
            np.rint(r.laplace(0, (0.125 if s.frac is None else 0.06) / spec.q_step(steps[s.name]), s.shape))
            .clip(-limit, limit)
            .astype(np.int64)
        )
    q["a1b"][:] = 0
    planes = [
        np.rint(r.laplace(0, 0.8 if p < 3 else 2 + 2 * p, cfg.plane_shape(p))).astype(np.int64)
        for p in range(cfg.planes)
    ]
    planes[1][:] = 0
    cal = [(int(r.integers(20, 200)), int(r.integers(-60, 60)), int(r.integers(0, 40))) for _ in planes]
    return spec.Model(
        cfg,
        q,
        steps,
        r.random(3).astype(np.float32),
        r.integers(-3000, 3000, (2, 2)),
        cal,
        planes,
        r.random(3).astype(np.float32),
    )


def as_torch(model: spec.Model, dtype) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
    """(flat latents, named weights in real units)"""
    w = {k: torch.from_numpy(np.asarray(v)) for k, v in model.floats(np.float64).items()}
    w |= {
        s.name: torch.from_numpy(model.arm_ints()[s.name] / 2.0**s.frac) for s in spec.tensor_specs(model.cfg) if s.frac
    }
    w["bo"] = torch.from_numpy(model.bo / 32768.0)
    return torch.from_numpy(np.concatenate([p.reshape(-1) for p in model.planes])).to(dtype), {
        k: v.to(dtype) for k, v in w.items()
    }


CONFIGS = [
    Config(67, 53, 4, **PROFILES["u2+"], tile_w=40),
    Config(64, 48, 5, **PROFILES["u3+"]),
    Config(67, 53, 5, **PROFILES["u3+max"], tile_w=128),
]


def test_synthesis_matches_the_reference():
    worst = 0.0
    for cfg in CONFIGS:
        model = random_model(cfg)
        for torch_type, numpy_type in ((torch.float32, np.float32), (torch.float64, np.float64)):
            lat, w = as_torch(model, torch_type)
            rgb, small = KinoSynth(cfg)(lat, w, preview="full")
            rgb, small, ref = (
                rgb[0].permute(1, 2, 0).numpy(),
                small[0].permute(1, 2, 0).numpy(),
                Synthesis(model, dtype=numpy_type),
            )
            error = max(np.abs(rgb - ref.rgb()).max(), np.abs(small - ref.preview()).max())
            if torch_type == torch.float32:
                worst = max(worst, float(error))
                assert error < 1e-4
            else:  # single precision may land on either side of a rounding boundary, double precision may not
                assert error < 1e-9 and (spec.to_u8(rgb, True) == spec.to_u8(ref.rgb(), True)).all()
    return f"max f32 difference {worst:.1e}, 0 LSB in f64"


def test_context_model_matches_the_integer_reference():
    peak = cells = 0
    for cfg in CONFIGS:
        model = random_model(cfg)
        arm, ref, (lat, w) = KinoArm(cfg), IntModel.of(model), as_torch(model, torch.float32)
        s = arm.normalise(lat)
        raw, sums = arm(s, w, exact=True), arm.ifce_planes(s, w)
        for p in range(cfg.planes):
            m, l = ref.plane_raw(p, model.planes)
            here = slice(arm.layout.offset[p], arm.layout.offset[p + 1])
            assert ((raw[:, here].double() * 32768).numpy() == np.stack((m, l))).all(), f"plane {p}"
            assert torch.equal(arm.plane(p, s, sums[p], w), raw[:, here]), f"plane {p} on its own"
            gain, bias, floor = model.cal[p]
            sym, (mi, d, lb) = arm.symbols(raw[:, here], p, gain, bias), ref.params(p, m, l, gain, bias)
            assert all((a.numpy() == b).all() for a, b in zip(sym, (mi, d, lb))), f"plane {p} symbols"
            bits = arm.coded_bits(lat[here], sym, floor).numpy()
            assert np.allclose(bits, spec.laplace_bits(model.planes[p].reshape(-1) - mi, lb, d, floor), atol=1e-3)
        peak, cells = max(peak, ref.peak), cells + lat.numel()
    assert peak < spec.EXACT_F32
    return f"{cells} cells equal, largest partial sum {peak} < 2^24"


class HostWaits(TorchDispatchMode):
    """Counts operations that read a value back or build a tensor from host data: the host waits for the GPU in each."""

    names, count = {"_local_scalar_dense", "lift_fresh", "nonzero", "masked_select", "equal"}, 0

    def __torch_dispatch__(self, operation, types, args=(), kwargs=None):
        self.count += operation._schema.name.split("::")[1] in self.names
        return operation(*args, **(kwargs or {}))


def test_training_steps_never_wait_for_the_device():
    waits, cfg = [], Config(32, 24, 3, **PROFILES["u3+"])
    target = torch.from_numpy(photo(32, 24).astype(np.float32) / 255).permute(2, 0, 1)[None]
    for steps in (12, 24):  # a third of the steps in each stage
        st = State(cfg, target, 0.0016)
        st.calibrate = lambda: None  # runs once, after the last step
        with HostWaits() as w:
            fit(st, Recipe(steps=steps, freeze_noise=0.34, freeze_latents=0.67, coarsen=False))
        waits.append(w.count)
    assert waits[0] == waits[1], f"{(waits[1] - waits[0]) / 12} waits per step"
    return f"{waits[0]} waits in total for 12 steps and for 24"


def encode(pixels: np.ndarray, options: Options) -> tuple[bytes, dict]:
    data, report, _ = encode_image(pixels, options, QUICK)
    assert report["wrong_symbols"] == 0
    if report["mode"] != "flat":
        assert report["clean_end"] and report["max_pixel_diff"] == 0 and report["max_partial_sum"] < spec.EXACT_F32
        assert options.rdoq == "none" or report["objective_after"] < report["objective_before"]
        assert report["header_bytes"] + report["weight_bytes"] + report["stage1_bytes"] + report[
            "stage2_bytes"
        ] + report["stage3_bytes"] + report["alpha_bytes"] == len(data)
    rust_agrees(data)
    return data, report


def test_u3_perceptual():
    data, r = encode(photo(64, 48), Options(profile="u3+", rdoq="perceptual", device="cpu"))
    assert r["psnr"] > 20
    return f"{len(data)} B, {r['psnr']:.2f} dB, objective {r['objective_before']:.5f} -> {r['objective_after']:.5f}"


def test_u2_psnr():
    # as few pixels per refit as a large picture gets, on sides that are no multiple of four
    data, r = encode(photo(67, 53, 1), Options(profile="u2+", rdoq="psnr", device="cpu", refit_pixels=1536))
    assert r["psnr"] > 20
    return f"{len(data)} B, {r['psnr']:.2f} dB, objective {r['objective_before']:.5f} -> {r['objective_after']:.5f}"


def test_flat_mode_is_lossless():
    ui = np.full((53, 67, 3), 250, np.uint8)
    ui[8:16, 5:60], ui[24:44:3, 6:50], ui[20:50, 54:62] = (20, 90, 200), 40, (200, 30, 60)
    data, r = encode(ui, Options(device="cpu"))
    assert r["mode"] == "flat" and r["lossless"] and (spec.decode(data).pixels() == ui).all()
    noise = np.random.default_rng(0).integers(0, 2, (9, 31, 4)).astype(np.uint8) * 255
    assert (spec.decode(encode(noise, Options(device="cpu"))[0]).pixels() == noise).all()
    return f"{len(data)} B for a {ui.shape[1]} x {ui.shape[0]} panel"


def test_alpha_mode():
    y, x = np.mgrid[0:48, 0:64]
    a8 = np.clip((20 - np.hypot(x - 30, y - 24)) / 8 * 255, 0, 255).round().astype(np.uint8)
    data, r = encode(np.dstack((photo(64, 48, 2), a8)), Options(rdoq="none", bcn=False, device="cpu"))
    assert r["mode"] == "neural+alpha" and r["alpha_psnr"] > 40
    shown = spec.decode(data).pixels()[..., 3]
    assert (shown[a8 == 0] == 0).all() and (shown[a8 == 255] == 255).all()
    return f"{len(data)} B, alpha {r['alpha_bytes']} B at {r['alpha_psnr']:.1f} dB"


def test_closing_bytes_carry():
    """The two bytes that close a flat stream must carry: one stream in a hundred or so has 0xFF in the second one."""
    r, seen, carried, flush = np.random.default_rng(105), [], 0, spec.flat_flush  # this seed meets the case early
    spec.flat_flush = lambda x1: seen.append(x1) or flush(x1)
    try:
        while carried < 1:
            tiny = r.integers(0, 200, (2, 3)).astype(np.uint8)
            assert (spec.flat_decode(spec.flat_encode(tiny), 3, 2) == tiny).all()
            carried += (seen[-1] >> 16 & 255) == 255
    finally:
        spec.flat_flush = flush
    return f"{len(seen)} streams"


def test_golden_vectors():
    """Files written by the Rust encoder, with what a conformant decoder makes of them."""
    folder, found = Path(__file__).resolve().parent.parent / "tests" / "vectors", []
    for path in sorted(folder.glob("*.kino")):
        data = path.read_bytes()
        for suffix, stage in ((".rgba", 3), (".stage1.rgba", 1)):
            if not (want := path.with_suffix(suffix)).exists():
                continue
            shown = spec.decode(data, stage).pixels()
            want = np.fromfile(want, np.uint8).reshape(*shown.shape[:2], 4)
            exact = 3 if data[5] != spec.MODE_FLAT else 0  # colours of a network may differ by one level
            assert np.abs(want[..., :3].astype(int) - shown[..., :3]).max() <= bool(exact), want
            assert (want[..., exact : shown.shape[2]] == shown[..., exact:]).all(), path.name + suffix
            assert shown.shape[2] == 4 or (want[..., 3] == 255).all()
        if (dump := path.with_suffix(".lat.bin")).exists():
            planes = spec.decode(data).model.planes
            assert (np.fromfile(dump, "<i4") == np.concatenate([p.reshape(-1) for p in planes])).all()
        found.append(path.stem)
    return ", ".join(found) or "none found"


def test_damaged_files_are_refused():
    model = random_model(CONFIGS[1])
    data = spec.encode_neural(model, Alpha(np.array([0, 90, 255], np.uint8), np.ones((48, 64), np.uint8), 0)).data
    flat = spec.encode_flat(np.eye(9, dtype=np.uint8), np.array([[0, 0, 0], [255, 255, 255]]))
    bad = [data[:n] for n in (0, 31, 40, len(data) // 3, len(data) - 1)] + [data + b"\0", flat + b"\0", flat[:-1]]
    chunk = 32 + spec.encode_neural(model).weights
    plane = 32 + 12 + 16  # first of the (gain, bias, floor) triples
    for source, at, kind, value in (
        (data, 0, "4s", b"KNP2"),
        (data, 4, "B", 2),
        (data, 5, "B", 3),
        (data, 6, "B", 0x80),
        (data, 7, "B", 9),
        (data, 12, "B", 8),
        (data, 15, "B", 0x20),
        (data, 16, "<H", 0),
        (data, 20, "<I", 1 << 31),
        (data, 24, "<I", 40),
        (data, plane + 1, "b", -128),
        (data, plane + 2, "B", 59),
        (data, chunk + 2, "<H", 1 << len(model.cfg.stage_planes(1))),
        (flat, 7, "B", 3),
    ):
        bad.append(source[:at] + struct.pack(kind, value) + source[at + struct.calcsize(kind) :])
    for k, file in enumerate(bad):
        try:
            spec.decode(file)
        except KinoError:
            continue
        raise AssertionError(f"damaged file {k} was accepted")
    # not damage: the step index of an all-zero tensor means nothing
    names = [s.name for s in spec.tensor_specs(model.cfg)]
    model.q["arm_m_sm"][:] = 0
    data, at = spec.encode_neural(model).data, plane + 3 * model.cfg.planes + 12 + 2 * names.index("arm_m_sm")
    assert data[at + 1] == 255
    odd = data[:at] + b"\x1f" + data[at + 1 :]
    assert (spec.decode(odd).pixels() == spec.decode(data).pixels()).all()
    rust_agrees(odd)
    return f"{len(bad)} files"


def test_reused_grid_and_checkpoint():
    from . import check_metal

    check_metal.check_coarsen("cpu")
    check_metal.check_resume()
    return "identical grids and restored model"


def test_rate_ceiling_and_transfer_budget():
    from unittest.mock import Mock, patch
    from . import optimize, train

    st = State(Config(32, 24, 3), torch.rand(1, 3, 24, 32), 0.0016)
    st.calibrate = lambda: None
    search = Mock(lam=1.0)
    search.objective.return_value = (1, 0, 100)
    search.sweep.return_value = (st.lat, 0, 0)
    optimize.refine(st, schedule=("all",), search=search, max_bits=1000)
    assert search.sweep.call_count == 1 and search.lam == 1.0
    search.sweep.reset_mock()
    with patch.object(optimize, "s2_score", return_value=99.0):
        search.dist.opsin.measure.return_value = 0.0
        optimize.refine(st, schedule=("all",), search=search, max_bits=80, target_s2=80)
    assert search.sweep.call_count > 1 and search.lam > 1.0
    assert spec.weight_bytes_from_bits(st.cfg, st.weight_bits()) == spec.weight_block_bytes(st.export())
    with patch.object(st, "export", side_effect=AssertionError("unnecessary latent export")):
        train.optimise(st, Options(bcn=False, max_bytes=6000), lambda *_: None)
    return "no extra under-budget sweep or plane export"


def test_native_and_bounded():
    from . import native_pack, train

    cli = rust_tool()
    if not cli:
        return "native CLI unavailable"
    native_pack.self_test(Path(__file__).resolve().parents[1], cli)
    rgb = photo(33, 25)
    for alpha in (False, True):
        pixels = np.dstack((rgb, rgb[..., 0])) if alpha else rgb
        o = Options(device="cpu", profile="u3+max", native_cli=cli, bounded=True, psy_train=1.0)
        data, report, state = encode_image(pixels, o, Recipe(steps=12))
        assert report["bounded"] and report["packer"] == "rust" and report["clean_end"]
        assert sum(report[k + "_bytes"] for k in ("header", "weight", "stage1", "stage2", "stage3", "alpha")) == len(data)
        assert bool(report["alpha_bytes"]) == alpha
        expected = spec.encode_neural(state.export(), train.alpha_plane(rgb[..., 0], o.alpha_levels) if alpha else None)
        np.testing.assert_array_equal(spec.decode(data).pixels(), spec.decode(expected.data).pixels())
    flat = np.zeros((8, 8, 3), np.uint8)
    assert encode_image(flat, Options(native_cli="unused"), QUICK)[1]["mode"] == "flat"
    return "Rust and Python pixels agree for RGB and alpha"


def test_native_web_lanes():
    from . import native_pack

    model = random_model(Config(512, 512, 4))
    # One skipped detail plane leaves 2 x 256 x 256 active cells.
    assert native_pack._web_states(model) == (32, 128, 64)
    compact_counts = native_pack._web_states(model, "compact")
    assert compact_counts == (4, 4, 64)
    with np.testing.assert_raises_regex(ValueError, "profile"):
        native_pack._web_states(model, "typo")
    tiny = random_model(CONFIGS[0])
    assert native_pack._web_states(tiny) == (0, 0, 0)
    # A single wide tile already at 128 lanes must stay there.
    capped = random_model(Config(2048, 256, 4, tile_w=65535))
    assert native_pack._web_states(capped)[1] == 0
    large = Config(16384, 2048, 4, tile_w=1)
    sparse = random_model(CONFIGS[0])
    sparse.cfg = large
    sparse.planes = [np.broadcast_to(False, large.plane_shape(p)) for p in range(large.planes)]
    assert native_pack._web_states(sparse) == (0, 0, 0)
    sparse.planes[3] = np.broadcast_to(True, large.plane_shape(3))
    with np.testing.assert_raises_regex(ValueError, "65535"):
        native_pack._web_states(sparse)

    cli = rust_tool()
    if not cli:
        return "lane bounds checked, native CLI unavailable"
    assert native_pack.encode(tiny, None, cli, web_lanes="balanced").data == native_pack.encode(tiny, None, cli).data
    default = native_pack.encode(model, None, cli)
    web = native_pack.encode(model, None, cli, web_lanes="balanced")
    compact = native_pack.encode(model, None, cli, web_lanes="compact")
    for packed, counts in ((default, (16, 64, 128)), (web, (32, 128, 64)), (compact, compact_counts)):
        offsets = (spec.HEADER_BYTES + packed.weights, *spec.parse_header(packed.data).ends[:2])
        assert tuple(struct.unpack_from("<H", packed.data, offset)[0] for offset in offsets) == counts
    assert web.weights == default.weights and web.stages[2] < default.stages[2]
    np.testing.assert_array_equal(spec.decode(web.data).pixels(), spec.decode(default.data).pixels())
    np.testing.assert_array_equal(spec.decode(compact.data).pixels(), spec.decode(default.data).pixels())
    for count in (0, 1, 65535):
        bad = bytearray(web.data)
        struct.pack_into("<H", bad, spec.HEADER_BYTES + web.weights, count)
        with np.testing.assert_raises(KinoError):
            spec.decode(bytes(bad))
    return f"{len(default.data)} -> {len(web.data)} B, same pixels"


def test_single_row_perceptual_loss():
    from .psy import HfSharp

    for shape in ((1, 1, 1, 300), (1, 1, 300, 1)):
        y = torch.rand(shape)
        assert HfSharp(y)(y) == 0
    return "single-row and single-column inputs"


def rust_tool() -> str | None:
    root = Path(__file__).resolve().parent.parent / "target"
    built = [p for p in (root / d / "kino" for d in ("release-fast", "release", "debug")) if p.is_file()]
    return os.environ.get("KINO_CLI") or (
        str(max(built, key=lambda p: p.stat().st_mtime)) if built else shutil.which("kino")
    )


def rust_agrees(data: bytes):
    """Decodes with the Rust tool as well, when it is built: same latents and largest sum, pixels within one level."""
    tool = rust_tool()
    if not tool:
        return
    ours = spec.decode(data)
    with tempfile.TemporaryDirectory() as tmp:
        path, rgba, dump = Path(tmp) / "a.kino", Path(tmp) / "a.rgba", Path(tmp) / "a.i32"
        path.write_bytes(data)
        verdict = json.loads(
            subprocess.run([tool, "verify", str(path)], check=True, capture_output=True, text=True).stdout
        )
        assert (
            verdict["pixel_differences"] == 0
            and verdict.get("symbol_differences", 0) == 0
            and verdict.get("clean_termination", True)
            and verdict.get("arm_peak_sum", ours.peak) == ours.peak
        )
        neural = data[5] != spec.MODE_FLAT
        subprocess.run(
            [tool, "decode", str(path), str(rgba), *(("--dump-latents", str(dump)) if neural else ())],
            check=True,
            capture_output=True,
        )
        pixels = ours.pixels()
        theirs = np.fromfile(rgba, np.uint8).reshape(*pixels.shape[:2], 4)[..., : pixels.shape[2]]
        assert np.abs(theirs.astype(int) - pixels).max() <= int(neural)
        if neural:
            assert (np.fromfile(dump, "<i4") == np.concatenate([p.reshape(-1) for p in ours.model.planes])).all()


def _run(name: str) -> tuple[str, float, float]:
    torch.set_num_threads(1)
    clock, cpu = time.perf_counter(), time.process_time()
    note = globals()[name]()
    return note, time.perf_counter() - clock, time.process_time() - cpu


def main() -> int:
    clock, total = time.perf_counter(), 0.0
    tests = [k for k in globals() if k.startswith("test_")]
    longest_first = sorted(tests, key=lambda k: k not in ("test_u3_perceptual", "test_u2_psnr"))
    with ProcessPoolExecutor(min(4, os.cpu_count() or 1)) as pool:
        jobs = {name: pool.submit(_run, name) for name in longest_first}
        for name in tests:
            note, wall, cpu = jobs[name].result()
            total += cpu
            print(f"ok  {name[5:].replace('_', ' '):46s} {wall:6.2f} s (CPU {cpu:5.2f})  {note}", flush=True)
    print(
        f"{len(tests)} checks passed in {time.perf_counter() - clock:.1f} s, {total:.1f} s of CPU. "
        + (
            f"Files were also decoded by {rust_tool()}"
            if rust_tool()
            else "The Rust tool is not built, so only the Python decoder was used"
        )
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
