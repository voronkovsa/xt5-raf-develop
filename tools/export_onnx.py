"""Convert the xtrans-dmz networks to ONNX: one file per film, mosaic tile in, picture tile out.

    .venv/bin/python tools/export_onnx.py                              # writes models/<film>.onnx for every film
    .venv/bin/python tools/export_onnx.py --check DSCF1784 classic-chrome [--provider coreml]

The graph is `net.Cluster.forward` + `film.Film.forward` of ../xtrans-dmz (commit 0301d68) rewritten with
operations every accelerator has (convolutions, no unfold/gather), fixed input size, and the CFA masks as an
input instead of a phase, so a tile may start anywhere on the sensor. Steps 4 and 5 of the pipeline are merged:
the film network gets the demosaic output directly.

    inputs:  mos  (1, 1, T, T) white-balanced mosaic limited at 1;  mask (1, 3, T, T) CFA masks (1 where measured);
             gain (1, 1, 1, 1) exposure correction as a factor, applied between the demosaic and the film
    output:  rgb  (1, 3, T, T) sRGB-encoded 0..1

A tile side that lies on the frame edge is padded by the graph exactly as the reference pads the frame; on the
other sides the caller drops MARGIN pixels.
"""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

ROOT = Path(__file__).resolve().parent.parent
SRC = ROOT.parent / "xtrans-dmz"
DEMOSAIC = "cluster24d3s"
CORE, MARGIN = 768, 12
TILE = CORE + 2 * MARGIN
K = 7
CFA = np.array([["GGRGGB", "GGBGGR", "BRGRBG", "GGBGGR", "GGRGGB", "RBGBRG"][r][c] == np.array(list("RGB"))
                for r in range(6) for c in range(6)]).argmax(1).reshape(6, 6)


def pad(t, n, reflect):
    """F.pad on the last two axes written as slices: the Pad operation is not taken by CoreML and splits the graph."""
    for axis in (2, 3):
        size = t.shape[axis]
        row = lambda i: t.narrow(axis, i, 1)
        edge = lambda idx: [row(i) if reflect else row(i) * 0 for i in idx]
        t = torch.cat(edge(range(n, 0, -1)) + [t] + edge(range(size - 2, size - 2 - n, -1)), axis)
    return t


class Develop(nn.Module):
    def __init__(self, dem, film):
        super().__init__()
        self.dem, self.film = dem, film
        g = lambda n, t: self.register_buffer(n, t)
        g("tent", torch.tensor(np.outer([1, 2, 3, 2, 1], [1, 2, 3, 2, 1]), dtype=torch.float32).expand(3, 1, 5, 5).clone())
        g("box", torch.full((1, 1, K, K), 1 / K ** 2))
        g("centre", F.one_hot(torch.tensor(K * K // 2), K * K).float().view(1, -1, 1, 1))

    def windows(self, t):
        """(1, 1, H, W) -> (1, K*K, H, W): the K x K neighbourhood of every pixel, zeros outside.
        Shifted copies, not a convolution with one-hot kernels: that costs 49 multiplications per value."""
        h, w = t.shape[2:]
        p = pad(t, K // 2, False)
        return torch.cat([p[:, :, y:y + h, x:x + w] for y in range(K) for x in range(K)], 1)

    def forward(self, mos, mask, gain):
        d = self.dem
        sparse = mask * mos
        tent = lambda t: F.conv2d(pad(t, 2, True), self.tent, groups=3)
        seen = torch.cat([sparse + (1 - mask) * tent(sparse) / tent(mask), sparse], 1)
        level = F.conv2d(pad(mos, K // 2, True), self.box) + 1e-4
        w = d["look.weight"]
        h = F.relu(F.conv2d(seen, w[:, :6], padding=1) / level + F.conv2d(mask, w[:, 6:], padding=1) + d["bias"])
        for i in range(3):
            h = F.relu(F.conv2d(h, d[f"deep.{i}.weight"], d[f"deep.{i}.bias"], padding=1))
        m = torch.sigmoid(F.conv2d(F.relu(F.conv2d(h, d["mid.weight"], d["mid.bias"])), d["decide.weight"], d["decide.bias"]))
        m = m + (1 - m) * self.centre
        unsure = 1 - m.clamp(max=1 - 1e-6)
        member, total, conf = [], [], []
        for c in range(3):      # per channel, so that no tensor has more than four axes (accelerators stop at four)
            near = self.windows(mask[:, c:c + 1])
            member.append((near * m).sum(1, keepdim=True))
            total.append((self.windows(sparse[:, c:c + 1]) * m).sum(1, keepdim=True))
            # the reference writes this product as exp(sum(log1p)); a product has no log(0) in half precision
            conf.append(1 - torch.prod(1 - near + near * unsure, 1, keepdim=True))
        member, total, conf = torch.cat(member, 1), torch.cat(total, 1), torch.cat(conf, 1)
        e = total / (member + 1e-8)
        t, n = (conf * e).sum(1, keepdim=True), conf.sum(1, keepdim=True)
        v = (conf * e + (1 - conf) * (t - conf * e)) / (conf + (1 - conf) * (n - conf) + 1e-8)
        own = (v * mask).sum(1, keepdim=True)
        rgb = v + (mos - own) * ((v + 0.005) / (own + 0.005)).clamp(0.25, 4)
        f = self.film
        x = F.conv2d((rgb * gain).clamp(0, 1), f["matrix"][:, :, None, None]).clamp(min=1e-5) ** (1 / 2.2)
        y = x
        for i in (0, 2, 4):
            y = F.conv2d(y, f[f"net.{i}.weight"][:, :, None, None], f[f"net.{i}.bias"])
            y = F.relu(y) if i < 4 else y
        return (x + y).clamp(0, 1)


def films():
    return sorted(p.stem for p in (SRC / "models" / "film").glob("*.pt"))


def module(film):
    dem = torch.load(SRC / "models" / f"{DEMOSAIC}.pt", map_location="cpu")
    a = dem["args"]
    assert (a["ch"], a["k"], a["deep"], a["cluster"]) == (24, K, 3, True), a
    f = torch.load(SRC / "models" / "film" / f"{film}.pt", map_location="cpu")
    assert f["args"] == {"width": 32, "act": "relu", "rare": 0.5, "demosaic": DEMOSAIC}, f["args"]
    return Develop(dem["state"], f["state"]).eval()


def export():
    (ROOT / "models").mkdir(exist_ok=True)
    x = (torch.rand(1, 1, TILE, TILE), torch.rand(1, 3, TILE, TILE).round(), torch.ones(1, 1, 1, 1))
    flat = []
    for film in films():
        torch.onnx.export(module(film), x, ROOT / "models" / f"{film}.onnx", input_names=["mos", "mask", "gain"],
                          output_names=["rgb"], opset_version=17, dynamo=False)
        f = torch.load(SRC / "models" / "film" / f"{film}.pt", map_location="cpu")["state"]
        flat += [f[k].reshape(-1) for k in ("matrix", "net.0.weight", "net.0.bias", "net.2.weight", "net.2.bias", "net.4.weight", "net.4.bias")]
        print(film, flush=True)
    # the film networks alone, for the CPU preview: 1292 float32 per film, films in sorted order
    torch.cat(flat).numpy().astype("<f4").tofile(ROOT / "models" / "films.f32")


def tiles(h, w):
    """(window y, x, core y, x) of every tile: the window stays inside the frame."""
    for y in range(0, h, CORE):
        for x in range(0, w, CORE):
            yield min(max(y - MARGIN, 0), h - TILE), min(max(x - MARGIN, 0), w - TILE), y, x


def check(frame, film, provider):
    """The whole frame through the ONNX file against the reference render and the camera's JPEG."""
    import onnxruntime as ort
    from PIL import Image
    Image.MAX_IMAGE_PIXELS = None
    stem = SRC / "data" / "samples" / "mosaic" / frame
    meta = json.loads(stem.with_suffix(".json").read_text())
    a = meta["active_area"]
    raw = np.fromfile(stem.with_suffix(".u16"), "<u2").reshape(meta["height"], meta["width"])
    raw = raw[a["y"]:a["y"] + a["height"], a["x"]:a["x"] + a["width"]].astype(np.float32)
    h, w = raw.shape
    idx = CFA[(np.arange(h)[:, None] + a["y"]) % 6, (np.arange(w)[None, :] + a["x"]) % 6]
    mos = np.minimum(np.clip((raw - meta["black_mean"]) / (16383 - meta["black_mean"]), 0, None) * np.float32(meta["wb_multipliers"])[idx], 1)
    mask = (idx[None] == np.arange(3)[:, None, None]).astype(np.float32)
    opts = {"coreml": [("CoreMLExecutionProvider", {"ModelFormat": "MLProgram", "MLComputeUnits": u})] for u in ("ALL", "CPUAndGPU", "CPUAndNeuralEngine")}
    names = {"cpu": ["CPUExecutionProvider"], "coreml": opts["coreml"], "gpu": [("CoreMLExecutionProvider", {"ModelFormat": "MLProgram", "MLComputeUnits": "CPUAndGPU"})],
             "npu": [("CoreMLExecutionProvider", {"ModelFormat": "MLProgram", "MLComputeUnits": "CPUAndNeuralEngine"})]}
    t = time.time()
    s = ort.InferenceSession(ROOT / "models" / f"{film}.onnx", providers=names[provider] + ["CPUExecutionProvider"])
    load = time.time() - t
    out = np.empty((h, w, 3), np.uint8)
    t = time.time()
    for y0, x0, y, x in tiles(h, w):
        r = s.run(None, {"mos": mos[None, None, y0:y0 + TILE, x0:x0 + TILE], "mask": mask[None, :, y0:y0 + TILE, x0:x0 + TILE], "gain": np.ones((1, 1, 1, 1), np.float32)})[0][0]
        out[y:y + CORE, x:x + CORE] = (r[:, y - y0:y - y0 + CORE, x - x0:x - x0 + CORE].transpose(1, 2, 0) * 255).round()
    print(f"{provider}: load {load:.1f} s, {time.time() - t:.1f} s for {w}x{h}, nan {np.isnan(r).any()}")
    err = lambda p, q: np.abs(p.astype(np.float32) - q)
    ref = np.asarray(Image.open(SRC / "runs" / "film" / f"{frame}_{film}.jpg"))
    cam = np.asarray(Image.open(SRC / "data" / "samples" / "cam" / "min" / f"{frame}_{film}.jpg"))
    e = err(out, ref)
    print(f"against the reference render (itself a JPEG): mean {e.mean():.3f}, max {e.max():.0f} levels")
    print(f"against the camera: per pixel {err(out, cam).mean():.2f} levels (reference: {err(ref, cam).mean():.2f})")
    Image.fromarray(out).save(ROOT / "out" / f"{frame}_{film}.{provider}.png") if (ROOT / "out").is_dir() else None


def selftest():
    """The rewritten graph against the reference formulas on a random mosaic (unfold, where, exp-sum-log1p)."""
    torch.manual_seed(0)
    m = module("provia")
    d, f = m.dem, m.film
    mos = torch.rand(1, 1, 60, 84)
    mask = torch.from_numpy(CFA[(np.arange(60)[:, None] + 3) % 6, np.arange(84)[None, :] % 6][None] == np.arange(3)[:, None, None]).float()[None]
    win = lambda t: F.unfold(t, K, padding=K // 2).view(1, t.shape[1], K * K, 60, 84)
    sparse = mask * mos
    conv = lambda t: F.conv2d(F.pad(t, (2, 2, 2, 2), mode="reflect"), m.tent, groups=3)
    seen = torch.cat([torch.where(mask > 0, sparse, conv(sparse) / conv(mask)), sparse], 1)
    level = F.conv2d(F.pad(mos, (3,) * 4, mode="reflect"), m.box) + 1e-4
    w = d["look.weight"]
    h = F.relu(F.conv2d(seen, w[:, :6], padding=1) / level + F.conv2d(mask, w[:, 6:], padding=1) + d["bias"])
    for i in range(3):
        h = F.relu(F.conv2d(h, d[f"deep.{i}.weight"], d[f"deep.{i}.bias"], padding=1))
    mm = torch.sigmoid(F.conv2d(F.relu(F.conv2d(h, d["mid.weight"], d["mid.bias"])), d["decide.weight"], d["decide.bias"]))
    mm = mm + (1 - mm) * m.centre
    near = win(mask)
    member, total = (near * mm[:, None]).sum(2), (win(sparse) * mm[:, None]).sum(2)
    conf = 1 - torch.exp((near * torch.log1p(-mm.clamp(max=1 - 1e-6))[:, None]).sum(2))
    e = total / (member + 1e-8)
    t, n = (conf * e).sum(1, keepdim=True), conf.sum(1, keepdim=True)
    v = (conf * e + (1 - conf) * (t - conf * e)) / (conf + (1 - conf) * (n - conf) + 1e-8)
    own = (v * mask).sum(1, keepdim=True)
    rgb = (v + (mos - own) * ((v + 0.005) / (own + 0.005)).clamp(0.25, 4))[0].permute(1, 2, 0).reshape(-1, 3)
    x = (rgb.clamp(0, 1).clamp(max=1) @ f["matrix"].T).clamp(min=1e-5) ** (1 / 2.2)
    y = F.linear(F.relu(F.linear(F.relu(F.linear(x, f["net.0.weight"], f["net.0.bias"])), f["net.2.weight"], f["net.2.bias"])), f["net.4.weight"], f["net.4.bias"])
    want = (x + y).clamp(0, 1).reshape(60, 84, 3).permute(2, 0, 1)
    diff = (m(mos, mask, torch.ones(1, 1, 1, 1))[0] - want).abs().max().item()
    assert diff < 2e-4, diff
    assert all(y0 % 1 == 0 and 0 <= y0 <= 5152 - TILE and (y0 == 0 or y - y0 >= MARGIN) and (y0 + TILE == 5152 or y0 + TILE - y - CORE >= MARGIN)
               for y0, _, y, _ in tiles(5152, 7728))
    print(f"selftest ok, graph differs from the reference formulas by {diff:.1e}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--check", nargs=2, metavar=("FRAME", "FILM"))
    ap.add_argument("--provider", default="cpu", choices=["cpu", "gpu", "npu"])
    ap.add_argument("--selftest", action="store_true")
    a = ap.parse_args()
    with torch.no_grad():
        selftest() if a.selftest else check(*a.check, a.provider) if a.check else export()
