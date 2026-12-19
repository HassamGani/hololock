"""Exact pure-PyTorch Reader-V3 (Local3DStem2DUNet) inference on Apple MPS / CUDA / CPU.

Matches `ScrollPrize/villa` `vesuvius_unet_3d_stem_2d` (508 state_dict tensors) with
`strict=True` verification, `robust_mad` (p1..p99) normalization, and Hann-windowed
overlap blending (`direction='both'`).
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

torch.set_num_threads(4)


class _ConvBlock2D(nn.Module):
    """Matches dynamic_network_architectures ConvDropoutNormReLU (stores conv/norm + all_modules)."""

    def __init__(self, in_c: int, out_c: int, kernel_size: int = 3, stride: int = 1, bias: bool = True) -> None:
        super().__init__()
        pad = kernel_size // 2
        self.conv = nn.Conv2d(in_c, out_c, kernel_size, stride=stride, padding=pad, bias=bias)
        self.norm = nn.InstanceNorm2d(out_c, affine=True, eps=1e-5)
        self.act = nn.LeakyReLU(negative_slope=1e-2, inplace=True)
        # Checkpoint stores duplicate parameter references under all_modules.0 / all_modules.1
        self.all_modules = nn.Sequential(self.conv, self.norm, self.act)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.act(self.norm(self.conv(x)))


class _BasicBlockD(nn.Module):
    """Matches dynamic_network_architectures BasicBlockD used in Reader-V3 encoder."""

    def __init__(self, in_c: int, out_c: int, stride: int = 1) -> None:
        super().__init__()
        self.conv1 = _ConvBlock2D(in_c, out_c, kernel_size=3, stride=stride, bias=True)
        self.conv2 = _ConvBlock2D(out_c, out_c, kernel_size=3, stride=1, bias=True)
        self.has_skip = (in_c != out_c) or (stride != 1)
        if self.has_skip:
            pool = nn.AvgPool2d(kernel_size=stride, stride=stride) if stride > 1 else nn.Identity()
            if in_c != out_c:
                self.skip = nn.Sequential(pool, _ConvBlock2D(in_c, out_c, kernel_size=1, stride=1, bias=False))
            else:
                self.skip = nn.Sequential(pool)
        else:
            self.skip = None
        self.nonlin = nn.LeakyReLU(negative_slope=1e-2, inplace=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.skip is None:
            res = x
        elif len(self.skip) == 2:
            res = self.skip[1].norm(self.skip[1].conv(self.skip[0](x)))
        else:
            res = self.skip[0](x)
        out = self.conv1(x)
        out = self.conv2.norm(self.conv2.conv(out))
        return self.nonlin(out + res)


class _Stem(nn.Module):
    def __init__(self, in_c: int, out_c: int) -> None:
        super().__init__()
        self.convs = nn.Sequential(_ConvBlock2D(in_c, out_c, kernel_size=3, stride=1, bias=True))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.convs(x)


class _EncStage(nn.Module):
    def __init__(self, in_c: int, out_c: int, n_blocks: int, stride: int) -> None:
        super().__init__()
        blocks = [_BasicBlockD(in_c, out_c, stride=stride)]
        for _ in range(1, n_blocks):
            blocks.append(_BasicBlockD(out_c, out_c, stride=1))
        self.blocks = nn.Sequential(*blocks)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.blocks(x)


class _DecStage(nn.Module):
    def __init__(self, in_c: int, out_c: int, n_conv: int = 1) -> None:
        super().__init__()
        convs = [_ConvBlock2D(in_c, out_c, kernel_size=3, stride=1, bias=True)]
        for _ in range(1, n_conv):
            convs.append(_ConvBlock2D(out_c, out_c, kernel_size=3, stride=1, bias=True))
        self.convs = nn.Sequential(*convs)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.convs(x)


class _ResUNet2D(nn.Module):
    def __init__(
        self,
        in_channels: int = 32,
        features: tuple[int, ...] = (32, 64, 128, 256, 320, 320),
        n_blocks: tuple[int, ...] = (1, 3, 4, 6, 6, 6),
        n_dec: tuple[int, ...] = (1, 1, 1, 1, 1),
    ) -> None:
        super().__init__()
        self.shared_encoder = nn.Module()
        self.shared_encoder.stem = _Stem(in_channels, features[0])
        enc_stages = []
        prev = features[0]
        for i, (f, nb) in enumerate(zip(features, n_blocks)):
            enc_stages.append(_EncStage(prev, f, nb, stride=1 if i == 0 else 2))
            prev = f
        self.shared_encoder.stages = nn.ModuleList(enc_stages)

        self.shared_decoder = nn.Module()
        transp = []
        dec_stages = []
        for i in range(len(features) - 1, 0, -1):
            c_in = features[i]
            c_skip = features[i - 1]
            transp.append(nn.ConvTranspose2d(c_in, c_skip, kernel_size=2, stride=2, bias=True))
            dec_stages.append(_DecStage(c_skip * 2, c_skip, n_conv=n_dec[len(features) - 1 - i]))
        self.shared_decoder.transpconvs = nn.ModuleList(transp)
        self.shared_decoder.stages = nn.ModuleList(dec_stages)

        self.task_heads = nn.ModuleDict({"ink": nn.Conv2d(features[0], 1, kernel_size=1, bias=True)})

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        s = self.shared_encoder.stem(x)
        skips = []
        for st in self.shared_encoder.stages:
            s = st(s)
            skips.append(s)
        h = skips[-1]
        for i, (tr, ds) in enumerate(zip(self.shared_decoder.transpconvs, self.shared_decoder.stages)):
            h = tr(h)
            sk = skips[-(i + 2)]
            if h.shape[-2:] != sk.shape[-2:]:
                h = F.interpolate(h, size=sk.shape[-2:], mode="bilinear", align_corners=False)
            h = ds(torch.cat([h, sk], dim=1))
        return self.task_heads["ink"](h)


class LocalDepthFusionStem(nn.Module):
    def __init__(self, channels: int = 16) -> None:
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv3d(1, channels, kernel_size=3, padding=1, bias=False),
            nn.InstanceNorm3d(channels, affine=True, eps=1e-5),
            nn.LeakyReLU(negative_slope=1e-2, inplace=True),
            nn.Conv3d(channels, channels, kernel_size=3, padding=1, bias=False),
            nn.InstanceNorm3d(channels, affine=True, eps=1e-5),
            nn.LeakyReLU(negative_slope=1e-2, inplace=True),
        )
        self.attention_logits = nn.Conv3d(channels, 1, kernel_size=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        feat = self.features(x)
        w = torch.softmax(self.attention_logits(feat).float(), dim=2).to(feat.dtype)
        att = (feat * w).sum(dim=2)
        mx = feat.amax(dim=2)
        return torch.cat([att, mx], dim=1)


class ReaderV3(nn.Module):
    def __init__(self, stem_channels: int = 16) -> None:
        super().__init__()
        self.depth_fusion = LocalDepthFusionStem(channels=stem_channels)
        self.network = _ResUNet2D(in_channels=2 * stem_channels)

    def forward(self, x_b1zyx: torch.Tensor) -> torch.Tensor:
        return self.network(self.depth_fusion(x_b1zyx))


def load_reader_v3(ckpt_path: str | Path, device: str | torch.device | None = None) -> tuple[ReaderV3, torch.device]:
    if device is None:
        if torch.cuda.is_available():
            dev = torch.device("cuda")
        elif torch.backends.mps.is_available():
            dev = torch.device("mps")
        else:
            dev = torch.device("cpu")
    else:
        dev = torch.device(device)

    ck = torch.load(str(ckpt_path), map_location="cpu", weights_only=True)
    sd = ck["model"] if isinstance(ck, dict) and "model" in ck else ck
    model = ReaderV3(stem_channels=16)
    # Note: conv.weight and all_modules.0.weight share storage in nn.Sequential — verify exact load!
    missing, unexpected = model.load_state_dict(sd, strict=True)
    if missing or unexpected:
        raise RuntimeError(f"Reader-V3 strict load mismatch: missing={missing}, unexpected={unexpected}")
    model.eval().to(dev)
    return model, dev


def normalize_robust_mad(patch_zyx: np.ndarray, valid_mask: np.ndarray | None = None) -> np.ndarray:
    """Exact ScrollPrize robust_mad (p1..p99 clip + median/MAD standardization)."""
    arr = np.asarray(patch_zyx, dtype=np.float32)
    ref = arr[:, valid_mask] if (valid_mask is not None and valid_mask.any()) else arr
    if ref.size == 0:
        return np.zeros_like(arr, dtype=np.float32)
    lo, hi = np.percentile(ref, [1.0, 99.0])
    arr = np.clip(arr, lo, hi)
    ref_c = np.clip(ref, lo, hi)
    med = float(np.median(ref_c))
    mad = float(np.median(np.abs(ref_c - med)))
    scale = max(1e-5, 1.4826 * mad)
    if scale < 1e-3:
        scale = max(1e-5, float(np.std(ref_c)))
    return ((arr - med) / scale).astype(np.float32)


def infer_reader_v3(
    model: ReaderV3,
    device: torch.device,
    stack_zyx: np.ndarray,
    valid_mask: np.ndarray | None = None,
    tile_size: int = 384,
    overlap: float = 0.5,
    both_directions: bool = True,
) -> np.ndarray:
    """Run Hann-windowed Reader-V3 ink probability inference on a [17, H, W] surface volume.

    If H or W is smaller than `tile_size`, reflects/pads safely and crops back.
    """
    assert stack_zyx.ndim == 3 and stack_zyx.shape[0] == 17, f"Expected (17, H, W), got {stack_zyx.shape}"
    D, H, W = stack_zyx.shape
    if valid_mask is None:
        valid_mask = np.ones((H, W), dtype=bool)

    def _run_one_dir(vol_zyx: np.ndarray) -> np.ndarray:
        norm = normalize_robust_mad(vol_zyx, valid_mask)
        if not valid_mask.all():
            norm = np.where(valid_mask[None], norm, 0.0)
        # Pad up to multiple / >= tile_size using reflect when possible
        ph = max(0, tile_size - H)
        pw = max(0, tile_size - W)
        # Also ensure divisibility padding for stride
        if ph > 0 or pw > 0:
            mode = "reflect" if (H > 1 and W > 1 and ph < H and pw < W) else "edge"
            norm_p = np.pad(norm, ((0, 0), (0, ph), (0, pw)), mode=mode)
        else:
            norm_p = norm
        Hp, Wp = norm_p.shape[1], norm_p.shape[2]
        stride = max(16, int(round(tile_size * (1.0 - overlap))))
        ys = list(range(0, max(1, Hp - tile_size + 1), stride))
        if ys[-1] != Hp - tile_size:
            ys.append(Hp - tile_size)
        xs = list(range(0, max(1, Wp - tile_size + 1), stride))
        if xs[-1] != Wp - tile_size:
            xs.append(Wp - tile_size)

        win = np.outer(np.hanning(tile_size), np.hanning(tile_size)).astype(np.float32)
        win /= max(1e-6, float(win.max()))
        win = np.maximum(win, 0.001)

        acc = np.zeros((Hp, Wp), dtype=np.float32)
        wsum = np.zeros((Hp, Wp), dtype=np.float32)
        with torch.no_grad():
            for y0 in ys:
                for x0 in xs:
                    tile = norm_p[:, y0 : y0 + tile_size, x0 : x0 + tile_size]
                    t_in = torch.from_numpy(tile)[None, None].to(device, dtype=torch.float32)
                    logits = model(t_in)[0, 0]
                    probs = torch.sigmoid(logits).to("cpu").numpy()
                    acc[y0 : y0 + tile_size, x0 : x0 + tile_size] += probs * win
                    wsum[y0 : y0 + tile_size, x0 : x0 + tile_size] += win
        out = (acc / np.maximum(wsum, 1e-6))[:H, :W]
        return out

    p_fwd = _run_one_dir(stack_zyx)
    if both_directions:
        p_rev = _run_one_dir(stack_zyx[::-1].copy())
        prob = np.maximum(p_fwd, p_rev)
    else:
        prob = p_fwd
    return np.where(valid_mask, prob, 0.0).astype(np.float32)
