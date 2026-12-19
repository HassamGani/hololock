"""Pure-PyTorch loader and inference wrapper for `scrollprize/winding_surface_model_v3` (Atlas v14).

Zero Triton, `dinovol_2`, or `vc_reader` dependencies; runs natively on Apple Silicon MPS, CUDA, or CPU.
Matches checkpoint `winding_surface_model_v3.pt` (SHA `c465422ef757649cbe3e4c9e0c98316129453e71`, step 29000)
strictly tensor-for-tensor on `ema_model` (excluding unused training-only keys `mask_token`, `local_cls_norm`,
and duplicated `.all_modules.` Sequential aliases).
"""

from __future__ import annotations

import math
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F


class _LayerNormNd(nn.Module):
    def __init__(self, c: int, eps: float = 1e-5):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(c))
        self.bias = nn.Parameter(torch.zeros(c))
        self.eps = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return F.layer_norm(
            x.movedim(1, -1), (self.weight.shape[0],), self.weight, self.bias, self.eps
        ).movedim(-1, 1)


class _ConvNorm(nn.Module):
    def __init__(self, ci: int, co: int, kernel: int = 3, stride: int = 1, bias: bool = False, act: bool = True):
        super().__init__()
        pad = kernel // 2
        self.conv = nn.Conv3d(ci, co, kernel, stride=stride, padding=pad, bias=bias)
        self.norm = _LayerNormNd(co)
        self.act = act

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        y = self.norm(self.conv(x))
        return F.relu(y, inplace=True) if self.act else y


class _BasicBlock(nn.Module):
    def __init__(self, ci: int, co: int, stride: int = 1):
        super().__init__()
        self.conv1 = _ConvNorm(ci, co, 3, stride=stride, bias=False, act=True)
        self.conv2 = _ConvNorm(co, co, 3, stride=1, bias=False, act=False)
        if stride != 1 or ci != co:
            self.skip = nn.Sequential(nn.AvgPool3d(stride, stride), _ConvNorm(ci, co, 1, 1, False, False))
        else:
            self.skip = nn.Identity()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return F.relu(self.conv2(self.conv1(x)) + self.skip(x), inplace=True)


class _Stem(nn.Module):
    def __init__(self):
        super().__init__()
        self.convs = nn.ModuleList([_ConvNorm(1, 32, 3, stride=1, bias=True, act=True)])

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.convs[0](x)


class _Stage(nn.Module):
    def __init__(self, ci: int, co: int, depth: int, stride: int):
        super().__init__()
        self.blocks = nn.ModuleList(
            [_BasicBlock(ci if i == 0 else co, co, stride if i == 0 else 1) for i in range(depth)]
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        for b in self.blocks:
            x = b(x)
        return x


class _DownProjection(nn.Module):
    def __init__(self):
        super().__init__()
        self.stem = _Stem()
        self.stages = nn.ModuleList(
            [
                _Stage(32, 32, 1, 1),
                _Stage(32, 64, 2, 2),
                _Stage(64, 128, 2, 2),
                _Stage(128, 256, 1, 2),
            ]
        )
        self.final_proj = nn.Conv3d(256, 480, 1, bias=True)

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, list[torch.Tensor]]:
        x = self.stem(x)
        skips = []
        for s in self.stages:
            x = s(x)
            skips.append(x)
        return self.final_proj(x), skips[:3]


class _CompassRoPE(nn.Module):
    def __init__(self, head_dim: int = 48, num_heads: int = 10):
        super().__init__()
        pairs = head_dim // 2
        self.register_buffer("periods", torch.empty(pairs, dtype=torch.float32))
        self.radii = nn.Parameter(torch.empty(num_heads, pairs, dtype=torch.float32))
        self.angles = nn.Parameter(torch.empty(num_heads, pairs, 2, dtype=torch.float32))
        idx = torch.arange(pairs, dtype=torch.float32)
        ph = (2.0 * math.pi / pairs) * idx[:, None] * idx[None, :]
        self.register_buffer("_hartley", (ph.cos() + ph.sin()) / math.sqrt(pairs), persistent=False)
        self._cache: dict[tuple[tuple[int, int, int], torch.device], tuple[torch.Tensor, torch.Tensor]] = {}

    def forward(self, shape: tuple[int, int, int]) -> tuple[torch.Tensor, torch.Tensor]:
        dev = self.radii.device
        key = (shape, dev)
        hit = self._cache.get(key)
        if hit is not None:
            return hit
        # Compute RoPE trig tables on CPU FP32 if needed for MPS numerical stability, then transfer
        axes = [torch.arange(0.5, s, dtype=torch.float32) / s for s in shape]
        coords = 2.0 * torch.stack(torch.meshgrid(*axes, indexing="ij"), dim=-1).reshape(-1, 3) - 1.0
        az = self.angles.detach().cpu().float()[..., 0]
        pol = self.angles.detach().cpu().float()[..., 1]
        radii = self.radii.detach().cpu().float()
        hartley = self._hartley.detach().cpu().float()
        sp = pol.sin()
        dirs = torch.stack((sp * az.cos(), sp * az.sin(), pol.cos()), dim=-1)
        freq = hartley @ (radii[..., None] * dirs)
        phases = (2.0 * math.pi * torch.einsum("td,hpd->htp", coords, freq)).tile(2)
        out = (phases.sin().to(dev), phases.cos().to(dev))
        self._cache[key] = out
        return out


def _apply_rope(x: torch.Tensor, sin: torch.Tensor, cos: torch.Tensor, prefix: int = 5) -> torch.Tensor:
    body = x[:, :, prefix:].float()
    a, b = body.chunk(2, dim=-1)
    rot = torch.cat((-b, a), dim=-1)
    spun = (body * cos + rot * sin).to(x.dtype)
    return torch.cat((x[:, :, :prefix], spun), dim=2)


class _Attention(nn.Module):
    def __init__(self, dim: int = 480, heads: int = 10):
        super().__init__()
        self.heads = heads
        self.head_dim = dim // heads
        self.qkv = nn.Linear(dim, 3 * dim, bias=False)
        self.q_norm = nn.RMSNorm(self.head_dim, eps=1e-6)
        self.k_norm = nn.RMSNorm(self.head_dim, eps=1e-6)
        self.proj = nn.Linear(dim, dim, bias=True)

    def forward(self, x: torch.Tensor, sin: torch.Tensor, cos: torch.Tensor) -> torch.Tensor:
        b, n, c = x.shape
        q, k, v = self.qkv(x).reshape(b, n, 3, self.heads, self.head_dim).permute(2, 0, 3, 1, 4).unbind(0)
        q = _apply_rope(self.q_norm(q).type_as(v), sin, cos)
        k = _apply_rope(self.k_norm(k).type_as(v), sin, cos)
        y = F.scaled_dot_product_attention(q, k, v)
        return self.proj(y.transpose(1, 2).reshape(b, n, c))


class _SwiGLU(nn.Module):
    def __init__(self, dim: int = 480, hidden: int = 3456):
        super().__init__()
        self.fc1 = nn.Linear(dim, hidden * 2, bias=True)
        self.fc2 = nn.Linear(hidden, dim, bias=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        g, h = self.fc1(x).chunk(2, dim=-1)
        return self.fc2(F.silu(g) * h)


class _ViTBlock(nn.Module):
    def __init__(self):
        super().__init__()
        self.norm1 = nn.LayerNorm(480)
        self.attn = _Attention(480, 10)
        self.rope_embed = _CompassRoPE(48, 10)
        self.gamma_1 = nn.Parameter(torch.ones(480))
        self.norm2 = nn.LayerNorm(480)
        self.mlp = _SwiGLU(480, 3456)
        self.gamma_2 = nn.Parameter(torch.ones(480))

    def forward(self, x: torch.Tensor, shape: tuple[int, int, int]) -> torch.Tensor:
        sin, cos = self.rope_embed(shape)
        x = x + self.gamma_1 * self.attn(self.norm1(x), sin, cos)
        return x + self.gamma_2 * self.mlp(self.norm2(x))


class _Backbone(nn.Module):
    def __init__(self):
        super().__init__()
        self.cls_token = nn.Parameter(torch.zeros(1, 1, 480))
        self.reg_token = nn.Parameter(torch.zeros(1, 4, 480))
        self.down_projection = _DownProjection()
        self.blocks = nn.ModuleList([_ViTBlock() for _ in range(10)])
        self.norm = nn.LayerNorm(480)

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, list[torch.Tensor]]:
        tok, skips = self.down_projection(x)
        b, c, d, h, w = tok.shape
        seq = tok.flatten(2).transpose(1, 2)
        prefix = torch.cat((self.cls_token, self.reg_token), dim=1).expand(b, -1, -1).to(seq.dtype)
        seq = torch.cat((prefix, seq), dim=1)
        shape = (d, h, w)
        for blk in self.blocks:
            seq = blk(seq, shape)
        patches = self.norm(seq[:, 5:]).transpose(1, 2).reshape(b, c, d, h, w)
        return patches, skips


class _ResBlock(nn.Module):
    def __init__(self, ci: int, co: int):
        super().__init__()
        self.first = nn.Conv3d(ci, co, 3, padding=1, bias=False)
        self.norm_first = nn.GroupNorm(8, co)
        self.second = nn.Conv3d(co, co, 3, padding=1, bias=False)
        self.norm_second = nn.GroupNorm(8, co)
        self.skip = nn.Conv3d(ci, co, 1, bias=False) if ci != co else nn.Identity()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        y = F.silu(self.norm_first(self.first(x)))
        return F.silu(self.norm_second(self.second(y)) + self.skip(x))


def _proj1x1(ci: int, co: int) -> nn.Sequential:
    return nn.Sequential(nn.Conv3d(ci, co, 1, bias=False), nn.GroupNorm(8, co), nn.SiLU())


def _tri_up(x: torch.Tensor, size: tuple[int, int, int]) -> torch.Tensor:
    return F.interpolate(x, size=size, mode="trilinear", align_corners=False)


class _CleanTrilinearDecoder(nn.Module):
    def __init__(self, widths: tuple[int, int, int, int] = (256, 128, 64, 32)):
        super().__init__()
        c3, c2, c1, c0 = widths
        self.tokens_proj = _proj1x1(480, c3)
        self.bottom1 = _ResBlock(c3, c3)
        self.bottom2 = _ResBlock(c3, c3)
        self.proj_24 = _proj1x1(c3, c2)
        self.skip2_proj = _proj1x1(128, c2)
        self.block_48 = _ResBlock(2 * c2, c2)
        self.proj_48 = _proj1x1(c2, c1)
        self.skip1_proj = _proj1x1(64, c1)
        self.block_96 = _ResBlock(2 * c1, c1)
        self.proj_96 = _proj1x1(c1, c0)
        self.skip0_proj = _proj1x1(33, c0)
        self.block_192 = _ResBlock(2 * c0, c0)

    def forward(self, ct_std: torch.Tensor, tokens: torch.Tensor, skips: list[torch.Tensor]):
        _, _, d, h, w = ct_std.shape
        y24 = self.bottom2(self.bottom1(self.tokens_proj(tokens)))
        y48 = self.block_48(torch.cat((_tri_up(self.proj_24(y24), (d // 4, h // 4, w // 4)), self.skip2_proj(skips[2])), dim=1))
        y96 = self.block_96(torch.cat((_tri_up(self.proj_48(y48), (d // 2, h // 2, w // 2)), self.skip1_proj(skips[1])), dim=1))
        s0 = self.skip0_proj(torch.cat((skips[0], ct_std.to(skips[0].dtype)), dim=1))
        feat = self.block_192(torch.cat((_tri_up(self.proj_96(y96), (d, h, w)), s0), dim=1))
        return y24, y48, y96, feat


def _spline_samples(knots: torch.Tensor) -> torch.Tensor:
    for dim in (-3, -2, -1):
        n = knots.shape[dim]
        lo = torch.cat((knots.narrow(dim, 0, 1), knots.narrow(dim, 0, n - 1)), dim=dim)
        hi = torch.cat((knots.narrow(dim, 1, n - 1), knots.narrow(dim, n - 1, 1)), dim=dim)
        knots = (lo + 4.0 * knots + hi) / 6.0
    return knots


class _PooledPhasorHead(nn.Module):
    def __init__(self, channels: int = 32, grid: int = 16, k_ev: int = 12, width: int = 48, max_turns: float = 0.55):
        super().__init__()
        self.grid = grid
        self.k_ev = k_ev
        self.max_turns = max_turns
        self.ev_proj = nn.Conv3d(channels, k_ev, 1, bias=True)
        in_ch = 12 + 3 * k_ev + 8
        self.e0 = _ResBlock(in_ch, width)
        self.e1 = _ResBlock(width, width * 2)
        self.u0 = _ResBlock(width * 2 + width, width)
        self.out_proj = nn.Conv3d(width, 1, 1)

    def forward(
        self,
        feat: torch.Tensor,
        ct_std: torch.Tensor,
        ct_raw: torch.Tensor,
        base_192: torch.Tensor,
        base_96: torch.Tensor,
        bp: torch.Tensor,
    ) -> torch.Tensor:
        _, _, d, h, w = base_192.shape
        g = self.grid
        s = d // g
        step_cells = max(1, g // 4)
        ct_fg = ct_raw[:, None] if ct_raw.ndim == 4 else ct_raw
        re_b_c, im_b_c, m_b_c, fg_c, re_k_c, im_k_c = [], [], [], [], [], []
        for cell0 in range(0, g, step_cells):
            c_cells = min(step_cells, g - cell0)
            z0, z1 = cell0 * s, (cell0 + c_cells) * s
            bp_c = bp[:, :, z0:z1].float()
            ct_c = ct_std[:, :, z0:z1].float()
            ang = math.tau * base_192[:, :, z0:z1].float()
            ca, sa = ang.cos(), ang.sin()
            ev_b = torch.cat(((bp_c - 0.5).clamp_min(0.0).square(), bp_c, ct_c, torch.ones_like(bp_c)), dim=1)
            re_b_c.append(F.avg_pool3d(ev_b * ca, s, s))
            im_b_c.append(F.avg_pool3d(ev_b * sa, s, s))
            m_b_c.append(F.avg_pool3d(ev_b, s, s))
            fg_c.append(F.avg_pool3d((ct_fg[:, :, z0:z1] > 0).float(), s, s))
            ev_k = self.ev_proj(feat[:, :, z0:z1].float())
            re_k_c.append(F.avg_pool3d(ev_k * ca, s, s))
            im_k_c.append(F.avg_pool3d(ev_k * sa, s, s))

        re_b = torch.cat(re_b_c, dim=2)
        im_b = torch.cat(im_b_c, dim=2)
        m_b = torch.cat(m_b_c, dim=2)
        fg = torch.cat(fg_c, dim=2)
        re_k = torch.cat(re_k_c, dim=2)
        im_k = torch.cat(im_k_c, dim=2)

        bg = F.interpolate(base_96.float(), size=(g, g, g), mode="area")
        grad_g = torch.cat(torch.gradient(bg, dim=(2, 3, 4)), dim=1) * (float(g) / 24.0)
        mag_b = (re_b.square() + im_b.square() + 1e-6).sqrt()
        mag_k = (re_k.square() + im_k.square() + 1e-6).sqrt()
        x = torch.cat(
            (re_b / (mag_b + 0.05), im_b / (mag_b + 0.05), mag_b, re_k / (mag_k + 0.05), im_k / (mag_k + 0.05), mag_k, m_b, grad_g, fg),
            dim=1,
        )
        h0 = self.e0(x)
        h1 = self.e1(F.avg_pool3d(h0, 2))
        h1 = h1 + h1.mean(dim=(2, 3, 4), keepdim=True)
        u0 = self.u0(torch.cat((_tri_up(h1, h0.shape[2:]), h0), dim=1))
        knots = self.max_turns * torch.tanh(self.out_proj(u0))
        return _tri_up(_spline_samples(knots), (d // 2, h // 2, w // 2))


def normalize_zscore_nonzero(ct: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    """Exact `vc_reader.transforms.Normalize('zscore', nonzero=True)` match."""
    x = ct[:, None].float() if ct.ndim == 4 else ct.float()
    out = torch.zeros_like(x)
    for b in range(x.shape[0]):
        xb = x[b]
        nz = xb != 0
        if nz.any():
            vals = xb[nz]
            mu = vals.mean()
            sd = vals.std(unbiased=False).clamp_min(eps)
            out[b] = torch.where(nz, (xb - mu) / sd, torch.zeros_like(xb))
    return out


def eigendecomp_Q_3x3(Q: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Closed-form Cardano eigendecomposition of 5-ch traceless `Q = n n^T - I/3` -> `(n_zyx, aniso)`."""
    q_zz, q_yy, q_zy, q_zx, q_yx = Q.float().unbind(dim=1)
    q_xx = -(q_zz + q_yy)
    p2 = q_zz * q_zz + q_yy * q_yy + q_xx * q_xx + 2.0 * (q_zy * q_zy + q_zx * q_zx + q_yx * q_yx)
    p = torch.sqrt((p2 * (1.0 / 6.0)).clamp_min(1e-14))
    inv_p = 1.0 / p
    b00, b11, b22 = q_zz * inv_p, q_yy * inv_p, q_xx * inv_p
    b01, b02, b12 = q_zy * inv_p, q_zx * inv_p, q_yx * inv_p
    det_b = b00 * (b11 * b22 - b12 * b12) - b01 * (b01 * b22 - b12 * b02) + b02 * (b01 * b12 - b11 * b02)
    phi = torch.acos((0.5 * det_b).clamp(-1.0, 1.0)) * (1.0 / 3.0)
    mu1 = torch.where(p2 < 1e-12, torch.zeros_like(p), 2.0 * p * torch.cos(phi))
    mu3 = 2.0 * p * torch.cos(phi + (2.0 * math.pi / 3.0))
    mu2 = torch.where(p2 < 1e-12, torch.zeros_like(p), -(mu1 + mu3))
    aniso = (mu1 - mu2).clamp(0.0, 1.0)

    r0 = torch.stack((q_zz - mu1, q_zy, q_zx), dim=-1)
    r1 = torch.stack((q_zy, q_yy - mu1, q_yx), dim=-1)
    r2 = torch.stack((q_zx, q_yx, q_xx - mu1), dim=-1)
    c0 = torch.cross(r0, r1, dim=-1)
    c1 = torch.cross(r0, r2, dim=-1)
    c2 = torch.cross(r1, r2, dim=-1)
    n0 = (c0 * c0).sum(dim=-1, keepdim=True)
    n1 = (c1 * c1).sum(dim=-1, keepdim=True)
    n2 = (c2 * c2).sum(dim=-1, keepdim=True)
    best = torch.where(n0 >= n1, c0, c1)
    bn = torch.maximum(n0, n1)
    best = torch.where(n2 > bn, c2, best)
    bn = torch.maximum(bn, n2)
    fb = torch.zeros_like(best)
    fb[..., 0] = 1.0
    vec = torch.where(bn > 1e-18, best / torch.sqrt(bn.clamp_min(1e-18)), fb)
    return vec.movedim(-1, 1), aniso


class WSMv3Model(nn.Module):
    """Exact pure-PyTorch inference architecture for `scrollprize/winding_surface_model_v3`."""

    def __init__(self, pooled_phasor_grid: int = 16, pooled_phasor_max_turns: float = 0.55):
        super().__init__()
        self.backbone = _Backbone()
        self.decoder = _CleanTrilinearDecoder()
        self.heads = nn.ModuleDict(
            {
                "band": nn.Conv3d(32, 1, 1),
                "Q": nn.Sequential(
                    nn.Conv3d(32, 32, 3, padding=1, bias=False),
                    nn.GroupNorm(8, 32),
                    nn.SiLU(),
                    nn.Conv3d(32, 5, 1),
                ),
                "phi_24": nn.Conv3d(256, 1, 1, bias=False),
                "delta_phi_48": nn.Conv3d(128, 1, 1, bias=False),
                "delta_phi_96": nn.Conv3d(64, 1, 1, bias=False),
                "phasor": _PooledPhasorHead(32, grid=pooled_phasor_grid, max_turns=pooled_phasor_max_turns),
            }
        )

    @torch.no_grad()
    def forward(self, ct_raw: torch.Tensor) -> dict[str, torch.Tensor]:
        x = normalize_zscore_nonzero(ct_raw)
        _, _, d, h, w = x.shape
        tokens, skips = self.backbone(x)
        y24, y48, y96, feat = self.decoder(x, tokens, skips)
        band = self.heads["band"](feat).float()
        Q = self.heads["Q"](feat).float()
        phi_24 = self.heads["phi_24"](y24.float())
        phi_48 = _tri_up(phi_24, (d // 4, h // 4, w // 4)) + self.heads["delta_phi_48"](y48.float())
        phi_96_raw = _tri_up(phi_48, (d // 2, h // 2, w // 2)) + self.heads["delta_phi_96"](y96.float())
        phi_96 = phi_96_raw - phi_96_raw.mean(dim=(2, 3, 4), keepdim=True)
        bp = band.sigmoid()
        # Ridge-weighted circular alignment matching training/eval identically
        w_b = (bp - 0.5).clamp_min(0.0).square()
        phi_up = _tri_up(phi_96, (d, h, w))
        ang = math.tau * phi_up
        ws = w_b.sum(dim=(2, 3, 4), keepdim=True)
        sm = (w_b * ang.sin()).sum(dim=(2, 3, 4), keepdim=True)
        cm = (w_b * ang.cos()).sum(dim=(2, 3, 4), keepdim=True)
        c_cube = torch.where(ws > 1e-4, torch.atan2(sm, cm) / math.tau, torch.zeros_like(sm))
        base_192 = phi_up - c_cube
        base_96 = phi_96 - c_cube
        delta_96 = self.heads["phasor"](feat, x, ct_raw.float(), base_192, base_96, bp)
        phi_192 = base_192 + _tri_up(delta_96, (d, h, w))
        return {"band_p": bp, "Q": Q, "phi_192": phi_192, "feat": feat.float()}


def load_wsm_v3(ckpt_path: str | Path, device: str | torch.device = "mps") -> tuple[WSMv3Model, dict]:
    """Load `ema_model` strictly from `winding_surface_model_v3.pt`."""
    ck = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    cfg = ck.get("cfg", {})
    model = WSMv3Model(
        pooled_phasor_grid=int(cfg.get("pooled_phasor_grid", 16)),
        pooled_phasor_max_turns=float(cfg.get("pooled_phasor_max_turns", 0.55)),
    )
    raw_sd = ck.get("ema_model") or ck["model"]
    skip = {"backbone.mask_token", "backbone.local_cls_norm.weight", "backbone.local_cls_norm.bias"}
    clean_sd = {}
    for k, v in raw_sd.items():
        kc = k.replace("_orig_mod.", "")
        if ".all_modules." in kc or kc in skip:
            continue
        clean_sd[kc] = v.detach().float().contiguous()
    model.load_state_dict(clean_sd, strict=True)
    model.eval().to(device)
    meta = {
        "step": int(ck.get("step", -1)),
        "ct_norm": str(cfg.get("ct_norm", "zscore_nonzero")),
        "loaded_tensors": len(clean_sd),
        "val_extract_recall": float(ck.get("val", {}).get("extract_recall", float("nan"))),
        "val_wrap_count_exact_acc": float(ck.get("val", {}).get("wrap_count_exact_acc", float("nan"))),
    }
    return model, meta
