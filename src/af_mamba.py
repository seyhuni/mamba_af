"""Phase 4A model: local CNN encoder + selective state-space (Mamba) blocks, written in plain PyTorch.

The block follows Gu & Dao, "Mamba: Linear-Time Sequence Modeling with Selective State Spaces" (2023):
input projection -> causal depthwise convolution -> SiLU -> selective state-space model -> gated output projection.
`mamba_ssm` (the reference implementation) is not used: it needs a compiled CUDA extension, and the project rules
allow a plain PyTorch implementation instead (no system-wide installs).

The recurrence  h_t = a_t * h_{t-1} + b_t  (diagonal, element-wise) is evaluated EXACTLY, not approximately, with a
two-level scan: all chunks of K steps are scanned side by side (K Python iterations), then the true state at the start
of every chunk is propagated over the chunks (L / K iterations) and added back. With K ~ sqrt(L) a 30-minute sequence
at 10 Hz (18,000 steps) needs about 270 iterations instead of 18,000. There is no division and no log-space trick,
so the result is numerically the same as the step-by-step loop (see tests in faz4_run.py --selftest).

Every block can carry its state (convolution tail and SSM state) from one piece of a recording to the next, so a
recording of any length is processed piece by piece with the same result as in one pass (streaming inference).
"""
from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint

from af_models import ResBlock, Stem10

RR_FEATS = 3


def selective_scan(x, dt, A, Bm, Cm, h0=None, chunk: int | None = None):
    """x, dt: [B, L, D]; A: [D, N]; Bm, Cm: [B, L, N]; h0: [B, D, N] or None.
    Returns y [B, L, D] with y_t = sum_n C_t[n] h_t[d, n] and the final state [B, D, N]."""
    B, L, D = x.shape
    N = A.shape[1]
    K = chunk or max(8, int(round(math.sqrt(L))))
    pad = (-L) % K
    a = torch.exp(dt.unsqueeze(-1) * A)                         # [B, L, D, N], in (0, 1]
    b = (dt * x).unsqueeze(-1) * Bm.unsqueeze(2)                # [B, L, D, N]
    if pad:                                                     # identity steps: a = 1, b = 0
        a = F.pad(a, (0, 0, 0, 0, 0, pad), value=1.0)
        b = F.pad(b, (0, 0, 0, 0, 0, pad))
    C = (L + pad) // K
    a, b = a.view(B, C, K, D, N), b.view(B, C, K, D, N)
    h = x.new_zeros(B, C, D, N)
    P = x.new_ones(B, C, D, N)
    hs, Ps = [], []
    # unbind instead of indexing inside the loops: the gradient of an indexed slice allocates a full-size tensor
    # for every iteration, which made the first version of this function several times slower than necessary
    for ak, bk in zip(a.unbind(2), b.unbind(2)):                # every chunk from a zero state, side by side
        h = ak * h + bk
        P = ak * P
        hs.append(h)
        Ps.append(P)
    h_end, P_end = h.unbind(1), P.unbind(1)                     # state and decay at the end of every chunk
    hs, Ps = torch.stack(hs, 2), torch.stack(Ps, 2)             # [B, C, K, D, N]
    H = x.new_zeros(B, D, N) if h0 is None else h0
    Hin = []
    for c in range(C):                                          # true state at the start of every chunk
        Hin.append(H)
        H = P_end[c] * H + h_end[c]
    full = hs + Ps * torch.stack(Hin, 1).unsqueeze(2)
    y = torch.einsum("bldn,bln->bld", full.view(B, L + pad, D, N)[:, :L], Cm)
    return y, H


def selective_scan_naive(x, dt, A, Bm, Cm, h0=None):
    """Step-by-step reference used only by the self-test."""
    B, L, D = x.shape
    h = x.new_zeros(B, D, A.shape[1]) if h0 is None else h0
    ys = []
    for t in range(L):
        h = torch.exp(dt[:, t].unsqueeze(-1) * A) * h + (dt[:, t] * x[:, t]).unsqueeze(-1) * Bm[:, t].unsqueeze(1)
        ys.append((h * Cm[:, t].unsqueeze(1)).sum(-1))
    return torch.stack(ys, 1), h


class SelectiveSSM(nn.Module):
    """One direction of a Mamba block (without the residual connection and the normalisation)."""

    def __init__(self, d_model: int, d_state: int = 8, expand: int = 2, d_conv: int = 4):
        super().__init__()
        self.D, self.N, self.d_conv = expand * d_model, d_state, d_conv
        self.R = max(1, math.ceil(d_model / 16))
        self.in_proj = nn.Linear(d_model, 2 * self.D, bias=False)
        self.conv = nn.Conv1d(self.D, self.D, d_conv, groups=self.D)
        self.x_proj = nn.Linear(self.D, self.R + 2 * self.N, bias=False)
        self.dt_proj = nn.Linear(self.R, self.D)
        self.A_log = nn.Parameter(torch.log(torch.arange(1, self.N + 1, dtype=torch.float32)).repeat(self.D, 1))
        self.Dp = nn.Parameter(torch.ones(self.D))
        self.out_proj = nn.Linear(self.D, d_model, bias=False)
        # step sizes start between 1e-3 and 1e-1 (as in the reference implementation)
        std = self.R ** -0.5
        nn.init.uniform_(self.dt_proj.weight, -std, std)
        dt = torch.exp(torch.rand(self.D) * (math.log(0.1) - math.log(1e-3)) + math.log(1e-3))
        with torch.no_grad():
            self.dt_proj.bias.copy_(dt + torch.log(-torch.expm1(-dt)))

    def forward(self, x, state=None):
        """x: [B, L, d_model]; state: (conv tail [B, D, d_conv - 1], h [B, D, N]) or None."""
        xi, z = self.in_proj(x).chunk(2, dim=-1)
        xc = xi.transpose(1, 2)
        tail = xc.new_zeros(xc.shape[0], self.D, self.d_conv - 1) if state is None else state[0].to(xc.dtype)
        xc = torch.cat([tail, xc], dim=2)
        new_tail = xc[:, :, -(self.d_conv - 1):].detach()
        xc = F.silu(self.conv(xc)).transpose(1, 2)
        with torch.autocast(xc.device.type, enabled=False):      # the scan itself always runs in float32
            xf = xc.float()
            dt, Bm, Cm = torch.split(F.linear(xf, self.x_proj.weight.float()), [self.R, self.N, self.N], dim=-1)
            dt = F.softplus(F.linear(dt, self.dt_proj.weight.float(), self.dt_proj.bias.float()))
            y, h = selective_scan(xf, dt, -torch.exp(self.A_log.float()), Bm, Cm, None if state is None else state[1])
            y = y + xf * self.Dp.float()
        return self.out_proj(y.to(z.dtype) * F.silu(z)), (new_tail, h.detach())


class MambaBlock(nn.Module):
    def __init__(self, d_model, d_state=8, expand=2, drop=0.0, bidir=False):
        super().__init__()
        self.norm = nn.LayerNorm(d_model)
        self.fwd = SelectiveSSM(d_model, d_state, expand)
        self.bwd = SelectiveSSM(d_model, d_state, expand) if bidir else None
        self.drop = nn.Dropout(drop)

    def forward(self, x, state=None):
        u = self.norm(x)
        y, st = self.fwd(u, state)
        if self.bwd is not None:                                  # offline variant: no state is carried
            y = y + self.bwd(u.flip(1))[0].flip(1)
        return x + self.drop(y), st


class MambaNet(nn.Module):
    """Local CNN encoder (10 Hz features) -> Mamba blocks on a coarser grid (10 / down Hz) -> per-step logit at 10 Hz.

    inputs: "ecg" (100 Hz waveform, primary), "rr" (10 Hz RR-interval trace) or "ecg+rr".
    The long-range path runs at 10 / down Hz (down = 4: one token per 0.4 s) so that 30 minutes are 4,500 steps;
    its output is repeated back to 10 Hz and added to the local features, which keep the timing of onsets and offsets.
    Look-ahead: the encoder sees about 1 s into the future and a coarse token covers up to 0.3 s ahead; the Mamba
    blocks only look backwards unless bidir is set. With decision delay d (set by the training targets, not here)
    the logit at step t refers to time t - d."""

    def __init__(self, width=64, layers=4, d_state=8, expand=2, drop=0.1, bidir=False, inputs="ecg", n_res=1,
                 down=4, grad_ckpt_from=8000):
        super().__init__()
        self.inputs, self.bidir, self.down_f, self.grad_ckpt_from = inputs, bidir, int(down), grad_ckpt_from
        if "ecg" in inputs:
            self.stem = Stem10(width)
            self.res = nn.Sequential(*[ResBlock(width, width, 7, 1, drop) for _ in range(n_res)])
        if "rr" in inputs:
            self.rr = nn.Sequential(nn.Linear(RR_FEATS, width), nn.GELU(), nn.Linear(width, width))
        self.down = nn.Conv1d(width, width, self.down_f, stride=self.down_f) if self.down_f > 1 else None
        self.blocks = nn.ModuleList([MambaBlock(width, d_state, expand, drop, bidir) for _ in range(layers)])
        self.norm = nn.LayerNorm(width)
        self.head = nn.Sequential(nn.Linear(width, width), nn.GELU(), nn.Linear(width, 1))

    def encode(self, x=None, rr=None):
        """x: [B, 1, L] at 100 Hz; rr: [B, L / 10, 3]. Returns local features [B, L / 10, width]."""
        tok = None
        if "ecg" in self.inputs:
            tok = self.res(self.stem(x)).transpose(1, 2)
        if "rr" in self.inputs:
            r = self.rr(rr.to(self.norm.weight.dtype))
            tok = r if tok is None else tok + r[:, : tok.shape[1]].to(tok.dtype)
        return tok

    def run_blocks(self, tok, states=None):
        """tok: local features [B, T, width]. When states are carried, T must be a multiple of `down`
        (except for the last piece of a recording)."""
        T = tok.shape[1]
        z = tok
        if self.down is not None:
            pad = (-T) % self.down_f
            z = self.down(F.pad(tok, (0, 0, 0, pad)).transpose(1, 2)).transpose(1, 2)
        new = []
        use_ckpt = self.training and z.shape[1] >= self.grad_ckpt_from and z.requires_grad
        for i, blk in enumerate(self.blocks):
            if use_ckpt:                                          # keeps only one block's scan in memory at a time
                z, st = checkpoint(blk, z, None, use_reentrant=False)
            else:
                z, st = blk(z, None if states is None else states[i])
            new.append(st)
        if self.down is not None:
            z = z.repeat_interleave(self.down_f, dim=1)[:, :T]
        return self.head(self.norm(tok + z)).squeeze(-1), new

    def forward(self, x=None, rr=None):
        return self.run_blocks(self.encode(x, rr))[0]


def n_params(m: nn.Module) -> int:
    return sum(p.numel() for p in m.parameters())
