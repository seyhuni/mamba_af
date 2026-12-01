"""Phase 4B models: spiking neural networks with leaky integrate-and-fire (LIF) neurons, trained with a surrogate
gradient.

SpikingRR (primary): one time step per heart beat. The three RR features of the beat are injected as a current into
the first spiking layer (direct encoding); all later layers and the readout are driven by spikes only. Layers may be
recurrent, and the network may run in both directions over the recording (offline), like the RR-LSTM it is compared
with.

SpikingECG (encoding ablation): the 100 Hz ECG is delta-coded into ON / OFF events (an event for every `delta`
normalised units the signal moves between two samples), the events are integrated by a strided synaptic filter, and
the neurons are updated at 10 Hz. No beat detector is needed.

LIF neuron, per step:  v <- beta * v + I;  s = [v >= v_th];  v <- v - s * v_th  (soft reset).
Surrogate gradient of the spike: 1 / (1 + SLOPE * |v - v_th|)^2  (fast sigmoid).

Several independent networks of the same shape can be trained in one pass (`models` > 1): their weights are stacked
along the leading dimension and never interact, so the result is that of separate runs while the Python loop over
time is paid once. `pack_states` / `unpack_state` convert between stacked and single-network weights.

Operation counts for the energy estimate (analysis plan, sections 12 and 14.4): an analog input costs one
multiply-accumulate (MAC) per synapse at every step; a spike (or input event) costs one accumulate (AC) per outgoing
synapse. Counting is switched on with `model.count = True` (inference only) and read with `model.pop_stats()`.
"""
from __future__ import annotations

import math

import torch
import torch.nn as nn

SLOPE = 10.0
RR_SCALE = (3.0, 5.0, 5.0)            # brings the three RR features (seconds, seconds, log ratio) to order one


class _Spike(torch.autograd.Function):
    @staticmethod
    def forward(ctx, v, v_th):
        ctx.save_for_backward(v)
        ctx.v_th = v_th
        return (v >= v_th).to(v.dtype)

    @staticmethod
    def backward(ctx, g):
        (v,) = ctx.saved_tensors
        return g / (1.0 + SLOPE * (v - ctx.v_th).abs()) ** 2, None


spike = _Spike.apply


class SpikingStack(nn.Module):
    """LIF layers scanned over time for G independent groups at once (group = one direction of one network).

    cur: first-layer input currents [G, B, T, H]. Returns the readout sum of the last layer's spikes, [G, B, T]
    (mean over the sim_steps sub-steps), so that long recordings never need the full spike tensor in memory."""

    def __init__(self, hidden: int, layers: int, groups: int, beta: float, v_th: float, rec: bool, drop: float):
        super().__init__()
        self.hidden, self.layers, self.groups, self.beta, self.v_th, self.rec = hidden, layers, groups, float(beta), float(v_th), bool(rec)
        b = 1.0 / math.sqrt(hidden)

        def w(scale=1.0):
            return nn.Parameter(torch.empty(groups, hidden, hidden).uniform_(-b * scale, b * scale))

        # feed-forward weights are drawn wider so that sparse spike inputs can reach the threshold at the start
        self.w_ff = nn.ParameterList([w(3.0) for _ in range(layers - 1)])
        self.w_rc = nn.ParameterList([w() for _ in range(layers)]) if rec else None
        self.w_out = nn.Parameter(torch.empty(groups, hidden).uniform_(-b, b))
        self.drop = nn.Dropout(drop)
        self.p_drop = float(drop)

    def fan_out(self) -> list[int]:
        """Outgoing synapses of one neuron in each layer (next layer or readout, plus recurrent)."""
        return [(self.hidden if i < self.layers - 1 else 1) + (self.hidden if self.rec else 0) for i in range(self.layers)]

    def forward(self, cur, sim_steps: int = 1, valid=None, count: list | None = None, state=None,
                return_state: bool = False):
        """state / return_state: membrane potentials and last spikes carried from one piece of a long sequence
        to the next (inference on long recordings; the result equals a single pass)."""
        G, B, T, H = cur.shape
        nl = self.layers
        if state is None:
            v = [cur.new_zeros(G, B, H) for _ in range(nl)]
            s = [cur.new_zeros(G, B, H) for _ in range(nl)]
        else:
            v, s = list(state[0]), list(state[1])
        cur_t = cur.unbind(2)                                   # unbind: no index bookkeeping in the backward pass
        m_t = None if valid is None else valid.to(cur.dtype).unbind(1)
        use_drop = self.training and self.p_drop > 0
        w_out = self.w_out[:, None, :]
        out = []
        for t in range(T):
            m = None if m_t is None else m_t[t][None, :, None]
            acc = None
            for _ in range(sim_steps):
                inp = None
                for i in range(nl):
                    I = cur_t[t] if i == 0 else torch.bmm(inp, self.w_ff[i - 1])
                    if self.w_rc is not None:
                        I = torch.baddbmm(I, s[i], self.w_rc[i])
                    vi = torch.add(I, v[i], alpha=self.beta)
                    si = spike(vi, self.v_th)
                    vi = torch.add(vi, si, alpha=-self.v_th)
                    if m is not None:                           # padded steps keep the old state and emit nothing
                        vi = torch.lerp(v[i], vi, m)
                        si = si * m
                    v[i], s[i] = vi, si
                    if count is not None:
                        count[i] = count[i] + si.sum()
                    inp = self.drop(si) if use_drop else si
                z = (s[-1] * w_out).sum(-1)
                acc = z if acc is None else acc + z
            out.append(acc)
        z = torch.stack(out, dim=2)
        z = z / sim_steps if sim_steps > 1 else z
        return (z, (v, s)) if return_state else z


class _Counting:
    """Operation counters shared by the two models."""

    def _init_count(self):
        self.count = False
        self._c = None
        self.track_rate = False          # training: keep the mean firing rate of the last forward pass (with gradient)
        self.last_rate = None

    def _accumulators(self, c):
        if c is not None:
            return c["spikes"]
        return [0.0] * self.layers if self.track_rate else None

    def _set_rate(self, c, acc, n_steps):
        if c is None and acc is not None:
            self.last_rate = sum(acc) / (n_steps * self.sim_steps * self.models * self.dirs * self.hidden * self.layers)

    def _counters(self, device):
        if not self.count:
            return None
        if self.models != 1:
            raise RuntimeError("operation counts are taken with a single network")
        if self._c is None:
            z = lambda: torch.zeros((), device=device, dtype=torch.float64)
            self._c = {"spikes": [z() for _ in range(self.layers)], "steps": z(), "beats": z(), "seconds": z(), "events": z()}
        return self._c

    def pop_stats(self) -> dict | None:
        """Raw counts since counting was switched on (and reset). Counts of several runs may simply be added."""
        if self._c is None:
            return None
        c, self._c = self._c, None
        H, D = self.hidden, self.dirs
        spikes = [float(x) for x in c["spikes"]]
        steps = float(c["steps"])                                # valid (sample, time step) pairs
        events = float(c["events"])
        fan = self.stack.fan_out()
        ac = sum(k * f for k, f in zip(spikes, fan))
        mac = 0.0
        if isinstance(self, SpikingRR):
            mac = steps * self.sim_steps * D * self.n_in * H     # analog currents into the first layer, every sub-step
        else:
            ac += events * D * H * (self.kernel / self.stride)   # every input event reaches kernel / stride positions
        return {"unit": "beat" if isinstance(self, SpikingRR) else "second", "beats": float(c["beats"]),
                "seconds": float(c["seconds"]), "events": events, "spikes": spikes,
                "neuron_steps": steps * self.sim_steps * D * H, "mac": mac, "ac": ac}


class SpikingRR(nn.Module, _Counting):
    """RR features per beat [B, T, 3] -> one logit per beat [B, T]; with models = M: [M, B, T, 3] -> [M, B, T]."""

    def __init__(self, hidden=128, layers=2, beta=0.9, v_th=1.0, bidir=True, rec=True, drop=0.1, sim_steps=1, n_in=3,
                 models=1):
        super().__init__()
        self.hidden, self.layers, self.sim_steps, self.bidir, self.n_in = int(hidden), int(layers), int(sim_steps), bool(bidir), int(n_in)
        self.models, self.dirs = int(models), 2 if bidir else 1
        G = self.models * self.dirs                                  # model-major: group = model * dirs + direction
        b = 1.0 / math.sqrt(n_in)
        self.w_in = nn.Parameter(torch.empty(G, n_in, hidden).uniform_(-b, b))
        self.b_in = nn.Parameter(torch.empty(G, 1, 1, hidden).uniform_(-b, b))
        self.register_buffer("in_scale", torch.tensor(RR_SCALE[:n_in]), persistent=False)
        self.stack = SpikingStack(hidden, layers, G, beta, v_th, rec, drop)
        self.bias = nn.Parameter(torch.zeros(self.models, 1, 1))
        self._init_count()

    def forward(self, f, lengths=None):
        """lengths: [B] number of real beats per row (padded batches at inference, single network only);
        None = all steps are real."""
        with torch.autocast(f.device.type, enabled=False):           # membrane potentials stay in float32
            single = f.dim() == 3
            f = (f[None] if single else f).float() * self.in_scale
            M, B, T, _ = f.shape
            valid = idx = None
            x = [f]
            if lengths is not None:
                ar = torch.arange(T, device=f.device)[None, :]
                valid = ar < lengths[:, None]
                idx = (lengths[:, None] - 1 - ar).clamp(min=0)       # each row is reversed inside its own length
            if self.bidir:
                x.append(f.flip(2) if idx is None else torch.gather(f, 2, idx[None, :, :, None].expand(M, -1, -1, f.shape[3])))
            x = torch.stack(x, dim=1).reshape(M * self.dirs, B, T, f.shape[3])
            cur = torch.einsum("gbti,gih->gbth", x, self.w_in) + self.b_in
            c = self._counters(f.device)
            acc = self._accumulators(c)
            z = self.stack(cur, self.sim_steps, valid, acc).view(M, self.dirs, B, T)
            self._set_rate(c, acc, float(B * T) if valid is None else valid.sum())
            out = z[:, 0]
            if self.bidir:
                out = out + (z[:, 1].flip(2) if idx is None else torch.gather(z[:, 1], 2, idx[None].expand(M, -1, -1)))
            if c is not None:
                n = float(B * T) if valid is None else valid.sum()
                c["steps"] += n
                c["beats"] += n
            out = out + self.bias
            return out[0] if single else out

    @torch.no_grad()
    def forward_long(self, f, lengths, piece: int = 2048):
        """Inference on long padded sequences [B, T, 3] (single network): the same result as forward(f, lengths),
        but the input currents are built piece by piece, so memory does not grow with the recording length."""
        if self.models != 1:
            raise RuntimeError("forward_long is for a single network")
        f = f.float() * self.in_scale
        B, T, C = f.shape
        ar = torch.arange(T, device=f.device)[None, :]
        valid = ar < lengths[:, None]
        idx = (lengths[:, None] - 1 - ar).clamp(min=0)
        x = [f]
        if self.bidir:
            x.append(torch.gather(f, 1, idx[:, :, None].expand(-1, -1, C)))
        x = torch.stack(x)                                           # [D, B, T, 3]
        c = self._counters(f.device)
        acc = self._accumulators(c)
        state, zs = None, []
        for a in range(0, T, piece):
            cur = torch.einsum("gbti,gih->gbth", x[:, :, a:a + piece], self.w_in) + self.b_in
            z, state = self.stack(cur, self.sim_steps, valid[:, a:a + piece], acc, state, True)
            zs.append(z)
        z = torch.cat(zs, dim=2)
        out = z[0]
        if self.bidir:
            out = out + torch.gather(z[1], 1, idx)
        if c is not None:
            n = valid.sum()
            c["steps"] += n
            c["beats"] += n
        return out + self.bias.view(1, 1)


def delta_events(x: torch.Tensor, delta: float) -> torch.Tensor:
    """Delta coding of a waveform [B, 1, L]: ON / OFF event counts per sample [B, 2, L] (no gradient).
    The change between two consecutive samples emits floor(|change| / delta) events of its sign."""
    with torch.no_grad():
        x = x.float()
        d = torch.zeros_like(x)
        d[:, :, 1:] = x[:, :, 1:] - x[:, :, :-1]
        n = torch.floor(d.abs() / delta)
        return torch.cat([n * (d > 0), n * (d < 0)], dim=1)


class SpikingECG(nn.Module, _Counting):
    """Delta-coded ECG [B, 1, L] at 100 Hz -> one logit per 10 Hz step [B, L / 10]; with models = M:
    [M, B, 1, L] -> [M, B, L / 10]."""
    stride = 10

    def __init__(self, hidden=128, layers=2, beta=0.9, v_th=1.0, bidir=True, rec=True, drop=0.1, sim_steps=1,
                 delta=0.25, kernel=20, models=1):
        super().__init__()
        self.hidden, self.layers, self.sim_steps, self.bidir = int(hidden), int(layers), int(sim_steps), bool(bidir)
        self.models, self.dirs = int(models), 2 if bidir else 1
        self.delta, self.kernel = float(delta), int(kernel)
        G = self.models * self.dirs
        self.syn = nn.Conv1d(2 * self.models, G * hidden, self.kernel, stride=self.stride, groups=self.models,
                             padding=(self.kernel - self.stride) // 2, bias=False)   # synaptic filter: events -> currents
        self.stack = SpikingStack(hidden, layers, G, beta, v_th, rec, drop)
        self.bias = nn.Parameter(torch.zeros(self.models, 1, 1))
        self._init_count()

    def forward(self, x):
        with torch.autocast(x.device.type, enabled=False):
            single = x.dim() == 3
            x = x[None] if single else x
            M, B, _, L = x.shape
            ev = delta_events(x.reshape(M * B, 1, L), self.delta).view(M, B, 2, L)
            cur = self.syn(ev.permute(1, 0, 2, 3).reshape(B, M * 2, L))             # [B, M * D * H, T]
            T = cur.shape[-1]
            cur = cur.view(B, M, self.dirs, self.hidden, T).permute(1, 2, 0, 4, 3)   # [M, D, B, T, H]
            if self.bidir:
                cur = torch.stack([cur[:, 0], cur[:, 1].flip(2)], dim=1)
            c = self._counters(x.device)
            acc = self._accumulators(c)
            z = self.stack(cur.reshape(M * self.dirs, B, T, self.hidden), self.sim_steps, None, acc).view(M, self.dirs, B, T)
            self._set_rate(c, acc, float(B * T))
            out = z[:, 0] + (z[:, 1].flip(2) if self.bidir else 0.0)
            if c is not None:
                c["steps"] += float(B * T)
                c["seconds"] += float(B * T) / 10.0
                c["events"] += ev.sum()
            out = out + self.bias
            return out[0] if single else out


def pack_states(states: list[dict]) -> dict:
    """Weights of M single networks -> weights of one network with models = M (every tensor is stacked on dim 0)."""
    return {k: torch.cat([st[k] for st in states], dim=0) for k in states[0]}


def unpack_state(state: dict, m: int, models: int) -> dict:
    """Weights of network m out of a stacked state (the inverse of pack_states)."""
    return {k: v.chunk(models, dim=0)[m].clone() for k, v in state.items()}


def clip_grad_per_model(model: nn.Module, models: int, max_norm: float = 1.0) -> None:
    """Gradient-norm clipping applied to every stacked network separately (as in separate runs)."""
    ps = [p for p in model.parameters() if p.grad is not None]
    if not ps:
        return
    sq = sum(p.grad.reshape(models, -1).pow(2).sum(1) for p in ps)
    scale = (max_norm / (sq.sqrt() + 1e-6)).clamp(max=1.0)
    for p in ps:
        p.grad.mul_(scale.view(models, *([1] * (p.grad.dim() - 1))) if p.grad.shape[0] == models
                    else scale.repeat_interleave(p.grad.shape[0] // models).view(-1, *([1] * (p.grad.dim() - 1))))


def train_bytes(cfg_model: dict, models: int, batch: int, steps_t: int, safety: float = 2.0) -> float:
    """Rough memory held for the backward pass of one training step (membrane potentials, spikes, dropout)."""
    H, nl = int(cfg_model.get("hidden", 128)), int(cfg_model.get("layers", 2))
    G = models * (2 if cfg_model.get("bidir", True) else 1)
    drop = float(cfg_model.get("drop", 0.1)) > 0
    per_step = sum(2 + (2 if drop and i < nl - 1 else 0) for i in range(nl))
    return safety * 4.0 * G * batch * H * per_step * steps_t * int(cfg_model.get("sim_steps", 1))


def add_stats(a: dict | None, b: dict | None) -> dict | None:
    if a is None or b is None:
        return a or b
    out = dict(a)
    for k in ("beats", "seconds", "events", "neuron_steps", "mac", "ac"):
        out[k] = a[k] + b[k]
    out["spikes"] = [x + y for x, y in zip(a["spikes"], b["spikes"])]
    return out


def energy(stats: dict, e_mac_pj: float, e_ac_pj: float, e_mul_pj: float) -> dict:
    """Rates and estimated energy from raw counts. `beats` and `seconds` must both be filled in by the caller."""
    nb, sec = max(stats["beats"], 1e-9), max(stats["seconds"], 1e-9)
    n_layers = len(stats["spikes"])
    per_layer = stats["neuron_steps"] / n_layers
    pj = stats["mac"] * e_mac_pj + stats["ac"] * e_ac_pj
    pj_leak = pj + stats["neuron_steps"] * e_mul_pj               # with one multiplication per neuron update (leak)
    return {"firing_rate": sum(stats["spikes"]) / max(stats["neuron_steps"], 1e-9),
            "firing_rate_by_layer": [k / max(per_layer, 1e-9) for k in stats["spikes"]],
            "mac_per_beat": stats["mac"] / nb, "ac_per_beat": stats["ac"] / nb,
            "nj_per_beat": pj / nb / 1000.0, "nj_per_beat_with_leak": pj_leak / nb / 1000.0,
            "uj_per_hour": pj / sec * 3600.0 / 1e6, "uj_per_hour_with_leak": pj_leak / sec * 3600.0 / 1e6,
            "input_events_per_second": stats["events"] / sec if stats["events"] else None,
            "beats": stats["beats"], "hours": stats["seconds"] / 3600.0}


def lstm_macs_per_beat(hidden: int, layers: int, n_in: int = 3, bidir: bool = True) -> float:
    """Multiply-accumulates of the RR-LSTM baseline per beat: input projection, LSTM layers, output layer.
    One LSTM layer and direction: 4 gates x (inputs + hidden) x hidden weights. Biases, activation functions and
    the element-wise gate products are not counted (this favours the LSTM)."""
    d = 2 if bidir else 1
    mac = n_in * hidden
    for i in range(layers):
        inp = hidden if i == 0 else hidden * d
        mac += d * 4 * (inp + hidden) * hidden
    return float(mac + hidden * d)


def n_params(m: nn.Module) -> int:
    return sum(p.numel() for p in m.parameters())
