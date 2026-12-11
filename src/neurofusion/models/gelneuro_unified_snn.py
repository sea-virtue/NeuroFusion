"""Causal Speck-shaped IAF encoder with an explicitly host-side multi-scale trace readout."""
from itertools import permutations
import math

import torch
from torch import nn


@torch.jit.script
def _iaf_forward(currents: torch.Tensor, membrane: torch.Tensor, alpha: float):
    output = torch.jit.annotate(list[torch.Tensor], [])
    positive = torch.jit.annotate(list[torch.Tensor], [])
    unclipped = torch.jit.annotate(list[torch.Tensor], [])
    for current in currents.unbind(1):
        raw = membrane + current
        voltage = raw.clamp_min(-1.)
        spike = voltage.floor().clamp_min(0.)
        membrane = voltage - spike
        output.append(alpha * spike + (1. - alpha) * current.relu())
        positive.append(voltage > 0.)
        unclipped.append(raw > -1.)
    return torch.stack(output,1),membrane,torch.stack(positive,1),torch.stack(unclipped,1)


@torch.jit.script
def _iaf_backward(grad: torch.Tensor, end: torch.Tensor, positive: torch.Tensor,
                  unclipped: torch.Tensor, current_positive: torch.Tensor, alpha: float):
    result = torch.empty_like(grad)
    carried = end
    for t in range(grad.size(1)-1,-1,-1):
        g=positive[:,t].to(grad.dtype)
        voltage_grad=(alpha*grad[:,t]*g+carried*(1.-g))*unclipped[:,t]
        result[:,t]=voltage_grad+(1.-alpha)*grad[:,t]*current_positive[:,t]
        carried=voltage_grad
    return result,carried


class _Integrate(torch.autograd.Function):
    @staticmethod
    def forward(ctx,currents,membrane,alpha):
        output,end,positive,unclipped=_iaf_forward(currents,membrane,alpha)
        ctx.save_for_backward(positive,unclipped,currents>0.)
        ctx.alpha=alpha
        return output,end
    @staticmethod
    def backward(ctx,grad,end):
        positive,unclipped,current_positive=ctx.saved_tensors
        dx,dm=_iaf_backward(grad,end,positive,unclipped,current_positive,ctx.alpha)
        return dx,dm,None


@torch.jit.script
def _trace_forward(spikes: torch.Tensor, trace: torch.Tensor, decay: torch.Tensor):
    history = torch.jit.annotate(list[torch.Tensor], [])
    for current in spikes.unbind(1):
        trace=trace*decay+current.unsqueeze(1)*(1.-decay)
        history.append(trace)
    all_trace=torch.stack(history,1)
    return all_trace.log1p().flatten(2),trace,all_trace


@torch.jit.script
def _trace_backward(grad: torch.Tensor, end: torch.Tensor, history: torch.Tensor, decay: torch.Tensor):
    local=grad.reshape_as(history)/(1.+history)
    carried=end
    result=history.new_empty((history.size(0),history.size(1),history.size(3)))
    for t in range(history.size(1)-1,-1,-1):
        current=local[:,t]+carried
        result[:,t]=(current*(1.-decay)).sum(1)
        carried=current*decay
    return result,carried


class _Trace(torch.autograd.Function):
    @staticmethod
    def forward(ctx,spikes,trace,decay):
        out,end,history=_trace_forward(spikes,trace,decay)
        ctx.save_for_backward(history,decay)
        return out,end
    @staticmethod
    def backward(ctx,grad,end):
        history,decay=ctx.saved_tensors
        dx,dt=_trace_backward(grad,end,history,decay)
        return dx,dt,None


def integrate(currents,membrane,alpha):
    return _Integrate.apply(currents,membrane,alpha)


def trace_readout(spikes,trace,decay):
    return _Trace.apply(spikes,trace,decay)


def polarity_trace_readout(counts, polarity_trace, decay, rate_scale, eps=1.5):
    """Causal 4-scale host-side polarity & spatial-concentration readout.

    Extracts 4 scale-invariant / physics-grounded features at each of the
    4 time scales (50, 150, 500, 1500 ms) from raw [B, T, 2, 32, 32] OFF/ON
    event counts, yielding 16 continuous features that preserve normal
    press/release polarity balance even under sparse soft-object contact.
    """
    center = counts[:, :, :, 8:24, 8:24].sum(dim=(-2, -1))  # [B, T, 2] (OFF, ON)
    total = counts.sum(dim=(-2, -1))                        # [B, T, 2] (OFF, ON)
    ring = (total - center).clamp_min(0.)
    streams = torch.cat((center, ring), dim=-1) * float(rate_scale)  # [B, T, 4]
    trace = polarity_trace
    history = []
    for current in streams.unbind(1):
        trace = trace * decay + current.unsqueeze(1) * (1. - decay)
        history.append(trace)
    all_trace = torch.stack(history, 1)  # [B, T, 4_scales, 4_streams]
    off_ctr, on_ctr, off_ring, on_ring = all_trace.unbind(-1)
    off_all = off_ctr + off_ring
    on_all = on_ctr + on_ring
    total_all = off_all + on_all
    ctr_all = off_ctr + on_ctr
    ring_all = off_ring + on_ring

    # 1. Global ON/OFF polarity balance in [-1, 1] (rate-invariant press vs release).
    balance = (on_all - off_all) / (total_all + eps)
    # 2. Center-vs-ring polarity contrast (radial indentation vs release).
    ctr_balance = (on_ctr - off_ctr) / (ctr_all + eps)
    ring_balance = (on_ring - off_ring) / (ring_all + eps)
    radial_polarity = ctr_balance - ring_balance
    # 3. Spatial concentration in [-1, 1] (center vs periphery activity).
    spatial_conc = (ctr_all - ring_all) / (total_all + eps)
    # 4. Log total activity (smooth contact intensity, 0 on silence).
    log_activity = total_all.log1p()

    features = torch.stack((balance, radial_polarity, spatial_conc, log_activity), dim=-1)
    return features.flatten(2), trace  # [B, T, 16], [B, 4, 4]


class GelNeuroUnifiedSNN(nn.Module):
    """Four Conv/IAF cores, 16 monitored outputs, 4 host traces -> 64 or 80 features.

    Input is raw nonnegative event counts in B,T,2,32,32; native DVS pooling
    is 4x4 sum pooling. No log operation or GRU is part of the chip backbone.
    alpha<1 is training-only continuation; deployment/inference uses alpha=1.
    When include_polarity_traces=True, appends 16 host-side 4-scale polarity &
    spatial-concentration features (same taus: 50, 150, 500, 1500 ms) so the
    high-dimensional encoding preserves both tangential slip and normal
    press/release dynamics.
    State is (four membrane tensors, host SNN trace tensor[, host polarity trace tensor]).
    """
    def __init__(self, bin_us=50_000, *, include_polarity_traces=False):
        super().__init__()
        self.bin_us = bin_us
        self.include_polarity_traces = bool(include_polarity_traces)
        self.feature_dim = 80 if self.include_polarity_traces else 64
        self.input_gain = .25
        self.rate_scale = 50_000. / bin_us
        self.convolutions = nn.ModuleList([
            nn.Conv2d(2, 16, 3, 2, 1, bias=False),
            nn.Conv2d(16, 32, 3, 2, 1, bias=False),
            nn.Conv2d(32, 64, 3, 2, 1, bias=False),
            nn.Conv2d(64, 16, 4, bias=False),
        ])
        for layer in self.convolutions:
            nn.init.kaiming_normal_(layer.weight, nonlinearity="relu")
        self.head = nn.Linear(self.feature_dim, 8)
        self.pressure_head = nn.Linear(self.feature_dim, 3) if self.include_polarity_traces else None
        self.pressure_task_count = 0
        taus = torch.tensor([50.,150.,500.,1500.])
        self.register_buffer("decay", (-float(bin_us)/1000./taus).exp().reshape(1,4,1))
        self.last_activity = None

    @classmethod
    def from_checkpoint(cls, checkpoint, bin_us=None, *, include_polarity_traces=None):
        """Load a training dt or an explicit replay dt without overwriting its decay."""
        dt=bin_us or checkpoint.get("native_feature_step_us",checkpoint["bin_us"])
        if dt<=0:
            raise ValueError("bin_us must be positive")
        ckpt_polarity = bool(checkpoint.get("include_polarity_traces", False))
        use_polarity = ckpt_polarity if include_polarity_traces is None else bool(include_polarity_traces)
        model=cls(dt, include_polarity_traces=use_polarity)
        state_dict = dict(checkpoint["model"])
        if use_polarity and not ckpt_polarity:
            # Upgrading a 64-dim SNN checkpoint into an 80-dim SNN+polarity encoder:
            # load all 4 SNN conv layers and copy existing 64-dim head weights into [:64].
            conv_state = {k: v for k, v in state_dict.items() if k.startswith("convolutions.")}
            model.load_state_dict(conv_state, strict=False)
            if "head.weight" in state_dict and state_dict["head.weight"].shape == (8, 64):
                with torch.no_grad():
                    model.head.weight.zero_()
                    model.head.weight[:, :64].copy_(state_dict["head.weight"])
                    model.head.bias.copy_(state_dict["head.bias"])
        else:
            model.load_state_dict(state_dict, strict=True)
        if checkpoint.get("kind") == "unified-iaf-pressure":
            model.pressure_task_count = len(checkpoint["classes"])
        model.input_gain=checkpoint.get("input_gain",.25)
        model.decay.copy_((-dt/1000./torch.tensor([50.,150.,500.,1500.])).exp().reshape(1,4,1))
        return model

    def encode(self, counts, state=None, alpha=1.):
        if counts.ndim != 5 or counts.shape[2:] != (2,32,32) or not counts.shape[1]:
            raise ValueError("Expected B,T,2,32,32 nonnegative event counts")
        batch, time = counts.shape[:2]
        values = counts * self.input_gain
        membranes, rates = [], []
        for i, conv in enumerate(self.convolutions):
            current = conv(values.flatten(0,1)).unflatten(0,(batch,time))
            mem = torch.zeros_like(current[:,0]) if state is None else state[0][i]
            values, mem = integrate(current, mem, float(alpha))
            membranes.append(mem)
            rates.append(values.mean())
        spikes = values.flatten(2)
        self.last_output_spikes = spikes.detach()
        trace = spikes.new_zeros(batch,4,16) if state is None else state[1]
        features, trace = trace_readout(spikes*self.rate_scale,trace,self.decay)
        self.last_activity = torch.stack(rates)
        if self.include_polarity_traces:
            pol_state = spikes.new_zeros(batch, 4, 4) if state is None else state[2]
            pol_features, pol_state = polarity_trace_readout(
                counts, pol_state, self.decay, self.rate_scale,
            )
            features = torch.cat((features, pol_features), dim=-1)
            return features, (tuple(membranes), trace, pol_state)
        return features,(tuple(membranes),trace)

    def predict_all(self, counts, state=None, alpha=1.):
        """Return (tangent_task, slide_direction, pressure_task, features, state)."""
        z, state = self.encode(counts, state, alpha)
        logits = self.head(z)
        pressure = self.pressure_head(z) if self.pressure_head is not None else logits[..., :3]
        return logits[..., :4], logits[..., 4:], pressure, z, state

    def forward(self, counts, state=None, alpha=1.):
        z, state = self.encode(counts,state,alpha)
        if self.pressure_task_count:
            if self.pressure_head is not None:
                return self.pressure_head(z), z.new_empty(z.shape[:-1] + (0,)), state
            logits = self.head(z)
            return logits[..., :self.pressure_task_count], logits[..., :0], state
        logits = self.head(z)
        return logits[...,:4],logits[...,4:],state

    def quantized_copy(self):
        """Joint 8-bit weights/16-bit thresholds; no additional quantization training."""
        result = GelNeuroUnifiedSNN(
            self.bin_us, include_polarity_traces=self.include_polarity_traces,
        ).to(next(self.parameters()).device)
        result.load_state_dict(self.state_dict())
        result.pressure_task_count = self.pressure_task_count
        result.input_gain = 1.
        layers = []
        for i, conv in enumerate(result.convolutions):
            weight = conv.weight.detach().clone()
            if i == 0:
                weight *= self.input_gain  # Fold fixed input gain into chip weights.
            scale = min(127./max(float(weight.abs().max()),1e-9),32767.)
            threshold = max(1,round(scale))
            integer = (weight*scale).round().clamp(-128,127)
            conv.weight.data.copy_(integer/threshold)
            layers.append(dict(layer=i,threshold_high=threshold,threshold_low=-threshold,
                               weight_min=int(integer.min()),weight_max=int(integer.max()),
                               zero_fraction=float(integer.eq(0).float().mean()),
                               weights=integer.to(torch.int8).cpu()))
        return result,layers

    def resource_estimate(self):
        width, layers = 32, []
        rounded = lambda n: 1 << (n-1).bit_length()
        for conv in self.convolutions:
            width=(width+2*conv.padding[0]-conv.kernel_size[0])//conv.stride[0]+1
            layers.append(dict(shape=[conv.out_channels,width,width],
                kernel_entries=conv.in_channels*rounded(conv.out_channels)*rounded(math.prod(conv.kernel_size)),
                neuron_entries=conv.out_channels*rounded(width)**2))
        budgets=[(16,64)]*3+[(32,32)]*2+[(64,16)]*2+[(16,16)]*2
        cores=next((p for p in permutations(range(9),len(layers)) if all(
            row["kernel_entries"]<=budgets[c][0]*1024 and
            row["neuron_entries"]<=budgets[c][1]*1024
            for row,c in zip(layers,p))),None)
        host_params = sum(p.numel() for p in self.head.parameters())
        if self.pressure_head is not None:
            host_params += sum(p.numel() for p in self.pressure_head.parameters())
        return dict(layers=layers,candidate_cores=cores,chip_parameters=sum(p.numel() for p in self.convolutions.parameters()),
                    host_parameters=host_params,
                    dvs_pool=[4,4],output_features=16,host_feature_dim=self.feature_dim,
                    scope="Static budgets; SDK mapping and asynchronous hardware replay require separate checks.")
