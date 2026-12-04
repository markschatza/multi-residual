"""Dense 3:1 Gated DeltaNet / attention decoder with gated residual streams."""
from dataclasses import dataclass, replace

import torch
from torch import nn
from torch.nn import functional as F


@dataclass(frozen=True)
class Qwen4HybridConfig:
    n_layers: int = 12
    d_model: int = 384
    n_heads: int = 6
    head_dim: int | None = None
    intermediate_size: int = 1152
    vocab_size: int = 16384
    max_seq_len: int = 512
    n_streams: int = 4

    def __post_init__(self):
        if min(self.n_heads, self.n_layers, self.d_model, self.n_streams,
               self.vocab_size, self.max_seq_len, self.intermediate_size) < 1:
            raise ValueError("Model dimensions must be positive")
        if self.head_dim is None:
            object.__setattr__(self, "head_dim", self.d_model // self.n_heads)
        if self.d_model != self.n_heads * self.head_dim or self.head_dim % 2:
            raise ValueError("d_model must match n_heads × even head_dim")


def serial_delta_rule(q, k, v, log_alpha, beta, state=None):
    """Read after writing. Layout [batch, head, time, feature], state [B,H,K,V]."""
    with torch.autocast(q.device.type, enabled=False):
        dtype = torch.float64 if q.dtype == torch.float64 else torch.float32
        q, k, v, log_alpha, beta = (x.to(dtype) for x in (q, k, v, log_alpha, beta))
        if state is None:
            state = q.new_zeros(*q.shape[:2], k.size(-1), v.size(-1))
        else:
            state = state.to(dtype)
        outputs = []
        for t in range(q.size(2)):
            prior = log_alpha[:, :, t, None, None].exp() * state
            key = k[:, :, t:t+1]
            error = beta[:, :, t, None, None] * (v[:, :, t:t+1] - key @ prior)
            state = prior + key.transpose(-2, -1) @ error
            outputs.append(q[:, :, t:t+1] @ state)
        return torch.cat(outputs, dim=2), state


def delta_chunks(q, k, v, log_alpha, beta, state=None, width=32):
    """Exact tiled delta rule. Only the incoming K×V state is sequential across tiles."""
    with torch.autocast(q.device.type, enabled=False):
        dtype = torch.float64 if q.dtype == torch.float64 else torch.float32
        batch, heads, time, dim = q.shape
        width = min(width, time)
        pad = -time % width
        n = (time + pad) // width
        def tiles(x):
            return F.pad(x.to(dtype), (0, 0, 0, pad)).reshape(batch, heads, n, width, x.size(-1))

        q, k, v = tiles(q), tiles(k), tiles(v)
        prefix = tiles(log_alpha.unsqueeze(-1)).squeeze(-1).cumsum(-1)
        beta = tiles(beta.unsqueeze(-1))
        decay = prefix.exp().unsqueeze(-1)
        # Mask before exp too: differences above the diagonal can overflow.
        retention = (prefix.unsqueeze(-1) - prefix.unsqueeze(-2)).tril().exp().tril()
        kt = k.transpose(-2, -1)
        lower = (beta * (k @ kt) * retention).tril(-1)
        rhs = torch.cat((beta * v, beta * decay * k), dim=-1)
        # Solve (I + lower) X = rhs by finite doubling. A strictly lower
        # triangular width×width matrix has zero width-th power.
        power = -lower
        span = 1
        while span < width:
            rhs = rhs + power @ rhs
            span *= 2
            if span < width:
                power = power @ power
        u, w = rhs.split([v.size(-1), dim], dim=-1)
        reads = (q @ kt) * retention
        local_y = reads @ u
        read_carry = decay * q - reads @ w
        last_keys = (k * retention[..., -1, :, None]).transpose(-2, -1)
        transition = decay[..., -1:, :] * torch.eye(dim, device=q.device, dtype=dtype) - last_keys @ w
        write = last_keys @ u
        state = torch.zeros_like(write[:, :, 0]) if state is None else state.to(dtype)
        incoming = []
        for i in range(n):
            incoming.append(state)
            state = transition[:, :, i] @ state + write[:, :, i]
        output = local_y + read_carry @ torch.stack(incoming, dim=2)
        return output.flatten(2, 3)[:, :, :time], state


class RMSNorm(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x):
        z = x.float()
        return (z * torch.rsqrt(z.square().mean(-1, keepdim=True) + 1e-5) * self.weight).to(x.dtype)


class GatedDeltaNet(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        d = cfg.d_model
        self.heads = cfg.n_heads
        self.qkv = nn.Linear(d, 3 * d, bias=False)
        self.conv = nn.Conv1d(3 * d, 3 * d, 4, groups=3 * d, bias=False)
        self.beta = nn.Linear(d, self.heads)
        self.log_alpha = nn.Linear(d, self.heads)
        for gate in (self.beta, self.log_alpha):
            nn.init.zeros_(gate.weight)
            nn.init.zeros_(gate.bias)
        self.head_norm = RMSNorm(cfg.head_dim)
        self.out_gate = nn.Linear(d, d, bias=False)
        self.out_proj = nn.Linear(d, d, bias=False)

    def forward(self, x, mask=None):
        qkv = self.qkv(x)
        if mask is not None:
            qkv = qkv * mask.unsqueeze(-1)
        filtered = self.conv(F.pad(qkv.transpose(1, 2), (3, 0))).transpose(1, 2)
        batch, time, d = x.shape
        q, k, v = (p.reshape(batch, time, self.heads, -1).transpose(1, 2)
                   for p in F.silu(filtered).chunk(3, dim=-1))
        q = F.normalize(q.float(), dim=-1, eps=1e-6)
        k = F.normalize(k.float(), dim=-1, eps=1e-6)
        beta = self.beta(x).float().transpose(1, 2).sigmoid()
        log_alpha = -F.softplus(self.log_alpha(x).float().transpose(1, 2) - 4.0)
        if mask is not None:
            beta = beta * mask[:, None]
            log_alpha = log_alpha * mask[:, None]
        y, _ = delta_chunks(q, k, v, log_alpha, beta)
        y = self.head_norm(y).transpose(1, 2).reshape(batch, time, d)
        return self.out_proj(y * F.silu(self.out_gate(x)))


class CausalSelfAttention(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        d = cfg.d_model
        self.heads = cfg.n_heads
        self.qkv = nn.Linear(d, 3 * d, bias=False)
        self.out_gate = nn.Linear(d, d, bias=False)
        self.out_proj = nn.Linear(d, d, bias=False)
        freq = 10000 ** (-torch.arange(0, cfg.head_dim, 2).float() / cfg.head_dim)
        angles = torch.arange(cfg.max_seq_len).float()[:, None] * freq
        self.register_buffer("cos", angles.cos(), persistent=False)
        self.register_buffer("sin", angles.sin(), persistent=False)

    def forward(self, x, mask=None):
        b, t, d = x.shape
        q, k, v = (p.reshape(b, t, self.heads, -1).transpose(1, 2)
                   for p in self.qkv(x).chunk(3, dim=-1))
        cos, sin = self.cos[:t], self.sin[:t]
        def rotate(p):
            a, b = p.float().chunk(2, dim=-1)
            return torch.cat((a * cos - b * sin, b * cos + a * sin), dim=-1).to(p.dtype)

        allowed = None
        if mask is not None:
            causal = torch.ones(t, t, device=x.device, dtype=torch.bool).tril()
            allowed = mask[:, None, None, :] & causal
        y = F.scaled_dot_product_attention(rotate(q), rotate(k), v, attn_mask=allowed,
                                           is_causal=allowed is None)
        return self.out_proj(y.transpose(1, 2).reshape(b, t, d) * self.out_gate(x).sigmoid())


class GatedResidual(nn.Module):
    """Convex stream read and independent, bounded token-conditioned writes."""
    def __init__(self, d_model, n_streams):
        super().__init__()
        self.read_logits = nn.Parameter(torch.zeros(n_streams))
        self.write_features = nn.Linear(d_model, n_streams, bias=False)
        # Different features let the streams specialize when these zero scales
        # first update, even though every stream starts with the same embedding.
        self.write_scale = nn.Parameter(torch.zeros(n_streams))

    def read(self, streams):
        weights = self.read_logits.float().softmax(-1)
        return (streams.float() * weights[:, None]).sum(-2).to(streams.dtype)

    def write(self, streams, x, y):
        gates = 1 + (self.write_features(x).float() * self.write_scale.float()).tanh()
        return streams + gates.to(streams.dtype).unsqueeze(-1) * y.unsqueeze(-2)


class Block(nn.Module):
    def __init__(self, cfg, index):
        super().__init__()
        self.mixer_norm = RMSNorm(cfg.d_model)
        self.mixer = (CausalSelfAttention if index % 4 == 3 else GatedDeltaNet)(cfg)
        self.mlp_norm = RMSNorm(cfg.d_model)
        self.gate_up = nn.Linear(cfg.d_model, 2 * cfg.intermediate_size, bias=False)
        self.down = nn.Linear(cfg.intermediate_size, cfg.d_model, bias=False)
        if cfg.n_streams > 1:
            self.mixer_residual = GatedResidual(cfg.d_model, cfg.n_streams)
            self.mlp_residual = GatedResidual(cfg.d_model, cfg.n_streams)
        else:
            self.mixer_residual = self.mlp_residual = None

    def mlp(self, x):
        gate, up = self.gate_up(self.mlp_norm(x)).chunk(2, dim=-1)
        return self.down(F.silu(gate) * up)

    def forward(self, x, mask):
        if self.mixer_residual is None:
            x = x + self.mixer(self.mixer_norm(x), mask)
            return x + self.mlp(x)
        read = self.mixer_residual.read(x)
        x = self.mixer_residual.write(x, read, self.mixer(self.mixer_norm(read), mask))
        read = self.mlp_residual.read(x)
        return self.mlp_residual.write(x, read, self.mlp(read))


class Qwen4HybridLM(nn.Module):
    def __init__(self, cfg=Qwen4HybridConfig(), *, n_streams=None):
        super().__init__()
        if n_streams is not None:
            cfg = replace(cfg, n_streams=n_streams)
        self.cfg = cfg
        self.embed = nn.Embedding(cfg.vocab_size, cfg.d_model)
        nn.init.normal_(self.embed.weight, std=0.02)
        self.blocks = nn.ModuleList(Block(cfg, i) for i in range(cfg.n_layers))
        self.final_norm = RMSNorm(cfg.d_model)
        self.lm_head = nn.Linear(cfg.d_model, cfg.vocab_size, bias=False)
        self.lm_head.weight = self.embed.weight

    def forward(self, input_ids, attention_mask=None):
        if input_ids.size(1) > self.cfg.max_seq_len:
            raise ValueError("Input exceeds max_seq_len")
        mask = None if attention_mask is None else attention_mask.bool()
        x = self.embed(input_ids)
        if self.cfg.n_streams > 1:
            x = x.unsqueeze(-2).expand(-1, -1, self.cfg.n_streams, -1).clone()
        for block in self.blocks:
            x = block(x, mask)
        if self.cfg.n_streams > 1:
            x = x.mean(dim=-2)
        return self.lm_head(self.final_norm(x))


@dataclass(frozen=True)
class ModelBConfig(Qwen4HybridConfig):
    n_streams: int = 1


class Qwen35HybridLM(Qwen4HybridLM):
    def __init__(self, cfg=ModelBConfig()):
        super().__init__(cfg, n_streams=1)
