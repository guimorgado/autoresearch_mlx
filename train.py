"""
Autoresearch pretraining script. Single-GPU (Apple Silicon), single-file.
Adapted for MLX from the PyTorch/CUDA original.
Usage: uv run train.py
"""

import gc
import json
import math
import os
import time
from dataclasses import dataclass, asdict

import mlx.core as mx
import mlx.nn as nn
from mlx.utils import tree_flatten, tree_map

from prepare import MAX_SEQ_LEN, TIME_BUDGET as _TIME_BUDGET, Tokenizer, make_dataloader, evaluate_bpb

# Override time budget here (prepare.py default is 300s = 5 min)
TIME_BUDGET = 1800  # 30 minutes — more training = more coherent text

# ---------------------------------------------------------------------------
# GPT Model
# ---------------------------------------------------------------------------

@dataclass
class GPTConfig:
    sequence_len: int = 2048
    vocab_size: int = 32768
    n_layer: int = 12
    n_head: int = 6
    n_kv_head: int = 6
    n_embd: int = 768
    window_pattern: str = "SSSL"


def norm(x):
    """RMS norm without learnable parameters (compute in float32 for stability)."""
    dtype = x.dtype
    x = x.astype(mx.float32)
    rms = mx.rsqrt(mx.mean(x * x, axis=-1, keepdims=True) + 1e-6)
    return (x * rms).astype(dtype)


def has_ve(layer_idx, n_layer):
    """Returns True if layer should have Value Embedding (alternating, last always included)."""
    return layer_idx % 2 == (n_layer - 1) % 2


def precompute_rotary(seq_len, head_dim, base=10000):
    channel_range = mx.arange(0, head_dim, 2).astype(mx.float32)
    inv_freq = 1.0 / (base ** (channel_range / head_dim))
    t = mx.arange(seq_len).astype(mx.float32)
    freqs = t[:, None] * inv_freq[None, :]
    cos = mx.cos(freqs).astype(mx.bfloat16)
    sin = mx.sin(freqs).astype(mx.bfloat16)
    cos = cos[None, :, None, :]  # (1, T, 1, head_dim//2)
    sin = sin[None, :, None, :]
    return cos, sin


def apply_rotary_emb(x, cos, sin):
    assert x.ndim == 4
    d = x.shape[3] // 2
    x1, x2 = x[..., :d], x[..., d:]
    y1 = x1 * cos + x2 * sin
    y2 = x1 * (-sin) + x2 * cos
    return mx.concatenate([y1, y2], axis=3)


# Attention mask cache (precomputed per (T, window_size) pair)
_mask_cache = {}

def get_attention_mask(T, window_size):
    """Create additive causal mask with optional sliding window."""
    key = (T, window_size)
    if key not in _mask_cache:
        rows = mx.arange(T)[:, None]
        cols = mx.arange(T)[None, :]
        causal = cols <= rows
        if window_size < T:
            window = (rows - cols) < window_size
            valid = causal & window
        else:
            valid = causal
        _mask_cache[key] = mx.where(valid, mx.array(0.0), mx.array(-1e9))
    return _mask_cache[key]


class CausalSelfAttention(nn.Module):
    def __init__(self, config, layer_idx):
        super().__init__()
        self.n_head = config.n_head
        self.n_kv_head = config.n_kv_head
        self.n_embd = config.n_embd
        self.head_dim = self.n_embd // self.n_head
        assert self.n_embd % self.n_head == 0
        assert self.n_kv_head <= self.n_head and self.n_head % self.n_kv_head == 0
        self.c_q = nn.Linear(self.n_embd, self.n_head * self.head_dim, bias=False)
        self.c_k = nn.Linear(self.n_embd, self.n_kv_head * self.head_dim, bias=False)
        self.c_v = nn.Linear(self.n_embd, self.n_kv_head * self.head_dim, bias=False)
        self.c_proj = nn.Linear(self.n_embd, self.n_embd, bias=False)
        self.ve_gate_channels = 32
        self._has_ve_gate = has_ve(layer_idx, config.n_layer)
        if self._has_ve_gate:
            self.ve_gate = nn.Linear(self.ve_gate_channels, self.n_kv_head, bias=False)

    def __call__(self, x, ve, cos_sin, window_size):
        B, T, C = x.shape
        q = self.c_q(x).reshape(B, T, self.n_head, self.head_dim)
        k = self.c_k(x).reshape(B, T, self.n_kv_head, self.head_dim)
        v = self.c_v(x).reshape(B, T, self.n_kv_head, self.head_dim)

        # Value residual (ResFormer): mix in value embedding with input-dependent gate per head
        if ve is not None:
            ve = ve.reshape(B, T, self.n_kv_head, self.head_dim)
            gate = 2 * mx.sigmoid(self.ve_gate(x[..., :self.ve_gate_channels]))
            v = v + mx.expand_dims(gate, -1) * ve

        cos, sin = cos_sin
        q = apply_rotary_emb(q, cos, sin)
        k = apply_rotary_emb(k, cos, sin)
        q, k = norm(q), norm(k)

        # Transpose for SDPA: (B, T, H, D) -> (B, H, T, D)
        q = q.transpose(0, 2, 1, 3)
        k = k.transpose(0, 2, 1, 3)
        v = v.transpose(0, 2, 1, 3)

        ws = window_size[0]
        mask = get_attention_mask(T, ws)
        scale = self.head_dim ** -0.5

        y = mx.fast.scaled_dot_product_attention(q, k, v, scale=scale, mask=mask)

        # Back to (B, T, H, D) then merge heads
        y = y.transpose(0, 2, 1, 3)
        y = y.reshape(B, T, -1)
        y = self.c_proj(y)
        return y


class MLP(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.c_fc = nn.Linear(config.n_embd, 4 * config.n_embd, bias=False)
        self.c_proj = nn.Linear(4 * config.n_embd, config.n_embd, bias=False)

    def __call__(self, x):
        x = self.c_fc(x)
        x = mx.maximum(x, 0) ** 2  # relu squared
        x = self.c_proj(x)
        return x


class Block(nn.Module):
    def __init__(self, config, layer_idx):
        super().__init__()
        self.attn = CausalSelfAttention(config, layer_idx)
        self.mlp = MLP(config)

    def __call__(self, x, ve, cos_sin, window_size):
        # Gradient checkpointing: recompute activations during backward instead of storing them
        def _attn_fn(x, ve, cos_sin, window_size):
            return self.attn(norm(x), ve, cos_sin, window_size)
        def _mlp_fn(x):
            return self.mlp(norm(x))
        x = x + mx.checkpoint(_attn_fn)(x, ve, cos_sin, window_size)
        x = x + mx.checkpoint(_mlp_fn)(x)
        return x


class GPT(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.config = config
        self.window_sizes = self._compute_window_sizes(config)

        self.wte = nn.Embedding(config.vocab_size, config.n_embd)
        self.h = [Block(config, i) for i in range(config.n_layer)]
        self.lm_head = nn.Linear(config.n_embd, config.vocab_size, bias=False)

        self.resid_lambdas = mx.ones(config.n_layer)
        self.x0_lambdas = mx.zeros(config.n_layer)

        # Value embeddings
        head_dim = config.n_embd // config.n_head
        kv_dim = config.n_kv_head * head_dim
        self.value_embeds = {
            str(i): nn.Embedding(config.vocab_size, kv_dim)
            for i in range(config.n_layer) if has_ve(i, config.n_layer)
        }

        # Rotary embeddings (will be frozen after init_weights)
        cos, sin = precompute_rotary(config.sequence_len * 10, head_dim)
        self.rotary_cos = cos
        self.rotary_sin = sin

    def init_weights(self):
        config = self.config
        n_embd = config.n_embd
        s = 3**0.5 * n_embd**-0.5

        # Embedding and unembedding
        self.wte.weight = mx.random.normal(self.wte.weight.shape).astype(mx.bfloat16)
        self.lm_head.weight = (mx.random.normal(self.lm_head.weight.shape) * 0.001).astype(mx.bfloat16)

        # Transformer blocks
        for block in self.h:
            block.attn.c_q.weight = mx.random.uniform(-s, s, block.attn.c_q.weight.shape).astype(mx.bfloat16)
            block.attn.c_k.weight = mx.random.uniform(-s, s, block.attn.c_k.weight.shape).astype(mx.bfloat16)
            block.attn.c_v.weight = mx.random.uniform(-s, s, block.attn.c_v.weight.shape).astype(mx.bfloat16)
            block.attn.c_proj.weight = mx.zeros(block.attn.c_proj.weight.shape, dtype=mx.bfloat16)
            block.mlp.c_fc.weight = mx.random.uniform(-s, s, block.mlp.c_fc.weight.shape).astype(mx.bfloat16)
            block.mlp.c_proj.weight = mx.zeros(block.mlp.c_proj.weight.shape, dtype=mx.bfloat16)

        # Per-layer scalars (float32 for stability)
        self.resid_lambdas = mx.ones(config.n_layer)
        self.x0_lambdas = mx.full((config.n_layer,), 0.1)

        # Value embeddings
        for key in self.value_embeds:
            ve = self.value_embeds[key]
            ve.weight = mx.random.uniform(-s, s, ve.weight.shape).astype(mx.bfloat16)

        # Gate weights init to zero (sigmoid(0)=0.5, scaled by 2 -> 1.0 = neutral)
        for block in self.h:
            if block.attn._has_ve_gate:
                block.attn.ve_gate.weight = mx.zeros(block.attn.ve_gate.weight.shape, dtype=mx.bfloat16)

        # Freeze rotary embeddings (non-trainable)
        self.freeze(keys=["rotary_cos", "rotary_sin"])

    def _compute_window_sizes(self, config):
        pattern = config.window_pattern.upper()
        assert all(c in "SL" for c in pattern)
        long_window = config.sequence_len
        short_window = long_window // 2
        char_to_window = {"L": (long_window, 0), "S": (short_window, 0)}
        window_sizes = []
        for layer_idx in range(config.n_layer):
            char = pattern[layer_idx % len(pattern)]
            window_sizes.append(char_to_window[char])
        window_sizes[-1] = (long_window, 0)
        return window_sizes

    def estimate_flops(self):
        """Estimated FLOPs per token (forward + backward)."""
        # Count params excluding rotary embeddings
        nparams = self.wte.weight.size + self.lm_head.weight.size + self.resid_lambdas.size + self.x0_lambdas.size
        for key in self.value_embeds:
            nparams += self.value_embeds[key].weight.size
        for block in self.h:
            for _, p in tree_flatten(block.parameters()):
                nparams += p.size
        value_embeds_numel = sum(self.value_embeds[k].weight.size for k in self.value_embeds)
        nparams_exclude = (self.wte.weight.size + value_embeds_numel +
                           self.resid_lambdas.size + self.x0_lambdas.size)
        h = self.config.n_head
        q = self.config.n_embd // self.config.n_head
        t = self.config.sequence_len
        attn_flops = 0
        for window_size in self.window_sizes:
            window = window_size[0]
            effective_seq = t if window < 0 else min(window, t)
            attn_flops += 12 * h * q * effective_seq
        return 6 * (nparams - nparams_exclude) + attn_flops

    def num_scaling_params(self):
        wte = self.wte.weight.size
        value_embeds = sum(self.value_embeds[k].weight.size for k in self.value_embeds)
        lm_head = self.lm_head.weight.size
        transformer_matrices = 0
        for block in self.h:
            for _, p in tree_flatten(block.parameters()):
                transformer_matrices += p.size
        scalars = self.resid_lambdas.size + self.x0_lambdas.size
        total = wte + value_embeds + lm_head + transformer_matrices + scalars
        return {
            'wte': wte, 'value_embeds': value_embeds, 'lm_head': lm_head,
            'transformer_matrices': transformer_matrices, 'scalars': scalars, 'total': total,
        }

    def __call__(self, idx, targets=None, reduction='mean'):
        B, T = idx.shape
        cos_sin = (self.rotary_cos[:, :T], self.rotary_sin[:, :T])

        x = self.wte(idx)
        x = norm(x)
        x0 = x
        for i, block in enumerate(self.h):
            x = self.resid_lambdas[i] * x + self.x0_lambdas[i] * x0
            ve = self.value_embeds[str(i)](idx) if str(i) in self.value_embeds else None
            x = block(x, ve, cos_sin, self.window_sizes[i])
        x = norm(x)

        softcap = 15
        logits = self.lm_head(x)
        logits = logits.astype(mx.float32)
        logits = softcap * mx.tanh(logits / softcap)

        if targets is not None:
            logits_flat = logits.reshape(-1, logits.shape[-1])
            targets_flat = targets.reshape(-1)
            loss = nn.losses.cross_entropy(logits_flat, targets_flat, reduction=reduction)
            return loss
        return logits


# ---------------------------------------------------------------------------
# Optimizer (MuonAdamW for MLX, single GPU only)
# ---------------------------------------------------------------------------

polar_express_coeffs = [
    (8.156554524902461, -22.48329292557795, 15.878769915207462),
    (4.042929935166739, -2.808917465908714, 0.5000178451051316),
    (3.8916678022926607, -2.772484153217685, 0.5060648178503393),
    (3.285753657755655, -2.3681294933425376, 0.46449024233003106),
    (2.3465413258596377, -1.7097828382687081, 0.42323551169305323),
]


def adamw_update(param, grad, state, lr, betas, eps, wd):
    """Single parameter AdamW update."""
    step = state.get('step', 0) + 1
    exp_avg = state.get('exp_avg', mx.zeros_like(param))
    exp_avg_sq = state.get('exp_avg_sq', mx.zeros_like(param))

    beta1, beta2 = betas

    # Weight decay
    param = param * (1 - lr * wd)

    # Update moments
    exp_avg = beta1 * exp_avg + (1 - beta1) * grad
    exp_avg_sq = beta2 * exp_avg_sq + (1 - beta2) * (grad ** 2)

    # Bias correction + step
    bias1 = 1 - beta1 ** step
    bias2 = 1 - beta2 ** step
    denom = mx.sqrt(exp_avg_sq / bias2) + eps
    step_size = lr / bias1
    param = param - step_size * exp_avg / denom

    return param, {'step': step, 'exp_avg': exp_avg, 'exp_avg_sq': exp_avg_sq}


def muon_update(stacked_grads, stacked_params, state, momentum_val, lr, wd, beta2, ns_steps):
    """Muon optimizer update for stacked same-shape parameters."""
    shape = stacked_grads.shape
    momentum_buffer = state.get('momentum_buffer', mx.zeros_like(stacked_grads))

    second_mom_shape = list(shape)
    if shape[-2] >= shape[-1]:
        second_mom_shape[-1] = 1
    else:
        second_mom_shape[-2] = 1
    second_momentum_buffer = state.get(
        'second_momentum_buffer',
        mx.zeros(second_mom_shape, dtype=stacked_grads.dtype),
    )

    # Nesterov momentum
    momentum_buffer = momentum_val * momentum_buffer + (1 - momentum_val) * stacked_grads
    g = (1 - momentum_val) * stacked_grads + momentum_val * momentum_buffer

    # Polar express orthogonalization
    X = g.astype(mx.bfloat16)
    X_norm = mx.sqrt((X.astype(mx.float32) ** 2).sum(axis=(-2, -1), keepdims=True))
    X = X / (X_norm * 1.02 + 1e-6).astype(mx.bfloat16)

    if shape[-2] > shape[-1]:
        for a, b, c in polar_express_coeffs[:ns_steps]:
            Xt = mx.swapaxes(X, -2, -1)
            A = Xt @ X
            B = b * A + c * (A @ A)
            X = a * X + X @ B
    else:
        for a, b, c in polar_express_coeffs[:ns_steps]:
            Xt = mx.swapaxes(X, -2, -1)
            A = X @ Xt
            B = b * A + c * (A @ A)
            X = a * X + B @ X

    g = X

    # NorMuon variance reduction
    red_dim = -1 if shape[-2] >= shape[-1] else -2
    v_mean = (g.astype(mx.float32) ** 2).mean(axis=red_dim, keepdims=True)
    red_dim_size = g.shape[red_dim]
    v_norm_sq = v_mean.sum(axis=(-2, -1), keepdims=True) * red_dim_size
    v_norm = mx.sqrt(v_norm_sq)

    second_momentum_buffer = (
        beta2 * second_momentum_buffer +
        (1 - beta2) * v_mean.astype(second_momentum_buffer.dtype)
    )

    step_size = mx.rsqrt(mx.maximum(second_momentum_buffer, 1e-10))
    scaled_sq_sum = (v_mean * red_dim_size) * (step_size.astype(mx.float32) ** 2)
    v_norm_new = mx.sqrt(mx.maximum(scaled_sq_sum.sum(axis=(-2, -1), keepdims=True), 1e-10))
    final_scale = step_size * (v_norm / v_norm_new).astype(step_size.dtype)
    g = g * final_scale.astype(g.dtype)

    # Cautious weight decay + parameter update
    mask = (g * stacked_params >= 0).astype(stacked_params.dtype)
    stacked_params = stacked_params - lr * g.astype(stacked_params.dtype) - lr * wd * stacked_params * mask

    new_state = {
        'momentum_buffer': momentum_buffer,
        'second_momentum_buffer': second_momentum_buffer,
    }
    return stacked_params, new_state


def _apply_flat_updates(model, flat_updates):
    """Apply flat (dotted-path -> array) updates to model, respecting lists vs dicts."""
    for path, value in flat_updates.items():
        keys = path.split(".")
        target = model
        for key in keys[:-1]:
            if isinstance(target, nn.Module):
                target = getattr(target, key)
            elif isinstance(target, list):
                target = target[int(key)]
            elif isinstance(target, dict):
                target = target[key]
        final_key = keys[-1]
        if isinstance(target, nn.Module):
            setattr(target, final_key, value)
        elif isinstance(target, dict):
            target[final_key] = value
        elif isinstance(target, list):
            target[int(final_key)] = value


class MuonAdamW:
    """Combined optimizer: Muon for 2D matrix params, AdamW for others."""

    def __init__(self, model, unembedding_lr, embedding_lr, matrix_lr,
                 weight_decay, adam_betas, scalar_lr):
        model_dim = model.config.n_embd
        dmodel_lr_scale = (model_dim / 768) ** -0.5
        print(f"Scaling AdamW LRs by 1/sqrt({model_dim}/768) = {dmodel_lr_scale:.6f}")

        self.param_configs = {}   # path -> {kind, lr, ...}
        self.muon_shape_groups = {}  # shape_tuple -> [paths]
        self.state = {}
        self._initial_lrs = {}

        flat_params = tree_flatten(model.trainable_parameters())

        for path, param in flat_params:
            if path == 'lm_head.weight':
                self.param_configs[path] = {
                    'kind': 'adamw', 'lr': unembedding_lr * dmodel_lr_scale,
                    'betas': adam_betas, 'eps': 1e-10, 'wd': 0.0,
                }
            elif path == 'wte.weight':
                self.param_configs[path] = {
                    'kind': 'adamw', 'lr': embedding_lr * dmodel_lr_scale,
                    'betas': adam_betas, 'eps': 1e-10, 'wd': 0.0,
                }
            elif path.startswith('value_embeds.') and path.endswith('.weight'):
                self.param_configs[path] = {
                    'kind': 'adamw', 'lr': embedding_lr * dmodel_lr_scale,
                    'betas': adam_betas, 'eps': 1e-10, 'wd': 0.0,
                }
            elif path == 'resid_lambdas':
                self.param_configs[path] = {
                    'kind': 'adamw', 'lr': scalar_lr * 0.01,
                    'betas': adam_betas, 'eps': 1e-10, 'wd': 0.0,
                }
            elif path == 'x0_lambdas':
                self.param_configs[path] = {
                    'kind': 'adamw', 'lr': scalar_lr,
                    'betas': (0.96, 0.95), 'eps': 1e-10, 'wd': 0.0,
                }
            elif path.startswith('h.'):
                shape = tuple(param.shape)
                shape_lr_scale = max(1.0, shape[-2] / shape[-1]) ** 0.5
                self.param_configs[path] = {
                    'kind': 'muon', 'lr': matrix_lr * shape_lr_scale,
                    'momentum': 0.95, 'ns_steps': 5, 'beta2': 0.95,
                    'wd': weight_decay,
                }
                if shape not in self.muon_shape_groups:
                    self.muon_shape_groups[shape] = []
                self.muon_shape_groups[shape].append(path)
            else:
                raise ValueError(f"Unknown parameter path: {path}")

            self._initial_lrs[path] = self.param_configs[path]['lr']

    def update_lr(self, lr_multiplier, muon_momentum=None, muon_wd=None):
        for path, cfg in self.param_configs.items():
            cfg['lr'] = self._initial_lrs[path] * lr_multiplier
            if cfg['kind'] == 'muon':
                if muon_momentum is not None:
                    cfg['momentum'] = muon_momentum
                if muon_wd is not None:
                    cfg['wd'] = muon_wd

    def step(self, model, grads):
        flat_grads = dict(tree_flatten(grads))
        flat_params = dict(tree_flatten(model.trainable_parameters()))
        new_params = {}

        # AdamW updates
        for path, cfg in self.param_configs.items():
            if cfg['kind'] != 'adamw':
                continue
            grad = flat_grads.get(path)
            if grad is None:
                continue
            new_param, new_state = adamw_update(
                flat_params[path], grad, self.state.get(path, {}),
                cfg['lr'], cfg['betas'], cfg['eps'], cfg['wd'],
            )
            new_params[path] = new_param
            self.state[path] = new_state

        # Muon updates (grouped by shape for efficiency)
        for shape, paths in self.muon_shape_groups.items():
            cfg = self.param_configs[paths[0]]
            stacked_grads = mx.stack([flat_grads[p] for p in paths])
            stacked_params = mx.stack([flat_params[p] for p in paths])

            state_key = f"muon_{shape}"
            new_stacked, new_state = muon_update(
                stacked_grads, stacked_params,
                self.state.get(state_key, {}),
                cfg['momentum'], cfg['lr'], cfg['wd'],
                cfg['beta2'], cfg['ns_steps'],
            )
            self.state[state_key] = new_state

            for i, path in enumerate(paths):
                new_params[path] = new_stacked[i]

        # Apply updates directly, respecting model structure (lists vs string-keyed dicts)
        _apply_flat_updates(model, new_params)

    def get_state_arrays(self):
        """Collect all optimizer state mx.arrays for mx.eval."""
        arrays = []
        for v in self.state.values():
            if isinstance(v, dict):
                for val in v.values():
                    if isinstance(val, mx.array):
                        arrays.append(val)
            elif isinstance(v, mx.array):
                arrays.append(v)
        return arrays


# ---------------------------------------------------------------------------
# Hyperparameters (edit these directly, no CLI flags needed)
# ---------------------------------------------------------------------------

# Model architecture
ASPECT_RATIO = 64       # model_dim = depth * ASPECT_RATIO
HEAD_DIM = 128          # target head dimension for attention
WINDOW_PATTERN = "SSSL" # sliding window pattern: L=full, S=half context

# Optimization
TOTAL_BATCH_SIZE = 2**19 # ~524K tokens per optimizer step
EMBEDDING_LR = 0.6      # learning rate for token embeddings (Adam)
UNEMBEDDING_LR = 0.004  # learning rate for lm_head (Adam)
MATRIX_LR = 0.04        # learning rate for matrix parameters (Muon)
SCALAR_LR = 0.5         # learning rate for per-layer scalars (Adam)
WEIGHT_DECAY = 0.2      # cautious weight decay for Muon
ADAM_BETAS = (0.8, 0.95) # Adam beta1, beta2
WARMUP_RATIO = 0.0      # fraction of time budget for LR warmup
WARMDOWN_RATIO = 0.5    # fraction of time budget for LR warmdown
FINAL_LR_FRAC = 0.0     # final LR as fraction of initial

# Model size
DEPTH = 8               # number of transformer layers
DEVICE_BATCH_SIZE = 8    # per-device batch size (reduce if OOM)

# Apple Silicon peak FLOPS (FP16/BF16) - adjust for your chip:
# M1 Max ~10.4T, M2 Max ~13.6T, M3 Max ~14.2T, M4 Max ~18T, M2 Ultra ~27T
APPLE_SILICON_PEAK_FLOPS = 14e12

# ---------------------------------------------------------------------------
# Setup: tokenizer, model, optimizer, dataloader
# ---------------------------------------------------------------------------

if __name__ == "__main__":

    t_start = time.time()
    mx.random.seed(42)

    tokenizer = Tokenizer.from_directory()
    vocab_size = tokenizer.get_vocab_size()
    print(f"Vocab size: {vocab_size:,}")

    def build_model_config(depth):
        base_dim = depth * ASPECT_RATIO
        model_dim = ((base_dim + HEAD_DIM - 1) // HEAD_DIM) * HEAD_DIM
        num_heads = model_dim // HEAD_DIM
        return GPTConfig(
            sequence_len=MAX_SEQ_LEN, vocab_size=vocab_size,
            n_layer=depth, n_head=num_heads, n_kv_head=num_heads, n_embd=model_dim,
            window_pattern=WINDOW_PATTERN,
        )

    config = build_model_config(DEPTH)
    print(f"Model config: {asdict(config)}")

    model = GPT(config)
    model.init_weights()
    mx.eval(model.parameters())

    param_counts = model.num_scaling_params()
    print("Parameter counts:")
    for key, value in param_counts.items():
        print(f"  {key:24s}: {value:,}")
    num_params = param_counts['total']
    num_flops_per_token = model.estimate_flops()
    print(f"Estimated FLOPs per token: {num_flops_per_token:e}")

    tokens_per_fwdbwd = DEVICE_BATCH_SIZE * MAX_SEQ_LEN
    assert TOTAL_BATCH_SIZE % tokens_per_fwdbwd == 0
    grad_accum_steps = TOTAL_BATCH_SIZE // tokens_per_fwdbwd

    optimizer = MuonAdamW(
        model,
        unembedding_lr=UNEMBEDDING_LR,
        embedding_lr=EMBEDDING_LR,
        scalar_lr=SCALAR_LR,
        adam_betas=ADAM_BETAS,
        matrix_lr=MATRIX_LR,
        weight_decay=WEIGHT_DECAY,
    )

    train_loader = make_dataloader(tokenizer, DEVICE_BATCH_SIZE, MAX_SEQ_LEN, "train")
    x, y, epoch = next(train_loader)  # prefetch first batch

    print(f"Time budget: {TIME_BUDGET}s")
    print(f"Gradient accumulation steps: {grad_accum_steps}")

    # Schedules (all based on progress = training_time / TIME_BUDGET)

    def get_lr_multiplier(progress):
        if progress < WARMUP_RATIO:
            return progress / WARMUP_RATIO if WARMUP_RATIO > 0 else 1.0
        elif progress < 1.0 - WARMDOWN_RATIO:
            return 1.0
        else:
            cooldown = (1.0 - progress) / WARMDOWN_RATIO
            return cooldown * 1.0 + (1 - cooldown) * FINAL_LR_FRAC

    def get_muon_momentum(step):
        frac = min(step / 300, 1)
        return (1 - frac) * 0.85 + frac * 0.95

    def get_weight_decay(progress):
        return WEIGHT_DECAY * (1 - progress)

    # Loss and gradient function
    def loss_fn(model, x, y):
        return model(x, y)

    loss_grad_fn = nn.value_and_grad(model, loss_fn)

    # -----------------------------------------------------------------------
    # Training loop
    # -----------------------------------------------------------------------

    t_start_training = time.time()
    smooth_train_loss = 0
    total_training_time = 0
    step = 0

    while True:
        t0 = time.time()

        # Gradient accumulation over micro-steps
        accum_grads = None
        for micro_step in range(grad_accum_steps):
            loss, grads = loss_grad_fn(model, x, y)
            # Eval each micro-step to prevent computation graph from growing unbounded
            mx.eval(loss, grads)
            if accum_grads is None:
                accum_grads = grads
            else:
                accum_grads = tree_map(lambda a, b: a + b, accum_grads, grads)
            train_loss = loss
            x, y, epoch = next(train_loader)

        # Average gradients
        accum_grads = tree_map(lambda g: g / grad_accum_steps, accum_grads)

        # Progress and schedules
        progress = min(total_training_time / TIME_BUDGET, 1.0)
        lrm = get_lr_multiplier(progress)
        muon_momentum = get_muon_momentum(step)
        muon_weight_decay = get_weight_decay(progress)

        optimizer.update_lr(lrm, muon_momentum, muon_weight_decay)
        optimizer.step(model, accum_grads)

        # Force evaluation (acts as synchronization point)
        mx.eval(train_loss, model.parameters(), *optimizer.get_state_arrays())

        train_loss_f = train_loss.item()

        # Fast fail: abort if loss is exploding or NaN
        if math.isnan(train_loss_f) or train_loss_f > 100:
            print("FAIL")
            exit(1)

        t1 = time.time()
        dt = t1 - t0

        if step > 10:
            total_training_time += dt

        # Logging
        ema_beta = 0.9
        smooth_train_loss = ema_beta * smooth_train_loss + (1 - ema_beta) * train_loss_f
        debiased_smooth_loss = smooth_train_loss / (1 - ema_beta**(step + 1))
        pct_done = 100 * progress
        tok_per_sec = int(TOTAL_BATCH_SIZE / dt)
        mfu = 100 * num_flops_per_token * TOTAL_BATCH_SIZE / dt / APPLE_SILICON_PEAK_FLOPS
        remaining = max(0, TIME_BUDGET - total_training_time)

        print(f"\rstep {step:05d} ({pct_done:.1f}%) | loss: {debiased_smooth_loss:.6f} | lrm: {lrm:.2f} | dt: {dt*1000:.0f}ms | tok/sec: {tok_per_sec:,} | mfu: {mfu:.1f}% | epoch: {epoch} | remaining: {remaining:.0f}s    ", end="", flush=True)

        # GC management
        if step == 0:
            gc.collect()
            gc.freeze()
            gc.disable()
        elif (step + 1) % 5000 == 0:
            gc.collect()

        step += 1

        # Time's up -- but only stop after warmup steps so we don't count compilation
        if step > 10 and total_training_time >= TIME_BUDGET:
            break

    print()  # newline after \r training log

    total_tokens = step * TOTAL_BATCH_SIZE

    # Final eval
    val_bpb = evaluate_bpb(model, tokenizer, DEVICE_BATCH_SIZE)

    # Final summary
    t_end = time.time()
    startup_time = t_start_training - t_start
    steady_state_mfu = 100 * num_flops_per_token * TOTAL_BATCH_SIZE * (step - 10) / total_training_time / APPLE_SILICON_PEAK_FLOPS if total_training_time > 0 else 0

    print("---")
    print(f"val_bpb:          {val_bpb:.6f}")
    print(f"training_seconds: {total_training_time:.1f}")
    print(f"total_seconds:    {t_end - t_start:.1f}")
    print(f"mfu_percent:      {steady_state_mfu:.2f}")
    print(f"total_tokens_M:   {total_tokens / 1e6:.1f}")
    print(f"num_steps:        {step}")
    print(f"num_params_M:     {num_params / 1e6:.1f}")
    print(f"depth:            {DEPTH}")

    # Save model weights and config for generation
    save_dir = os.path.join(os.path.expanduser("~"), ".cache", "autoresearch", "model")
    os.makedirs(save_dir, exist_ok=True)
    model.save_weights(os.path.join(save_dir, "model.safetensors"))
    with open(os.path.join(save_dir, "config.json"), "w") as f:
        json.dump(asdict(config), f)
    print(f"Model saved to {save_dir}")
