# autoresearch-mlx

Fork of [karpathy/autoresearch](https://github.com/karpathy/autoresearch) adapted to run on **Apple Silicon** using [MLX](https://github.com/ml-explore/mlx) instead of PyTorch + CUDA.

## What changed

The original project requires an NVIDIA GPU (H100). This fork replaces the entire PyTorch stack with Apple's MLX framework so it runs natively on any Mac with Apple Silicon (M1/M2/M3/M4).

### Key changes in `train.py`

| Component | Original (PyTorch) | This fork (MLX) |
|-----------|-------------------|-----------------|
| Framework | `torch.nn` | `mlx.nn` |
| Attention | Flash Attention 3 (CUDA kernel) | `mx.fast.scaled_dot_product_attention` |
| Compilation | `torch.compile` | Not needed (MLX fuses ops automatically) |
| Mixed precision | `torch.amp.autocast` | Native bfloat16 weights |
| Gradient computation | `loss.backward()` | `nn.value_and_grad` |
| Device | `torch.device("cuda")` | Unified memory (automatic) |
| Memory optimization | — | Gradient checkpointing via `mx.checkpoint` |

The MuonAdamW optimizer (Muon for matrix params + AdamW for embeddings/scalars) was fully reimplemented for MLX, preserving the polar express orthogonalization, NorMuon variance reduction, and cautious weight decay.

### New: `generate.py`

Interactive text generation script to chat with the trained model:

```bash
uv run generate.py
```

## Results

Trained on Apple Silicon for 5 minutes (default time budget):

```
val_bpb:          1.915
training_seconds: 306.3
tok/sec:          31,057
mfu:              58.47%
total_tokens_M:   15.7
num_params_M:     50.3
```

## Quick start

**Requirements:** Mac with Apple Silicon, Python 3.10+, [uv](https://docs.astral.sh/uv/).

```bash
# 1. Install uv (if needed)
curl -LsSf https://astral.sh/uv/install.sh | sh

# 2. Install dependencies
uv sync

# 3. Download data and train tokenizer (one-time, ~2 min)
uv run prepare.py

# 4. Train the model
uv run train.py

# 5. Generate text with the trained model
uv run generate.py
```

## Project structure

```
prepare.py      — constants, data prep + runtime utilities (do not modify)
train.py        — model, optimizer, training loop (MLX, adapted from PyTorch original)
generate.py     — interactive text generation with trained model
program.md      — agent instructions
pyproject.toml  — dependencies (mlx, no pytorch)
```

## Tuning for your Mac

In `train.py` you can adjust:

- **`DEVICE_BATCH_SIZE`** (default 8) — increase if you have more RAM, decrease if OOM
- **`TIME_BUDGET`** (default 1800s) — more time = lower val_bpb = more coherent text
- **`DEPTH`** (default 8) — number of transformer layers, main knob for model size
- **`APPLE_SILICON_PEAK_FLOPS`** (default 14e12) — set to your chip's BF16 peak for accurate MFU reporting

## How it works

The model is a GPT-style transformer trained from scratch on text from the internet. Each training step:

1. Reads a batch of tokenized text
2. Predicts the next token at each position (forward pass through 8 transformer layers)
3. Computes the error (cross-entropy loss)
4. Calculates gradients (how much to adjust each of the 50M weights)
5. Updates weights using MuonAdamW optimizer

After training, the model is evaluated on unseen text to produce `val_bpb` (bits per byte) — a vocab-size-independent metric where lower is better.

## Credits

- Original project: [karpathy/autoresearch](https://github.com/karpathy/autoresearch)
- MLX framework: [ml-explore/mlx](https://github.com/ml-explore/mlx)

## License

MIT
