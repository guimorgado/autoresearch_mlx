"""
Interactive text generation with a trained autoresearch model.
Usage: uv run generate.py
"""

import os
import json

import mlx.core as mx

from train import GPT, GPTConfig
from prepare import Tokenizer

# ---------------------------------------------------------------------------
# Load model
# ---------------------------------------------------------------------------

save_dir = os.path.join(os.path.expanduser("~"), ".cache", "autoresearch", "model")
config_path = os.path.join(save_dir, "config.json")
weights_path = os.path.join(save_dir, "model.safetensors")

if not os.path.exists(weights_path):
    print("No trained model found. Run 'uv run train.py' first.")
    exit(1)

with open(config_path) as f:
    config = GPTConfig(**json.load(f))

model = GPT(config)
# Custom weight loading (MLX's load_weights mishandles string-keyed dicts like value_embeds)
from train import _apply_flat_updates
weights = dict(mx.load(weights_path))
_apply_flat_updates(model, weights)
mx.eval(model.parameters())
from mlx.utils import tree_flatten
print(f"Model loaded ({sum(p.size for _, p in tree_flatten(model.parameters())) / 1e6:.1f}M params)")

tokenizer = Tokenizer.from_directory()

# ---------------------------------------------------------------------------
# Generation
# ---------------------------------------------------------------------------

def generate(prompt, max_tokens=200, temperature=0.8):
    """Generate text autoregressively from a prompt."""
    tokens = tokenizer.encode(prompt)
    if not tokens:
        tokens = [tokenizer.get_bos_token_id()]

    for _ in range(max_tokens):
        # Truncate to max sequence length
        input_tokens = tokens[-config.sequence_len:]
        x = mx.array([input_tokens])

        # Forward pass - get logits for last position
        logits = model(x)  # (1, T, vocab_size)
        logits = logits[:, -1, :]  # (1, vocab_size) - last position only

        # Temperature sampling
        if temperature <= 0:
            next_token = mx.argmax(logits, axis=-1).item()
        else:
            logits = logits / temperature
            probs = mx.softmax(logits, axis=-1)
            next_token = mx.random.categorical(probs).item()

        tokens.append(next_token)

        # Decode and print the new token incrementally
        new_text = tokenizer.decode([next_token])
        print(new_text, end="", flush=True)

    print()  # final newline
    return tokenizer.decode(tokens)


# ---------------------------------------------------------------------------
# Interactive loop
# ---------------------------------------------------------------------------

print()
print("=== Autoresearch Text Generator ===")
print("Type a prompt and press Enter. The model will continue the text.")
print("Commands: 'quit' to exit, 'temp X' to set temperature (default 0.8)")
print()

temperature = 0.8

while True:
    try:
        prompt = input(">>> ")
    except (EOFError, KeyboardInterrupt):
        print("\nBye!")
        break

    if not prompt.strip():
        continue
    if prompt.strip().lower() == "quit":
        break
    if prompt.strip().lower().startswith("temp "):
        try:
            temperature = float(prompt.strip().split()[1])
            print(f"Temperature set to {temperature}")
        except (ValueError, IndexError):
            print("Usage: temp 0.8")
        continue

    print(f"\n{prompt}", end="")
    generate(prompt, max_tokens=200, temperature=temperature)
    print()
