# Transformers

A decoder-only transformer, built from the bottom up. The attention module is written first and tested against PyTorch's own, and the GPT then imports it instead of using PyTorch's.

## Map

```mermaid
flowchart TD
  attn["Causal multi-head attention"] -->|the GPT's attention layer| gpt["Tiny char-level GPT"]
```

Solid arrow: the code is imported. Dashed arrow: the idea carries over, the code doesn't.

## Components

- **[Causal multi-head attention](attention/README.md)**: scaled dot-product attention written out step by step, with GPT-2's layer names so its weights load straight in. At GPT-2 small size it matches PyTorch to 2.4e-7 in float32. Reading the sequence length from the wrong end of the tensor's shape gave a 2×2 mask against 6×6 scores.
  *Checked against:* `F.scaled_dot_product_attention`, outputs and gradients, in float32 and float64.
- **[Tiny char-level GPT](gpt/README.md)**: a 0.8M-parameter GPT that writes fake Shakespeare after 72 seconds of training on an Apple M4. With PyTorch's default initialization it starts at loss 83 instead of ln 65 ≈ 4.17: confidently wrong before it has seen any text.
  *Checked against:* `nn.TransformerEncoderLayer`, block by block, and n-gram baselines (validation loss 1.63 against 2.05 for a trigram model).
