# Model Symbol Table

## Context
- Plan slug: `scgpt-jax-port`
- Generated date: `2026-03-16`

| Symbol | Meaning | Domain/Support | Shape/Type | Defined In Source | Notes |
| --- | --- | --- | --- | --- | --- |
| `G` | Gene vocabulary size | [0, 60697] | int | gene_tokenizer.py | Includes special tokens |
| `B` | Batch size | [1, ∞) | int | config | Training hyperparameter |
| `L` | Sequence length (genes per cell) | [1, 3000] | int | config | Max genes per cell |
| `d` | Model dimension | {128, 256, 512} | int | model.py | Embedding dimension |
| `H` | Number of attention heads | {4, 8, 16} | int | model.py | Must divide d |
| `N` | Number of transformer layers | [1, 12] | int | model.py | Depth of encoder |
| `x` | Gene expression values | [0, ∞) | float32 | input | Raw counts or normalized |
| `x̂` | Binned expression values | [0, 50] | int | preprocess.py | 51 bins (0-50) |
| `g` | Gene IDs | [0, G) | int | input | Vocabulary indices |
| `e_g` | Gene embeddings | ℝ^d | (B, L, d) | model.py:GeneEncoder | Learned embeddings |
| `e_v` | Value embeddings | ℝ^d | (B, L, d) | model.py:ValueEncoder | Expression encoding |
| `e` | Combined embeddings | ℝ^d | (B, L, d) | model.py | e_g + e_v or e_g * e_v |
| `h` | Hidden states | ℝ^d | (B, L, d) | model.py | Transformer output |
| `c` | Cell embedding | ℝ^d | (B, d) | model.py | cls/avg-pool/w-pool |
| `Q, K, V` | Query, Key, Value | ℝ^d | (B, H, L, d/H) | model.py | Attention projections |
| `A` | Attention weights | [0, 1] | (B, H, L, L) | model.py | softmax(QK^T/√d) |
| `M` | Attention mask | {0, 1} | (B, L, L) | model.py | 0=masked, 1=attend |
| `μ` | Predicted expression mean | ℝ | (B, L) | ExprDecoder | Reconstruction target |
| `π` | Zero probability | [0, 1] | (B, L) | ExprDecoder | For zero-inflated model |
| `y` | Cell type labels | [0, C) | int | input | Classification target |
| `b` | Batch labels | [0, n_batch) | int | input | For batch correction |
| `α` | Learning rate | (0, 1) | float | config | Typically 1e-4 |
| `λ` | Loss weight | [0, 1] | float | config | Multi-task weighting |
| `pad_token_id` | Padding token | {0} | int | tokenizer | Reserved token |
| `cls_token_id` | CLS token | {1} | int | tokenizer | Cell representation |
| `mask_token_id` | Mask token | {2} | int | tokenizer | For MLM training |

## Checks
- [x] No undefined symbols.
- [x] No conflicting symbol reuse.
- [x] Support/domain constraints are explicit.
