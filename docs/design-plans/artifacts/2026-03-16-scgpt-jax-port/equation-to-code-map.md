# Equation To Code Map

## Context
- Plan slug: `scgpt-jax-port`
- Generated date: `2026-03-16`

| Equation ID | Equation (LaTeX or text) | Intended Computation | Target Module/Function | Test ID | Status |
| --- | --- | --- | --- | --- | --- |
| EQ-1 | `e = Embed(g) + FC(x̂)` | Gene + value embedding sum | `model.ScGPTModel.encode` | T-EMB-1 | pending |
| EQ-2 | `e = Embed(g) * FC(x̂)` | Gene + value embedding product (scale mode) | `model.ScGPTModel.encode` | T-EMB-2 | pending |
| EQ-3 | `Q = e · W_Q, K = e · W_K, V = e · W_V` | Attention projections | `model.MultiHeadAttention` | T-ATT-1 | pending |
| EQ-4 | `A = softmax(Q·K^T / √d_k + M)` | Scaled dot-product attention | `model.MultiHeadAttention` | T-ATT-2 | pending |
| EQ-5 | `h = LayerNorm(e + Dropout(A·V))` | Attention output with residual | `model.TransformerEncoderLayer` | T-TRF-1 | pending |
| EQ-6 | `h = LayerNorm(h + Dropout(FFN(h)))` | FFN output with residual | `model.TransformerEncoderLayer` | T-TRF-2 | pending |
| EQ-7 | `FFN(h) = GELU(h·W_1 + b_1)·W_2 + b_2` | Feed-forward network | `model.TransformerEncoderLayer` | T-FFN-1 | pending |
| EQ-8 | `c = h[0]` (cls mode) | Cell embedding from CLS token | `model.ScGPTModel._get_cell_emb` | T-CELL-1 | pending |
| EQ-9 | `c = mean(h, axis=1)` (avg-pool mode) | Cell embedding from mean pooling | `model.ScGPTModel._get_cell_emb` | T-CELL-2 | pending |
| EQ-10 | `c = sum(h * w) / sum(w)` (w-pool mode) | Weighted pooling by expression | `model.ScGPTModel._get_cell_emb` | T-CELL-3 | pending |
| EQ-11 | `μ = FC_3(ReLU(FC_2(ReLU(FC_1(h)))))` | Expression decoder MLP | `model.ExprDecoder` | T-DEC-1 | pending |
| EQ-12 | `π = sigmoid(FC_zero(h))` | Zero probability head | `model.ExprDecoder` | T-DEC-2 | pending |
| EQ-13 | `L_GEP = MSE(μ[masked], x[masked])` | Gene expression prediction loss | `loss.masked_mse_loss` | T-LOSS-1 | pending |
| EQ-14 | `L_CLS = CrossEntropy(FC_cls(c), y)` | Cell type classification loss | `loss.cls_loss` | T-LOSS-2 | pending |
| EQ-15 | `L_MVC = MSE(MVC(c)[masked], x[masked])` | Masked value completion loss | `loss.mvc_loss` | T-LOSS-3 | pending |
| EQ-16 | `x̂ = bin(x, n_bins=51)` | Expression value binning | `preprocess.binning` | T-PRE-1 | pending |
| EQ-17 | `LN(x) = γ * (x - μ) / √(σ² + ε) + β` | Layer normalization | `eqx.nn.LayerNorm` | T-LN-1 | pending |

## Checks
- [x] Objective sign and optimization direction are correct (minimize losses).
- [x] Update rules map to concrete computation steps.
- [x] Every mapped equation has a corresponding test target.
