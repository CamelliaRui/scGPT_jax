# scGPT JAX Port - Foundation Model for Single-Cell Multi-omics Design

## Status
Approved for Implementation

## Handoff Decision
- Current decision: ready-for-implementation
- Ready for implementation: yes
- Blocking items: None

## Metadata
- Date: 2026-03-16
- Slug: scgpt-jax-port
- Artifact Directory: `docs/design-plans/artifacts/2026-03-16-scgpt-jax-port`

## Problem Statement
Port the scGPT (single-cell Generative Pre-trained Transformer) foundation model from PyTorch to JAX/Equinox for single-cell multi-omics analysis. scGPT is a transformer-based model trained on 33M+ cells that learns gene and cell embeddings for downstream tasks including cell type annotation, batch integration, and gene network inference. A JAX implementation enables better GPU utilization, functional programming patterns, and integration with the JAX scientific computing ecosystem.

## Definition of Done
1. All P0 components ported with numerical parity (tolerance: 1e-5) against PyTorch reference.
2. Forward pass produces identical outputs given identical inputs and weights.
3. Gradient computation matches PyTorch autograd within tolerance.
4. H5AD ingress pipeline loads and preprocesses data correctly.
5. CLI supports `fit`, `infer`, and `simulate` workflows.
6. Unit tests cover all model components with synthetic data validation.
7. Integration tests demonstrate end-to-end training on small dataset.

## Goals and Non-Goals
### Goals
- Full model architecture parity with PyTorch scGPT (commit `05a7c94`)
- GPU-accelerated training and inference via JAX
- Clean separation: ingress (H5AD) → pipeline (validation) → numerics (JAX) → egress (outputs)
- Support downstream tasks: cell embedding, cell type annotation, batch integration
- Reproducible training with explicit RNG control
- Simulation API for inference validation

### Non-Goals
- Performance optimization beyond functional parity (defer to post-port phase)
- Flash attention implementation (use standard attention initially)
- Multi-GPU/TPU distributed training (single-device first)
- scGPT-spatial or other extension variants
- Pre-trained weight loading from PyTorch checkpoints (separate task)

## Model Acquisition Path
- Path: `existing-codebase-port`
- Why this path: User has specified porting the existing scGPT PyTorch implementation to JAX, with full model parity as the objective. The source codebase is pinned.
- User selection confirmation: Confirmed via kickoff document

## Required Workflow States
- model_path_decided: yes
- codebase_investigation_complete_if_port: yes
- simulation_contract_complete_if_in_scope: yes

## Model Specification Sources
| Source ID | Path/Link | Type | Notes | Confidence |
| --- | --- | --- | --- | --- |
| SRC-1 | https://github.com/bowang-lab/scGPT | GitHub repo | Primary source, commit 05a7c94 | high |
| SRC-2 | https://www.nature.com/articles/s41592-024-02201-0 | Paper | Nature Methods 2024, architecture details | high |
| SRC-3 | scgpt/model/model.py | Source file | Core model implementation | high |
| SRC-4 | scgpt/preprocess.py | Source file | Binning and preprocessing | high |

## Model Option Analysis (Required When `suggested-model`)
N/A - using `existing-codebase-port` path.

## Existing Codebase Port Contract (Required When `existing-codebase-port`)
- Porting objective: Full numerical parity port of scGPT from PyTorch to JAX/Equinox
- Source selection confirmation: User confirmed scGPT as the source

### Source Pin
| Source ID | Source Type | Path/URL | Commit/Tag | Notes |
| --- | --- | --- | --- | --- |
| PORT-SRC-1 | github-url | https://github.com/bowang-lab/scGPT | 05a7c94270277ea08fa48b4f815513a191a32ce9 | Version 0.2.4 |

### Behavior Inventory And Parity Targets
| Behavior ID | Surface | Current Behavior | Target Behavior | Evidence Plan |
| --- | --- | --- | --- | --- |
| PORT-BHV-1 | numerics | GeneEncoder: Embedding + LayerNorm | Identical via eqx.nn.Embedding + eqx.nn.LayerNorm | Unit test with fixed weights, compare outputs |
| PORT-BHV-2 | numerics | ContinuousValueEncoder: FC + activation + FC | Identical via eqx.nn.Linear layers | Unit test with same initialization |
| PORT-BHV-3 | numerics | TransformerEncoderLayer: MultiHeadAttention + FFN | Custom implementation with identical attention | Layer-by-layer output comparison |
| PORT-BHV-4 | numerics | ExprDecoder: 3-layer MLP with optional zero prob | Identical MLP structure | Reconstruction loss parity |
| PORT-BHV-5 | api | forward(gene_ids, values, ...) -> embeddings | Identical signature and outputs | Integration test |
| PORT-BHV-6 | io | Load/save model checkpoints | Equinox serialization | Round-trip test |

## Codebase Investigation Findings (Required When `existing-codebase-port`)
- Investigation mode: `github-url`
- Investigation completion: yes
- Investigator: `scientific-codebase-investigation-pass` (via kickoff)

| Finding ID | Source Scope | Summary | Evidence | Status |
| --- | --- | --- | --- | --- |
| PORT-INV-1 | model.py | Gene+Value embeddings summed or multiplied | model.py:150-180 | confirmed |
| PORT-INV-2 | model.py | 12 transformer layers, 8 heads, 512 dim default | model.py:TransformerModel.__init__ | confirmed |
| PORT-INV-3 | model.py | Cell embedding via cls/avg-pool/w-pool | model.py:_get_cell_emb_from_layer | confirmed |
| PORT-INV-4 | preprocess.py | Expression binned to 51 levels (0-50) | preprocess.py:Preprocessor | confirmed |
| PORT-INV-5 | model.py | ExprDecoder outputs mean + optional zero_prob | model.py:848-887 | confirmed |
| PORT-INV-6 | loss.py | Multiple loss functions: masked_mse, masked_ce | loss.py | confirmed |

## External Research Findings (When Triggered)
| Claim ID | Claim | Source URL | Source Type | Access Date | Confidence |
| --- | --- | --- | --- | --- | --- |
| EXT-1 | scGPT uses 12 transformer layers, 8 heads, 512-dim embeddings | https://arxiv.org/html/2407.13205v1 | paper | 2026-03-16 | high |
| EXT-2 | Gene expression binned into 50 equidistant bins | https://virtualcellmodels.cziscience.com/model/scgpt | official-doc | 2026-03-16 | high |
| EXT-3 | scGPT trained on 33M+ cells from CellXGene | https://www.nature.com/articles/s41592-024-02201-0 | paper | 2026-03-16 | high |
| EXT-4 | Attention mask allows known→unknown gene prediction | https://www.biorxiv.org/content/10.1101/2023.04.30.538439v2.full | paper | 2026-03-16 | high |
| EXT-5 | JaxSCVI exists as JAX VAE implementation | https://docs.scvi-tools.org/en/stable/user_guide/models/scvi.html | official-doc | 2026-03-16 | high |

## Mathematical Sanity Checks
- Summary: Model architecture is well-documented with clear mathematical foundations. Transformer attention, layer normalization, and embedding operations have standard formulations.
- Blocking issues: None identified
- Accepted risks:
  - Numerical precision differences between PyTorch and JAX may require tolerance tuning
  - Dropout behavior differs (JAX uses explicit PRNG keys)

Detailed artifacts:
- `docs/design-plans/artifacts/2026-03-16-scgpt-jax-port/model-symbol-table.md`
- `docs/design-plans/artifacts/2026-03-16-scgpt-jax-port/equation-to-code-map.md`

## Solver Strategy Decision
- User preference: Optax optimizers (gradient descent via Adam/AdamW)
- Chosen strategy: Optax-based training with `optax.adamw`
- Why this strategy: Standard JAX ecosystem choice, well-tested, supports gradient clipping and learning rate schedules natively

## Solver Translation Feasibility
- Summary: Training uses standard gradient descent optimization, which maps directly to Optax. No custom solver logic required.
- Blocking constraints: None
- Custom-solver rationale: N/A - using Optax

Detailed artifact:
- `docs/design-plans/artifacts/2026-03-16-scgpt-jax-port/solver-feasibility-matrix.md`

## Layer Contracts
### Ingress
- Contract: `load_h5ad(path: str) -> CanonicalBatch`
- Supported formats: H5AD (AnnData)
- Rejection rules:
  - Reject if file not found or invalid HDF5
  - Reject if required obs/var fields missing
  - Reject if expression matrix is not sparse or dense float

### Pipeline
- Contract: `preprocess(batch: CanonicalBatch) -> ProcessedBatch`
- Validation-first checks:
  - Gene IDs within vocabulary bounds
  - Expression values non-negative
  - Batch size > 0
  - Sequence length within model limits

### Numerics
- Contract: `forward(model: ScGPTModel, batch: ProcessedBatch, key: PRNGKey) -> ModelOutput`
- All functions are pure (no side effects)
- JIT-compatible via `eqx.filter_jit`
- Result/status semantics: Return structured `ModelOutput` dataclass with embeddings, predictions, optional attention weights

### Egress
- Contract: `save_embeddings(output: ModelOutput, path: str) -> None`
- Output/exit-code mapping:
  - Success: exit 0, write H5AD with embeddings in obsm
  - Validation error: exit 1, stderr message
  - Runtime error: exit 2, stderr with traceback

## Data Conversion and Copy Strategy
| Source Format | Copy Mode | Rationale |
| --- | --- | --- |
| H5AD sparse matrix | single-copy | Convert scipy.sparse to JAX array once at ingress |
| H5AD dense matrix | zero-copy via mmap | Memory-map large arrays when possible |
| Gene vocabulary | single-copy | Small, loaded once at startup |

## Multi-Input Reconciliation Contract (Required When Multiple Tabular Sources Feed Numerics)
N/A - single H5AD input source per batch.

## Validation Strategy
- Boundary checks: File existence, HDF5 validity, required fields present
- Shape/range/domain checks:
  - Expression values >= 0
  - Gene IDs in [0, vocab_size)
  - Batch labels in [0, n_batches) if provided
- Multi-input alignment checks: N/A
- Failure semantics: Raise `ValidationError` with descriptive message before any numerics execution

## Testing and Verification Strategy
- TDD scope: All model components, loss functions, preprocessing utilities
- Regression strategy: Golden output comparison against PyTorch reference
- Verification commands:
  ```bash
  pytest tests/ -v                    # Unit tests
  pytest tests/integration/ -v        # Integration tests
  python -m scgpt_jax.verify_parity   # Numerical parity check
  ```

## Simulation And Inference-Consistency Validation
- In scope: yes
- Simulate entrypoint/signature:
  ```python
  def simulate(config: SimulationConfig, key: PRNGKey) -> SyntheticBatch
  ```
- Inputs: SimulationConfig (n_cells, n_genes, seq_len, d_model, n_heads, n_layers, sparsity, seed)
- Outputs: SyntheticBatch (gene_ids, values, target_values, src_key_padding_mask, batch_labels)
- Seed/RNG policy: Explicit JAX PRNGKey splitting, deterministic replay with same seed

### Assumption Alignment
| Inference Assumption | Simulation Rule | Mismatch Risk | Mitigation |
| --- | --- | --- | --- |
| Gene IDs are valid vocab indices | Sample from [0, n_genes) with reserved tokens | Low | Unit test vocabulary bounds |
| Expression values non-negative | Log-normal or zero-inflated distribution | Low | Validate in preprocessing |
| Padding tokens have zero values | Set values[mask] = pad_value | Low | Assert in batch collation |
| Sparse expression (~70% zeros) | Configurable sparsity mask | Medium | Match empirical sparsity |
| CLS token at position 0 | Prepend CLS ID, value=0 | Low | Hardcoded in collator |

### Planned Validation Experiments
| Experiment ID | Type | Success Criterion | Notes |
| --- | --- | --- | --- |
| SIM-1 | recovery | Forward pass JAX == PyTorch within 1e-5 | Layer-by-layer comparison |
| SIM-2 | recovery | Gradient JAX == PyTorch within 1e-4 | Single training step |
| SIM-3 | recovery | Masked gene reconstruction loss decreases | Training convergence |

## Risks and Open Questions
| ID | Risk or Question | Severity | Mitigation or Next Step | Owner |
| --- | --- | --- | --- | --- |
| R1 | Numerical precision differences PyTorch vs JAX | Medium | Use float32, compare with tolerance | Developer |
| R2 | Dropout randomness differs (explicit PRNG) | Low | Set eval mode for parity tests | Developer |
| R3 | Flash attention not available in JAX | Low | Use standard attention initially | Developer |
| R4 | Large model may not fit in GPU memory | Medium | Implement gradient checkpointing if needed | Developer |
| R5 | torchtext vocab format needs conversion | Low | Write vocab converter utility | Developer |

## Acceptance Criteria
1. All P0 model components pass unit tests with synthetic data
2. Forward pass numerical parity with PyTorch (tolerance 1e-5)
3. Gradient parity with PyTorch (tolerance 1e-4)
4. CLI `fit` command trains model on small dataset
5. CLI `simulate` command generates valid synthetic batches
6. H5AD files load and preprocess correctly
7. Model checkpoints save and load correctly
8. Integration test demonstrates cell embedding extraction

## Status Transition Log
| Date | From | To | Why | By |
| --- | --- | --- | --- | --- |
| 2026-03-16 | N/A | Draft | Plan created | Claude |
| 2026-03-16 | Draft | In Review | Ready for user review | Claude |
| 2026-03-16 | In Review | Approved for Implementation | User approved | User |
