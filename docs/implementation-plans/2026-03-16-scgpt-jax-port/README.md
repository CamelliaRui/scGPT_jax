# scGPT JAX Port Implementation Plan

## Status
Draft

## Metadata
- Date: 2026-03-16
- Slug: scgpt-jax-port
- Source design plan: `docs/design-plans/2026-03-16-scgpt-jax-port.md`
- Working directory: `/Users/camellia/PycharmProjects/scGPT_jax`

## Handoff Decision
- Current decision: blocked
- Ready to execute: no
- Blocking items:
  - Pending phase file completion and review.

## Execution Constraints
- Required workflow: task-level TDD (`failing test -> implementation -> passing test`)
- Architecture profile: `modular-domain`
- Profile selection rule:
  - chosen `modular-domain` because scGPT has multiple distinct concerns (tokenization, model, training, CLI) that benefit from clear module boundaries
- Boundary invariants:
  - organize modules by concern: `tokenizer/`, `model/`, `preprocess/`, `train/`, `cli/`
  - keep parsing/format conversion in ingress layer (`io/`)
  - keep numerics entrypoints array/PyTree-only (`model/`)

## External Dependency Research (When Triggered)
| Claim ID | Related Phase/Task | Claim | Source URL | Access Date | Confidence | Impact on Plan |
| --- | --- | --- | --- | --- | --- | --- |
| EXT-1 | Phase 1 | Equinox provides eqx.nn.Embedding, LayerNorm, Linear | https://docs.kidger.site/equinox/ | 2026-03-16 | high | Use native Equinox modules |
| EXT-2 | Phase 7 | Optax provides adamw with warmup_cosine_decay_schedule | https://optax.readthedocs.io/ | 2026-03-16 | high | Use Optax for training |

## Acceptance Criteria Traceability
| AC ID | Design Plan Criterion | Phase | Task IDs | Test IDs | Status |
| --- | --- | --- | --- | --- | --- |
| AC1 | All P0 components ported with numerical parity (1e-5) | 2,3,4,5 | P2.T1-T3, P3.T1-T2, P4.T1-T3, P5.T1-T4 | TEST-EMB-*, TEST-ATT-*, TEST-MOD-*, TEST-DEC-* | pending |
| AC2 | Forward pass identical outputs | 4 | P4.T3 | TEST-MOD-03 | pending |
| AC3 | Gradient computation matches PyTorch | 7 | P7.T2 | TEST-TRAIN-02 | pending |
| AC4 | H5AD ingress loads and preprocesses correctly | 6 | P6.T1-T3 | TEST-IO-01, TEST-IO-02, TEST-PRE-01 | pending |
| AC5 | CLI supports fit, infer, simulate | 8 | P8.T1-T3 | TEST-CLI-01, TEST-CLI-02, TEST-CLI-03 | pending |
| AC6 | Unit tests cover all model components | 2,3,4,5 | All | All TEST-* | pending |
| AC7 | Integration tests demonstrate e2e training | 7,8 | P7.T3, P8.T1 | TEST-INT-01 | pending |

## Simulation Validation Traceability (When In Scope)
| Validation ID | Design Simulation Requirement | Phase | Task IDs | Test IDs | Status |
| --- | --- | --- | --- | --- | --- |
| SIMVAL-1 | simulate interface contract | 9 | P9.T1 | TEST-SIM-01 | pending |
| SIMVAL-2 | Seed/RNG deterministic replay | 9 | P9.T2 | TEST-SIM-02 | pending |
| SIMVAL-3 | Forward pass parity (SIM-1) | 9 | P9.T3 | TEST-SIM-03 | pending |
| SIMVAL-4 | Gradient parity (SIM-2) | 9 | P9.T3 | TEST-SIM-04 | pending |
| SIMVAL-5 | Training convergence (SIM-3) | 9 | P9.T4 | TEST-SIM-05 | pending |

## Phase Index
| Phase | File | Goal | Review Profile | Done Gate |
| --- | --- | --- | --- | --- |
| 1 | `phase_01.md` | Project setup, vocabulary, config types | `minimal` | pytest passes, package imports |
| 2 | `phase_02.md` | Embedding layers (Gene, Value encoders) | `numerics` | Embedding parity tests pass |
| 3 | `phase_03.md` | Transformer layers (Attention, FFN) | `numerics` | Transformer parity tests pass |
| 4 | `phase_04.md` | Model assembly (ScGPTModel) | `numerics` | Forward pass parity test passes |
| 5 | `phase_05.md` | Decoders and loss functions | `numerics` | Decoder + loss parity tests pass |
| 6 | `phase_06.md` | Ingress (H5AD loading, preprocessing) | `api-cli` | H5AD load + preprocess tests pass |
| 7 | `phase_07.md` | Training pipeline (Optax, train step) | `numerics` | Training step + gradient tests pass |
| 8 | `phase_08.md` | CLI implementation (fit, infer, simulate) | `api-cli` | CLI contract tests pass |
| 9 | `phase_09_simulation_validation.md` | Simulation validation | `inference` | All SIM-* validation tests pass |

## Global Verification Commands
```text
pytest tests/ -v                           # All unit tests pass
pytest tests/integration/ -v               # Integration tests pass
python -m scgpt_jax.verify_parity          # Numerical parity check
scgpt-jax fit --help                       # CLI help works
scgpt-jax simulate --config test.yaml      # Simulate command works
```

## Review Checkpoints
1. Run `scientific-code-reviewer` after each phase.
2. Select phase-level baseline reviewers from the phase review profile:
   - `minimal`, `api-cli`, `numerics`, `inference`, `full`.
3. Escalate reviewers from touched surfaces even if phase profile is lower:
   - boundary contracts -> `scientific-architecture-reviewer`
   - numerics changes -> `numerics-interface-auditor`
   - CLI/API changes -> `scientific-cli-api-reviewer`
   - inference-engine or deterministic-solver changes -> `scientific-inference-algorithm-reviewer`
4. Evaluate boundary findings against `modular-domain` architecture profile.
5. Resolve all blocking findings before continuing.

## Fresh-Context Handoff Bundle
When ready to execute, use this command in a fresh session:
```bash
cd /Users/camellia/PycharmProjects/scGPT_jax
# Execute implementation plan:
# /execute-scientific-implementation-plan /Users/camellia/PycharmProjects/scGPT_jax/docs/implementation-plans/2026-03-16-scgpt-jax-port
```

## Execution Log
| Date | Phase | Status | Evidence |
| --- | --- | --- | --- |
| 2026-03-16 | initialization | blocked | implementation plan created |
