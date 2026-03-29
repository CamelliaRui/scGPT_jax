# Test Requirements

Use this file to enforce acceptance-criteria-to-test traceability.

## Requirements Matrix
| Test ID | AC ID | Phase | Task IDs | Test Type | Command | Failure-First Evidence Required | Status |
| --- | --- | --- | --- | --- | --- | --- | --- |
| TEST-SETUP-01 | AC6 | 1 | P1.T1 | unit | `pytest tests/test_config.py -v` | yes | pending |
| TEST-SETUP-02 | AC6 | 1 | P1.T2 | unit | `pytest tests/test_vocab.py -v` | yes | pending |
| TEST-EMB-01 | AC1 | 2 | P2.T1 | numerics-regression | `pytest tests/test_embeddings.py::test_gene_encoder_parity -v` | yes | pending |
| TEST-EMB-02 | AC1 | 2 | P2.T2 | numerics-regression | `pytest tests/test_embeddings.py::test_value_encoder_parity -v` | yes | pending |
| TEST-EMB-03 | AC1 | 2 | P2.T3 | numerics-regression | `pytest tests/test_embeddings.py::test_combined_embedding -v` | yes | pending |
| TEST-ATT-01 | AC1 | 3 | P3.T1 | numerics-regression | `pytest tests/test_attention.py::test_multihead_attention_parity -v` | yes | pending |
| TEST-ATT-02 | AC1 | 3 | P3.T2 | numerics-regression | `pytest tests/test_attention.py::test_transformer_layer_parity -v` | yes | pending |
| TEST-MOD-01 | AC1 | 4 | P4.T1 | numerics-regression | `pytest tests/test_model.py::test_encoder_stack_parity -v` | yes | pending |
| TEST-MOD-02 | AC1 | 4 | P4.T2 | numerics-regression | `pytest tests/test_model.py::test_cell_embedding_modes -v` | yes | pending |
| TEST-MOD-03 | AC2 | 4 | P4.T3 | numerics-regression | `pytest tests/test_model.py::test_forward_pass_parity -v` | yes | pending |
| TEST-DEC-01 | AC1 | 5 | P5.T1 | numerics-regression | `pytest tests/test_decoders.py::test_expr_decoder_parity -v` | yes | pending |
| TEST-DEC-02 | AC1 | 5 | P5.T2 | numerics-regression | `pytest tests/test_decoders.py::test_cls_decoder_parity -v` | yes | pending |
| TEST-DEC-03 | AC1 | 5 | P5.T3 | numerics-regression | `pytest tests/test_decoders.py::test_mvc_decoder_parity -v` | yes | pending |
| TEST-LOSS-01 | AC1 | 5 | P5.T4 | numerics-regression | `pytest tests/test_loss.py::test_masked_mse_loss -v` | yes | pending |
| TEST-LOSS-02 | AC1 | 5 | P5.T4 | numerics-regression | `pytest tests/test_loss.py::test_masked_ce_loss -v` | yes | pending |
| TEST-IO-01 | AC4 | 6 | P6.T1 | integration | `pytest tests/test_io.py::test_h5ad_load -v` | yes | pending |
| TEST-IO-02 | AC4 | 6 | P6.T2 | integration | `pytest tests/test_io.py::test_vocab_loading -v` | yes | pending |
| TEST-PRE-01 | AC4 | 6 | P6.T3 | unit | `pytest tests/test_preprocess.py::test_binning -v` | yes | pending |
| TEST-PRE-02 | AC4 | 6 | P6.T3 | unit | `pytest tests/test_preprocess.py::test_batch_collation -v` | yes | pending |
| TEST-TRAIN-01 | AC3 | 7 | P7.T1 | numerics-regression | `pytest tests/test_train.py::test_optax_optimizer_setup -v` | yes | pending |
| TEST-TRAIN-02 | AC3 | 7 | P7.T2 | numerics-regression | `pytest tests/test_train.py::test_gradient_parity -v` | yes | pending |
| TEST-TRAIN-03 | AC7 | 7 | P7.T3 | integration | `pytest tests/test_train.py::test_train_step -v` | yes | pending |
| TEST-CLI-01 | AC5 | 8 | P8.T1 | cli-contract | `pytest tests/test_cli.py::test_fit_command -v` | yes | pending |
| TEST-CLI-02 | AC5 | 8 | P8.T2 | cli-contract | `pytest tests/test_cli.py::test_infer_command -v` | yes | pending |
| TEST-CLI-03 | AC5 | 8 | P8.T3 | cli-contract | `pytest tests/test_cli.py::test_simulate_command -v` | yes | pending |
| TEST-INT-01 | AC7 | 8 | P8.T1 | integration | `pytest tests/integration/test_e2e_training.py -v` | yes | pending |
| TEST-SIM-01 | SIMVAL-1 | 9 | P9.T1 | simulation-calibration | `pytest tests/test_simulate.py::test_simulate_interface -v` | yes | pending |
| TEST-SIM-02 | SIMVAL-2 | 9 | P9.T2 | simulation-calibration | `pytest tests/test_simulate.py::test_deterministic_replay -v` | yes | pending |
| TEST-SIM-03 | SIMVAL-3 | 9 | P9.T3 | simulation-calibration | `pytest tests/test_simulate.py::test_forward_parity_validation -v` | yes | pending |
| TEST-SIM-04 | SIMVAL-4 | 9 | P9.T3 | simulation-calibration | `pytest tests/test_simulate.py::test_gradient_parity_validation -v` | yes | pending |
| TEST-SIM-05 | SIMVAL-5 | 9 | P9.T4 | simulation-calibration | `pytest tests/test_simulate.py::test_training_convergence -v` | yes | pending |

## Test Types
- `unit`: single function/module behavior
- `integration`: boundary crossing and API composition
- `property`: invariants and edge behavior
- `cli-contract`: stdout/stderr/exit-code and parse behavior
- `numerics-regression`: solver result/stability/transform behavior
- `simulation-calibration`: parameter recovery, SBC, or posterior predictive simulation checks

## Hard Requirements
1. Every AC must have at least one mapped test.
2. Every behavior-changing task must have failure-first evidence.
3. Every bug fix must include a regression test.
4. Phase completion is blocked when mapped tests are missing or failing.
