# Solver Feasibility Matrix

## Context
- Plan slug: `scgpt-jax-port`
- Generated date: `2026-03-16`

| Candidate | Problem Form Fit | AD Compatibility | Constraint Handling | Status/Error Mapping | Feasible | Notes |
| --- | --- | --- | --- | --- | --- | --- |
| **Optax (adamw)** | minimize (gradient descent) | Full JAX grad support | None needed (unconstrained) | Loss values + grad norms | **yes** | Standard choice for deep learning |
| Optimistix | minimize/root-finding | Full JAX grad support | Box constraints possible | Structured result types | no | Overkill for standard SGD training |
| Lineax | linear systems only | Full JAX grad support | Linear constraints | Solution/residual | no | Not applicable to neural network training |
| Custom Solver | minimize | Full JAX grad support | Custom | Custom | no | No justification to deviate from Optax |

## Optax Configuration

```python
import optax

# Standard training optimizer
optimizer = optax.chain(
    optax.clip_by_global_norm(1.0),  # Gradient clipping
    optax.adamw(
        learning_rate=optax.warmup_cosine_decay_schedule(
            init_value=0.0,
            peak_value=1e-4,
            warmup_steps=1000,
            decay_steps=100000,
            end_value=1e-6,
        ),
        weight_decay=0.01,
    ),
)
```

## Training Loop Pattern

```python
import equinox as eqx
import jax

@eqx.filter_jit
def train_step(model, opt_state, batch, key):
    def loss_fn(model):
        output = model(batch, key=key)
        return compute_loss(output, batch)

    loss, grads = eqx.filter_value_and_grad(loss_fn)(model)
    updates, opt_state = optimizer.update(grads, opt_state, model)
    model = eqx.apply_updates(model, updates)
    return model, opt_state, loss
```

## Decision
- Preferred solver path: **Optax with AdamW optimizer**
- Reason: Standard deep learning optimizer in JAX ecosystem. Well-tested, supports learning rate schedules, gradient clipping, and weight decay natively. No custom solver logic needed for this porting task.
- Benchmark or validation requirement: Compare training curves (loss vs step) between JAX and PyTorch implementations on identical data to verify optimizer behavior parity.
