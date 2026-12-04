
from __future__ import annotations

from typing import Mapping

import jax
import jax.numpy as jnp
import optax

from flax.training import train_state

from aimusic.ml.neural_model import FactorizedTransitionModel
from aimusic.scoring.priors import STRUCTURAL_STREAM_NAMES


def create_train_state(
    model: FactorizedTransitionModel,
    batch: Mapping[str, jax.Array],
    *,
    seed: int = 42,
    learning_rate: float = 0.001,
) -> train_state.TrainState:
    """Initialize neural parameters and the optimizer."""

    rng = jax.random.PRNGKey(seed)

    variables = model.init(rng, batch)

    optimizer = optax.adam(learning_rate)

    return train_state.TrainState.create(
        apply_fn=model.apply,
        params=variables["params"],
        tx=optimizer,
    )


def transition_loss(
    params,
    apply_fn,
    batch: Mapping[str, jax.Array],
):
    """Calculate factorized next-state negative log-likelihood."""

    logits = apply_fn(
        {"params": params},
        batch,
    )

    stream_losses = {}

    for stream in STRUCTURAL_STREAM_NAMES:

        targets = batch[f"next_{stream}"]

        loss = optax.softmax_cross_entropy_with_integer_labels(
            logits[stream],
            targets,
        )

        stream_losses[stream] = jnp.mean(loss)

    total_loss = jnp.sum(
        jnp.stack(tuple(stream_losses.values()))
    )

    return total_loss, stream_losses


@jax.jit
def train_step(
    state: train_state.TrainState,
    batch: Mapping[str, jax.Array],
):
    """Perform one neural network optimization step."""

    def loss_fn(params):
        return transition_loss(
            params,
            state.apply_fn,
            batch,
        )

    (loss, stream_losses), gradients = jax.value_and_grad(
        loss_fn,
        has_aux=True,
    )(state.params)

    state = state.apply_gradients(
        grads=gradients,
    )

    return state, loss, stream_losses


@jax.jit
def evaluate_batch(
    state: train_state.TrainState,
    batch: Mapping[str, jax.Array],
):
    """Evaluate a batch without updating model parameters."""

    return transition_loss(
        state.params,
        state.apply_fn,
        batch,
    )
