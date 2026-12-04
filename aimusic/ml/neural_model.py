
from __future__ import annotations

from typing import Mapping

import flax.linen as nn
import jax
import jax.numpy as jnp

from aimusic.scoring.priors import STRUCTURAL_STREAM_NAMES


class FactorizedTransitionModel(nn.Module):
    """Neural model predicting the next structural musical event."""

    vocab_sizes: tuple[tuple[str, int], ...]
    embedding_dim: int = 32
    hidden_dim: int = 128

    @nn.compact
    def __call__(
        self,
        inputs: Mapping[str, jax.Array],
    ) -> dict[str, jax.Array]:

        embeddings = []

        # Convert each input token into a learned vector.
        for stream, vocab_size in self.vocab_sizes:
            embedded = nn.Embed(
                num_embeddings=vocab_size,
                features=self.embedding_dim,
                name=f"embedding_{stream}",
            )(inputs[f"prev_{stream}"])

            embeddings.append(embedded)

        # Combine information from all musical streams.
        x = jnp.concatenate(embeddings, axis=-1)

        # Learn relationships between musical features.
        x = nn.Dense(
            self.hidden_dim,
            name="hidden_1",
        )(x)
        x = nn.relu(x)

        x = nn.Dense(
            self.hidden_dim,
            name="hidden_2",
        )(x)
        x = nn.relu(x)

        # Predict each next-state token independently,
        # conditioned on the shared neural representation.
        outputs = {}

        for stream, vocab_size in self.vocab_sizes:
            outputs[stream] = nn.Dense(
                vocab_size,
                name=f"output_{stream}",
            )(x)

        return outputs


def create_model(
    vocab_sizes: Mapping[str, int],
    embedding_dim: int = 32,
    hidden_dim: int = 128,
) -> FactorizedTransitionModel:
    """Create a model using the repository's structural vocabulary."""

    expected = set(STRUCTURAL_STREAM_NAMES)

    if set(vocab_sizes) != expected:
        raise ValueError(
            f"Expected streams {expected}, "
            f"received {set(vocab_sizes)}."
        )

    if any(size <= 0 for size in vocab_sizes.values()):
        raise ValueError("Vocabulary sizes must be positive.")

    if embedding_dim <= 0 or hidden_dim <= 0:
        raise ValueError("Model dimensions must be positive.")

    return FactorizedTransitionModel(
        vocab_sizes=tuple(
            (stream, vocab_sizes[stream])
            for stream in STRUCTURAL_STREAM_NAMES
        ),
        embedding_dim=embedding_dim,
        hidden_dim=hidden_dim,
    )
