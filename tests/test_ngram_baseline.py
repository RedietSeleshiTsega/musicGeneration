"""Tests for the REQ-07 statistical comparison baseline."""

from types import SimpleNamespace

import numpy as np
import pytest

from aimusic.core.config import StyleConfig
from aimusic.core.vocab import build_default_vocabularies
from aimusic.ml.dataset import STREAM_FIELD_MAP
from aimusic.ml.ngram_baseline import NGramPrior
from aimusic.scoring.priors import STRUCTURAL_STREAM_NAMES


@pytest.fixture
def fitted_prior():
    vocab = build_default_vocabularies(StyleConfig())
    prior = NGramPrior(vocab, alpha=0.1, strength=20)

    arrays = {}

    for stream in STRUCTURAL_STREAM_NAMES:
        size = prior.sizes[stream]

        arrays[f"prev_{stream}"] = np.array(
            [0, 0, 0, 0], dtype=np.int64
        )

        arrays[f"next_{stream}"] = np.array(
            [0, 0, 1 % size, 0], dtype=np.int64
        )

    prior.fit(arrays)

    return prior, arrays


def make_query(source, target):
    prev = {}
    nxt = {}

    for stream in STRUCTURAL_STREAM_NAMES:
        prev_field, next_field = STREAM_FIELD_MAP[stream]
        prev[prev_field] = source
        nxt[next_field] = target

    return SimpleNamespace(
        prev_event=SimpleNamespace(**prev),
        next_event=SimpleNamespace(**nxt),
    )


def test_probability_rows_are_normalized(fitted_prior):
    prior, _ = fitted_prior

    for table in prior.log_tables.values():
        probabilities = np.exp(table)

        np.testing.assert_allclose(
            probabilities.sum(axis=1),
            1.0,
            atol=1e-12,
        )

        assert np.all(probabilities > 0)
        assert np.isfinite(table).all()


def test_scalar_and_batch_agree(fitted_prior):
    prior, _ = fitted_prior

    queries = [
        make_query(0, 0),
        make_query(0, 1),
        make_query(1, 0),
    ]

    scalar = [
        prior.score_transition(query)
        for query in queries
    ]

    batch = prior.score_transition_batch(queries)

    np.testing.assert_allclose(
        scalar, batch, atol=1e-12
    )


def test_unseen_context_uses_unigram(fitted_prior):
    prior, arrays = fitted_prior

    for stream in STRUCTURAL_STREAM_NAMES:
        size = prior.sizes[stream]

        counts = np.bincount(
            arrays[f"next_{stream}"],
            minlength=size,
        ).astype(float)

        expected = counts + prior.alpha
        expected /= expected.sum()

        # Only source token 0 was observed.
        for source in range(1, size):
            np.testing.assert_allclose(
                np.exp(prior.log_tables[stream][source]),
                expected,
                atol=1e-12,
            )


def test_array_and_query_scores_agree(fitted_prior):
    prior, _ = fitted_prior

    queries = [
        make_query(0, 0),
        make_query(0, 1),
        make_query(1, 0),
    ]

    arrays = {}

    for stream in STRUCTURAL_STREAM_NAMES:
        arrays[f"prev_{stream}"] = np.array([0, 0, 1])
        arrays[f"next_{stream}"] = np.array([0, 1, 0])

    np.testing.assert_allclose(
        prior.score_arrays(arrays),
        prior.score_transition_batch(queries),
        atol=1e-12,
    )


def test_invalid_token_rejected(fitted_prior):
    prior, _ = fitted_prior

    with pytest.raises(ValueError):
        prior.score_transition(make_query(-1, 0))


def test_empty_batch(fitted_prior):
    prior, _ = fitted_prior

    assert prior.score_transition_batch([]) == ()


def test_unfitted_prior_rejects_scoring():
    vocab = build_default_vocabularies(StyleConfig())
    prior = NGramPrior(vocab)

    with pytest.raises(RuntimeError):
        prior.score_transition(make_query(0, 0))


@pytest.mark.parametrize(
    "alpha,strength",
    [
        (0, 20),
        (-1, 20),
        (0.1, 0),
        (0.1, -1),
        (float("nan"), 20),
        (0.1, float("inf")),
    ],
)
def test_invalid_hyperparameters(alpha, strength):
    vocab = build_default_vocabularies(StyleConfig())

    with pytest.raises(ValueError):
        NGramPrior(
            vocab,
            alpha=alpha,
            strength=strength,
        )