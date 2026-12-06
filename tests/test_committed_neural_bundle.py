"""Regression tests for the committed REQ-07 trained artifact."""

from pathlib import Path

import pytest

from aimusic.ml.inference import load_trained_neural_prior
from aimusic.ml.neural_adapter import validate_neural_artifact


REPO_ROOT = Path(__file__).resolve().parents[1]
BUNDLE = REPO_ROOT / "artifacts" / "neural-v2"


def test_committed_bundle_integrity():
    assert BUNDLE.is_dir(), "Committed neural bundle is missing"

    validate_neural_artifact(str(BUNDLE))


def test_committed_bundle_loads():
    prior = load_trained_neural_prior(
        str(BUNDLE),
        expected_edo=12,
    )

    assert prior.model is not None
    assert (
        prior.model.provenance["model_family"]
        == "flax_factorized_mlp"
    )

    assert (
        prior.model.provenance["artifact_hashes"]["weights.msgpack"]
        == "1a17d9117d3e875a12ea0b3f25e3560f7d47ba482e7cc0882674b572dfde4c91"
    )


def test_committed_bundle_rejects_incompatible_edo():
    with pytest.raises(ValueError):
        load_trained_neural_prior(
            str(BUNDLE),
            expected_edo=19,
        )


def test_committed_bundle_rejects_unsupported_memory_order():
    with pytest.raises(ValueError):
        load_trained_neural_prior(
            str(BUNDLE),
            memory_order=2,
        )