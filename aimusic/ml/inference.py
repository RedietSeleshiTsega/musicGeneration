
from __future__ import annotations

from pathlib import Path

from aimusic.core.config import NeuralPriorConfig

from aimusic.ml.bundle import load_prior_bundle
from aimusic.ml.count_prior import (
    CountPriorConfig,
    CountPriorModel,
)
from aimusic.ml.neural_artifacts import (
    MODEL_FAMILY,
    PriorArtifactError,
    read_json,
)

from aimusic.scoring.priors import (
    NeuralPrior,
    NeuralPriorManifest,
)


def load_trained_neural_prior(
    bundle_dir: str,
    *,
    runtime=None,
    expected_edo: int = 12,
    expected_style=None,
    memory_order: int = 1,
) -> NeuralPrior:
    """Load a trained prior through the public adapter."""

    root = Path(bundle_dir)

    raw_manifest = read_json(
        root / "manifest.json"
    )

    family = raw_manifest.get("model_family")

    if family == MODEL_FAMILY:

        from aimusic.ml.neural_adapter import (
            load_neural_model,
        )

        model, raw_manifest, _, _ = load_neural_model(
            root,
            runtime=runtime,
            expected_edo=expected_edo,
            expected_style=expected_style,
            memory_order=memory_order,
        )

        manifest = NeuralPriorManifest.from_dict(
            raw_manifest
        )

        config = NeuralPriorConfig(
            model_family=manifest.model_family,
            model_version=manifest.model_version,
            factorization_mode=manifest.factorization_mode,
            checkpoint_path=manifest.checkpoint_path,
            tokenizer_path=manifest.tokenizer_path,
            manifest_path=str(root / "manifest.json"),
            supports_batch_scoring=True,
            batch_size=model.runtime.batch_size,
            memory_order=1,
        )

        return NeuralPrior(
            config=config,
            manifest=manifest,
            model=model,
        )

    if family != "jax_count_prior":
        raise PriorArtifactError(
            f"Unsupported model family: {family!r}. "
            "Use a supported trained prior bundle."
        )

    # Preserve the legacy count-prior bundle loader.
    bundle = load_prior_bundle(bundle_dir)

    model = CountPriorModel.from_count_state(
        bundle.count_state,
        bundle.vocabularies,
        config=CountPriorConfig(),
    )

    config = NeuralPriorConfig(
        model_family=bundle.manifest.model_family,
        model_version=bundle.manifest.model_version,
        factorization_mode=bundle.manifest.factorization_mode,
        checkpoint_path=bundle.manifest.checkpoint_path,
        tokenizer_path=bundle.manifest.tokenizer_path,
        manifest_path=str(bundle.bundle_dir / "manifest.json"),
        supports_batch_scoring=bundle.manifest.supports_batch_scoring,
    )

    return NeuralPrior(
        config=config,
        manifest=bundle.manifest,
        model=model,
    )
