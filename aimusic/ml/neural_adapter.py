from __future__ import annotations

from collections import OrderedDict
from dataclasses import dataclass
from pathlib import Path
from typing import Sequence

import jax
import numpy as np

from flax import serialization

from aimusic.core.config import PriorFactorization
from aimusic.core.vocab import build_default_vocabularies

from aimusic.ml.dataset import (
    STREAM_FIELD_MAP,
    vocab_sizes_from_vocabularies,
)
from aimusic.ml.neural_model import create_model
from aimusic.ml.neural_artifacts import (
    MANIFEST_VERSION,
    MODEL_FAMILY,
    MODEL_VERSION,
    PriorArtifactError,
    read_json,
    sha256_file,
    verify_artifact_hashes,
)
from aimusic.ml.vocab_export import (
    export_vocabularies_json,
    vocabularies_from_export,
)

from aimusic.scoring.priors import (
    STRUCTURAL_STREAM_NAMES,
    TokenizedPriorQuery,
)


class PriorInferenceError(RuntimeError):
    """Raised when neural inference cannot complete safely."""


@dataclass(frozen=True)
class PriorRuntimeConfig:
    """Runtime settings for trained neural inference."""

    device: str = "cpu"
    dtype: str = "float32"
    batch_size: int = 128
    cache_size: int = 4096
    deterministic: bool = True

    def __post_init__(self):

        if self.device not in ("cpu", "gpu"):
            raise ValueError("Device must be cpu or gpu.")

        if self.dtype != "float32":
            raise ValueError(
                "This model currently supports float32 only."
            )

        if not 1 <= self.batch_size <= 1024:
            raise ValueError(
                "Batch size must be between 1 and 1024."
            )

        if not 0 <= self.cache_size <= 65536:
            raise ValueError(
                "Cache size must be between 0 and 65536."
            )

        if not self.deterministic:
            raise ValueError(
                "This adapter requires deterministic inference."
            )


def validate_neural_artifact(
    bundle_dir,
    *,
    expected_edo=12,
    expected_style=None,
    memory_order=1,
):
    """Validate model compatibility before restoring weights."""

    root = Path(bundle_dir)

    manifest = read_json(root / "manifest.json")

    required = {
        "manifest_version": MANIFEST_VERSION,
        "model_family": MODEL_FAMILY,
        "model_version": MODEL_VERSION,
        "factorization_mode": "factorized",
        "expected_edo": expected_edo,
        "context_length": 1,
        "future_hint_length": 0,
        "supports_batch_scoring": True,
        "checkpoint_path": "weights.msgpack",
        "tokenizer_path": "vocabularies.json",
        "token_streams": list(STRUCTURAL_STREAM_NAMES),
        "supported_dtypes": ["float32"],
    }

    for name, expected in required.items():

        actual = manifest.get(name)

        if actual != expected:
            raise PriorArtifactError(
                f"Incompatible {name}: "
                f"expected {expected!r}, got {actual!r}. "
                "Use a compatible neural prior bundle."
            )

    if memory_order != 1:
        raise PriorArtifactError(
            "This neural prior requires memory_order=1. "
            f"Received {memory_order}."
        )

    verify_artifact_hashes(root, manifest)

    config = read_json(root / "model_config.json")

    config_checks = {
        "model_family": MODEL_FAMILY,
        "model_version": MODEL_VERSION,
        "edo": expected_edo,
        "context_length": 1,
        "factorization_mode": "factorized",
        "dtype": "float32",
        "future_hint_length": 0,
    }

    for name, expected in config_checks.items():

        if config.get(name) != expected:
            raise PriorArtifactError(
                f"Model configuration mismatch: {name}. "
                f"Expected {expected!r}, "
                f"got {config.get(name)!r}."
            )

    for name in ("embedding_dim", "hidden_dim"):

        value = config.get(name)

        if type(value) is not int or not 1 <= value <= 1024:
            raise PriorArtifactError(
                f"Invalid model dimension: {name}={value}."
            )

    vocabulary_export = read_json(
        root / "vocabularies.json"
    )

    try:
        _, artifact_style = vocabularies_from_export(
            vocabulary_export
        )

        artifact_vocab = build_default_vocabularies(
            artifact_style,
            edo=expected_edo,
        )

    except (ValueError, TypeError, KeyError) as exc:
        raise PriorArtifactError(
            f"Invalid artifact vocabulary: {exc}"
        ) from exc

    reconstructed_export = export_vocabularies_json(
        artifact_vocab,
        artifact_style,
    )

    for stream in STRUCTURAL_STREAM_NAMES:

        if (
            vocabulary_export.get(stream)
            != reconstructed_export.get(stream)
        ):
            raise PriorArtifactError(
                f"Token mapping mismatch in {stream}. "
                "Restore the vocabulary used during training."
            )

    if expected_style is not None:

        runtime_vocab = build_default_vocabularies(
            expected_style,
            edo=expected_edo,
        )

        runtime_export = export_vocabularies_json(
            runtime_vocab,
            expected_style,
        )

        for stream in STRUCTURAL_STREAM_NAMES:

            if (
                runtime_export[stream]
                != vocabulary_export[stream]
            ):
                raise PriorArtifactError(
                    f"Runtime vocabulary mismatch in {stream}. "
                    "Use the vocabulary from the trained bundle."
                )

    sizes = vocab_sizes_from_vocabularies(
        artifact_vocab
    )

    if config.get("vocab_sizes") != sizes:
        raise PriorArtifactError(
            "Model vocabulary dimensions do not match "
            "the exported token vocabulary."
        )

    return manifest, config, artifact_style, artifact_vocab


def inference_bucket_size(count: int, maximum: int) -> int:
    """Round up to a power of two, bounded by the configured batch size."""
    if not 1 <= count <= maximum:
        raise ValueError("Invalid inference batch size.")
    return min(maximum, 1 << (count - 1).bit_length())


class TrainedNeuralModel:
    """Production adapter for the trained factorized MLP."""

    required_history_order = 1

    def __init__(self, model, params, vocab_sizes, runtime, device, provenance):
        self.model = model
        self.params = params
        self.vocab_sizes = vocab_sizes
        self.runtime = runtime
        self.device = device
        self.provenance = provenance
        self._cache = OrderedDict()
        self._fields = tuple(STREAM_FIELD_MAP[s][0] for s in STRUCTURAL_STREAM_NAMES)
        self._sizes = tuple(vocab_sizes[s] for s in STRUCTURAL_STREAM_NAMES)
        self._offsets = np.cumsum((0,) + self._sizes[:-1], dtype=np.intp)
        self.cache_hits = 0
        self.cache_misses = 0
        self.forward_calls = 0
        self.forward_rows = 0
        self.padded_rows = 0
        self.batch_shape_histogram = {}
        self.fallback_count = 0
        self._predict = jax.jit(self._predict_log_probabilities)

    def _predict_log_probabilities(self, params, source_matrix):
        batch = {
            f"prev_{stream}": source_matrix[:, index]
            for index, stream in enumerate(STRUCTURAL_STREAM_NAMES)
        }
        logits = self.model.apply({"params": params}, batch)
        return jax.numpy.concatenate(tuple(
            jax.nn.log_softmax(logits[stream], axis=-1)
            for stream in STRUCTURAL_STREAM_NAMES
        ), axis=-1)

    def _event_key(self, event):
        values = tuple(getattr(event, field) for field in self._fields)
        for stream, token, size in zip(STRUCTURAL_STREAM_NAMES, values, self._sizes):
            if not 0 <= token < size:
                raise PriorInferenceError(
                    f"Invalid token {token} for {stream}. Vocabulary size is {size}."
                )
        return values

    def _remember(self, key, distributions):
        if self.runtime.cache_size == 0:
            return
        self._cache[key] = distributions
        self._cache.move_to_end(key)
        while len(self._cache) > self.runtime.cache_size:
            self._cache.popitem(last=False)

    def _predict_sources(self, source_keys):
        result = {}
        missing = []
        for key in dict.fromkeys(source_keys):
            if key in self._cache:
                self.cache_hits += 1
                self._cache.move_to_end(key)
                result[key] = self._cache[key]
            else:
                self.cache_misses += 1
                missing.append(key)

        for start in range(0, len(missing), self.runtime.batch_size):
            chunk = missing[start:start + self.runtime.batch_size]
            count = len(chunk)
            bucket = inference_bucket_size(count, self.runtime.batch_size)
            matrix = np.zeros((bucket, len(self._fields)), dtype=np.int32)
            matrix[:count] = chunk
            try:
                packed = jax.device_put(matrix, self.device)
                outputs = np.asarray(self._predict(self.params, packed))
            except Exception as exc:
                raise PriorInferenceError(f"Neural forward pass failed: {exc}") from exc
            if outputs.shape != (bucket, sum(self._sizes)):
                raise PriorInferenceError("Unexpected neural output shape.")
            if not np.all(np.isfinite(outputs[:count])):
                raise PriorInferenceError("Non-finite predictions.")
            self.forward_calls += 1
            self.forward_rows += count
            self.padded_rows += bucket - count
            self.batch_shape_histogram[bucket] = self.batch_shape_histogram.get(bucket, 0) + 1
            # Padded rows never enter the cache or affect transition scores.
            for index, key in enumerate(chunk):
                distributions = outputs[index].copy()
                result[key] = distributions
                self._remember(key, distributions)
        return result

    def score_transition(self, query: TokenizedPriorQuery) -> float:
        return self.score_transition_batch((query,))[0]

    def score_transition_batch(self, queries: Sequence[TokenizedPriorQuery]) -> tuple[float, ...]:
        queries = tuple(queries)
        if not queries:
            return ()
        scores = []
        for start in range(0, len(queries), self.runtime.batch_size):
            chunk = queries[start:start + self.runtime.batch_size]
            source_keys = []
            target_keys = []
            for query in chunk:
                if query.factorization_mode is not PriorFactorization.FACTORIZED:
                    raise PriorInferenceError("Only factorized scoring is supported.")
                source_keys.append(self._event_key(query.prev_event))
                target_keys.append(self._event_key(query.next_event))
            distributions = self._predict_sources(source_keys)
            target_indices = np.asarray(target_keys, dtype=np.intp) + self._offsets
            rows = np.stack([distributions[source] for source in source_keys])
            selected = np.take_along_axis(rows, target_indices, axis=1)
            logp = selected.sum(axis=1, dtype=np.float64)
            if not np.all(np.isfinite(logp)):
                raise PriorInferenceError("Non-finite transition score.")
            scores.extend(logp.tolist())
        return tuple(scores)

    def diagnostics(self):
        total = self.cache_hits + self.cache_misses
        return {
            **self.provenance,
            "effective_mode": "trained_neural",
            "forward_calls": self.forward_calls,
            "forward_rows": self.forward_rows,
            "padded_rows": self.padded_rows,
            "batch_shape_policy": "power_of_two_capped",
            "batch_shape_histogram": dict(self.batch_shape_histogram),
            "cache_hits": self.cache_hits,
            "cache_misses": self.cache_misses,
            "cache_entries": len(self._cache),
            "cache_hit_rate": self.cache_hits / total if total else 0.0,
            "fallback_count": self.fallback_count,
        }


def load_neural_model(
    bundle_dir,
    *,
    runtime=None,
    expected_edo=12,
    expected_style=None,
    memory_order=1,
):
    """Restore validated neural weights for production inference."""

    root = Path(bundle_dir)

    runtime = (
        PriorRuntimeConfig()
        if runtime is None
        else runtime
    )

    manifest, config, style, vocab = (
        validate_neural_artifact(
            root,
            expected_edo=expected_edo,
            expected_style=expected_style,
            memory_order=memory_order,
        )
    )

    try:

        devices = jax.devices(runtime.device)

        if not devices:
            raise RuntimeError("No matching device.")

        device = devices[0]

    except Exception as exc:
        raise PriorArtifactError(
            f"Device {runtime.device!r} is unavailable. "
            "Select an available device, such as cpu."
        ) from exc

    model = create_model(
        config["vocab_sizes"],
        embedding_dim=config["embedding_dim"],
        hidden_dim=config["hidden_dim"],
    )

    dummy_batch = {
        f"prev_{stream}": jax.device_put(
            np.zeros(1, dtype=np.int32),
            device,
        )
        for stream in STRUCTURAL_STREAM_NAMES
    }

    try:

        template = model.init(
            jax.device_put(
                jax.random.PRNGKey(0),
                device,
            ),
            dummy_batch,
        )["params"]

        params = serialization.from_bytes(
            template,
            (root / "weights.msgpack").read_bytes(),
        )

        template_leaves, template_tree = (
            jax.tree_util.tree_flatten(template)
        )

        loaded_leaves, loaded_tree = (
            jax.tree_util.tree_flatten(params)
        )

        if loaded_tree != template_tree:
            raise ValueError(
                "Checkpoint parameter structure mismatch."
            )

        for expected, actual in zip(
            template_leaves, loaded_leaves
        ):

            actual = np.asarray(actual)

            if actual.shape != expected.shape:
                raise ValueError(
                    "Checkpoint parameter shape mismatch."
                )

            if actual.dtype != np.dtype("float32"):
                raise ValueError(
                    "Checkpoint parameter dtype mismatch."
                )

            if not np.all(np.isfinite(actual)):
                raise ValueError(
                    "Checkpoint contains non-finite weights."
                )

        params = jax.device_put(params, device)

    except Exception as exc:
        raise PriorArtifactError(
            f"Could not restore neural checkpoint: {exc}"
        ) from exc

    provenance = {
        "requested_mode": "trained_neural",
        "model_family": manifest["model_family"],
        "model_version": manifest["model_version"],
        "manifest_version": manifest["manifest_version"],
        "artifact_hashes": {
            **manifest["artifact_hashes"],
            "manifest.json": sha256_file(
                root / "manifest.json"
            ),
        },
        "runtime": {
            "device": runtime.device,
            "resolved_device": str(device),
            "dtype": runtime.dtype,
            "batch_size": runtime.batch_size,
            "cache_size": runtime.cache_size,
            "deterministic": runtime.deterministic,
            "jax_version": jax.__version__,
            "batch_shape_policy": "power_of_two_capped",
        },
    }

    adapter = TrainedNeuralModel(
        model=model,
        params=params,
        vocab_sizes=config["vocab_sizes"],
        runtime=runtime,
        device=device,
        provenance=provenance,
    )
    adapter.artifact_style = style
    adapter.artifact_vocabularies = vocab


    return adapter, manifest, style, vocab
