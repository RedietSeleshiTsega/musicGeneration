
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

from aimusic.scoring.priors import STRUCTURAL_STREAM_NAMES


MANIFEST_VERSION = 2
MODEL_FAMILY = "flax_factorized_mlp"
MODEL_VERSION = "1.0.0"

REQUIRED_ARTIFACTS = (
    "weights.msgpack",
    "model_config.json",
    "vocabularies.json",
    "training_metrics.json",
    "dataset_split.json",
)


class PriorArtifactError(ValueError):
    """Raised when a neural prior artifact is invalid."""


def sha256_file(path: Path) -> str:
    """Calculate the SHA-256 digest of a file."""

    digest = hashlib.sha256()

    with path.open("rb") as handle:
        for chunk in iter(
            lambda: handle.read(65536), b""
        ):
            digest.update(chunk)

    return digest.hexdigest()


def read_json(path: Path) -> dict:
    """Load a JSON artifact with actionable errors."""

    try:
        data = json.loads(
            path.read_text(encoding="utf-8")
        )
    except (OSError, ValueError) as exc:
        raise PriorArtifactError(
            f"Cannot read artifact {path}: {exc}"
        ) from exc

    if not isinstance(data, dict):
        raise PriorArtifactError(
            f"{path.name} must contain a JSON object."
        )

    return data


def create_manifest(bundle_dir: str | Path) -> dict:
    """Create a versioned neural prior manifest."""

    root = Path(bundle_dir)

    hashes = {}

    for filename in REQUIRED_ARTIFACTS:

        path = root / filename

        if not path.is_file():
            raise PriorArtifactError(
                f"Missing required artifact: {path}"
            )

        hashes[filename] = sha256_file(path)

    config = read_json(
        root / "model_config.json"
    )

    manifest = {
        "manifest_version": MANIFEST_VERSION,
        "model_family": MODEL_FAMILY,
        "model_version": MODEL_VERSION,
        "factorization_mode": config["factorization_mode"],
        "token_streams": list(STRUCTURAL_STREAM_NAMES),
        "checkpoint_path": "weights.msgpack",
        "tokenizer_path": "vocabularies.json",
        "supports_batch_scoring": True,
        "expected_edo": config["edo"],
        "context_length": config["context_length"],
        "future_hint_length": config["future_hint_length"],
        "supported_dtypes": ["float32"],
        "artifact_hashes": hashes,
        "metadata": [],
    }

    path = root / "manifest.json"

    path.write_text(
        json.dumps(
            manifest,
            indent=2,
            sort_keys=True,
        ),
        encoding="utf-8",
    )

    return manifest


def verify_artifact_hashes(
    bundle_dir: str | Path,
    manifest: dict,
) -> None:
    """Verify integrity of all required artifacts."""

    root = Path(bundle_dir)

    hashes = manifest.get("artifact_hashes")

    if not isinstance(hashes, dict):
        raise PriorArtifactError(
            "Manifest is missing artifact hashes."
        )

    for filename in REQUIRED_ARTIFACTS:

        expected = hashes.get(filename)

        if not isinstance(expected, str):
            raise PriorArtifactError(
                f"Missing hash for {filename}."
            )

        path = root / filename

        if not path.is_file():
            raise PriorArtifactError(
                f"Required artifact is missing: {filename}"
            )

        actual = sha256_file(path)

        if actual != expected:
            raise PriorArtifactError(
                f"SHA-256 mismatch for {filename}. "
                "Restore the original artifact or "
                "rebuild the model bundle."
            )


def main():

    parser = argparse.ArgumentParser(
        description="Manage neural prior artifacts."
    )

    parser.add_argument(
        "action",
        choices=("create", "verify"),
    )

    parser.add_argument(
        "--bundle-dir",
        required=True,
    )

    args = parser.parse_args()

    root = Path(args.bundle_dir)

    if args.action == "create":

        manifest = create_manifest(root)

        print("Manifest created successfully.")

    else:

        manifest = read_json(
            root / "manifest.json"
        )

    verify_artifact_hashes(root, manifest)

    print("All artifact hashes verified.")

    print(
        "Model family:",
        manifest["model_family"],
    )

    print(
        "Model version:",
        manifest["model_version"],
    )

    print(
        "Manifest SHA-256:",
        sha256_file(root / "manifest.json"),
    )


if __name__ == "__main__":
    main()
