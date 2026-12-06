# REQ-07 — Trained Neural Symbolic Prior

## Overview

This implementation replaces placeholder neural transition scoring with a trained factorized neural model integrated into the existing music generation pipeline.

## Implementation

- Flax-based neural transition model with learned embeddings, two hidden layers and eight factorized output heads.
- Production inference adapter supporting repeatable CPU scoring, batching, bounded LRU caching and explicit device configuration.
- Checkpoint restoration with SHA-256 artifact verification and compatibility checks.
- Validation of EDO, vocabulary mappings, factorization mode, context length and batch capabilities.
- Explicit distinction between neutral scoring and unavailable-model fallback.
- Model provenance and runtime configuration recorded in generation manifests.
- Neural model internals remain outside the planning and graph modules, with automated architecture guardrails enforcing static import restrictions.

Deterministic mode is required by configuration, and repeatable CPU inference has been verified. GPU execution and cross-device determinism have not been verified.

## Training

The expanded model was trained using the POP909-CL MIDI corpus and existing repository annotation utilities.

| Dataset | Selected compositions | Usable transitions |
|---|---:|---:|
| Training | 727 | 228,309 |
| Validation | 91 | 29,492 |
| Testing | 91 | 28,111 |

Of the 909 selected compositions, 893 produced usable transitions.

The model uses 32-dimensional embeddings, 128-dimensional hidden layers, Adam optimization, a learning rate of 0.001 and a batch size of 128.

Early stopping terminated training at epoch 13 and restored the best validation checkpoint from epoch 9. Original held-out composition assignments were preserved during corpus expansion.

Dataset splitting is performed at the composition level before transition extraction. Parameter updates use only training data, validation loss determines checkpoint selection, and test evaluation occurs after the best checkpoint is restored. Future-hint inputs are disabled.

A source-level audit found no direct train/test leakage in the training implementation. A SHA-256 duplicate audit covering all 909 MIDI files identified 909 unique file hashes, with no byte-identical duplicates within or across dataset splits.

The audit results are available in `docs/req07-evaluation/duplicate_audit.json`. This verification does not exclude musically equivalent compositions stored with different encodings, arrangements or transpositions.

## Evaluation

| Model | Test NLL | Perplexity |
|---|---:|---:|
| NeuralPrior | 6.8295 | 924.72 |
| NGramPrior | 7.6259 | 2,050.54 |
| Uniform reference | 15.6390 | 6,193,152 |

The trained neural model achieved approximately 10.44% lower negative log-likelihood and 54.90% lower perplexity than the validation-tuned NGramPrior on the same 28,111 held-out transitions.

The statistical baseline conditions each output stream on its corresponding previous token, whereas the neural model conditions all output streams on the combined eight-stream previous state. Consequently, the measured likelihood improvement cannot be attributed exclusively to the neural architecture. Access to cross-stream context may contribute to the improvement.

NullPrior was retained as a neutral algorithmic baseline for graph-level evaluation rather than treated as a normalized probability model.

Graph-level ablations evaluated convergence, chord diversity, chord-change rate, tension alignment, graph size and planning runtime.

The initial graph-level evaluation used three seeds and eight-beat sequences. All nine runs converged, but no consistent structural benefit was demonstrated. The neural prior showed improvements in some tension-shape and peak-timing measurements, while absolute tension error and planning runtime remained worse than the neutral baseline.

## Statistical baseline optimization

The comparison NGramPrior uses vectorized transition counting, precomputed log-probability tables and count-dependent weighted interpolation between unigram and bigram probabilities.

A validation search over 24 smoothing and backoff configurations selected alpha=0.1 and strength=20.

The NGramPrior used in this evaluation is a new comparison-only first-order statistical baseline. It is distinct from the previously developed adaptive multi-order NGramPrior. Results from the earlier implementation are not directly comparable because the data, factorization and evaluation configurations differ.

## Structural scoring

Six combinations of learned and algorithmic scoring weights were evaluated using separate validation and evaluation seeds.

Although lambda_data=2.0 and lambda_gttm=1.0 performed best during validation, the improvement did not generalize to independent evaluation seeds. The original 1.0/1.0 configuration is therefore retained as the recommended experimental setting.

## Extended Graph-Level Evaluation

The graph-level evaluation was expanded to 10 independent seeds (301–310), using 16-beat sequences and identical scoring weights across NullPrior, NGramPrior and NeuralPrior.

All 30 generation runs converged successfully and produced valid decoded score representations.

| Metric | NullPrior | NGramPrior | NeuralPrior |
|---|---:|---:|---:|
| Average unique chords | 1.70 | 1.50 | 2.30 |
| Chord-change rate | 5.33% | 5.33% | 13.33% |
| Average SB iterations | 3.90 | 3.70 | 2.90 |
| Tension MAE | 0.3430 | 0.3717 | 0.3830 |
| Tension shape correlation | 0.0507 | 0.0924 | -0.0019 |
| Mean planning time (s) | 21.46 | 24.35 | 28.90 |

The neural prior produced 53.33% more unique chords on average and required 21.62% fewer SB iterations than the statistical baseline. However, it exhibited higher tension error, weaker tension-shape correlation and increased planning runtime.

These results demonstrate measurable effects on generated musical structure but do not establish overall musical quality superiority.

The complete experimental results are available in `docs/req07-evaluation/comparison_v2_extended.json`.

## Verification

- 468 automated tests passed.
- 95 subtests passed.
- 16 dedicated neural acceptance and optimization tests passed.
- 17 architecture and NGramPrior tests passed, including 14 newly added test cases.
- Architecture guardrails enforce static import restrictions between planning modules and ML implementation modules.
- Statistical probability normalization, weighted backoff, scalar/batch consistency and invalid-input handling have been tested.
- Implementation-specific Flake8 checks passed.
- Git whitespace checks passed.
- No new regression failures were introduced.
- The expanded checkpoint successfully generated score JSON, multitrack MIDI, generation manifests and render packages.

The full regression suite reported four existing Orbax dependency warnings and no test failures.

## Scope and remaining considerations

The implementation supports first-order structural context and float32 inference. CPU execution has been verified; GPU execution remains unverified.

The existing corpus annotation procedure uses heuristic musical labels. Expert annotation integration and longer-context neural architectures are outside the current REQ-07 implementation.

Sixteen compositions did not produce usable transitions and were excluded from training and evaluation. These exclusions are recorded in the training metrics.

Inference optimizations preserve numerical scoring accuracy, but a controlled speed improvement has not yet been established.

A joint-state statistical baseline has not been implemented. Such a baseline would provide a more controlled comparison by giving both the statistical and neural models access to the same previous-state information.

## Checkpoint reproduction

The trained model bundle contains:

- weights.msgpack
- manifest.json
- model_config.json
- vocabularies.json
- training_metrics.json
- dataset_split.json

The trained artifact is approximately 280 KiB uncompressed and is included under `artifacts/neural-v2/`. Artifact validation, public adapter loading and end-to-end music generation have been verified using this repository-contained checkpoint. The model can be loaded without retraining.

### Windows CPU installation

The existing ML optional dependency group requests CUDA
dependencies, which prevented installation on native Windows.

For CPU execution, install the base package and compatible
ML dependencies separately:

```powershell
python -m pip install -e .
python -m pip install "jax==0.12.1" "flax==0.12.12" "optax==0.2.9" "orbax-checkpoint==0.12.13" tqdm
$env:JAX_PLATFORMS = "cpu"
python -m pip check
```

Checkpoint loading and end-to-end generation were verified in a fresh repository checkout with a newly created Python virtual environment.

The clean-environment generation reproduced the original graph size, solver iteration count, convergence delta and generated note count without retraining.

### Run generation using the included checkpoint

The following command uses the included trained model without requiring retraining.

```powershell
python -m aimusic.app.cli generate --seed 42 --beats 8 --edo 12 --meter "4/4" --groove-family straight --prior-bundle --prior-bundle "artifacts/neural-v2" --prior-device cpu --lambda-data 1.0 --lambda-gttm 1.0 --out "outputs/neural-v2-test"
```

### Retraining from scratch

To reproduce the expanded training configuration, first extract the recorded dataset split from the evaluation report:

```powershell
python -c "import json; from pathlib import Path; p=Path('docs/req07-evaluation/comparison_v2_tuned.json'); Path('req07_dataset_split.json').write_text(json.dumps(json.loads(p.read_text(encoding='utf-8'))['dataset_split'], indent=2), encoding='utf-8')"
```

Configure CPU execution:

```powershell
$env:JAX_PLATFORMS = "cpu"
```

Train using the same POP909-CL MIDI corpus:

```powershell
python -m aimusic.ml.neural_corpus_train --midi-dir "..\POP909-CL-Dataset\POP909_chord_annotated" --output "..\neural_artifacts\neural-v2-reproduced" --all-files --preserve-split "req07_dataset_split.json" --epochs 30 --patience 4 --min-delta 0.001 --batch-size 128 --seed 42 --learning-rate 0.001
```

Create the artifact manifest:

```powershell
python -c "from aimusic.ml.neural_artifacts import create_manifest; create_manifest(r'..\neural_artifacts\neural-v2-reproduced')"
```

Validate the generated artifact:

```powershell
python -c "from aimusic.ml.neural_adapter import validate_neural_artifact; validate_neural_artifact(r'..\neural_artifacts\neural-v2-reproduced'); print('Artifact validation passed')"
```

Run music generation using the trained checkpoint:

```powershell
python -m aimusic.app.cli generate --seed 42 --beats 8 --edo 12 --meter "4/4" --groove-family straight --prior-bundle "..\neural_artifacts\neural-v2-reproduced" --prior-device cpu --lambda-data 1.0 --lambda-gttm 1.0 --out "..\neural_outputs\trained_v2_reproduced"
```

Reproduce the extended graph-level evaluation:

```powershell
python -m aimusic.ml.neural_compare --bundle-dir "..\neural_artifacts\neural-v2-reproduced" --midi-dir "..\POP909-CL-Dataset\POP909_chord_annotated" --output "..\neural_artifacts\comparison_v2_extended_reproduced.json" --tune-ngram --beats 16 --seeds 301 302 303 304 305 306 307 308 309 310 --lambda-data 1.0 --lambda-gttm 1.0
```



Reproduction requires the same corpus contents, annotation implementation and compatible dependency versions. Identical checkpoint hashes across different environments are not guaranteed.

The extracted expanded split preserves the training, validation and test assignments but does not separately identify the original ten held-out compositions. Reproducing the original-subset evaluation requires the original V1 dataset split.

### Clean-environment training reproduction

The full training procedure was successfully reproduced in a fresh repository checkout using a newly created Python virtual environment, JAX 0.12.1 and CPU execution.

The reproduced model matched the original V2 model in training history, validation results, held-out test metrics and excluded compositions.

Both trained weight files produced the identical SHA-256 hash:

`1a17d9117d3e875a12ea0b3f25e3560f7d47ba482e7cc0882674b572dfde4c91`

This confirms byte-for-byte reproducibility of the trained weights under the tested environment.

The reproduced training achieved:

- Best epoch: 9
- Early stopping epoch: 13
- Best validation NLL: 6.897245426183153
- Test NLL: 6.8294907094557775
- Test perplexity: 924.7197415128378
- Held-out transitions: 28,111

The reproduced checkpoint also passed artifact compatibility and integrity validation.

The reproduction used the complete expanded dataset split rather than the original V1 split. Consequently, the original ten-song subset evaluation was not separately reproduced.

The reproduction evidence is available in `docs/req07-evaluation/training_metrics_reproduced.json`.

These results establish reproducibility under the tested Windows CPU configuration, but do not guarantee identical results across different hardware platforms or dependency versions.