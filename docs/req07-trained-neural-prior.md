# REQ-07 — Trained Neural Symbolic Prior

## Overview

This implementation replaces placeholder neural transition scoring with a trained factorized neural model integrated into the existing music generation pipeline.

## Implementation

- Flax-based neural transition model with learned embeddings, two hidden layers and eight factorized output heads.
- Production inference adapter supporting deterministic scoring, batching, bounded LRU caching and explicit device configuration.
- Checkpoint restoration with SHA-256 artifact verification and compatibility checks.
- Validation of EDO, vocabulary mappings, factorization mode, context length and batch capabilities.
- Explicit distinction between neutral scoring and unavailable-model fallback.
- Model provenance and runtime configuration recorded in generation manifests.
- Neural model internals remain outside the planning and graph modules.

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

## Evaluation

| Model | Test NLL | Perplexity |
|---|---:|---:|
| NeuralPrior | 6.8295 | 924.72 |
| NGramPrior | 7.6259 | 2,050.54 |
| Uniform reference | 15.6390 | 6,193,152 |

The trained neural model achieved approximately 10.44% lower negative log-likelihood and 54.90% lower perplexity than the validation-tuned NGramPrior.

NullPrior was retained as a neutral algorithmic baseline for graph-level evaluation rather than treated as a normalized probability model.

Graph-level ablations evaluated convergence, chord diversity, chord-change rate, tension alignment, graph size and planning runtime.

## Statistical baseline optimization

The comparison NGramPrior uses vectorized transition counting, precomputed log-probability tables and count-dependent weighted interpolation between unigram and bigram probabilities.

A validation search over 24 smoothing and backoff configurations selected alpha=0.1 and strength=20.

## Structural scoring

Six combinations of learned and algorithmic scoring weights were evaluated using separate validation and evaluation seeds.

Although lambda_data=2.0 and lambda_gttm=1.0 performed best during validation, the improvement did not generalize to independent evaluation seeds. The original 1.0/1.0 configuration is therefore retained as the recommended experimental setting.

## Verification

- 454 automated tests passed.
- 95 subtests passed.
- 16 dedicated neural acceptance and optimization tests passed.
- Implementation-specific Flake8 checks passed.
- Git whitespace checks passed.
- The expanded checkpoint successfully generated score JSON, multitrack MIDI, generation manifests and render packages.

## Scope and remaining considerations

The implementation supports first-order structural context and float32 inference. CPU execution has been verified; GPU execution remains unverified.

The existing corpus annotation procedure uses heuristic musical labels. Expert annotation integration and longer-context neural architectures are outside the current REQ-07 implementation.

Inference optimizations preserve numerical scoring accuracy, but a controlled speed improvement has not yet been established.