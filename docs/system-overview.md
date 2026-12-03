# System Overview

[Component diagrams](component-diagram.md) · [Class diagrams](class-diagram.md) · [Sequence diagrams](sequence-diagram.md)

## Purpose and scope

Mini MLOps is a configuration-driven Python application for running a single machine-learning training and evaluation experiment. It separates model selection, dataset access, preprocessing, training, evaluation and experiment tracking. The application can run locally or as a one-shot Docker Compose service.

This document describes the training repository's `main` branch. An inference API, automated model promotion and a cloud deployment are outside the implemented scope shown here.

## System context

```mermaid
flowchart LR
    Engineer[ML Engineer] -->|Starts experiment and supplies configuration| App[Mini MLOps Training System]
    App -->|Reads dataset at selected revision| DVC[DVC Data Registry]
    App -->|Loads existing model by URI when configured| MLflow[MLflow Tracking and Model Registry]
    App -->|Logs experiment and trained model when enabled| MLflow
    App -->|Writes model and metadata when tracking is enabled| FS[(Local Artifact Directory)]
    App -->|Reports evaluation metrics| Engineer
    Engineer -->|Reviews experiment runs| MLflow
```

## Runtime architecture

```mermaid
flowchart TB
    Operator[ML Engineer]
    Config[JSON training configuration and environment]
    Registry[DVC repository]
    Remote[(DVC remote storage)]
    subgraph Compose[Docker Compose deployment]
        direction TB
        Training[training service - Python application]
        Tracking[mlflow service - HTTP port 5000]
        Training -->|MLflow client requests| Tracking
    end
    subgraph Persistent[Persistent storage]
        DB[(SQLite backend)]
        MLArtifacts[(MLflow artifact files)]
        LocalArtifacts[(Local model and metadata)]
    end
    Operator -->|Starts training| Training
    Config -->|Read-only configuration mount| Training
    Training -->|Reads selected revision| Registry
    Training -->|Read-only DVC mount| Remote
    Tracking --> DB
    Tracking --> MLArtifacts
    Training -->|Writable artifact mount| LocalArtifacts
    Operator -->|Localhost port 5000| Tracking
```

The Compose training service waits for MLflow's health check, uses `http://mlflow:5000`, mounts the configuration and DVC storage read-only, and mounts the local artifact directory read/write. The MLflow service persists its SQLite database and served artifacts in the `mlartifacts` named volume. Its published UI port is bound to localhost. The diagram depicts the Compose configuration, not a guarantee that every external dependency or configured registry alias exists.

## Inputs and outputs

| Input | Role |
| --- | --- |
| `configs/training.json` | Model source, model name and parameters, split settings, metric names and tracking flag |
| Environment variables | Configuration path, DVC repository/path/revision/remote, MLflow connection and local artifact location |
| DVC dataset | CSV containing feature columns and a `target` column |
| MLflow model URI | Optional existing scikit-learn model to load before fitting |

| Output | Condition |
| --- | --- |
| Trained estimator and metric dictionary | Returned by the pipeline on success |
| Console logs | Evaluation results and progress |
| MLflow run, parameters, metrics and logged model | Tracking enabled |
| `wine_experiment.joblib` and `wine_experiment.json` | Tracking enabled and local artifact writes succeed |

## Implementation boundaries

- The current entry point wires the DVC dataset loader and the standard scaler; alternate dataset loaders exist but are not selected by `main()`.
- Model selection supports creating a new estimator or loading one from MLflow at the entry point. Loaded estimators are fitted again by the training workflow.
- The checked-in configuration selects the MLflow source with `models:/try_registry@champion`. This alias must already exist; logging a model does not itself create or promote a registered version in this code.
- Model persistence currently saves the estimator, not the fitted preprocessing transformer. A downstream consumer must not assume the artifact performs raw-feature preprocessing.

## Source references

- [Application entry point](../src/mini_mlops/main.py)
- [Training configuration](../configs/training.json)
- [Docker Compose](../docker-compose.yml)
- [Pipeline](../src/mini_mlops/workflows/experiment_pipeline.py)
- [Tracking decorator](../src/mini_mlops/utils/decorators.py)
