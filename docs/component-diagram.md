# Component Diagram

[System overview](system-overview.md) · [Class diagrams](class-diagram.md) · [Sequence diagrams](sequence-diagram.md)

## Application structure

The entry point is the composition root: it constructs concrete dependencies and supplies them to the workflows. The experiment pipeline coordinates the five execution stages; the optional tracking decorator handles run lifecycle and persistence outside the core pipeline.

```mermaid
flowchart TB
    ConfigFile[Training JSON and environment] --> Main[main.py - Composition Root]
    Main --> Config[Configuration Loader]
    Config --> TrainingConfig[TrainingConfig]
    Main --> MF[ModelFactory]
    Main --> Metrics[MetricFactory]
    Main --> P[ExperimentPipeline]
    Main -.->|Optional wrapper| Decorator[experiment_tracker]
    Decorator -->|Invokes run| P
    subgraph Core[Experiment execution]
        P --> Data[DatasetLoader]
        P --> Split[TrainTestSplitter]
        P --> Prep[PreprocessingStrategy]
        P --> Train[TrainingWorkflow]
        P --> Eval[EvaluationWorkFlow]
        P -->|Receives estimator| Model[scikit-learn estimator]
        Train -->|fit| Model
        Eval -->|predict| Model
        Eval --> Evaluator[ModelEvaluator]
        Evaluator --> Metric[Metric implementations]
    end
    MF -->|Creates or loads| Model
    Metrics -->|Creates configured metrics| Metric
    Data -.-> DVC[DVCDatasetLoader]
    Prep -.-> Scaler[StandardScalerStrategy]
    subgraph Infra[Infrastructure adapters]
        Decorator --> Tracker[MLflowTracker]
        Decorator --> Store[LocalArtifactStore]
        MF --> Loader[Model loaders]
    end
    DVC --> DVCRemote[(DVC repository and remote)]
    Tracker --> MLflow[(MLflow service)]
    Loader -->|MLflow model loading| MLflow
    Loader -->|Local loading capability| Disk[(Filesystem)]
    Store --> Disk
```

Solid arrows show use or creation dependencies, not execution order. Dashed arrows denote implementation selection or optional wrapping. The local model loader exists at factory level but is not selected by the current entry point.

## Responsibilities

| Component | Responsibility |
| --- | --- |
| `main.py` | Configures logging, reads environment and composes dependencies. |
| `config` | Reads JSON and validates the `TrainingConfig` dataclass. |
| `data` | Loads feature and target data; creates a stratified split. |
| `preprocessing` | Provides the scaler via a strategy contract. |
| `factories` | Selects estimator classes, model loaders and metrics. |
| `models` | Loads persisted estimators via Joblib or MLflow. |
| `workflows` | Coordinates data preparation, fit and held-out evaluation. |
| `evaluation` | Computes named scores using metric implementations. |
| `adapters` | Provides MLflow and filesystem integrations behind protocols. |
| `utils.decorators` | Wraps execution with tracking, artifact persistence and final run status. |

## Data flow

```mermaid
flowchart LR
    CSV[DVC CSV] --> Load[Load features X and target y]
    Load --> Split[Stratified train-test split]
    Split --> Train[Training features and labels]
    Split --> Test[Test features and labels]
    Train --> Fit[Fit and transform training features]
    Fit -.->|Fitted scaler| Transform[Transform test features]
    Test --> Transform
    Fit --> Training[Fit estimator]
    Train -->|Training labels| Training
    Training -->|Fitted estimator| Predict[Predict test labels]
    Transform --> Predict
    Predict --> Score[Calculate metrics]
    Test -->|True labels| Score
    Training --> Result[Estimator and metric dictionary]
    Score --> Result
    Result -->|If tracking enabled| Persist[Log and persist results]
```

The split is performed before fitting the scaler, and the scaler is fitted on training features only. The training and evaluation stages do not write artifacts themselves. The pipeline returns the estimator and results; the decorator consumes those outputs when tracking is enabled.

## Design patterns

| Pattern | Implementation |
| --- | --- |
| Composition root and dependency injection | `main()` constructs dependencies and injects them into `ExperimentPipeline` and `EvaluationWorkFlow`. |
| Strategy | `PreprocessingStrategy` abstracts scaler creation. |
| Factory | `ModelFactory` and `MetricFactory` centralize object selection. |
| Adapter | `MLflowTracker`, `LocalArtifactStore` and model loaders encapsulate external integrations. |
| Decorator | `experiment_tracker` adds cross-cutting tracking behavior without modifying pipeline logic. |
| Structural typing | Python protocols define the expected component behavior without requiring explicit inheritance. |

## Source references

[Entry point](../src/mini_mlops/main.py) · [Pipeline](../src/mini_mlops/workflows/experiment_pipeline.py) · [Decorator](../src/mini_mlops/utils/decorators.py) · [Model factory](../src/mini_mlops/factories/model_factory.py) · [Metric factory](../src/mini_mlops/factories/metric_factory.py)
