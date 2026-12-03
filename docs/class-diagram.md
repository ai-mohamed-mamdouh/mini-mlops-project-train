# Class Diagram

[System overview](system-overview.md) · [Component diagrams](component-diagram.md) · [Sequence diagrams](sequence-diagram.md)

The diagrams are split into focused views to avoid a single oversized class diagram. Only architecturally relevant members are shown. Dashed realization arrows indicate structural conformance to a Python protocol, not explicit inheritance. Dashed dependency arrows indicate use; solid arrows indicate stored references.

## 1. Pipeline and data preparation

```mermaid
classDiagram
    direction TB
    class ExperimentPipeline {
        +data_loader
        +splitter
        +pre_processor
        +model
        +training_workflow
        +evaluation_workflow
        +run()
    }
    class DatasetLoader {
        <<interface>>
        +load_data()
    }
    class DVCDatasetLoader {
        +repo
        +path
        +rev
        +remote
        +remote_url
        +load_data()
    }
    class LocalDatasetLoader {
        +data_path
        +load_data()
    }
    class SklearnWineDatasetLoader {
        +load_data()
    }
    class TrainTestSplitter {
        +test_size
        +random_state
        +split(X, y)
    }
    class PreprocessingStrategy {
        <<interface>>
        +create() BaseEstimator
    }
    class StandardScalerStrategy {
        +create() BaseEstimator
    }
    class TrainableModel {
        <<interface>>
        +fit(X_train, y_train, kwargs)
    }
    class TrainingWorkflow {
        +run(model, X_train, y_train) TrainableModel
    }
    class EvaluationWorkFlow {
        +run(model, X_test, y_test)
    }
    ExperimentPipeline --> DatasetLoader
    ExperimentPipeline --> TrainTestSplitter
    ExperimentPipeline --> PreprocessingStrategy
    ExperimentPipeline --> TrainableModel
    ExperimentPipeline --> TrainingWorkflow
    ExperimentPipeline --> EvaluationWorkFlow
    DatasetLoader <|.. DVCDatasetLoader
    DatasetLoader <|.. LocalDatasetLoader
    DatasetLoader <|.. SklearnWineDatasetLoader
    PreprocessingStrategy <|.. StandardScalerStrategy
    TrainingWorkflow ..> TrainableModel : fits
```

`TrainableModel` declares only `fit()` in the current code. Runtime evaluation also calls `predict()`, and the tracking decorator uses `get_params()`; those additional requirements are not represented by that protocol.

## 2. Model creation and loading

```mermaid
classDiagram
    direction TB
    class ModelFactory {
        -_models
        -_loaders
        +create(name, params)
        +load(source, params)
    }
    class ModelLoader {
        <<interface>>
        +load()
    }
    class LocalModelLoader {
        +path
        +load()
    }
    class MLflowModelLoader {
        +model_uri
        +load()
    }
    class LogisticRegression
    class LinearRegression
    class RandomForestClassifier
    ModelFactory ..> LogisticRegression : creates
    ModelFactory ..> LinearRegression : creates
    ModelFactory ..> RandomForestClassifier : creates
    ModelFactory ..> ModelLoader : selects
    ModelLoader <|.. LocalModelLoader
    ModelLoader <|.. MLflowModelLoader
```

The estimator classes are provided by scikit-learn, not custom implementations. The factory exposes local loading and linear regression, but the entry point only selects `new` or `mlflow`, and the built-in evaluation metrics are classification metrics.

## 3. Evaluation and metrics

```mermaid
classDiagram
    direction TB
    class EvaluationWorkFlow {
        +config
        +evaluator
        +metrics
        +run(model, X_test, y_test)
    }
    class TrainingConfig {
        +dataset_name
        +data_source
        +test_size
        +random_state
        +model_name
        +model_source
        +model_uri
        +model_params
        +preprocessing
        +metrics
        +artifact_dir
        +experiment_name
        +enable_tracking
        +from_dict(config_data)
    }
    class ModelEvaluator {
        +evaluate(y_true, y_pred, metrics)
    }
    class MetricFactory {
        -_metrics
        +create(metric_name) Metric
        +create_many(metric_names)
    }
    class Metric {
        <<interface>>
        +name
        +calculate(y_true, y_pred) float
    }
    class AccuracyMetric {
        +name
        +calculate(y_true, y_pred) float
    }
    class PrecisionMetric {
        +name
        +calculate(y_true, y_pred) float
    }
    class RecallMetric {
        +name
        +calculate(y_true, y_pred) float
    }
    class F1Metric {
        +name
        +calculate(y_true, y_pred) float
    }
    EvaluationWorkFlow --> TrainingConfig
    EvaluationWorkFlow --> ModelEvaluator
    EvaluationWorkFlow --> "0..*" Metric : stores
    ModelEvaluator ..> Metric : calculates
    MetricFactory ..> Metric : creates
    Metric <|.. AccuracyMetric
    Metric <|.. PrecisionMetric
    Metric <|.. RecallMetric
    Metric <|.. F1Metric
```

Metrics are constructed by the composition root, not by the evaluator. Precision, recall and F1 use weighted averaging.

## 4. Tracking and persistence adapters

```mermaid
classDiagram
    direction LR
    class ArtifactStore {
        <<interface>>
        +save_model(model, filename) Path
        +save_metadata(metadata, filename) Path
    }
    class LocalArtifactStore {
        +artifact_dir
        +save_model(model, filename) Path
        +save_metadata(metadata, filename) Path
    }
    class ExperimentTracker {
        <<interface>>
        +start_run(run_name) str
        +log_params(params)
        +log_metrics(metrics, step)
        +log_model(model, model_name)
        +log_artifact(local_path, artifact_path)
        +end_run(status)
    }
    class MLflowTracker {
        +start_run(run_name) str
        +log_params(params)
        +log_metrics(metrics, step)
        +log_model(model, model_name)
        +log_artifact(local_path, artifact_path)
        +end_run(status)
        -_serialize_params(params)
    }
    ArtifactStore <|.. LocalArtifactStore
    ExperimentTracker <|.. MLflowTracker
```

`experiment_tracker` is a function-based decorator, not a class. It accepts the `ExperimentTracker` and optional `ArtifactStore` protocols and wraps `ExperimentPipeline.run`; see the [tracking sequence](sequence-diagram.md#3-tracked-experiment).

## Source references

- [Data protocols](../src/mini_mlops/data/protocols.py) and [loaders](../src/mini_mlops/data/loader.py)
- [Model protocols](../src/mini_mlops/models/protocols.py) and [loaders](../src/mini_mlops/models/loader.py)
- [Preprocessing protocols](../src/mini_mlops/preprocessing/protocols.py) and [strategies](../src/mini_mlops/preprocessing/strategies.py)
- [Trainable model protocol](../src/mini_mlops/factories/protocols.py)
- [Evaluation protocols](../src/mini_mlops/evaluation/protocols.py) and [metrics](../src/mini_mlops/evaluation/metrics.py)
- [Adapter protocols](../src/mini_mlops/adapters/protocols.py)
