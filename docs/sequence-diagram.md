# Sequence Diagram

[System overview](system-overview.md) · [Component diagrams](component-diagram.md) · [Class diagrams](class-diagram.md)

## 1. Application bootstrap and model selection

```mermaid
sequenceDiagram
    actor E as ML Engineer
    participant M as main()
    participant C as Config Loader
    participant F as ModelFactory
    participant L as MLflowModelLoader
    participant R as MLflow
    participant MF as MetricFactory
    participant P as ExperimentPipeline
    participant D as Tracking Decorator
    E->>M: Start application
    M->>M: Setup logging and load environment
    M->>C: load_training_config(path)
    C-->>M: Validated TrainingConfig
    M->>M: Construct DVC loader, splitter and scaler strategy
    alt model_source is mlflow
        M->>F: load(source, model_uri)
        F->>L: Construct loader and call load()
        L->>R: sklearn.load_model(model_uri)
        R-->>L: Existing estimator
        L-->>F: Estimator
        F-->>M: Estimator
    else model_source is new
        M->>F: create(model_name, model_params)
        F-->>M: New estimator
    else Unsupported model source
        M-->>E: Raise ValueError
    end
    M->>MF: create_many(config.metrics)
    MF-->>M: Metric instances
    M->>M: Construct evaluator and workflows
    M->>P: Inject dependencies
    alt Tracking enabled
        M->>M: Construct MLflowTracker and LocalArtifactStore
        M->>D: Wrap pipeline.run
        D-->>M: Wrapped callable
        M->>D: Execute callable
        D->>P: run()
        P-->>D: Model and metric results
        D-->>M: Model and metric results
    else Tracking disabled
        M->>P: run()
        P-->>M: Model and metric results
    end
    M-->>E: Log evaluation results
```

The existing-model branch runs before `MLflowTracker` is constructed. The MLflow model-loading call must therefore already be able to resolve the configured URI (for example through `MLFLOW_TRACKING_URI`). Unsupported sources abort startup; the remaining diagram represents successful model selection.

## 2. Training and evaluation pipeline

```mermaid
sequenceDiagram
    participant C as Caller
    participant P as ExperimentPipeline
    participant L as DVCDatasetLoader
    participant DVC as DVC Registry and Remote
    participant S as TrainTestSplitter
    participant PS as StandardScalerStrategy
    participant SC as StandardScaler
    participant T as TrainingWorkflow
    participant Model as Estimator
    participant E as EvaluationWorkFlow
    participant EV as ModelEvaluator
    participant Metric as Metric
    C->>P: run()
    P->>L: load_data()
    L->>DVC: Open dataset by path, repo and revision
    DVC-->>L: CSV stream
    L->>L: Parse CSV and separate target
    L-->>P: X, y
    P->>S: split(X, y)
    S-->>P: X_train, X_test, y_train, y_test
    P->>PS: create()
    PS-->>P: StandardScaler instance
    P->>SC: fit_transform(X_train)
    SC-->>P: Scaled training features
    P->>SC: transform(X_test)
    SC-->>P: Scaled test features
    P->>T: run(model, X_train, y_train)
    T->>Model: fit(X_train, y_train)
    Model-->>T: Fit completes
    T-->>P: Fitted estimator
    P->>E: run(model, X_test, y_test)
    E->>Model: predict(X_test)
    Model-->>E: y_pred
    E->>EV: evaluate(y_test, y_pred, metrics)
    loop Each configured metric
        EV->>Metric: calculate(y_test, y_pred)
        Metric-->>EV: Score
    end
    EV-->>E: Metric dictionary
    E-->>P: Metric dictionary
    P-->>C: Fitted estimator and metric dictionary
```

The same fitted scaler transforms the test features without learning from them. The estimator is fitted whether it was newly created or loaded. The pipeline updates its progress bar across five stages.

## 3. Tracked experiment

```mermaid
sequenceDiagram
    participant M as main()
    participant W as Decorator Wrapper
    participant T as MLflowTracker
    participant ML as MLflow Server
    participant P as ExperimentPipeline
    participant S as LocalArtifactStore
    participant FS as Filesystem
    M->>W: Execute wrapped run()
    W->>T: start_run(run_name)
    T->>ML: Start run
    ML-->>T: Active run ID
    T-->>W: Run ID
    Note over W: Initialize status to FAILED
    W->>P: run()
    alt Pipeline and persistence succeed
        P-->>W: Model and metric results
        W->>W: Read model parameters and config
        W->>T: log_params(model parameters)
        T->>ML: Log serialized parameters
        W->>T: log_params(config)
        T->>ML: Log serialized configuration
        W->>T: log_metrics(results)
        T->>ML: Log scores
        W->>T: log_model(model, model_name)
        T->>ML: Log scikit-learn model
        opt Local artifact store supplied
            W->>S: save_model(model, filename)
            S->>FS: Write Joblib artifact
            W->>S: save_metadata(metadata, filename)
            S->>FS: Write JSON metadata
        end
        Note over W: Set status to FINISHED
    else Pipeline, logging or persistence raises
        Note over W: Status remains FAILED
    end
    W->>T: end_run(status) in finally
    T->>ML: End run with status
    alt Success
        W-->>M: Model and metric results
    else Failure
        W-->>M: Propagate exception
    end
```

The wrapper starts the run before entering its `try/finally`; a failure in `start_run()` therefore does not enter the cleanup block. After a run starts, exceptions from training or persistence lead to a failed status and propagate to the caller, assuming cleanup itself succeeds. Writes and MLflow logging are not transactional; partial outputs may remain after failure. Tracking disabled bypasses this entire wrapper, including local artifact persistence.

## Source references

[Entry point](../src/mini_mlops/main.py) · [Pipeline](../src/mini_mlops/workflows/experiment_pipeline.py) · [Training workflow](../src/mini_mlops/workflows/train_workflow.py) · [Evaluation workflow](../src/mini_mlops/workflows/evaluation_workflow.py) · [Tracking decorator](../src/mini_mlops/utils/decorators.py) · [MLflow adapter](../src/mini_mlops/adapters/experiment_trackers.py)
