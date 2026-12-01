from tqdm import tqdm

from mini_mlops.data.protocols import DatasetLoader
from mini_mlops.data.splitter import TrainTestSplitter
from mini_mlops.factories.protocols import TrainableModel
from mini_mlops.preprocessing.protocols import PreprocessingStrategy


class ExperimentPipeline:
    """Orchestrate the end-to-end machine learning experiment."""

    def __init__(
        self,
        data_loader: DatasetLoader,
        splitter: TrainTestSplitter,
        pre_processor: PreprocessingStrategy,
        model: TrainableModel,
        training_workflow,
        evaluation_workflow,
    ):
        self.data_loader = data_loader
        self.splitter = splitter
        self.pre_processor = pre_processor
        self.model = model
        self.training_workflow = training_workflow
        self.evaluation_workflow = evaluation_workflow

    def run(self):
        """Execute the training and evaluation pipeline."""

        with tqdm(
            total=5,
            desc="Training Pipeline",
            unit="stage",
            leave=True,
            dynamic_ncols=True,
        ) as progress:
            # Load dataset
            progress.set_description("Loading dataset")
            X, y = self.data_loader.load_data()
            progress.update(1)

            # Split dataset
            progress.set_description("Splitting dataset")
            X_train, X_test, y_train, y_test = self.splitter.split(X, y)
            progress.update(1)

            # Preprocessing
            progress.set_description("Preprocessing")
            processor = self.pre_processor.create()

            X_train = processor.fit_transform(X_train)
            X_test = processor.transform(X_test)
            progress.update(1)

            # Training
            progress.set_description("Training model")
            model = self.training_workflow.run(self.model, X_train, y_train)
            progress.update(1)

            # Evaluation
            progress.set_description("Evaluating model")
            results = self.evaluation_workflow.run(model, X_test, y_test)
            progress.set_description("Training completed")
            progress.update(1)

        return model, results
