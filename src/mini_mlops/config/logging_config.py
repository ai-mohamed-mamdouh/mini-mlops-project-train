import logging


def setup_logging() -> None:
    logging.basicConfig(
        level=logging.WARNING,
        format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
    )

    logging.getLogger("mini_mlops").setLevel(logging.INFO)
    logging.getLogger("__main__").setLevel(logging.INFO)

    # Suppress third-party logs
    for library in ["mlflow", "asyncssh", "dulwich", "scmrepo", "dvc"]:
        logging.getLogger(library).setLevel(logging.ERROR)

    # Enable DVC progress bar
    logging.getLogger("dvc.progress").setLevel(logging.INFO)
