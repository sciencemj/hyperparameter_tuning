import mlflow

MLFLOW_TRACKING_URI = "http://127.0.0.1:5001"
MLFLOW_EXPERIMENT = "hyperparameter-tuning"


def setup_mlflow() -> None:
    """Point MLflow at the tracking server and turn on autologging."""
    mlflow.set_tracking_uri(MLFLOW_TRACKING_URI)
    mlflow.set_experiment(MLFLOW_EXPERIMENT)
    # mlflow.autolog()


def main() -> None:
    setup_mlflow()
    print("Hello from hyperparameter-tuning!")
