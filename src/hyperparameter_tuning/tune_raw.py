import hydra
import mlflow
import optuna
import torch
from omegaconf import DictConfig

from .data import get_dataloaders
from .engine import evaluate, train_one_epoch
from .model import CNN


def setup_mlflow(uri, experiment) -> None:
    """Point MLflow at the tracking server and turn on autologging."""
    mlflow.set_tracking_uri(uri)
    mlflow.set_experiment(experiment)


@hydra.main(version_base=None, config_path="../../conf", config_name="config")
def main(cfg: DictConfig) -> None:
    torch.manual_seed(cfg.seed)
    device = torch.device(
        "cuda"
        if torch.cuda.is_available()
        else "mps"
        if torch.backends.mps.is_available()
        else "cpu"
    )
    setup_mlflow(cfg.mlflow.tracking_uri, cfg.mlflow.experiment)

    pruner = optuna.pruners.MedianPruner(
        n_startup_trials=cfg.optuna.n_startup_trials,
        n_warmup_steps=cfg.optuna.n_warmup_steps,
    )
    study = optuna.create_study(
        direction="maximize", pruner=pruner, study_name=cfg.optuna.study_name
    )

    with mlflow.start_run(run_name=f"study: {cfg.optuna.study_name}"):
        study.optimize(build_objective(cfg, device), n_trials=cfg.optuna.n_trials)
        mlflow.log_params(study.best_params)
        mlflow.log_metric("best_val_acc", study.best_value)

    print(study.best_params, study.best_value)


def build_objective(cfg, device):
    def objective(trial: optuna.Trial):
        channels = trial.suggest_categorical("channels", [16, 32, 64])
        num_blocks = trial.suggest_int("num_blocks", 2, 3)
        dropout = trial.suggest_float("dropout", 0.0, 0.5)
        use_residual = trial.suggest_categorical("use_residual", [True, False])
        lr = trial.suggest_float("lr", 1e-4, 1e-1, log=True)
        batch_size = trial.suggest_categorical("batch_size", [64, 128, 256])

        train_loader, val_loader, _ = get_dataloaders(cfg=cfg)
        model = CNN(
            channels=channels,
            num_blocks=num_blocks,
            kernel_size=cfg.model.kernel_size,
            dropout=dropout,
            use_residual=use_residual,
            num_classes=cfg.model.num_classes,
        ).to(device)
        optimizer = torch.optim.Adam(params=model.parameters(), lr=lr)

        with mlflow.start_run(nested=True, run_name=f"trial-{trial.number}"):
            params = {
                "channels": channels,
                "num_blocks": num_blocks,
                "dropout": dropout,
                "use_residual": use_residual,
                "lr": lr,
                "batch_size": batch_size,
                "optimizer": "adam",
            }
            mlflow.log_params(params=params)

            for epoch in range(cfg.train.epochs):
                train_one_epoch(
                    model=model, loader=train_loader, optimizer=optimizer, device=device
                )
                val_acc = evaluate(model=model, loader=val_loader, device=device)
                mlflow.log_metric("val_acc", val_acc, step=epoch)

                trial.report(val_acc, epoch)
                if trial.should_prune():
                    mlflow.set_tag("status", "prune")
                    raise optuna.TrialPruned()

            mlflow.set_tag("status", "complete")
            return val_acc

    return objective


if __name__ == "__main__":
    main()
