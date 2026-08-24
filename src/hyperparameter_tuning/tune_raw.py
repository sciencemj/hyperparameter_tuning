from pathlib import Path

import hydra
import mlflow
import optuna
import torch
from omegaconf import DictConfig, OmegaConf

from .data import get_dataloaders
from .engine import evaluate, train_one_epoch
from .model import CNN

# 콘솔 스크립트로 실행하면 hydra 가 상대 config_path 를 모듈 경로로 해석한다.
# __file__ 기준 절대경로로 주면 `python -m` 과 콘솔 스크립트 양쪽에서 동작한다.
CONF_DIR = str(Path(__file__).resolve().parents[2] / "conf")


def setup_mlflow(uri, experiment) -> None:
    """Point MLflow at the tracking server. No autolog - we log explicitly."""
    mlflow.set_tracking_uri(uri)
    mlflow.set_experiment(experiment)


@hydra.main(version_base=None, config_path=CONF_DIR, config_name="config")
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
        direction="maximize",
        pruner=pruner,
        study_name=cfg.optuna.study_raw,
        storage=cfg.optuna.storage,
        load_if_exists=True,
    )

    with mlflow.start_run(run_name=f"study: {cfg.optuna.study_raw}"):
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

        # trial 이 뽑은 batch_size 로 덮어쓴 사본을 만든다. cfg 원본은 건드리지 않는다.
        trial_cfg = OmegaConf.merge(cfg, {"data": {"batch_size": batch_size}})
        train_loader, val_loader, _ = get_dataloaders(cfg=trial_cfg)

        model = CNN(
            channels=channels,
            num_blocks=num_blocks,
            kernel_size=cfg.model.kernel_size,
            dropout=dropout,
            use_residual=use_residual,
            num_classes=cfg.model.num_classes,
        ).to(device)
        optimizer = torch.optim.Adam(params=model.parameters(), lr=lr)

        pruned = False
        with mlflow.start_run(nested=True, run_name=f"trial-{trial.number}"):
            params = {
                "channels": channels,
                "num_blocks": num_blocks,
                "kernel_size": cfg.model.kernel_size,
                "dropout": dropout,
                "use_residual": use_residual,
                "lr": lr,
                "batch_size": batch_size,
                "optimizer": "adam",
            }
            mlflow.log_params(params=params)

            for epoch in range(cfg.train.epochs):
                train_loss = train_one_epoch(
                    model=model, loader=train_loader, optimizer=optimizer, device=device
                )
                val_acc = evaluate(model=model, loader=val_loader, device=device)
                mlflow.log_metric("train_loss", train_loss, step=epoch)
                mlflow.log_metric("val_acc", val_acc, step=epoch)

                trial.report(val_acc, epoch)
                if trial.should_prune():
                    mlflow.set_tag("status", "pruned")
                    pruned = True
                    break

            if not pruned:
                mlflow.set_tag("status", "complete")

        # with 를 정상 종료시킨 뒤에 던진다. 안에서 던지면 run 이 FAILED 로 남는다.
        if pruned:
            raise optuna.TrialPruned()

        return val_acc

    return objective


if __name__ == "__main__":
    main()
