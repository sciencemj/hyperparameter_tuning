"""Weights & Biases + Lightning 버전. tune_lightning.py 에서 로거만 바꾼 것."""

from pathlib import Path

import hydra
import lightning.pytorch as pl
import optuna
import torch
import wandb
from lightning.pytorch.loggers import WandbLogger
from omegaconf import DictConfig, OmegaConf
from optuna_integration.pytorch_lightning import PyTorchLightningPruningCallback

from .data import get_dataloaders
from .model import CNN
from .tune_lightning import LitCNN  # 모델 래퍼는 그대로 재사용

CONF_DIR = str(Path(__file__).resolve().parents[2] / "conf")


@hydra.main(version_base=None, config_path=CONF_DIR, config_name="config")
def main(cfg: DictConfig) -> None:
    torch.manual_seed(cfg.seed)

    pruner = optuna.pruners.MedianPruner(
        n_startup_trials=cfg.optuna.n_startup_trials,
        n_warmup_steps=cfg.optuna.n_warmup_steps,
    )
    study = optuna.create_study(
        direction="maximize",
        pruner=pruner,
        study_name=cfg.optuna.study_wandb,
        storage=cfg.optuna.storage,
        load_if_exists=True,
    )
    study.optimize(build_objective(cfg), n_trials=cfg.optuna.n_trials)

    print(study.best_params, study.best_value)


def build_objective(cfg):
    def objective(trial: optuna.Trial):
        params = {
            "channels": trial.suggest_categorical("channels", [16, 32, 64]),
            "num_blocks": trial.suggest_int("num_blocks", 2, 3),
            "dropout": trial.suggest_float("dropout", 0.0, 0.5),
            "use_residual": trial.suggest_categorical("use_residual", [True, False]),
            "lr": trial.suggest_float("lr", 1e-4, 1e-1, log=True),
            "batch_size": trial.suggest_categorical("batch_size", [64, 128, 256]),
        }

        trial_cfg = OmegaConf.merge(cfg, {"data": {"batch_size": params["batch_size"]}})
        train_loader, val_loader, _ = get_dataloaders(cfg=trial_cfg)

        # group 이 mlflow 의 parent run 역할을 한다. 같은 group 의 run 이 UI 에서 묶인다.
        logger = WandbLogger(
            project=cfg.wandb.project,
            name=f"trial-{trial.number}",
            group=cfg.optuna.study_wandb,
            offline=cfg.wandb.offline,
        )
        logger.log_hyperparams(params)

        model = CNN(
            channels=params["channels"],
            num_blocks=params["num_blocks"],
            kernel_size=cfg.model.kernel_size,
            dropout=params["dropout"],
            use_residual=params["use_residual"],
            num_classes=cfg.model.num_classes,
        )
        trainer = pl.Trainer(
            max_epochs=cfg.train.epochs,
            logger=logger,
            callbacks=[PyTorchLightningPruningCallback(trial, "val_acc")],
            enable_checkpointing=False,
            enable_progress_bar=False,
            log_every_n_steps=20,
        )

        try:
            trainer.fit(LitCNN(model, lr=params["lr"]), train_loader, val_loader)
            return trainer.callback_metrics["val_acc"].item()
        finally:
            # WandbLogger 는 스스로 run 을 안 닫는다.
            # 안 닫으면 다음 trial 이 같은 run 에 이어서 쌓인다. pruning 예외 때도 닫아야 한다.
            wandb.finish()

    return objective


if __name__ == "__main__":
    main()
