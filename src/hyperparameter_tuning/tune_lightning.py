from pathlib import Path

import hydra
import lightning.pytorch as pl
import mlflow
import optuna
import torch
import torch.nn.functional as F
from lightning.pytorch.loggers import MLFlowLogger
from omegaconf import DictConfig, OmegaConf
from optuna_integration.pytorch_lightning import PyTorchLightningPruningCallback

from .data import get_dataloaders
from .model import CNN

# 콘솔 스크립트로 실행하면 hydra 가 상대 config_path 를 모듈 경로로 해석한다.
# __file__ 기준 절대경로로 주면 `python -m` 과 콘솔 스크립트 양쪽에서 동작한다.
CONF_DIR = str(Path(__file__).resolve().parents[2] / "conf")


class LitCNN(pl.LightningModule):
    def __init__(self, net: CNN, lr: float):
        super().__init__()
        self.net = net
        self.lr = lr

    def forward(self, x):
        return self.net(x)

    def training_step(self, batch, batch_idx):
        x, y = batch
        y_hat = self(x)
        loss = F.cross_entropy(y_hat, y)
        self.log("train_loss", loss)
        return loss  # 반환하지 않으면 Lightning 이 backward/step 을 건너뛴다

    def validation_step(self, batch, batch_idx):
        x, y = batch
        y_hat = self(x)
        val_acc = y_hat.argmax(dim=1).eq(y).float().mean()  # 개수가 아니라 비율
        self.log("val_acc", val_acc)

    def configure_optimizers(self):
        return torch.optim.Adam(self.parameters(), self.lr)


def setup_mlflow(uri, experiment) -> None:
    """Point MLflow at the tracking server. No autolog - we log explicitly."""
    mlflow.set_tracking_uri(uri)
    mlflow.set_experiment(experiment)


@hydra.main(version_base=None, config_path=CONF_DIR, config_name="config")
def main(cfg: DictConfig) -> None:
    torch.manual_seed(cfg.seed)
    setup_mlflow(cfg.mlflow.tracking_uri, cfg.mlflow.experiment)

    pruner = optuna.pruners.MedianPruner(
        n_startup_trials=cfg.optuna.n_startup_trials,
        n_warmup_steps=cfg.optuna.n_warmup_steps,
    )
    study = optuna.create_study(
        direction="maximize",
        pruner=pruner,
        study_name=cfg.optuna.study_lightning,
        storage=cfg.optuna.storage,
        load_if_exists=True,
    )

    with mlflow.start_run(run_name=f"study: {cfg.optuna.study_lightning}") as parent:
        study.optimize(
            build_objective(cfg, parent.info.run_id), n_trials=cfg.optuna.n_trials
        )
        mlflow.log_params(study.best_params)
        mlflow.log_metric("best_val_acc", study.best_value)

    print(study.best_params, study.best_value)


def build_objective(cfg, parent_run_id):
    def objectives(trial: optuna.Trial):
        channels = trial.suggest_categorical("channels", [16, 32, 64])
        num_blocks = trial.suggest_int("num_blocks", 2, 3)
        dropout = trial.suggest_float("dropout", 0.0, 0.5)
        use_residual = trial.suggest_categorical("use_residual", [True, False])
        lr = trial.suggest_float("lr", 1e-4, 1e-1, log=True)
        batch_size = trial.suggest_categorical("batch_size", [64, 128, 256])

        # trial 이 뽑은 batch_size 로 덮어쓴 사본을 만든다. cfg 원본은 건드리지 않는다.
        trial_cfg = OmegaConf.merge(cfg, {"data": {"batch_size": batch_size}})
        train_loader, val_loader, _ = get_dataloaders(cfg=trial_cfg)

        logger = MLFlowLogger(
            experiment_name=cfg.mlflow.experiment,
            tracking_uri=cfg.mlflow.tracking_uri,
            run_name=f"trial-{trial.number}",
            # MLFlowLogger 는 MlflowClient 로 run 을 직접 만들어서 fluent API 의
            # active run 을 못 본다. 부모 태그를 손으로 붙여야 nested 가 된다.
            tags={"mlflow.parentRunId": parent_run_id},
        )
        trainer = pl.Trainer(
            max_epochs=cfg.train.epochs,
            logger=logger,
            callbacks=[PyTorchLightningPruningCallback(trial, "val_acc")],
            enable_checkpointing=False,
            log_every_n_steps=20,
            enable_progress_bar=False,
        )
        model = CNN(
            channels=channels,
            num_blocks=num_blocks,
            kernel_size=cfg.model.kernel_size,
            dropout=dropout,
            use_residual=use_residual,
            num_classes=cfg.model.num_classes,
        )
        lit_model = LitCNN(model, lr=lr)
        trainer.fit(lit_model, train_loader, val_loader)
        return trainer.callback_metrics["val_acc"].item()

    return objectives


if __name__ == "__main__":
    main()
