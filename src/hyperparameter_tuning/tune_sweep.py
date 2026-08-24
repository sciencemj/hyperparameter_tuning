"""W&B Sweeps 버전. optuna 를 쓰지 않는다 — 탐색을 W&B 서버가 한다."""

from pathlib import Path

import hydra
import lightning.pytorch as pl
import torch
import wandb
from lightning.pytorch.loggers import WandbLogger
from omegaconf import DictConfig, OmegaConf

from .data import get_dataloaders
from .model import CNN
from .tune_lightning import LitCNN

CONF_DIR = str(Path(__file__).resolve().parents[2] / "conf")

# optuna 의 trial.suggest_* 에 대응하는 부분. 코드가 아니라 선언적 설정이다.
SEARCH_SPACE = {
    "channels": {"values": [16, 32, 64]},
    "num_blocks": {"values": [2, 3]},
    "dropout": {"min": 0.0, "max": 0.5},
    "use_residual": {"values": [True, False]},
    "lr": {"distribution": "log_uniform_values", "min": 1e-4, "max": 1e-1},
    "batch_size": {"values": [64, 128, 256]},
}


@hydra.main(version_base=None, config_path=CONF_DIR, config_name="config")
def main(cfg: DictConfig) -> None:
    torch.manual_seed(cfg.seed)

    sweep_config = {
        "method": cfg.wandb.sweep_method,
        "metric": {"name": "val_acc", "goal": "maximize"},
        "parameters": SEARCH_SPACE,
        # optuna 의 MedianPruner 자리. 다만 판단을 W&B 서버가 하고 run 을 통째로 중단시킨다.
        "early_terminate": {"type": "hyperband", "min_iter": 2},
    }

    sweep_id = wandb.sweep(sweep_config, project=cfg.wandb.project)
    print(f"sweep_id = {sweep_id}")

    wandb.agent(sweep_id, function=build_train(cfg), count=cfg.wandb.sweep_count)


def build_train(cfg):
    def train():
        # agent 가 고른 파라미터가 wandb.config 로 들어온다. optuna 의 trial 객체 자리.
        run = wandb.init()
        params = wandb.config

        trial_cfg = OmegaConf.merge(cfg, {"data": {"batch_size": params.batch_size}})
        train_loader, val_loader, _ = get_dataloaders(cfg=trial_cfg)

        model = CNN(
            channels=params.channels,
            num_blocks=params.num_blocks,
            kernel_size=cfg.model.kernel_size,
            dropout=params.dropout,
            use_residual=params.use_residual,
            num_classes=cfg.model.num_classes,
        )
        trainer = pl.Trainer(
            max_epochs=cfg.train.epochs,
            # agent 가 이미 만든 run 을 넘긴다. 안 넘기면 run 이 두 개 생긴다.
            logger=WandbLogger(experiment=run),
            enable_checkpointing=False,
            enable_progress_bar=False,
            log_every_n_steps=20,
        )

        try:
            trainer.fit(LitCNN(model, lr=params.lr), train_loader, val_loader)
        finally:
            wandb.finish()

    return train


if __name__ == "__main__":
    main()
