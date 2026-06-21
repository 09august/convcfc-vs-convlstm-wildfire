import os
import sys
from pathlib import Path

import torch
import torch.utils.data.dataset as torch_dataset
import wandb
from pytorch_lightning.cli import LightningCLI
from pytorch_lightning.utilities import rank_zero_only

PROJECT_ROOT = Path(__file__).resolve().parents[1]
WILDFIRE_SRC = PROJECT_ROOT / "WildfireSpreadTS" / "src"
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))
if str(WILDFIRE_SRC) not in sys.path:
    sys.path.append(str(WILDFIRE_SRC))

if not hasattr(torch_dataset, "T_co") and hasattr(torch_dataset, "_T_co"):
    torch_dataset.T_co = torch_dataset._T_co

from dataloader.FireSpreadDataModule import FireSpreadDataModule  # noqa: E402
from dataloader.FireSpreadDataset import FireSpreadDataset  # noqa: E402
from models import (  # noqa: F401,E402
    BaseModel,
    CfCLightning,
    ConvCfCLightning,
    ConvLSTMLightning,
)

os.environ["HDF5_USE_FILE_LOCKING"] = "FALSE"
torch.set_float32_matmul_precision("high")


class WildfireLightningCLI(LightningCLI):
    def add_arguments_to_parser(self, parser):
        parser.link_arguments("trainer.default_root_dir", "trainer.logger.init_args.save_dir")
        parser.link_arguments("model.class_path", "trainer.logger.init_args.name")
        parser.add_argument("--do_train", type=bool)
        parser.add_argument("--do_test", type=bool)
        parser.add_argument("--ckpt_path", type=str, default=None)

    def before_instantiate_classes(self):
        n_features = FireSpreadDataset.get_n_features(
            self.config.data.n_leading_observations,
            self.config.data.features_to_keep,
            self.config.data.remove_duplicate_features,
        )
        self.config.model.init_args.n_channels = n_features

    def before_fit(self):
        self.wandb_setup()

    def before_test(self):
        self.wandb_setup()

    @rank_zero_only
    def wandb_setup(self):
        if wandb.run is None:
            return
        config_file_name = os.path.join(wandb.run.dir, "cli_config.yaml")
        cfg_string = self.parser.dump(self.config, skip_none=False)
        with open(config_file_name, "w", encoding="utf-8") as f:
            f.write(cfg_string)
        wandb.save(config_file_name, policy="now", base_path=wandb.run.dir)
        wandb.define_metric("train_loss_epoch", summary="min")
        wandb.define_metric("val_loss", summary="min")
        wandb.define_metric("train_f1_epoch", summary="max")
        wandb.define_metric("val_f1", summary="max")


def main():
    cli = WildfireLightningCLI(
        BaseModel,
        FireSpreadDataModule,
        subclass_mode_model=True,
        save_config_kwargs={"overwrite": True},
        parser_kwargs={"parser_mode": "yaml"},
        run=False,
    )
    if cli.config.do_train:
        cli.trainer.fit(cli.model, cli.datamodule, ckpt_path=cli.config.ckpt_path)

    ckpt = "best" if cli.config.do_train else cli.config.ckpt_path

    if cli.config.do_test:
        cli.trainer.test(cli.model, cli.datamodule, ckpt_path=ckpt)


if __name__ == "__main__":
    main()
