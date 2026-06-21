import math
from abc import ABC
from typing import Any, Optional, Tuple

import matplotlib.pyplot as plt
import pytorch_lightning as pl
import torch
import torchmetrics
import wandb

from .losses import JaccardLoss


class BaseModel(pl.LightningModule, ABC):
    def __init__(
        self,
        n_channels: int,
        loss_function: str,
        required_img_size: Optional[Tuple[int, int]] = None,
        *args: Any,
        **kwargs: Any,
    ):
        super().__init__(*args, **kwargs)
        self.save_hyperparameters()
        if loss_function != "Jaccard":
            raise ValueError("This project supports only Jaccard loss.")

        self.required_img_size = (
            torch.Size(required_img_size) if required_img_size is not None else None
        )
        self.loss = JaccardLoss()
        self.train_f1 = torchmetrics.F1Score("binary")
        self.val_f1 = torchmetrics.F1Score("binary")
        self.test_f1 = torchmetrics.F1Score("binary")
        self.test_avg_precision = torchmetrics.AveragePrecision(
            "binary", thresholds=100
        )
        self.test_precision = torchmetrics.Precision("binary")
        self.test_recall = torchmetrics.Recall("binary")
        self.test_iou = torchmetrics.JaccardIndex("binary")
        self.confusion_matrix = torchmetrics.ConfusionMatrix("binary")
        self.test_pr_curve = torchmetrics.PrecisionRecallCurve(
            "binary", thresholds=100
        )

    def forward(self, inputs):
        return self.model(inputs)

    def get_pred_and_gt(self, batch):
        inputs, target = batch
        if self.required_img_size is None or inputs.shape[-2:] == self.required_img_size:
            return self(inputs).squeeze(1), target

        batch_size, _, _, height, width = inputs.shape
        if batch_size != 1:
            raise ValueError("Full-scene tiled inference requires batch_size=1.")

        tile_height, tile_width = self.required_img_size
        output = inputs.new_zeros(batch_size, height, width)
        rows = math.ceil(height / tile_height)
        columns = math.ceil(width / tile_width)

        for row in range(rows):
            row_start = height - tile_height if row == rows - 1 else row * tile_height
            row_end = row_start + tile_height
            for column in range(columns):
                col_start = (
                    width - tile_width
                    if column == columns - 1
                    else column * tile_width
                )
                col_end = col_start + tile_width
                tile = inputs[..., row_start:row_end, col_start:col_end]
                output[:, row_start:row_end, col_start:col_end] = self(tile).squeeze(1)

        return output, target

    def training_step(self, batch, batch_idx):
        prediction, target = self.get_pred_and_gt(batch)
        loss = self.loss(prediction, target)
        self.train_f1(prediction, target)
        self.log(
            "train_loss",
            loss,
            on_step=True,
            on_epoch=True,
            prog_bar=True,
            sync_dist=True,
        )
        self.log(
            "train_f1",
            self.train_f1,
            on_step=True,
            on_epoch=True,
            prog_bar=True,
        )
        return loss

    def validation_step(self, batch, batch_idx):
        prediction, target = self.get_pred_and_gt(batch)
        loss = self.loss(prediction, target)
        self.val_f1(prediction, target)
        self.log("val_loss", loss, on_epoch=True, prog_bar=True, sync_dist=True)
        self.log("val_f1", self.val_f1, on_epoch=True, prog_bar=True)

    def test_step(self, batch, batch_idx):
        prediction, target = self.get_pred_and_gt(batch)
        loss = self.loss(prediction, target)
        self.test_f1(prediction, target)
        self.test_avg_precision(prediction, target)
        self.test_precision(prediction, target)
        self.test_recall(prediction, target)
        self.test_iou(prediction, target)
        self.confusion_matrix.update(prediction, target)
        self.test_pr_curve.update(prediction, target)
        self.log("test_loss", loss, sync_dist=True)
        self.log_dict(
            {
                "test_f1": self.test_f1,
                "test_AP": self.test_avg_precision,
                "test_precision": self.test_precision,
                "test_recall": self.test_recall,
                "test_iou": self.test_iou,
            }
        )

    def on_test_epoch_end(self):
        if wandb.run is None:
            return
        matrix = self.confusion_matrix.compute().cpu().numpy()
        wandb.log(
            {
                "Test confusion matrix": wandb.Table(
                    data=matrix,
                    columns=["Predicted background", "Predicted fire"],
                )
            }
        )
        figure, _ = self.test_pr_curve.plot(score=True)
        wandb.log({"Test PR Curve": wandb.Image(figure)})
        plt.close(figure)
