from typing import Any

import torch
import torch.nn as nn
from ncps.torch import CfCCell

from .BaseModel import BaseModel


class FireMaskCfC(nn.Module):
    def __init__(
        self,
        in_channels: int,
        feature_channels: int = 32,
        hidden_channels: int = 32,
    ):
        super().__init__()
        self.hidden_channels = hidden_channels
        self.encoder = nn.Sequential(
            nn.Conv2d(in_channels, 16, 3, stride=2, padding=1),
            nn.BatchNorm2d(16),
            nn.ReLU(inplace=True),
            nn.Conv2d(16, 32, 3, stride=2, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.Conv2d(32, feature_channels, 3, stride=2, padding=1),
            nn.BatchNorm2d(feature_channels),
            nn.ReLU(inplace=True),
        )
        self.cell = CfCCell(feature_channels, hidden_channels)
        self.decoder = nn.Sequential(
            nn.ConvTranspose2d(hidden_channels, 64, 4, stride=2, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.ConvTranspose2d(64, 32, 4, stride=2, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.ConvTranspose2d(32, 16, 4, stride=2, padding=1),
            nn.BatchNorm2d(16),
            nn.ReLU(inplace=True),
            nn.Conv2d(16, 1, 3, padding=1),
        )

    def forward(self, video):
        batch_size, sequence_length, channels, height, width = video.shape
        frames = video.reshape(batch_size * sequence_length, channels, height, width)
        encoded = self.encoder(frames)
        _, feature_channels, grid_height, grid_width = encoded.shape
        encoded = encoded.reshape(
            batch_size,
            sequence_length,
            feature_channels,
            grid_height,
            grid_width,
        )
        features = encoded.permute(0, 3, 4, 1, 2).reshape(
            batch_size * grid_height * grid_width,
            sequence_length,
            feature_channels,
        )

        state = video.new_zeros(features.size(0), self.hidden_channels)
        elapsed_time = video.new_ones(features.size(0), 1)
        output = None
        for timestep in range(sequence_length):
            output, state = self.cell(features[:, timestep], state, elapsed_time)

        hidden_grid = output.reshape(
            batch_size,
            grid_height,
            grid_width,
            self.hidden_channels,
        ).permute(0, 3, 1, 2)
        prediction = self.decoder(hidden_grid)
        if prediction.shape[-2:] != (height, width):
            prediction = nn.functional.interpolate(
                prediction,
                size=(height, width),
                mode="bilinear",
                align_corners=False,
            )
        return prediction


class CfCLightning(BaseModel):
    def __init__(
        self,
        n_channels: int,
        feature_channels: int = 32,
        hidden_channels: int = 32,
        flatten_temporal_dimension: bool = False,
        pos_class_weight: float = 1.0,
        use_doy: bool = False,
        required_img_size=None,
        *args: Any,
        **kwargs: Any,
    ):
        super().__init__(n_channels=n_channels, *args, **kwargs)
        self.model = FireMaskCfC(
            in_channels=n_channels,
            feature_channels=feature_channels,
            hidden_channels=hidden_channels,
        )
