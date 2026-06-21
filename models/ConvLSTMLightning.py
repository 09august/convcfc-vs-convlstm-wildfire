from typing import Any

import torch.nn as nn

from .BaseModel import BaseModel
from .convlstm import ConvLSTM


class ConvLSTMSegmentation(nn.Module):
    def __init__(
        self,
        input_size,
        input_dim,
        hidden_dim,
        kernel_size,
        num_layers,
        pad_value=0,
    ):
        super().__init__()
        self.convlstm_encoder = ConvLSTM(
            input_size=input_size,
            input_dim=input_dim,
            hidden_dim=hidden_dim,
            kernel_size=kernel_size,
            num_layers=num_layers,
        )
        self.classification_layer = nn.Conv2d(
            hidden_dim,
            1,
            kernel_size,
            padding=kernel_size[0] // 2,
        )
        self.pad_value = pad_value

    def forward(self, video):
        pad_mask = (video == self.pad_value).all(dim=(-1, -2, -3))
        states = self.convlstm_encoder(
            video,
            pad_mask=pad_mask if pad_mask.any() else None,
        )
        return self.classification_layer(states[-1][1])


class ConvLSTMLightning(BaseModel):
    def __init__(
        self,
        n_channels: int,
        img_height_width,
        kernel_size,
        num_layers: int,
        hidden_dim: int = 64,
        *args: Any,
        **kwargs: Any,
    ):
        super().__init__(
            n_channels=n_channels,
            required_img_size=img_height_width,
            *args,
            **kwargs,
        )
        self.model = ConvLSTMSegmentation(
            input_size=tuple(img_height_width),
            input_dim=n_channels,
            hidden_dim=hidden_dim,
            kernel_size=tuple(kernel_size),
            num_layers=num_layers,
        )
