from typing import Any

import torch
import torch.nn as nn

from .BaseModel import BaseModel


class ConvCfCCell(nn.Module):
    """CfC-style recurrent cell with convolutional gates.

    This keeps the same spatial tensor layout as ConvLSTM while replacing the
    LSTM memory update with a closed-form continuous-time interpolation.
    """

    def __init__(
        self,
        input_dim: int,
        hidden_dim: int,
        kernel_size=(3, 3),
        bias: bool = True,
    ):
        super().__init__()
        self.hidden_dim = hidden_dim
        padding = kernel_size[0] // 2, kernel_size[1] // 2
        self.conv = nn.Conv2d(
            in_channels=input_dim + hidden_dim,
            out_channels=4 * hidden_dim,
            kernel_size=kernel_size,
            padding=padding,
            bias=bias,
        )

    def forward(self, input_tensor, h_cur):
        combined = torch.cat([input_tensor, h_cur], dim=1)
        ff1, ff2, time_a, time_b = torch.split(
            self.conv(combined),
            self.hidden_dim,
            dim=1,
        )

        ff1 = torch.tanh(ff1)
        ff2 = torch.tanh(ff2)
        interp = torch.sigmoid(time_a + time_b)
        return ff1 * (1.0 - interp) + ff2 * interp

    def init_hidden(self, batch_size: int, height: int, width: int, device):
        return torch.zeros(batch_size, self.hidden_dim, height, width, device=device)


class ConvCfC(nn.Module):
    def __init__(
        self,
        input_dim: int,
        hidden_dim: int,
        kernel_size=(3, 3),
        num_layers: int = 1,
        bias: bool = True,
    ):
        super().__init__()
        self.hidden_dim = [hidden_dim] * num_layers
        self.kernel_size = [kernel_size] * num_layers
        self.num_layers = num_layers

        self.cell_list = nn.ModuleList()
        for layer_idx in range(num_layers):
            cur_input_dim = input_dim if layer_idx == 0 else self.hidden_dim[layer_idx - 1]
            self.cell_list.append(
                ConvCfCCell(
                    input_dim=cur_input_dim,
                    hidden_dim=self.hidden_dim[layer_idx],
                    kernel_size=self.kernel_size[layer_idx],
                    bias=bias,
                )
            )

    def forward(self, input_tensor):
        batch_size, seq_len, _, height, width = input_tensor.shape
        hidden_state = [
            cell.init_hidden(batch_size, height, width, input_tensor.device)
            for cell in self.cell_list
        ]
        cur_layer_input = input_tensor
        for layer_idx, cell in enumerate(self.cell_list):
            h = hidden_state[layer_idx]
            output_inner = []
            for t in range(seq_len):
                h = cell(cur_layer_input[:, t], h)
                output_inner.append(h)

            layer_output = torch.stack(output_inner, dim=1)
            cur_layer_input = layer_output
        return h


class ConvCfC_Seg(nn.Module):
    def __init__(
        self,
        input_dim,
        hidden_dim,
        kernel_size,
        num_layers,
    ):
        super().__init__()
        self.convcfc_encoder = ConvCfC(
            input_dim=input_dim,
            hidden_dim=hidden_dim,
            kernel_size=kernel_size,
            num_layers=num_layers,
        )
        self.classification_layer = nn.Conv2d(
            in_channels=hidden_dim,
            out_channels=1,
            kernel_size=kernel_size,
            padding=kernel_size[0] // 2,
        )

    def forward(self, video):
        out = self.convcfc_encoder(video)
        return self.classification_layer(out)


class ConvCfCLightning(BaseModel):
    def __init__(
        self,
        n_channels: int,
        img_height_width,
        kernel_size,
        num_layers: int,
        hidden_dim: int = 64,
        *args: Any,
        **kwargs: Any
    ):
        super().__init__(
            n_channels=n_channels,
            required_img_size=img_height_width,
            *args,
            **kwargs
        )

        self.model = ConvCfC_Seg(
            input_dim=n_channels,
            hidden_dim=hidden_dim,
            kernel_size=tuple(kernel_size),
            num_layers=num_layers,
        )
