"""ConvLSTM core adapted from TUM-LMF/MTLCC-pytorch."""

import torch
import torch.nn as nn


class ConvLSTMCell(nn.Module):
    def __init__(self, input_size, input_dim, hidden_dim, kernel_size, bias=True):
        super().__init__()
        self.height, self.width = input_size
        self.hidden_dim = hidden_dim
        padding = kernel_size[0] // 2, kernel_size[1] // 2
        self.conv = nn.Conv2d(
            input_dim + hidden_dim,
            4 * hidden_dim,
            kernel_size,
            padding=padding,
            bias=bias,
        )

    def forward(self, input_tensor, state):
        hidden, cell = state
        gates = self.conv(torch.cat([input_tensor, hidden], dim=1))
        input_gate, forget_gate, output_gate, candidate = torch.chunk(gates, 4, dim=1)
        input_gate = torch.sigmoid(input_gate)
        forget_gate = torch.sigmoid(forget_gate)
        output_gate = torch.sigmoid(output_gate)
        candidate = torch.tanh(candidate)
        next_cell = forget_gate * cell + input_gate * candidate
        next_hidden = output_gate * torch.tanh(next_cell)
        return next_hidden, next_cell

    def init_hidden(self, batch_size, device):
        shape = (batch_size, self.hidden_dim, self.height, self.width)
        return torch.zeros(shape, device=device), torch.zeros(shape, device=device)


class ConvLSTM(nn.Module):
    def __init__(
        self,
        input_size,
        input_dim,
        hidden_dim,
        kernel_size,
        num_layers=1,
        bias=True,
    ):
        super().__init__()
        hidden_dims = [hidden_dim] * num_layers
        kernel_sizes = [kernel_size] * num_layers
        self.num_layers = num_layers
        self.cell_list = nn.ModuleList(
            ConvLSTMCell(
                input_size=input_size,
                input_dim=input_dim if layer == 0 else hidden_dims[layer - 1],
                hidden_dim=hidden_dims[layer],
                kernel_size=kernel_sizes[layer],
                bias=bias,
            )
            for layer in range(num_layers)
        )

    def forward(self, input_tensor, pad_mask=None):
        layer_input = input_tensor
        final_states = []

        for cell in self.cell_list:
            hidden, memory = cell.init_hidden(input_tensor.size(0), input_tensor.device)
            outputs = []
            for timestep in range(input_tensor.size(1)):
                hidden, memory = cell(layer_input[:, timestep], (hidden, memory))
                outputs.append(hidden)

            layer_output = torch.stack(outputs, dim=1)
            if pad_mask is not None:
                last_positions = (~pad_mask).sum(dim=1) - 1
                layer_output = layer_output[
                    torch.arange(layer_output.size(0), device=layer_output.device),
                    last_positions,
                ]
            layer_input = layer_output
            final_states.append((hidden, memory))

        return final_states
