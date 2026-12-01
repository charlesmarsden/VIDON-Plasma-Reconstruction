"""VIDON: a variable-input deep operator network (Prasthofer, De Ryck and Mishra, 2022)."""

import math

import torch
from torch import nn


def mlp(n_inputs, n_outputs, width, n_hidden=2):
    layers = [nn.Linear(n_inputs, width), nn.Tanh()]
    for _ in range(n_hidden - 1):
        layers += [nn.Linear(width, width), nn.Tanh()]
    return nn.Sequential(*layers, nn.Linear(width, n_outputs))


class VIDON(nn.Module):
    """Reconstructs three field components on a fixed grid from readings at any number of sites.

    The branch turns the sites into rank x 3 coefficients. The trunk supplies `rank` spatial functions
    shared by the components: a network of the coordinates, or the fixed `modes` if they are given.
    The output is multiplied by `output_scale`, the typical size of the field the network has to produce.
    """

    def __init__(self, coordinates, rank, n_heads, width, modes=None, output_scale=1.0):
        super().__init__()
        self.rank = rank
        self.width = width
        self.register_buffer("coordinates", coordinates)  # [pixel, 2], each scaled to [-1, 1]
        self.register_buffer("modes", modes)  # [pixel, rank] or None
        self.register_buffer("output_scale", torch.tensor(output_scale))
        self.coordinate_encoder = mlp(2, width, width)
        self.value_encoder = mlp(3, width, width)
        self.scores = nn.ModuleList([mlp(width, 1, width) for _ in range(n_heads)])
        self.values = nn.ModuleList([mlp(width, width, width) for _ in range(n_heads)])
        self.branch = mlp(n_heads * width, rank * 3, width)
        self.trunk = mlp(2, rank, width, n_hidden=3) if modes is None else None
        # the output starts at zero, so a network added to another estimate starts as that estimate
        nn.init.zeros_(self.branch[-1].weight)
        nn.init.zeros_(self.branch[-1].bias)

    def forward(self, sites, readings):
        """sites: pixel indices [n_sites]. readings: [batch, n_sites, 3]. Returns [batch, pixel, 3]."""
        encoded = self.coordinate_encoder(self.coordinates[sites]) + self.value_encoder(readings)
        pooled = []
        for score, value in zip(self.scores, self.values):
            weights = torch.softmax(score(encoded) / math.sqrt(self.width), dim=1)  # attention over the sites
            pooled.append((weights * value(encoded)).sum(dim=1))
        coefficients = self.branch(torch.cat(pooled, dim=-1)).unflatten(1, (self.rank, 3))
        basis = self.trunk(self.coordinates) if self.modes is None else self.modes
        return self.output_scale * torch.einsum("qp,bpc->bqc", basis, coefficients)
