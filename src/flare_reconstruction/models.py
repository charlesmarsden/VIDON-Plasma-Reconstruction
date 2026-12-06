"""VIDON: a variable-input deep operator network (Prasthofer, De Ryck and Mishra, 2022)."""

import math

import torch
from torch import nn


def mlp(n_inputs, n_outputs, width, n_hidden=2):
    layers = [nn.Linear(n_inputs, width), nn.Tanh()]
    for _ in range(n_hidden - 1):
        layers += [nn.Linear(width, width), nn.Tanh()]
    return nn.Sequential(*layers, nn.Linear(width, n_outputs))


class AttentionDecoder(nn.Module):
    """The decoder of the Senseiver (Santos et al., 2023), which follows that of Perceiver IO (Jaegle et al., 2022).

    The query of a grid point is its sine-cosine position encoding with one learned vector appended, passed
    through a linear layer. The queries attend to the latent tokens of a frame and then pass through an MLP.
    Both steps normalize their input and add their output to it. A linear layer gives the field components.
    """

    def __init__(self, coordinates, token_width, width, n_heads, n_bands=32):
        super().__init__()
        # per axis, n_bands frequencies from 1 up to half the number of grid points along it
        angles = [
            math.pi * axis[:, None] * torch.linspace(1.0, len(axis.unique()) / 2, n_bands, device=axis.device)
            for axis in coordinates.T
        ]
        positions = torch.cat([angle.sin() for angle in angles] + [angle.cos() for angle in angles], dim=1)
        self.register_buffer("positions", positions)  # [pixel, 4 x n_bands]
        self.vector = nn.Parameter(torch.empty(token_width).normal_(0.0, 0.02))
        self.query = nn.Linear(positions.shape[1] + token_width, width)
        self.query_norm = nn.LayerNorm(width)
        self.token_norm = nn.LayerNorm(token_width)
        self.attention = nn.MultiheadAttention(width, n_heads, kdim=token_width, vdim=token_width, batch_first=True)
        self.mlp = nn.Sequential(nn.LayerNorm(width), nn.Linear(width, width), nn.GELU(), nn.Linear(width, width))
        self.output = nn.Linear(width, 3)

    def forward(self, tokens):
        """tokens: [batch, n_tokens, token_width]. Returns [batch, pixel, 3]."""
        query = self.query(torch.cat([self.positions, self.vector.expand(len(self.positions), -1)], dim=1))
        normalized_query = self.query_norm(query)
        outputs = []
        # the arrays of the decoder are [frame, pixel, width], too large for a whole batch of validation frames
        for chunk in self.token_norm(tokens).split(64):
            attended = self.attention(normalized_query.expand(len(chunk), -1, -1), chunk, chunk, need_weights=False)[0]
            x = query + attended
            outputs.append(self.output(x + self.mlp(x)))
        return torch.cat(outputs)


class VIDON(nn.Module):
    """Reconstructs three field components on a fixed grid from readings at any number of sites.

    The branch turns the sites into rank x 3 coefficients. The trunk supplies `rank` spatial functions
    shared by the components: a network of the coordinates, or the fixed `modes` if they are given.
    The output is multiplied by `output_scale`, the typical size of the field the network has to produce.

    With `attention` the branch gives `rank` latent tokens of `token_width` numbers each in place of the
    coefficients, and an AttentionDecoder takes the place of the trunk and of the product with it.
    """

    def __init__(
        self, coordinates, rank, n_heads, width, modes=None, output_scale=1.0, attention=False, token_width=32
    ):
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
        self.branch = mlp(n_heads * width, rank * (token_width if attention else 3), width)
        self.trunk = mlp(2, rank, width, n_hidden=3) if modes is None and not attention else None
        self.decoder = AttentionDecoder(coordinates, token_width, width, n_heads) if attention else None
        self.zero_output()

    def zero_output(self):
        """Set the last layer to zero, so a network added to another estimate starts as that estimate."""
        last_layer = self.branch[-1] if self.decoder is None else self.decoder.output
        nn.init.zeros_(last_layer.weight)
        nn.init.zeros_(last_layer.bias)

    def forward(self, sites, readings):
        """sites: pixel indices [n_sites]. readings: [batch, n_sites, 3]. Returns [batch, pixel, 3]."""
        encoded = self.coordinate_encoder(self.coordinates[sites]) + self.value_encoder(readings)
        pooled = []
        for score, value in zip(self.scores, self.values):
            weights = torch.softmax(score(encoded) / math.sqrt(self.width), dim=1)  # attention over the sites
            pooled.append((weights * value(encoded)).sum(dim=1))
        coefficients = self.branch(torch.cat(pooled, dim=-1)).unflatten(1, (self.rank, -1))
        if self.decoder is not None:  # the coefficients are then the latent tokens
            return self.output_scale * self.decoder(coefficients)
        basis = self.trunk(self.coordinates) if self.modes is None else self.modes
        return self.output_scale * torch.einsum("qp,bpc->bqc", basis, coefficients)
