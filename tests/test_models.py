import math

import torch
from torch import nn

from flare_reconstruction.models import VIDON


def make_model(modes=None):
    torch.manual_seed(0)
    coordinates = torch.cartesian_prod(torch.linspace(-1, 1, 6), torch.linspace(-1, 1, 5))
    return VIDON(coordinates, rank=4, n_heads=2, width=8, modes=modes)


def test_output_starts_at_zero_and_ignores_the_order_of_the_sites():
    model = make_model()
    sites = torch.tensor([3, 11, 20, 27])
    readings = torch.randn(2, 4, 3)

    assert model(sites, readings).shape == (2, 30, 3)
    assert (model(sites, readings) == 0).all()

    nn.init.normal_(model.branch[-1].weight)
    order = torch.tensor([2, 0, 3, 1])
    assert model(sites, readings).abs().max() > 0
    assert torch.allclose(model(sites, readings), model(sites[order], readings[:, order]), atol=1e-6)


def test_svd_trunk_is_saved_but_not_trained():
    model = make_model(modes=torch.randn(30, 4))

    assert model.trunk is None
    assert "modes" in model.state_dict()
    assert "modes" not in dict(model.named_parameters())


def make_attention_model():
    torch.manual_seed(0)
    coordinates = torch.cartesian_prod(torch.linspace(-1, 1, 6), torch.linspace(-1, 1, 5))
    return VIDON(coordinates, rank=4, n_heads=2, width=8, attention=True)


def test_attention_output_starts_at_zero_and_ignores_the_order_of_the_sites_and_the_other_frames():
    model = make_attention_model()
    sites = torch.tensor([3, 11, 20, 27])
    readings = torch.randn(70, 4, 3)  # more frames than the decoder takes at once

    assert model.trunk is None
    assert model(sites, readings).shape == (70, 30, 3)
    assert (model(sites, readings) == 0).all()

    nn.init.normal_(model.decoder.output.weight)
    order = torch.tensor([2, 0, 3, 1])
    output = model(sites, readings)
    assert output.abs().max() > 0
    assert torch.allclose(output, model(sites[order], readings[:, order]), atol=1e-5)
    assert torch.allclose(output[-3:], model(sites, readings[-3:]), atol=1e-5)


def test_attention_decoder_is_the_decoder_of_the_senseiver():
    torch.manual_seed(0)
    decoder = make_attention_model().decoder
    nn.init.normal_(decoder.output.weight)
    tokens = torch.randn(2, 4, 32)

    # positional.py of the Senseiver for a grid of 6 x 5 points and 32 frequency bands
    pos = torch.stack(torch.meshgrid(torch.linspace(-1, 1, 6), torch.linspace(-1, 1, 5), indexing="ij"), dim=2)
    grids = [pos[..., i : i + 1] * torch.linspace(1.0, n / 2.0, 32)[None] for i, n in enumerate((6, 5))]
    encoding = torch.cat([torch.sin(math.pi * g) for g in grids] + [torch.cos(math.pi * g) for g in grids], dim=-1)
    encoding = encoding.flatten(0, 1)
    assert torch.allclose(decoder.positions, encoding, atol=1e-6)

    # Decoder.forward of the Senseiver (model.py), with its preproc, cross_attention and postproc written out
    query = decoder.query(torch.cat([encoding, decoder.vector.expand(30, -1)], dim=1)).expand(2, -1, -1)
    kv = decoder.token_norm(tokens)
    x = decoder.attention(decoder.query_norm(query), kv, kv)[0] + query
    x = decoder.mlp(x) + x
    assert torch.allclose(decoder(tokens), decoder.output(x), atol=1e-5)
