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
