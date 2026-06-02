import torch
import torch.nn as nn

from perception.picmdr import PICMDR


class DummyDepthNet(nn.Module):
    def forward(self, x):
        return torch.ones(
            x.shape[0],
            1,
            x.shape[2],
            x.shape[3],
            device=x.device,
        )


def test_picmdr_forward():
    model = PICMDR(depth_net=DummyDepthNet())

    img = torch.randn(1, 3, 64, 64)

    D, C, Cbar, amb, d, loss = model(img)

    assert D.shape[0] == 1
    assert C.shape[0] == 1
    assert d.shape == (1, 64)