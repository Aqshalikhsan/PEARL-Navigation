import torch

from perception.cnn_encoder import CNNEncoder


def test_cnn_output():
    model = CNNEncoder(pretrained=False)

    x = torch.randn(1, 3, 224, 224)

    outputs = model(x)

    assert isinstance(outputs, list)

    assert len(outputs) == 3

    for feat in outputs:
        assert feat.ndim == 4
        assert feat.shape[1] == 256