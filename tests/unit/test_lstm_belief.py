import torch

from perception.lstm_belief import LSTMBelief


def test_lstm_forward():
    model = LSTMBelief()

    B = 2

    Z = torch.randn(B, 256)
    d = torch.randn(B, 64)
    sigma = torch.randn(B, 256)

    s_t, hidden, delta_h = model(Z, d, sigma)

    assert s_t.shape == (B, 256)
    assert delta_h.shape == (B,)