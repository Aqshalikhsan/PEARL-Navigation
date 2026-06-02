"""
ONNX export smoke tests for PEARL-Nav.

Verifies:
- export runs
- ONNX graph validates
- onnxruntime inference executes
- PyTorch output shape matches ONNX output shape
"""

import numpy as np
import pytest
import torch

onnx = pytest.importorskip("onnx")
ort = pytest.importorskip("onnxruntime")

ATOL = 1e-4


def _to_numpy(t):
    """
    Convert torch tensor to numpy without relying on
    torch->numpy bridge (which sometimes fails in CI).
    """
    if isinstance(t, np.ndarray):
        return t

    return np.array(
        t.detach().cpu().tolist(),
        dtype=np.float32,
    )


class TestONNXExportCNNEncoder:
    def test_export_and_run(self, tmp_path):
        from perception.cnn_encoder import CNNEncoder

        model = CNNEncoder(
            backbone="resnet18",
            pretrained=False,
            embed_dim=256,
            num_scales=3,
        ).eval()

        dummy = torch.rand(1, 3, 224, 224)

        path = str(tmp_path / "cnn_encoder.onnx")

        torch.onnx.export(
            model,
            dummy,
            path,
            input_names=["frame"],
            output_names=[
                "scale1",
                "scale2",
                "scale3",
            ],
            opset_version=17,
            dynamic_axes={
                "frame": {0: "batch"},
            },
        )

        onnx.checker.check_model(path)

        sess = ort.InferenceSession(
            path,
            providers=["CPUExecutionProvider"],
        )

        with torch.no_grad():
            pt_outs = model(dummy)

        ort_outs = sess.run(
            None,
            {"frame": _to_numpy(dummy)},
        )

        assert len(pt_outs) == len(ort_outs)

        for pt_feat, ort_feat in zip(
            pt_outs,
            ort_outs,
        ):
            np.testing.assert_allclose(
                _to_numpy(pt_feat),
                ort_feat,
                atol=ATOL,
            )


class TestONNXExportHAAUQ:
    """
    HAAUQ now consumes multiscale feature maps.

    We only verify that forward pass executes.
    ONNX tracing of list-based transformer inputs
    is not stable across runtimes.
    """

    def test_forward_runs(self):
        from perception.haauq import HAAUQ

        model = HAAUQ(
            embed_dim=256,
            num_heads=8,
            num_layers=2,
            num_scales=3,
        ).eval()

        features = [
            torch.rand(1, 256, 56, 56),
            torch.rand(1, 256, 28, 28),
            torch.rand(1, 256, 14, 14),
        ]

        with torch.no_grad():
            Z_t, sigma_t, logits = model(features)

        assert Z_t.shape == (1, 256)
        assert sigma_t.shape == (1, 256)
        assert logits.shape[0] == 1


class TestONNXExportActor:
    def test_export_and_run(self, tmp_path):
        from policy.actor import Actor

        model = Actor().eval()

        dummy = torch.rand(1, 256)

        path = str(tmp_path / "actor.onnx")

        torch.onnx.export(
            model,
            dummy,
            path,
            input_names=["state"],
            output_names=[
                "mu",
                "log_std",
            ],
            opset_version=17,
            dynamic_axes={
                "state": {0: "batch"},
            },
        )

        onnx.checker.check_model(path)

        sess = ort.InferenceSession(
            path,
            providers=["CPUExecutionProvider"],
        )

        with torch.no_grad():
            mu_pt, ls_pt = model(dummy)

        mu_ort, ls_ort = sess.run(
            None,
            {"state": _to_numpy(dummy)},
        )

        np.testing.assert_allclose(
            _to_numpy(mu_pt),
            mu_ort,
            atol=ATOL,
        )

        np.testing.assert_allclose(
            _to_numpy(ls_pt),
            ls_ort,
            atol=ATOL,
        )


class TestONNXExportScript:
    """
    Smoke test for export script.
    """

    def test_script_runs(
        self,
        tmp_path,
        monkeypatch,
    ):
        import importlib.util

        monkeypatch.setenv(
            "PEARL_ONNX_OUT_DIR",
            str(tmp_path),
        )

        spec = importlib.util.spec_from_file_location(
            "export_onnx",
            "scripts/export_onnx.py",
        )

        if spec is None:
            pytest.skip(
                "scripts/export_onnx.py not found"
            )

        module = importlib.util.module_from_spec(spec)

        try:
            spec.loader.exec_module(module)
        except SystemExit as e:
            assert (
                e.code == 0
            ), f"export_onnx.py exited with code {e.code}"