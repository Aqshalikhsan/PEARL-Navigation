"""
ONNX export smoke test for all PEARL-Nav modules.
Verifies: export runs, ONNX graph validates, onnxruntime inference matches PyTorch output.
"""

import numpy as np
import pytest
import torch

onnx = pytest.importorskip("onnx")
ort = pytest.importorskip("onnxruntime")


ATOL = 1e-4


def _to_numpy(t):
    return t.detach().cpu().numpy()


class TestONNXExportCNNEncoder:
    def test_export_and_run(self, tmp_path):
        from perception.cnn_encoder import CNNEncoder

        model = CNNEncoder().eval()
        dummy = torch.rand(1, 3, 480, 640)
        path = str(tmp_path / "cnn_encoder.onnx")

        torch.onnx.export(
            model,
            dummy,
            path,
            input_names=["frame"],
            output_names=["features"],
            opset_version=17,
            dynamic_axes={"frame": {0: "batch"}},
        )
        onnx.checker.check_model(path)

        sess = ort.InferenceSession(path, providers=["CPUExecutionProvider"])
        with torch.no_grad():
            pt_out = model(dummy)
        ort_out = sess.run(None, {"frame": _to_numpy(dummy)})[0]

        np.testing.assert_allclose(pt_out.numpy(), ort_out, atol=ATOL)


class TestONNXExportHAAUQ:
    def test_export_and_run(self, tmp_path):
        from perception.haauq import HAAUQ

        model = HAAUQ(embed_dim=256, num_heads=8).eval()
        n_tokens = 196
        dummy = torch.rand(1, n_tokens, 256)
        path = str(tmp_path / "haauq.onnx")

        torch.onnx.export(
            model,
            dummy,
            path,
            input_names=["tokens"],
            output_names=["Z", "sigma"],
            opset_version=17,
        )
        onnx.checker.check_model(path)

        sess = ort.InferenceSession(path, providers=["CPUExecutionProvider"])
        with torch.no_grad():
            Z_pt, sigma_pt = model(dummy)
        Z_ort, sigma_ort = sess.run(None, {"tokens": _to_numpy(dummy)})

        np.testing.assert_allclose(Z_pt.numpy(), Z_ort, atol=ATOL)
        np.testing.assert_allclose(sigma_pt.numpy(), sigma_ort, atol=ATOL)


class TestONNXExportPPOActor:
    def test_export_and_run(self, tmp_path):
        from policy.actor import GaussianActor

        model = GaussianActor(state_dim=512, action_dim=2).eval()
        dummy = torch.rand(1, 512)
        path = str(tmp_path / "actor.onnx")

        torch.onnx.export(
            model,
            dummy,
            path,
            input_names=["state"],
            output_names=["mu", "log_std"],
            opset_version=17,
            dynamic_axes={"state": {0: "batch"}},
        )
        onnx.checker.check_model(path)

        sess = ort.InferenceSession(path, providers=["CPUExecutionProvider"])
        with torch.no_grad():
            mu_pt, ls_pt = model(dummy)
        mu_ort, ls_ort = sess.run(None, {"state": _to_numpy(dummy)})

        np.testing.assert_allclose(mu_pt.numpy(), mu_ort, atol=ATOL)
        np.testing.assert_allclose(ls_pt.numpy(), ls_ort, atol=ATOL)


class TestONNXExportScript:
    """Smoke test: scripts/export_onnx.py exports without crashing."""

    def test_script_runs(self, tmp_path, monkeypatch):
        """Run the export script with a randomly initialised checkpoint."""
        import importlib.util
        import sys

        # Patch checkpoint path to a temp file
        monkeypatch.setenv("PEARL_ONNX_OUT_DIR", str(tmp_path))

        spec = importlib.util.spec_from_file_location(
            "export_onnx", "scripts/export_onnx.py"
        )
        if spec is None:
            pytest.skip("scripts/export_onnx.py not found")

        module = importlib.util.module_from_spec(spec)
        try:
            spec.loader.exec_module(module)
        except SystemExit as e:
            assert e.code == 0, f"export_onnx.py exited with code {e.code}"
