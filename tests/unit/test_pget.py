from training.pget import PGETMonitor


def test_pget_basic():
    cfg = {
        "pget": {
            "enabled": True,
            "truncation_threshold": 0.8,
            "belief_drift_weight": 0.1,
            "consecutive_k": 3,
        }
    }

    pget = PGETMonitor(cfg)

    assert not pget.step(0.1, 0.0)

    pget.step(1.0, 0.0)
    pget.step(1.0, 0.0)

    assert pget.step(1.0, 0.0)