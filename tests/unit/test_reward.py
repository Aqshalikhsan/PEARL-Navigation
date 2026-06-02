from envs.reward import RewardCalculator


def test_reward():
    cfg = {}

    reward = RewardCalculator(cfg)

    result = reward.compute(
        d_prev=10,
        d_curr=9,
        d_min=2,
        heading=0,
        row_dir=0,
        omega_t=0,
        omega_prev=0,
        A_t=0.1,
        action_norm=1,
    )

    assert "total" in result
    assert isinstance(result["total"], float)