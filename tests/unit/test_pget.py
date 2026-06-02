"""
Unit tests for training/pget.py
Compatible with current PEARL-Nav implementation.
"""

from training.pget import PGETMonitor


class TestPGETMonitor:

    def setup_method(self):

        self.cfg = {
            "pget": {
                "enabled": True,
                "truncation_threshold": 0.8,
                "belief_drift_weight": 0.1,
                "consecutive_k": 3,
            }
        }

        self.monitor = PGETMonitor(
            self.cfg
        )

    # --------------------------------------------------
    # Initialization
    # --------------------------------------------------

    def test_initial_state(self):

        assert (
            self.monitor.get_counter()
            == 0
        )

        assert (
            self.monitor.was_truncated()
            is False
        )

    # --------------------------------------------------
    # Reset
    # --------------------------------------------------

    def test_reset(self):

        self.monitor.step(
            1.0,
            0.0,
        )

        self.monitor.reset()

        assert (
            self.monitor.get_counter()
            == 0
        )

        assert (
            self.monitor.was_truncated()
            is False
        )

    # --------------------------------------------------
    # Below Threshold
    # --------------------------------------------------

    def test_below_threshold(self):

        truncate = self.monitor.step(
            A_t=0.1,
            delta_h=0.0,
        )

        assert truncate is False

        assert (
            self.monitor.get_counter()
            == 0
        )

    # --------------------------------------------------
    # Single Exceedance
    # --------------------------------------------------

    def test_counter_increment(self):

        truncate = self.monitor.step(
            A_t=1.0,
            delta_h=0.0,
        )

        assert truncate is False

        assert (
            self.monitor.get_counter()
            == 1
        )

    # --------------------------------------------------
    # Counter Reset
    # --------------------------------------------------

    def test_counter_resets(self):

        self.monitor.step(
            A_t=1.0,
            delta_h=0.0,
        )

        assert (
            self.monitor.get_counter()
            == 1
        )

        self.monitor.step(
            A_t=0.0,
            delta_h=0.0,
        )

        assert (
            self.monitor.get_counter()
            == 0
        )

    # --------------------------------------------------
    # Truncation Trigger
    # --------------------------------------------------

    def test_episode_truncation(self):

        self.monitor.step(
            A_t=1.0,
            delta_h=0.0,
        )

        self.monitor.step(
            A_t=1.0,
            delta_h=0.0,
        )

        truncate = self.monitor.step(
            A_t=1.0,
            delta_h=0.0,
        )

        assert truncate is True

        assert (
            self.monitor.was_truncated()
            is True
        )

    # --------------------------------------------------
    # Belief Drift Contribution
    # --------------------------------------------------

    def test_delta_h_affects_score(self):

        truncate = self.monitor.step(
            A_t=0.75,
            delta_h=1.0,
        )

        assert truncate is False

        assert (
            self.monitor.get_counter()
            == 1
        )

    # --------------------------------------------------
    # Disabled Mode
    # --------------------------------------------------

    def test_disabled_monitor(self):

        cfg = {
            "pget": {
                "enabled": False,
                "truncation_threshold": 0.8,
                "belief_drift_weight": 0.1,
                "consecutive_k": 3,
            }
        }

        monitor = PGETMonitor(cfg)

        for _ in range(10):

            truncate = monitor.step(
                A_t=10.0,
                delta_h=10.0,
            )

            assert truncate is False

        assert (
            monitor.was_truncated()
            is False
        )

    # --------------------------------------------------
    # Counter Persistence
    # --------------------------------------------------

    def test_counter_persistence(self):

        self.monitor.step(
            A_t=1.0,
            delta_h=0.0,
        )

        self.monitor.step(
            A_t=1.0,
            delta_h=0.0,
        )

        assert (
            self.monitor.get_counter()
            == 2
        )

    # --------------------------------------------------
    # Counter After Truncation
    # --------------------------------------------------

    def test_counter_after_truncation(self):

        for _ in range(3):

            self.monitor.step(
                A_t=1.0,
                delta_h=0.0,
            )

        assert (
            self.monitor.get_counter()
            == 3
        )

        assert (
            self.monitor.was_truncated()
            is True
        )

    # --------------------------------------------------
    # Stress Test
    # --------------------------------------------------

    def test_many_steps(self):

        self.monitor.reset()

        for i in range(100):

            self.monitor.step(
                A_t=0.2,
                delta_h=0.1,
            )

        assert (
            self.monitor.was_truncated()
            is False
        )

    # --------------------------------------------------
    # Exact Threshold
    # --------------------------------------------------

    def test_exact_threshold(self):

        truncate = self.monitor.step(
            A_t=0.8,
            delta_h=0.0,
        )

        assert truncate is False

        assert (
            self.monitor.get_counter()
            == 0
        )

    # --------------------------------------------------
    # Large Belief Drift
    # --------------------------------------------------

    def test_large_delta_h(self):

        truncate = self.monitor.step(
            A_t=0.0,
            delta_h=20.0,
        )

        assert truncate is False

        assert (
            self.monitor.get_counter()
            == 1
        )

    # --------------------------------------------------
    # Truncated Flag Persistence
    # --------------------------------------------------

    def test_truncated_flag_persistence(self):

        for _ in range(3):

            self.monitor.step(
                A_t=1.0,
                delta_h=0.0,
            )

        assert (
            self.monitor.was_truncated()
            is True
        )

        self.monitor.step(
            A_t=0.0,
            delta_h=0.0,
        )

        assert (
            self.monitor.was_truncated()
            is True
        )