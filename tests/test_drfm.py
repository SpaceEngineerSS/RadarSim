"""
DRFM jammer states and the burn-through range.

References:
    - Schleher, "Electronic Warfare in the Information Age", 1999
    - Skolnik, "Radar Handbook", 3rd Ed.
"""

import numpy as np
import pytest

from radarsim.physics.ecm import (
    DRFMConfig,
    DRFMJammer,
    DRFMState,
    ECMSimulator,
)

# DRFM jammer states


class TestDRFMStateMachine:
    """
    Verify DRFM jammer state transitions.

    State Machine: IDLE → CAPTURE → PULL → RELEASE

    Reference: Schleher (1999)
    """

    def test_initial_state_idle(self):
        """Jammer starts in IDLE state."""
        jammer = DRFMJammer()
        assert jammer.state == DRFMState.IDLE
        assert not jammer.is_active

    def test_activate_starts_capture(self):
        """Activation transitions to CAPTURE."""
        jammer = DRFMJammer()
        jammer.activate()
        assert jammer.state == DRFMState.CAPTURE
        assert jammer.is_active

    def test_capture_to_pull_transition(self):
        """After capture_dwell_s, transitions to PULL."""
        config = DRFMConfig(capture_dwell_s=1.0)
        jammer = DRFMJammer(config)
        jammer.activate()

        # Step through capture phase
        for _ in range(10):
            jammer.step(0.11)  # 10 × 0.11 = 1.1s > 1.0s

        assert jammer.state == DRFMState.PULL

    def test_pull_to_release_transition(self):
        """At max_pull_m, transitions to RELEASE then IDLE."""
        config = DRFMConfig(
            capture_dwell_s=0.1,
            pull_rate_mps=1000.0,
            max_pull_m=100.0,
        )
        jammer = DRFMJammer(config)
        jammer.activate()

        # Fast-forward through capture
        jammer.step(0.2)
        assert jammer.state == DRFMState.PULL

        # Pull until max
        for _ in range(20):
            jammer.step(0.01)  # 20 × 0.01 × 1000 = 200m > 100m

        # Should have transitioned through RELEASE → IDLE
        assert jammer.state == DRFMState.IDLE
        assert not jammer.is_active

    def test_deactivate_resets_state(self):
        """Deactivation returns to IDLE and resets offsets."""
        jammer = DRFMJammer()
        jammer.activate()
        jammer.step(5.0)  # Past capture
        jammer.step(1.0)  # Some pull
        jammer.deactivate()

        assert jammer.state == DRFMState.IDLE
        assert jammer.pull_offset_m == 0.0

    def test_rgpo_range_offset_increases(self):
        """Range offset must increase during PULL phase."""
        config = DRFMConfig(
            capture_dwell_s=0.1,
            pull_rate_mps=100.0,
            max_pull_m=5000.0,
        )
        jammer = DRFMJammer(config)
        jammer.activate()
        jammer.step(0.2)  # Past capture

        offsets = []
        for _ in range(10):
            jammer.step(1.0)
            offsets.append(jammer.pull_offset_m)

        # Must be monotonically increasing
        for i in range(1, len(offsets)):
            assert offsets[i] > offsets[i - 1], "Pull offset not increasing"

    def test_vgpo_mode(self):
        """VGPO mode should increase Doppler offset."""
        config = DRFMConfig(
            capture_dwell_s=0.1,
            mode="vgpo",
            vgpo_accel_hz_per_s=50.0,
        )
        jammer = DRFMJammer(config)
        jammer.activate()
        jammer.step(0.2)  # Past capture
        jammer.step(2.0)  # 2s × 50 Hz/s = 100 Hz

        assert jammer.pull_offset_hz == pytest.approx(100.0, abs=1.0)


# Burn-through range


class TestBurnThrough:
    """
    Verify burn-through range calculation.

    Reference: Schleher (1999)
    """

    def test_burn_through_in_range(self):
        """Burn-through must be in valid range for standard parameters."""
        sim = ECMSimulator(radar_wavelength=0.03)
        # Standard radar vs jammer scenario
        # R_bt = sqrt(Pt*Gt*sigma / (Pj*Gj*4pi*SNR_req*Bj/Br))
        r_bt = sim.calculate_burn_through_range(
            radar_power_watts=100e3,
            radar_gain_linear=10 ** (35 / 10),
            jammer_power_watts=1000.0,
            jammer_gain_linear=10 ** (6 / 10),
            target_rcs_m2=1.0,
            required_snr_linear=10 ** (13 / 10),
            radar_bandwidth_hz=1e6,
            jammer_bandwidth_hz=100e6,
        )
        r_bt_km = r_bt / 1000.0
        # Burn-through range should be positive and finite
        assert r_bt_km > 0, (
            f"Burn-through range should be positive, got {r_bt_km:.3f} km"
        )
        assert np.isfinite(r_bt_km), "Burn-through range should be finite"
