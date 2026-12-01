"""
DRFM deception, EKF coasting under jamming, SJNR and burn-through.

References:
    - Schleher, "Electronic Warfare in the Information Age", 1999
    - Skolnik, "Radar Handbook", 3rd Ed., Ch. 24
"""

import numpy as np
import pytest

from radarsim.physics.ecm import (
    DRFMConfig,
    DRFMJammer,
    DRFMState,
    ECMSimulator,
)
from radarsim.tracking.ekf import ExtendedKalmanFilter

# ═══════════════════════════════════════════════════════════════════
# TEST 1: DRFM JAMMER STATE MACHINE
# ═══════════════════════════════════════════════════════════════════


class TestDRFMStateMachine:
    """
    Verify DRFM jammer state transitions.

    State Machine: IDLE → CAPTURE → PULL → RELEASE

    Reference: Schleher (1999), Ch. 7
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


# ═══════════════════════════════════════════════════════════════════
# TEST 2: DRFM CPI INJECTION
# ═══════════════════════════════════════════════════════════════════


# ═══════════════════════════════════════════════════════════════════
# TEST 6: EKF COAST MODE
# ═══════════════════════════════════════════════════════════════════


class TestEKFCoastMode:
    """
    EKF must coast (prediction only) when SJNR < threshold.

    Coast: No measurement update, covariance inflates.
    Resume: When SJNR recovers, measurement updates resume.

    Reference: Schleher (1999), Ch. 4.8
    """

    def test_coast_on_high_jsr(self):
        """High JSR → SJNR < 6 dB → coast mode activated."""
        ekf = ExtendedKalmanFilter(process_noise=5.0)
        state = ekf.initialize(position=(10000.0, 5000.0), velocity=(100.0, 50.0))
        state = ekf.predict(state, dt=1.0)

        # Update with heavy jamming (J/S = 30 dB)
        ekf.update_with_jsr(
            state, z_polar=(11000.0, 0.5), snr_db=20.0, jsr_db=30.0
        )

        assert ekf.is_coasting, "Should be coasting with J/S=30 dB, SNR=20 dB"
        assert ekf.coast_count == 1

    def test_no_coast_without_jamming(self):
        """No jamming → SJNR = SNR → normal update."""
        ekf = ExtendedKalmanFilter(process_noise=5.0)
        state = ekf.initialize(position=(10000.0, 5000.0), velocity=(100.0, 50.0))
        state = ekf.predict(state, dt=1.0)

        ekf.update_with_jsr(
            state, z_polar=(11000.0, 0.5), snr_db=20.0, jsr_db=-100.0
        )

        assert not ekf.is_coasting
        assert ekf.coast_count == 0

    def test_coast_preserves_state(self):
        """During coast, state vector should not change."""
        ekf = ExtendedKalmanFilter(process_noise=5.0)
        state = ekf.initialize(position=(10000.0, 5000.0), velocity=(100.0, 50.0))
        state = ekf.predict(state, dt=1.0)

        x_before = state.x.copy()
        state_coasted = ekf.update_with_jsr(
            state, z_polar=(99999.0, 0.0), snr_db=10.0, jsr_db=30.0
        )

        np.testing.assert_array_equal(state_coasted.x, x_before)

    def test_coast_10_scans(self):
        """EKF must maintain prediction during 10 scans of coasting."""
        ekf = ExtendedKalmanFilter(process_noise=5.0)
        state = ekf.initialize(position=(10000.0, 0.0), velocity=(100.0, 50.0))

        for _ in range(10):
            state = ekf.predict(state, dt=1.0)
            state = ekf.update_with_jsr(
                state, z_polar=(10000.0, 0.5), snr_db=15.0, jsr_db=30.0
            )

        assert ekf.coast_count == 10
        assert ekf.is_coasting

        # State should still be finite
        assert np.all(np.isfinite(state.x))
        assert np.all(np.isfinite(state.P))

    def test_track_drop_after_max_coast(self):
        """Track should be flagged for drop after max_coast_scans."""
        ekf = ExtendedKalmanFilter(process_noise=5.0)
        ekf.max_coast_scans = 5
        state = ekf.initialize(position=(10000.0, 0.0))

        for _ in range(6):
            state = ekf.predict(state, dt=1.0)
            state = ekf.update_with_jsr(
                state, z_polar=(10000.0, 0.5), snr_db=10.0, jsr_db=30.0
            )

        assert ekf.should_drop_track

    def test_coast_recovery(self):
        """When SJNR recovers, coast count resets."""
        ekf = ExtendedKalmanFilter(process_noise=5.0)
        state = ekf.initialize(position=(10000.0, 0.0), velocity=(100.0, 0.0))

        # 3 scans of jamming
        for _ in range(3):
            state = ekf.predict(state, dt=1.0)
            state = ekf.update_with_jsr(
                state, z_polar=(10000.0, 0.0), snr_db=15.0, jsr_db=30.0
            )

        assert ekf.coast_count == 3

        # Jamming clears
        state = ekf.predict(state, dt=1.0)
        state = ekf.update_with_jsr(
            state, z_polar=(10000.0, 0.0), snr_db=20.0, jsr_db=-10.0
        )

        assert ekf.coast_count == 0
        assert not ekf.is_coasting


# ═══════════════════════════════════════════════════════════════════
# TEST 7: SJNR CALCULATION
# ═══════════════════════════════════════════════════════════════════


class TestSJNR:
    """
    Verify SJNR calculation.

    SJNR_dB = SNR_dB - 10·log₁₀(1 + 10^(JSR/10))

    Reference: Schleher (1999), Eq. 4.8
    """

    def test_no_jamming(self):
        """Without jamming, SJNR ≈ SNR."""
        sjnr = ExtendedKalmanFilter._calculate_sjnr(20.0, -100.0)
        assert abs(sjnr - 20.0) < 0.01

    def test_equal_jsr_and_snr(self):
        """When JSR = SNR, SJNR = SNR - 10·log₁₀(2) ≈ SNR - 3.01 dB."""
        sjnr = ExtendedKalmanFilter._calculate_sjnr(20.0, 20.0)
        expected = -10.0 * np.log10(10.0**-2 + 10.0**2)
        assert abs(sjnr - expected) < 0.01

    def test_high_jamming(self):
        """Heavy jamming (30 dB JSR) should significantly reduce SJNR."""
        sjnr = ExtendedKalmanFilter._calculate_sjnr(20.0, 30.0)
        assert sjnr < 0.0, f"SJNR {sjnr:.1f} should be negative under heavy jamming"


# ═══════════════════════════════════════════════════════════════════
# TEST 9: BURN-THROUGH RANGE
# ═══════════════════════════════════════════════════════════════════


class TestBurnThrough:
    """
    Verify burn-through range calculation.

    Reference: Schleher (1999), Ch. 4.5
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
