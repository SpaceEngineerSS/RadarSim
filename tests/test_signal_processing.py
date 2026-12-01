"""
Signal processing checked against theory: matched-filter gain of an LFM chirp,
Barker code sidelobes, CFAR false-alarm rate, chirp generation and the
matched filter.

References:
    - Richards, M. (2005). "Fundamentals of Radar Signal Processing"
    - Levanon, N. & Mozeson, E. (2004). "Radar Signals"
    - Barker, R.H. (1953). "Group Synchronizing of Binary Digital Systems"
"""

import numpy as np
import pytest

from radarsim.signal.cfar import CFARDetector, CFARType
from radarsim.signal.waveforms import BARKER_CODES, RadarWaveforms


class TestLFMCompressionGain:
    """
    A unit-amplitude chirp of N samples, filtered by its own matched filter,
    peaks at |y|^2 = N^2 against an input energy N: the gain is N
    (Richards 2005).
    """

    @pytest.mark.parametrize(
        ("bandwidth", "pulse_width", "sample_rate"),
        [(10e6, 10e-6, 100e6), (1e6, 10e-6, 50e6), (5e6, 20e-6, 50e6), (20e6, 5e-6, 100e6)],
    )
    def test_matched_filter_gain_is_the_number_of_samples(
        self, bandwidth, pulse_width, sample_rate
    ):
        chirp = RadarWaveforms.lfm_chirp(bandwidth, pulse_width, sample_rate)
        output = RadarWaveforms.matched_filter(chirp, chirp)
        gain_db = 10 * np.log10(np.max(np.abs(output) ** 2) / np.sum(np.abs(chirp) ** 2))
        assert gain_db == pytest.approx(10 * np.log10(len(chirp)), abs=0.01)

    @pytest.mark.parametrize(
        ("bandwidth", "pulse_width", "time_bandwidth"),
        [(10e6, 10e-6, 100), (1e6, 10e-6, 10), (5e6, 20e-6, 100), (20e6, 5e-6, 100)],
    )
    def test_compression_gain_is_the_time_bandwidth_product(
        self, bandwidth, pulse_width, time_bandwidth
    ):
        gain_db = RadarWaveforms.pulse_compression_gain(bandwidth, pulse_width)
        assert gain_db == pytest.approx(10 * np.log10(time_bandwidth), abs=1e-9)


class TestBarker13Sidelobes:
    """Barker-13: peak 13, every sidelobe of magnitude at most 1, PSL -22.28 dB
    (Levanon & Mozeson 2004)."""

    @pytest.fixture
    def autocorrelation(self):
        code = BARKER_CODES[13].astype(complex)
        return np.abs(np.correlate(code, code, mode="full"))

    def test_barker_13_main_peak_is_thirteen(self, autocorrelation):
        assert autocorrelation[12] == pytest.approx(13.0, abs=1e-12)

    def test_barker_13_peak_sidelobe_is_one_thirteenth(self, autocorrelation):
        sidelobes = np.delete(autocorrelation, 12)
        assert np.max(sidelobes) == pytest.approx(1.0, abs=1e-12)
        psl_db = 20 * np.log10(np.max(sidelobes) / autocorrelation[12])
        assert psl_db == pytest.approx(-22.28, abs=0.01)


class TestCACFARFalseAlarmRate:
    """
    CA-CFAR on complex Gaussian noise: square-law samples are exponential,
    and the threshold multiplier is set for the requested Pfa
    (Richards 2005).
    """

    @staticmethod
    def _false_alarms(pfa, n_samples, guard_cells=2, reference_cells=16, seed=0):
        rng = np.random.default_rng(seed)
        noise = rng.standard_normal(n_samples) + 1j * rng.standard_normal(n_samples)
        detector = CFARDetector(
            guard_cells=guard_cells,
            reference_cells=reference_cells,
            pfa=pfa,
            cfar_type=CFARType.CA,
        )
        detections, _ = detector.detect(np.abs(noise) ** 2, db_input=False)
        margin = guard_cells + reference_cells
        valid = detections[margin:-margin]
        return int(np.sum(valid)), len(valid)

    @pytest.mark.slow
    def test_false_alarm_count_at_pfa_1e_3_is_within_four_sigma(self):
        alarms, cells = self._false_alarms(1e-3, 100_000)
        # Four binomial sigmas: sliding-window decisions share reference cells,
        # so they are slightly correlated and the binomial spread is optimistic.
        sigma = np.sqrt(cells * 1e-3 * (1 - 1e-3))
        assert abs(alarms - 1e-3 * cells) <= 4 * sigma

    @pytest.mark.slow
    def test_false_alarm_rate_at_pfa_1e_4_is_within_a_factor_of_five(self):
        alarms, cells = self._false_alarms(1e-4, 500_000)
        assert 0.2 < (alarms / cells) / 1e-4 < 5.0


class TestBarkerCodes:
    """Test Barker code definitions and properties."""

    def test_barker_code_lengths(self):
        """Verify all defined Barker code lengths"""
        expected_lengths = [2, 3, 4, 5, 7, 11, 13]
        assert list(BARKER_CODES.keys()) == expected_lengths

    def test_barker13_sequence(self):
        """Barker-13 sequence must match reference"""
        # Reference: Barker, 1953
        expected = np.array([1, 1, 1, 1, 1, -1, -1, 1, 1, -1, 1, -1, 1])
        assert np.array_equal(BARKER_CODES[13], expected)

    def test_barker7_sequence(self):
        """Barker-7 sequence must match reference"""
        expected = np.array([1, 1, 1, -1, -1, 1, -1])
        assert np.array_equal(BARKER_CODES[7], expected)

    def test_all_barker_psl(self):
        """All Barker codes should have PSL = 1/N"""
        for length, code in BARKER_CODES.items():
            code_complex = code.astype(complex)
            autocorr = np.correlate(code_complex, code_complex, mode="full")

            center = len(code) - 1
            main_peak = np.abs(autocorr[center])
            sidelobes = np.abs(autocorr.copy())
            sidelobes[center] = 0
            max_sidelobe = np.max(sidelobes)

            # PSL should be exactly 1
            assert max_sidelobe == pytest.approx(1.0, abs=0.01), (
                f"Barker-{length} max sidelobe ({max_sidelobe}) should be 1"
            )

            # Main peak should equal N
            assert main_peak == pytest.approx(float(length), abs=0.01), (
                f"Barker-{length} main peak ({main_peak}) should be {length}"
            )


class TestLFMChirpGeneration:
    """Test LFM chirp waveform generation."""

    def test_chirp_length(self):
        """Chirp length should match pulse_width × sample_rate"""
        pulse_width = 10e-6
        sample_rate = 100e6

        chirp = RadarWaveforms.lfm_chirp(10e6, pulse_width, sample_rate)
        expected_length = int(pulse_width * sample_rate)

        assert len(chirp) == expected_length

    def test_chirp_unit_amplitude(self):
        """LFM chirp should have approximately unit amplitude"""
        chirp = RadarWaveforms.lfm_chirp(10e6, 10e-6, 100e6)
        amplitudes = np.abs(chirp)

        assert np.allclose(amplitudes, 1.0, atol=0.01)

    def test_up_vs_down_chirp(self):
        """Up and down chirps should be complex conjugates"""
        up_chirp = RadarWaveforms.lfm_chirp(10e6, 10e-6, 100e6, up_chirp=True)
        down_chirp = RadarWaveforms.lfm_chirp(10e6, 10e-6, 100e6, up_chirp=False)

        # Down chirp = complex conjugate of up chirp
        assert np.allclose(np.conj(up_chirp), down_chirp, atol=0.01)


class TestMatchedFilter:
    """Test matched filter implementation."""

    def test_matched_filter_output_length(self):
        """MF output length should be N + M - 1"""
        signal = np.random.randn(100) + 1j * np.random.randn(100)
        reference = np.random.randn(50) + 1j * np.random.randn(50)

        output = RadarWaveforms.matched_filter(signal, reference)
        expected_length = len(signal) + len(reference) - 1

        assert len(output) == expected_length

    def test_matched_filter_peak_at_center(self):
        """Autocorrelation peak should be at center"""
        pulse = np.ones(10, dtype=complex)

        output = RadarWaveforms.matched_filter(pulse, pulse)
        peak_idx = np.argmax(np.abs(output))
        expected_peak_idx = len(pulse) - 1  # Center for autocorrelation

        assert abs(peak_idx - expected_peak_idx) <= 1

    def test_matched_filter_snr_improvement(self):
        """MF should improve SNR by integration length"""
        # Create pulse + noise
        pulse_length = 100
        pulse = np.ones(pulse_length, dtype=complex)
        noise = (
            np.random.randn(pulse_length) + 1j * np.random.randn(pulse_length)
        ) * 0.1
        signal = pulse + noise

        # Apply matched filter
        output = RadarWaveforms.matched_filter(signal, pulse)

        # Peak should be approximately pulse_length²
        peak = np.max(np.abs(output))
        expected_peak = pulse_length  # pulse energy

        assert peak > 0.9 * expected_peak


class TestCFARDetector:
    """Test CFAR detector functionality."""

    def test_cfar_detects_strong_target(self):
        """CFAR should detect target well above noise floor"""
        # Create noise with embedded target
        n_samples = 1000
        noise = np.abs(np.random.randn(n_samples)) ** 2  # Exponential-like

        # Add strong target at center
        target_idx = 500
        noise[target_idx] = 100 * np.mean(noise)  # 20 dB above noise

        detector = CFARDetector(
            guard_cells=2, reference_cells=16, pfa=1e-4, cfar_type=CFARType.CA
        )

        detections, _ = detector.detect(noise)

        # Target should be detected
        assert detections[target_idx]

    @pytest.mark.parametrize(
        "cfar_type", [CFARType.CA, CFARType.GO, CFARType.SO, CFARType.OS]
    )
    def test_threshold_multiplier_achieves_requested_pfa(self, cfar_type):
        rng = np.random.default_rng(2026)
        sample_count = 100_000
        reference_per_side = 8
        detector = CFARDetector(
            guard_cells=2,
            reference_cells=reference_per_side,
            pfa=1e-3,
            cfar_type=cfar_type,
        )
        cut = rng.exponential(size=sample_count)
        reference = rng.exponential(
            size=(sample_count, 2 * reference_per_side)
        )
        if cfar_type == CFARType.CA:
            estimate = reference.mean(axis=1)
        elif cfar_type == CFARType.GO:
            estimate = np.maximum(
                reference[:, :reference_per_side].mean(axis=1),
                reference[:, reference_per_side:].mean(axis=1),
            )
        elif cfar_type == CFARType.SO:
            estimate = np.minimum(
                reference[:, :reference_per_side].mean(axis=1),
                reference[:, reference_per_side:].mean(axis=1),
            )
        else:
            estimate = np.partition(reference, detector.os_rank - 1, axis=1)[
                :, detector.os_rank - 1
            ]
        measured = np.mean(cut > detector.threshold_multiplier * estimate)
        standard_deviation = np.sqrt(1e-3 * (1.0 - 1e-3) / sample_count)
        assert abs(measured - 1e-3) < 4.0 * standard_deviation

    def test_true_2d_ca_cfar_detects_target_and_returns_calibrated_threshold(self):
        rng = np.random.default_rng(9)
        power = rng.exponential(size=(64, 96))
        power[32, 48] = 100.0
        detector = CFARDetector(
            guard_cells=1,
            reference_cells=3,
            pfa=1e-3,
            cfar_type=CFARType.CA,
        )

        detections, thresholds = detector.detect_2d(power, db_input=False)

        assert detections[32, 48]
        assert thresholds[32, 48] > 0.0
        assert not np.any(thresholds[:4])

    def test_cfar_loss_is_positive_and_relative_to_known_noise_threshold(self):
        loss_db = CFARDetector.calculate_cfar_loss(32, 1e-6)
        assert loss_db == pytest.approx(0.94, abs=0.05)

    def test_invalid_cfar_configuration_and_input_are_rejected(self):
        with pytest.raises(ValueError, match="pfa"):
            CFARDetector(pfa=1.0)
        detector = CFARDetector()
        with pytest.raises(ValueError, match="non-negative"):
            detector.detect(np.array([1.0, -1.0, 2.0]))
