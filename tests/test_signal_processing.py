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
from radarsim.signal.waveforms import BARKER_CODES, matched_filter, pulse_samples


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
        chirp = pulse_samples("lfm", bandwidth, pulse_width, sample_rate)
        output = matched_filter(chirp, chirp)
        gain_db = 10 * np.log10(np.max(np.abs(output) ** 2) / np.sum(np.abs(chirp) ** 2))
        assert gain_db == pytest.approx(10 * np.log10(len(chirp)), abs=0.01)

    @pytest.mark.parametrize(
        ("bandwidth", "pulse_width"), [(10e6, 10e-6), (5e6, 20e-6), (20e6, 5e-6), (2e6, 100e-6)]
    )
    def test_compressed_pulse_is_one_over_the_bandwidth_wide(self, bandwidth, pulse_width):
        """The -4 dB width of the compressed LFM pulse is 1/B (Levanon & Mozeson 2004)."""
        sample_rate = 40.0 * bandwidth
        chirp = pulse_samples("lfm", bandwidth, pulse_width, sample_rate)
        envelope = np.abs(matched_filter(chirp, chirp))
        above = np.flatnonzero(envelope >= envelope.max() * 10 ** (-3.92 / 20))
        width_s = (above[-1] - above[0] + 1) / sample_rate
        assert width_s == pytest.approx(1.0 / bandwidth, rel=0.08)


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


class TestLFMPulse:
    def test_length_and_amplitude(self):
        chirp = pulse_samples("lfm", 10e6, 10e-6, 100e6)
        assert len(chirp) == 1000
        np.testing.assert_allclose(np.abs(chirp), 1.0, atol=1e-12)

    def test_frequency_sweeps_the_bandwidth_upwards(self):
        bandwidth, sample_rate = 10e6, 100e6
        chirp = pulse_samples("lfm", bandwidth, 10e-6, sample_rate)
        frequency = np.diff(np.unwrap(np.angle(chirp))) * sample_rate / (2 * np.pi)
        assert frequency[0] == pytest.approx(-bandwidth / 2, rel=0.01)
        assert frequency[-1] == pytest.approx(bandwidth / 2, rel=0.01)
        assert np.all(np.diff(frequency) > 0)


class TestMatchedFilter:
    def test_equals_the_correlation_sum(self):
        rng = np.random.default_rng(3)
        signal = rng.standard_normal(100) + 1j * rng.standard_normal(100)
        reference = rng.standard_normal(50) + 1j * rng.standard_normal(50)
        output = matched_filter(signal, reference)
        assert len(output) == 149
        np.testing.assert_allclose(output, np.correlate(signal, reference, mode="full"), atol=1e-9)

    def test_echo_peaks_at_its_delay(self):
        chirp = pulse_samples("lfm", 10e6, 10e-6, 100e6)
        received = np.zeros(4000, dtype=complex)
        received[1234 : 1234 + len(chirp)] = chirp
        peak = int(np.argmax(np.abs(matched_filter(received, chirp))))
        assert peak == 1234 + len(chirp) - 1

    def test_output_snr_is_the_pulse_energy_over_the_noise_density(self):
        """Peak^2 / noise variance at the output is E / sigma^2 for white noise of variance sigma^2."""
        rng = np.random.default_rng(5)
        chirp = pulse_samples("lfm", 10e6, 10e-6, 100e6)
        sigma = 2.0
        noise = sigma * (rng.standard_normal((400, 3000)) + 1j * rng.standard_normal((400, 3000))) / np.sqrt(2)
        outputs = np.array([matched_filter(row, chirp)[len(chirp) : 3000] for row in noise])
        noise_power = float(np.mean(np.abs(outputs) ** 2))
        energy = float(np.sum(np.abs(chirp) ** 2))
        assert energy**2 / noise_power == pytest.approx(energy / sigma**2, rel=0.03)
