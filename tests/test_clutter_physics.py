import numpy as np
import pytest

from radarsim.physics.clutter import ClutterModel


def test_constant_gamma_ground_reflectivity_uses_sine_grazing_law():
    sigma0_db = ClutterModel.ground_clutter_sigma0(
        np.radians(30.0), gamma_db=-20.0
    )
    assert sigma0_db == pytest.approx(-23.010299956639813)


def test_constant_gamma_ground_reflectivity_increases_with_grazing_angle():
    values = [
        ClutterModel.ground_clutter_sigma0(np.radians(angle), terrain_type="rural")
        for angle in (0.1, 1.0, 10.0, 45.0)
    ]
    assert np.all(np.diff(values) > 0.0)


def test_constant_gamma_rejects_unknown_uncalibrated_terrain():
    with pytest.raises(ValueError, match="unknown terrain type"):
        ClutterModel.ground_clutter_sigma0(np.radians(5.0), "tundra")


@pytest.mark.parametrize(
    ("polarization", "expected_db"),
    (
        ("HH", -14.152949283094422),
        ("VV", -12.747674016980767),
        ("HV", -24.20084898920081),
    ),
)
def test_oh1992_bare_soil_reference_case(polarization, expected_db):
    sigma0_db = ClutterModel.bare_soil_oh1992_sigma0(
        np.radians(40.0),
        5.0,
        complex(8.0, -0.8),
        0.01,
        polarization,
    )
    assert sigma0_db == pytest.approx(expected_db, abs=1e-12)


@pytest.mark.parametrize(
    "args",
    (
        (np.radians(19.9), 5.0, complex(8.0, -0.8), 0.01, "HH"),
        (np.radians(80.1), 5.0, complex(8.0, -0.8), 0.01, "HH"),
        (np.radians(40.0), 0.9, complex(8.0, -0.8), 0.01, "HH"),
        (np.radians(40.0), 5.0, complex(0.8, -0.1), 0.01, "HH"),
        (np.radians(40.0), 5.0, complex(8.0, 0.8), 0.01, "HH"),
        (np.radians(40.0), 5.0, complex(8.0, -0.8), 0.0005, "HH"),
    ),
)
def test_oh1992_rejects_inputs_outside_measurement_domain(args):
    with pytest.raises(ValueError):
        ClutterModel.bare_soil_oh1992_sigma0(*args)


@pytest.mark.parametrize(
    ("grazing_deg", "sea_state", "frequency_ghz", "polarization", "expected_db"),
    (
        (0.1, 0, 0.5, "HH", -112.42869977373226),
        (3.0, 3, 9.3, "HH", -40.888859947001855),
        (10.0, 4, 17.0, "VV", -29.211852646254712),
        (60.0, 6, 35.0, "VV", -14.770213739853158),
    ),
)
def test_nrl_five_parameter_sea_reflectivity(
    grazing_deg, sea_state, frequency_ghz, polarization, expected_db
):
    sigma0_db = ClutterModel.sea_clutter_sigma0(
        np.radians(grazing_deg), sea_state, frequency_ghz, polarization
    )
    assert sigma0_db == pytest.approx(expected_db, abs=1e-12)


def test_nrl_sea_reflectivity_increases_with_sea_state():
    values = [
        ClutterModel.sea_clutter_sigma0(np.radians(3.0), state, 10.0, "HH")
        for state in range(7)
    ]
    assert np.all(np.diff(values) > 0.0)


@pytest.mark.parametrize(
    "args",
    (
        (np.radians(0.09), 3, 10.0, "HH"),
        (np.radians(60.01), 3, 10.0, "HH"),
        (np.radians(3.0), 3, 0.49, "HH"),
        (np.radians(3.0), 7, 10.0, "HH"),
        (np.radians(3.0), 3, 10.0, "HV"),
    ),
)
def test_nrl_model_rejects_inputs_outside_validation_domain(args):
    with pytest.raises(ValueError):
        ClutterModel.sea_clutter_sigma0(*args)


def test_surface_resolution_cell_uses_pulse_and_both_beamwidths():
    area = ClutterModel.surface_resolution_cell_area(
        range_m=20_000.0,
        pulse_width_s=1e-6,
        azimuth_beamwidth_rad=np.radians(2.0),
        elevation_beamwidth_rad=np.radians(3.0),
        grazing_angle_rad=np.radians(5.0),
    )
    range_extent = 299_792_458.0e-6 / 2.0 / np.cos(np.radians(5.0))
    cross_range = 40_000.0 * np.tan(np.radians(1.0))
    # Pulse-limited strip R theta x (c tau / 2) sec(psi): Skolnik 2008, Ch. 7.
    assert area == pytest.approx(range_extent * cross_range)


def test_beam_limited_cell_is_the_elliptical_footprint():
    area = ClutterModel.surface_resolution_cell_area(
        range_m=5_000.0,
        pulse_width_s=100e-6,
        azimuth_beamwidth_rad=np.radians(2.0),
        elevation_beamwidth_rad=np.radians(2.0),
        grazing_angle_rad=np.radians(60.0),
    )
    minor = 10_000.0 * np.tan(np.radians(1.0))
    major = minor / np.sin(np.radians(60.0))
    assert area == pytest.approx(np.pi / 4.0 * minor * major)


def test_platform_motion_spread_matches_skolnik_0_6_v_theta_over_lambda():
    wavelength, speed, beamwidth = 0.03, 250.0, np.radians(3.0)
    sigma_v = ClutterModel.platform_motion_spread_mps(speed, beamwidth, np.radians(90.0))
    assert 2.0 * sigma_v / wavelength == pytest.approx(0.6 * speed / wavelength * beamwidth, rel=2e-3)
    assert ClutterModel.platform_motion_spread_mps(speed, beamwidth, 0.0) == 0.0


def test_weibull_exceedance_is_rayleigh_at_shape_two_and_matches_samples():
    assert ClutterModel.weibull_exceedance(13.8, 2.0) == pytest.approx(np.exp(-13.8))
    rng = np.random.default_rng(5)
    for shape in (0.8, 1.2, 1.6):
        # The sampler takes the shape of the power, i.e. half the amplitude shape.
        power = ClutterModel.ground_clutter_weibull(0.0, 1.0, shape / 2.0, 2_000_000, rng)
        for threshold in (3.0, 8.0):
            assert np.mean(power > threshold) == pytest.approx(
                ClutterModel.weibull_exceedance(threshold, shape), rel=0.08
            )


def test_k_exceedance_matches_samples_and_tends_to_rayleigh():
    rng = np.random.default_rng(6)
    for nu in (0.5, 1.0, 5.0):
        power = ClutterModel.sea_clutter_k_distribution(0.0, 1.0, size=2_000_000, rng=rng, shape_nu=nu)
        for threshold in (3.0, 8.0):
            assert np.mean(power > threshold) == pytest.approx(
                ClutterModel.k_distribution_exceedance(threshold, nu), rel=0.08
            )
    assert ClutterModel.k_distribution_exceedance(9.0, 150.0) == pytest.approx(np.exp(-9.0), rel=0.3)
    assert ClutterModel.k_distribution_exceedance(9.0, 0.5) > 20 * np.exp(-9.0)


def test_sea_clutter_is_spikier_at_low_grazing_and_in_horizontal_polarisation():
    nu = ClutterModel.sea_k_shape
    assert nu(np.radians(0.5), 300.0, "HH") < nu(np.radians(5.0), 300.0, "HH")
    assert nu(np.radians(1.0), 300.0, "HH") < nu(np.radians(1.0), 300.0, "VV")
    # The empirical fit by hand: psi 1 deg, A_c 100 m, VV.
    assert nu(np.radians(1.0), 100.0, "VV") == pytest.approx(10 ** (0.625 * 2 - 1.39))


def test_noise_and_clutter_are_combined_as_powers():
    sinr_db = ClutterModel.signal_to_noise_plus_clutter_db(
        snr_db=20.0, target_rcs_m2=1.0, clutter_rcs_m2=0.1
    )
    assert sinr_db == pytest.approx(-10.0 * np.log10(0.01 + 0.1))


def test_zero_clutter_preserves_thermal_snr():
    assert ClutterModel.signal_to_noise_plus_clutter_db(
        13.5, 2.0, 0.0
    ) == pytest.approx(13.5)


# ------------------------------------------------- false alarms in clutter


def test_rayleigh_clutter_and_one_pulse_keep_the_design_false_alarm_rate():
    for cnr in (0.5, 10.0, 1000.0):
        assert ClutterModel.false_alarm_probability(1e-6, cnr, "weibull", 2.0) == pytest.approx(
            1e-6, rel=0.01
        )
        assert ClutterModel.false_alarm_probability(1e-6, cnr, "k", 5000.0) == pytest.approx(
            1e-6, rel=0.01
        )
    assert ClutterModel.false_alarm_probability(1e-6, 0.0, "k", 0.3, 8) == 1e-6


def test_clutter_dominated_cell_tends_to_the_clutter_exceedance():
    threshold = -np.log(1e-4)
    assert ClutterModel.false_alarm_probability(1e-4, 1e5, "k", 1.0) == pytest.approx(
        ClutterModel.k_distribution_exceedance(threshold, 1.0), rel=0.05
    )
    assert ClutterModel.false_alarm_probability(1e-4, 1e5, "weibull", 1.2) == pytest.approx(
        ClutterModel.weibull_exceedance(threshold, 1.2), rel=0.05
    )


@pytest.mark.parametrize(
    "family, shape, cnr, pulses",
    [("k", 1.0, 10.0, 1), ("k", 0.5, 3.0, 4), ("weibull", 1.2, 10.0, 1), ("weibull", 2.0, 10.0, 4)],
)
def test_clutter_false_alarm_probability_matches_a_monte_carlo(family, shape, cnr, pulses):
    from scipy import special

    trials, pfa = 1_000_000, 1e-3
    rng = np.random.default_rng(17)
    if family == "k":
        intensity = rng.gamma(shape, 1.0 / shape, trials) * rng.exponential(1.0, trials)
    else:
        k = shape / 2.0
        intensity = rng.weibull(k, trials) / special.gamma(1.0 + 1.0 / k)
    clutter = np.sqrt(cnr * intensity)[:, None]  # holds its value over the dwell
    noise = (
        rng.standard_normal((trials, pulses)) + 1j * rng.standard_normal((trials, pulses))
    ) / np.sqrt(2)
    statistic = (np.abs(clutter + noise) ** 2).sum(axis=1)
    measured = np.mean(statistic > special.gammainccinv(pulses, pfa) * (1.0 + cnr))
    assert ClutterModel.false_alarm_probability(pfa, cnr, family, shape, pulses) == pytest.approx(
        measured, rel=0.06
    )


def test_spikier_clutter_and_frozen_clutter_raise_the_false_alarm_rate():
    rate = ClutterModel.false_alarm_probability
    assert rate(1e-6, 10.0, "k", 0.3) > rate(1e-6, 10.0, "k", 3.0) > 1e-6
    assert rate(1e-6, 10.0, "weibull", 1.0) > rate(1e-6, 10.0, "weibull", 1.6) > 1e-6
    # Rayleigh clutter that does not change over eight pulses is not averaged.
    assert rate(1e-6, 10.0, "weibull", 2.0, 8) > 1e-3
