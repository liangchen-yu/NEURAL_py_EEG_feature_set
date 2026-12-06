"""Flat channels and zero power (step c1).

With the reference missing-data rule (params['MISSING_DATA_RULE'] =
'reference', the default) a value whose denominator is 0 is NaN, without
warnings, as in neural_eeg_features 0.6.1 (NEURAL_parameters.undefined_as_nan):
relative power, flatness, entropy (also for a single bin), the edge frequency
and spectral_diff without power; Higuchi FD with a curve length of 0; Katz FD
with a denominator of 0; the envelope correlation of a flat channel; coherence
and BSI where their denominator is 0. With 'original' (the original settings)
every value is as before; the tests pin it.

The expected values are written out, or are the reference package's, recorded
once as literals (FLAT_SUMMARY, FLAT_ZERO_CHANNEL): neural_eeg_features 0.6.1,
run in its own environment (numba's cache outside both repositories), with its
default FeatureConfig for the 19 non-IBI features and channel_pairs
[('C3_O1', 'C4_O2'), ('C3_T3', 'C4_T4')], on flat_input() (its SHA-256 is
checked). There, as here, the zero channel's value is the same in every epoch.
Its katz_fd([0, 5, 0]) and higuchi_fd(zeros) are NaN; on coherence_input() its
coherence is NaN and its BSI 1; on a pair of zero channels its three
connectivity features are NaN; on a pair with one zero channel its BSI is 1 and
its correlation and coherence NaN. On constant_pair_input() (a channel
constant at 12.5 paired with noise) its correlation of the first epoch in the
two lowest bands is CONSTANT_PAIR_FIRST_EPOCH.

Synthetic data only.
"""
import contextlib
import io
import warnings

import numpy as np
import pandas as pd
import pytest

import neural_eeg_features_inputs as inputs
import test_neural_eeg_features_defaults as defaults
from NEURAL_py_EEG import (NEURAL_parameters, amplitude_features, connectivity_features, fd_features,
                           generate_all_features, rEEG, spectral_features)

FS = 64
NAN = float("nan")
INF = float("inf")
RTOL, ATOL = defaults.RTOL, defaults.ATOL
SPECTRAL = ["spectral_power", "spectral_relative_power", "spectral_flatness", "spectral_diff", "spectral_entropy",
            "spectral_edge_frequency"]
AMPLITUDE = ["amplitude_env_mean", "amplitude_env_SD", "amplitude_skew", "amplitude_kurtosis"]
REEG = ["rEEG_median", "rEEG_lower_margin", "rEEG_upper_margin", "rEEG_CV", "rEEG_asymmetry"]
CONNECTIVITY = ["connectivity_BSI", "connectivity_corr", "connectivity_coh_mean"]
SINGLE_CHANNEL = SPECTRAL + ["FD"] + AMPLITUDE + REEG
MAIN = {"spectral": spectral_features.main_spectral, "FD": fd_features.main_fd,
        "amplitude": amplitude_features.main_amplitude, "rEEG": rEEG.main_rEEG}


def group_settings(rule, group):
    params = NEURAL_parameters.NEURAL_parameters()
    params["MISSING_DATA_RULE"] = rule
    return NEURAL_parameters.group_settings(params, group)


def direct(rule, feature, x, **changes):
    """(values, warnings) of feature's function called directly on x with the
    defaults of its group and the missing-data rule rule."""
    group = feature.split("_")[0]
    settings = group_settings(rule, group)
    settings.update(changes)
    with warnings.catch_warnings(record=True) as seen:
        warnings.simplefilter("always")
        value = MAIN[group](x.copy(), FS, feature, settings)
    return np.atleast_1d(value), [str(w.message) for w in seen]


def connectivity(rule, feature, x, labels=("C3-O1", "C4-O2")):
    with warnings.catch_warnings(record=True) as seen:
        warnings.simplefilter("always")
        value = connectivity_features.main_connectivity(x.T.copy(), FS, feature, np.array(labels),
                                                        group_settings(rule, "connectivity"))
    return np.atleast_1d(value), [str(w.message) for w in seen]


# ---------------------------------------------------------------------------
# 1. A flat epoch, every single-channel feature called directly
# ---------------------------------------------------------------------------
# 16 s of zeros at 64 Hz: (the reference rule's values, the original rule's)
ZERO_EPOCH = {
    "spectral_power": ([0.0] * 4, [0.0] * 4),
    "spectral_relative_power": ([NAN] * 4, [0.0] * 4),
    "spectral_flatness": ([NAN] * 4, [INF] * 4),
    "spectral_diff": ([NAN] * 4, [NAN] * 4),
    "spectral_entropy": ([NAN] * 4, [-0.0] * 4),
    "spectral_edge_frequency": ([NAN], [0.0]),
    "FD": ([NAN], [NAN]),
    "amplitude_env_mean": ([0.0] * 4, [0.0] * 4),
    "amplitude_env_SD": ([0.0] * 4, [0.0] * 4),
    "amplitude_skew": ([NAN] * 4, [NAN] * 4),
    "amplitude_kurtosis": ([NAN] * 4, [NAN] * 4),
    "rEEG_median": ([0.0], [0.0]),
    "rEEG_lower_margin": ([0.0], [0.0]),
    "rEEG_upper_margin": ([0.0], [0.0]),
    "rEEG_CV": ([NAN], [NAN]),
    "rEEG_asymmetry": ([NAN], [NAN]),
}


def test_a_flat_epoch_called_directly():
    """Every single-channel feature on 16 s of zeros: the reference package's
    values (NaN where a denominator is 0), without a warning, with the
    reference rule; the original values (relative power 0, flatness infinity,
    entropy -0, edge frequency 0 Hz; numpy's warnings) with the original rule.
    A constant non-zero epoch has no power in any band either: its relative
    power is NaN (original: 0)."""
    assert set(ZERO_EPOCH) == set(SINGLE_CHANNEL)
    for feature, (reference, original) in ZERO_EPOCH.items():
        value, caught = direct("reference", feature, np.zeros(16 * FS))
        np.testing.assert_array_equal(value, reference, err_msg=feature)
        assert caught == [], (feature, caught)
        value, caught = direct("original", feature, np.zeros(16 * FS))
        np.testing.assert_array_equal(value, original, err_msg=feature)
        if feature in ("spectral_relative_power", "spectral_flatness", "spectral_entropy"):
            assert np.signbit(value).all() == (feature == "spectral_entropy"), feature  # -0 stays -0
    constant = np.full(16 * FS, 12.5)
    for rule, expected in (("reference", [NAN] * 4), ("original", [0.0] * 4)):
        np.testing.assert_array_equal(direct(rule, "spectral_power", constant)[0], [0.0] * 4)
        np.testing.assert_array_equal(direct(rule, "spectral_relative_power", constant)[0], expected)


def test_entropy_of_a_single_bin():
    """A band with one bin (4-4.01 Hz: bin 256 of the 4096-point FFT at 64 Hz)
    has no entropy (log(1) = 0): NaN with the reference rule, as the
    reference package (it needs more than one bin); -infinity with the
    original rule. The other band is unchanged."""
    assert spectral_features.band_bins(4, 4.01, 4096, FS).tolist() == [256]
    x = inputs.make_input("64 Hz")[0][:16 * FS, 0].copy()
    bands = [[4, 4.01], [4, 7]]
    reference, caught = direct("reference", "spectral_entropy", x, freq_bands=bands)
    original, _ = direct("original", "spectral_entropy", x, freq_bands=bands)
    assert np.isnan(reference[0]) and caught == []
    assert original[0] == -INF
    assert reference[1] == original[1] and np.isfinite(reference[1])


def test_katz_with_a_zero_denominator():
    """[0, 5, 0]: log(d / L) + log(N - 1) = log(1 / 2) + log(2) = 0. NaN with
    the reference rule (the reference package's katz_fd: its divide), infinity
    with the original rule; the band filtered samples given directly."""
    filtered = [np.array([0.0, 5.0, 0.0])]
    for rule, expected in (("reference", NAN), ("original", INF)):
        settings = group_settings(rule, "FD")
        settings["method"] = "katz"
        with warnings.catch_warnings(record=True) as seen:
            warnings.simplefilter("always")
            value = fd_features.main_fd(np.zeros(3), FS, "FD", settings, filtered=filtered)
        np.testing.assert_array_equal(value, [expected])
        assert (seen == []) == (rule == "reference")
    assert fd_features.fd_katz([3, 7, 8, 9, 1]) == pytest.approx(2.3875, abs=1e-4)  # the docstring's example


# ---------------------------------------------------------------------------
# 2. Connectivity with flat channels, called directly
# ---------------------------------------------------------------------------
def coherence_input():
    """16 s of two seeded noise channels, the first scaled by 1e-170 and the
    second by 1e150: the first one's spectrum underflows to 0 (pxx * pyy = 0)
    while the cross-spectrum does not."""
    x = np.random.default_rng(7).normal(size=(16 * FS, 2))
    x[:, 0] *= 1e-170
    x[:, 1] *= 1e150
    return x


def test_connectivity_of_flat_channels():
    """One zero channel in a pair: BSI 1 (|0 - R| / (0 + R)), correlation and
    coherence NaN; both channels zero: all three NaN; with the reference rule
    without warnings (the original rule's values are the same, with numpy's
    and scipy's warnings). A spectrum that underflows to 0: coherence NaN with
    the reference rule, infinity with the original rule."""
    one = inputs.make_input("64 Hz")[0][:16 * FS, :2].copy()
    one[:, 0] = 0.0
    both = np.zeros((16 * FS, 2))
    for x, expected in ((one, {"connectivity_BSI": 1.0, "connectivity_corr": NAN, "connectivity_coh_mean": NAN}),
                        (both, dict.fromkeys(CONNECTIVITY, NAN))):
        for feature in CONNECTIVITY:
            reference, caught = connectivity("reference", feature, x)
            original, caught_original = connectivity("original", feature, x)
            np.testing.assert_array_equal(reference, [expected[feature]] * 4, err_msg=feature)
            np.testing.assert_array_equal(original, reference, err_msg=feature)
            assert caught == [], (feature, caught)
            if feature != "connectivity_coh_mean" and x is both:  # pins: the original rule's warnings
                assert caught_original, feature
    for rule, expected in (("reference", NAN), ("original", INF)):
        value, caught = connectivity(rule, "connectivity_coh_mean", coherence_input())
        np.testing.assert_array_equal(value, [expected] * 4)
        assert caught == []


# ---------------------------------------------------------------------------
# 3. A flat channel in a recording, at the defaults, against the reference package
# ---------------------------------------------------------------------------
FLAT_CHANNELS = ["C3_O1", "C4_O2", "C3_T3", "C4_T4"]
FLAT_SHA256 = "ca8ebe1fb19e31dd1945f3d765fa995c248bfdc743082c1b9d6152d9c11f1726"

FLAT_SUMMARY = {
    "spectral_power": [136.99892454455605, 61.091779206505976, 53.68971854724746, 137.9672262364001],
    "spectral_relative_power": [0.3738015844839707, 0.1458929455281135, 0.1427357941246922, 0.3349746867052459],
    "spectral_flatness": [0.7910734905108237, 0.9500633646771628, 0.9120472639663988, 0.9415076659012187],
    "spectral_diff": [0.02106160790845516, 0.03606957900072516, 0.02716516808715944, 0.026657181815998222],
    "spectral_entropy": [0.9592270842191074, 0.9905705220199883, 0.985534312178586, 0.9917886032488368],
    "spectral_edge_frequency": [27.078125],
    "FD": [1.865688180093266],
    "amplitude_skew": [0.11105981594772932, 0.003317069335809585, 0.0020957458060426406, 0.036942266822862606],
    "amplitude_kurtosis": [2.903899718941729, 2.858338333481999, 3.0450645691637743, 3.0578307847713346],
    "amplitude_env_mean": [268.7071618928996, 121.4731503680516, 104.3584260003887, 270.36077654505016],
    "amplitude_env_SD": [252.77994103852177, 111.94366373563614, 113.14285704599311, 266.3311493057644],
    "connectivity_BSI": [0.3782335439644295, 0.4403043551191968, 0.4460260538825209, 0.37772785006579285],
    "connectivity_corr": [0.3470768219823208, 0.3368977235828219, 0.40774517486269707, 0.3772480429118136],
    "connectivity_coh_mean": [0.3772202418754754, 0.3225054948997808, 0.3731507170206845, 0.3972089409276072],
    "rEEG_median": [82.88849611957647],
    "rEEG_lower_margin": [54.11226113009094],
    "rEEG_upper_margin": [120.02533504257727],
    "rEEG_CV": [0.23574655047734241],
    "rEEG_asymmetry": [0.05648257651067737],
}
# the zero channel's values (the reference package's per-channel table; the
# same in each of its epochs)
FLAT_ZERO_CHANNEL = {feature: reference for feature, (reference, original) in ZERO_EPOCH.items()}


def flat_input():
    """128 s of four channels of the clean 64 Hz fixture input, the first, C3_O1, all zero."""
    x = inputs.make_input("64 Hz")[0][:128 * FS, [inputs.CHANNELS.index(c) for c in FLAT_CHANNELS]].copy()
    x[:, 0] = 0.0
    return x


def test_a_flat_channel_matches_the_reference_package():
    """flat_input at the defaults, each non-IBI feature: the summaries
    (feat_st and feats_median_all) the reference package's within the
    tolerance of the fixture comparisons; the zero channel's values (every
    epoch; rEEG: its one window) the reference package's; no warning."""
    x = flat_input()
    assert inputs.sha256(x) == FLAT_SHA256
    for feature, expected in FLAT_SUMMARY.items():
        data = {"eeg_data": pd.DataFrame(x, columns=FLAT_CHANNELS), "Fs": FS, "ch_labels": list(FLAT_CHANNELS)}
        with warnings.catch_warnings(record=True) as seen, contextlib.redirect_stdout(io.StringIO()):
            warnings.simplefilter("always")
            per_epochs, names, feat_st, median_ch, median_all = generate_all_features.generate_all_features(
                data, feat_set=[feature])
        assert [str(w.message) for w in seen] == [], feature
        np.testing.assert_allclose(feat_st[feature], expected, rtol=RTOL, atol=ATOL, err_msg=feature)
        np.testing.assert_allclose(median_all.to_numpy(dtype=float)[0], expected, rtol=RTOL, atol=ATOL,
                                   err_msg=feature)
        if feature in FLAT_ZERO_CHANNEL:
            zero = np.asarray(per_epochs, dtype=float)[0]  # the zero channel: [epoch][band]
            assert zero.shape[0] == 29, feature
            # rEEG: its one 128 s window, in the first row (the other rows NaN)
            rows = zero[[0]] if feature.startswith("rEEG") else zero
            np.testing.assert_array_equal(rows, np.tile(FLAT_ZERO_CHANNEL[feature], (len(rows), 1)), err_msg=feature)


CONSTANT_PAIR_SHA256 = "c7fa4bdeb1863aa325234c68daecd846750febfa982bd399ee691cc13a1c7889"
# The reference package's connectivity_corr of the first epoch (0-16 s) in the
# two lowest bands, where the filtered constant channel is the taper's
# transient. In most other epochs it is at rounding level, and the correlation
# with it is rounding noise (one-ulp changes of the input move it by up to 350
# times, in both packages), so only its range is checked there.
CONSTANT_PAIR_FIRST_EPOCH = [-0.14301395497873834, -0.3295299753671397]


def constant_pair_input():
    """192 s at 64 Hz: C3-O1 constant at 12.5, C4-O2 seeded noise."""
    x = np.empty((192 * FS, 2))
    x[:, 0] = 12.5
    x[:, 1] = np.random.default_rng(2026).normal(scale=20.0, size=192 * FS)
    return x


def test_a_constant_channel_paired_with_noise():
    """connectivity_corr at the defaults, with warnings as errors: no warning
    (scipy.stats.pearsonr gave 17 NearConstantInputWarning, in the middle
    epochs of 7-13 Hz); every value finite and in [-1, 1]; the first epoch of
    the two lowest bands the reference package's."""
    x = constant_pair_input()
    assert inputs.sha256(x) == CONSTANT_PAIR_SHA256
    data = {"eeg_data": pd.DataFrame(x, columns=["C3-O1", "C4-O2"]), "Fs": FS, "ch_labels": ["C3-O1", "C4-O2"]}
    with warnings.catch_warnings(), contextlib.redirect_stdout(io.StringIO()):
        warnings.simplefilter("error")
        median_ch = generate_all_features.generate_all_features(data, feat_set=["connectivity_corr"])[3]
    epochs = median_ch.to_numpy(dtype=float)  # one pair: its values, [epoch][band]
    assert epochs.shape == (45, 4)
    assert np.isfinite(epochs).all() and (np.abs(epochs) <= 1).all()
    np.testing.assert_allclose(epochs[0, :2], CONSTANT_PAIR_FIRST_EPOCH, rtol=RTOL, atol=ATOL)


# envelope_correlation's input lengths: every length from 2 to 64 samples, the
# powers of two up to 4096 and 1000, and 20 seeded random lengths up to 8192
ENVELOPE_LENGTHS = sorted(set(range(2, 65)) | {128, 256, 512, 1000, 1024, 2048, 4096}
                          | set(np.random.default_rng(11).integers(2, 8193, 20).tolist()))


def test_the_reference_rule_never_calls_pearsonr(monkeypatch):
    """With the reference rule (the default) every correlation is the
    reference package's formula, never scipy.stats.pearsonr (which warns on
    nearly constant envelopes), whatever the length or the values. Made to
    raise, pearsonr is not reached by envelope_correlation on envelopes of
    each length of ENVELOPE_LENGTHS (seeded squared noise, whose correlation
    is numpy's corrcoef to 1e-12; a constant envelope, NaN; a nearly constant
    one, a number), nor by connectivity_corr through generate_all_features at
    64, 128 and 256 Hz (16 s epochs of 1024, 2048 and 4096 samples), all
    without warnings. With the original rule it is reached, and fails."""
    calls = []

    def pearsonr(*args, **kwargs):
        calls.append(len(args[0]))
        raise AssertionError("scipy.stats.pearsonr called")

    monkeypatch.setattr(connectivity_features.stats, "pearsonr", pearsonr)
    reference = {"MISSING_DATA_RULE": "reference"}
    rng = np.random.default_rng(7)
    labels = ["C3-O1", "C4-O2"]
    with warnings.catch_warnings(), contextlib.redirect_stdout(io.StringIO()):
        warnings.simplefilter("error")
        for n in ENVELOPE_LENGTHS:
            env1, env2 = rng.normal(size=(2, n)) ** 2
            assert connectivity_features.envelope_correlation(env1, env2, reference) == pytest.approx(
                np.corrcoef(env1, env2)[0, 1], rel=0, abs=1e-12), n
            assert np.isnan(connectivity_features.envelope_correlation(env1, np.full(n, 2.5), reference)), n
            nearly = 2.5 + 1e-12 * rng.normal(size=n)
            assert np.isfinite(connectivity_features.envelope_correlation(nearly, env2, reference)), n
        for fs in (64, 128, 256):
            x = rng.normal(scale=20.0, size=(64 * fs, 2))
            data = {"eeg_data": pd.DataFrame(x, columns=labels), "Fs": fs, "ch_labels": labels}
            median_ch = generate_all_features.generate_all_features(data, feat_set=["connectivity_corr"])[3]
            assert np.isfinite(median_ch.to_numpy(dtype=float)).all(), fs
    assert calls == []
    with pytest.raises(AssertionError, match="^scipy.stats.pearsonr called$"):
        connectivity_features.envelope_correlation(env1, env2, {"MISSING_DATA_RULE": "original"})
    params = NEURAL_parameters.NEURAL_parameters()
    params["MISSING_DATA_RULE"] = "original"
    with pytest.raises(ValueError, match="^Feature connectivity_corr failed: AssertionError: scipy.stats.pearsonr"):
        generate_all_features.generate_all_features(data, feat_set=["connectivity_corr"], params=params)
    assert len(calls) == 2
