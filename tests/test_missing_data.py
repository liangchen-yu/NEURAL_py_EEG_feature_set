"""The missing-data rule, params['MISSING_DATA_RULE'] (step 5: 5a, 5b).

'reference': missing samples (NaN) are handled as by neural_eeg_features 0.6.1,
the default since 5b (with EPOCH_IGNORE_PRC_NANS 20); 'original': as by the
original NEURAL (the original settings: with 50). NEURAL_parameters.MISSING_DATA_RULES
describes both. Most tests here pass the rule explicitly, so they do not depend
on the default.

Every expected value is written out here, or is the reference package's,
recorded once as a literal (the GAPS_, ONE_RANGE_, MIXED_ and REEG_GAP_
values): neural_eeg_features 0.6.1, run in its own environment (with numba's
cache outside both repositories), with its default FeatureConfig for the
features listed and channel_pairs = neural_eeg_features_inputs.PAIRS (it
pairs only names with '-'), on the inputs that gaps_input, one_range_input
and mixed_input build here (their SHA-256 is checked, so the inputs are those
the values were recorded on), and rEEG_median on reeg_gap_input. Its gate
(extraction._usable) was recorded on the cases of GATE.

Synthetic data only.
"""
import contextlib
import io
import os
import re
import subprocess
import sys
import traceback
import warnings

import numpy as np
import pandas as pd
import pytest

import edge_cases
import neural_eeg_features_inputs as inputs
import neural_outputs
import test_neural_eeg_features_defaults as defaults
from NEURAL_py_EEG import (NEURAL_parameters, amplitude_features, connectivity_features, fd_features,
                           generate_all_features, rEEG, spectral_features, utils)

FS = 64
CHANNELS = inputs.CHANNELS
RTOL, ATOL = defaults.RTOL, defaults.ATOL  # as the comparison with the reference fixtures
NAN = float("nan")
SPECTRAL = ["spectral_power", "spectral_relative_power", "spectral_flatness", "spectral_diff", "spectral_entropy",
            "spectral_edge_frequency"]
AMPLITUDE = ["amplitude_env_mean", "amplitude_env_SD", "amplitude_skew", "amplitude_kurtosis"]
REEG = ["rEEG_median", "rEEG_lower_margin", "rEEG_upper_margin", "rEEG_CV", "rEEG_asymmetry"]
CONNECTIVITY = ["connectivity_BSI", "connectivity_corr", "connectivity_coh_mean"]
NON_IBI = SPECTRAL + ["FD"] + AMPLITUDE + REEG + CONNECTIVITY


def settings(rule, threshold=20, **changes):
    """NEURAL_parameters() with this missing-data rule and threshold
    (EPOCH_IGNORE_PRC_NANS; 20, the reference package's) and any other
    changes of its top-level settings."""
    params = NEURAL_parameters.NEURAL_parameters()
    params["MISSING_DATA_RULE"], params["EPOCH_IGNORE_PRC_NANS"] = rule, threshold
    params.update(changes)
    return params


def run(x, channels, features, params, caught=None):
    """generate_all_features on x (samples x channels, 64 Hz). Its warnings
    are added to caught, if given, else ignored."""
    data = {"eeg_data": pd.DataFrame(x, columns=list(channels)), "Fs": FS, "ch_labels": list(channels)}
    with warnings.catch_warnings(record=True) as seen, contextlib.redirect_stdout(io.StringIO()):
        warnings.simplefilter("always")
        out = generate_all_features.generate_all_features(data, feat_set=features, params=params)
    if caught is not None:
        caught.extend(str(w.message) for w in seen)
    return out


def columns(out, feature):
    """feats_median_ch's columns of feature (its bands, in order)."""
    return [name for name in out[1] if name.startswith(feature + "__")]


def finite_median(values, axis):
    """The median of the finite values along axis, NaN where there are none
    (the reference package's _numeric.median), written out."""
    return defaults.finite_median(values, axis)


def cause_of(error):
    """(type, text, functions of the traceback) of the error behind error."""
    cause = error.__context__
    return type(cause), str(cause), [frame.name for frame in traceback.extract_tb(cause.__traceback__)]


def set_nan(x, channel, first, last):
    x[int(round(first * FS)):int(round(last * FS)), CHANNELS.index(channel)] = np.nan


def clean(seconds, channels=8):
    """The first seconds of the clean 64 Hz input of the reference fixtures."""
    return inputs.make_input("64 Hz")[0][:seconds * FS, :channels].copy()


def gaps_input():
    """192 s of the clean 64 Hz input with staggered gaps: C3_O1 20-21 s and
    98-98.2 s, C3_T3 100-100.5 s, Cz_C3 60-63.2 s (205 samples), C4_Cz 10-80 s
    (whole epochs without data in a channel that is not paired), and F4_C4
    without any sample."""
    x = clean(192)
    set_nan(x, "C3_O1", 20, 21)
    set_nan(x, "C3_O1", 98, 98.2)
    set_nan(x, "C3_T3", 100, 100.5)
    set_nan(x, "Cz_C3", 60, 63.2)
    set_nan(x, "C4_Cz", 10, 80)
    x[:, CHANNELS.index("F4_C4")] = np.nan
    return x


def one_range_input():
    """128 s of C3_O1 with data only from 10 to 11 s: a single finite rEEG range."""
    x = clean(128, 1)
    keep = x[10 * FS:11 * FS].copy()
    x[:] = np.nan
    x[10 * FS:11 * FS] = keep
    return x


def mixed_input():
    """16 s (one epoch) of C3_O1 and C4_O2, with 600 of C3_O1's 1,024 samples missing."""
    x = clean(16, 2)
    x[:600, 0] = np.nan
    return x


def reeg_gap_input():
    """tests/test_reeg_windows.py's input: 192 s, 70 s of it missing (54.7 % of the first rEEG window)."""
    x = np.random.default_rng(5).normal(scale=20, size=(192 * 64, 1))
    x[10 * 64:80 * 64] = np.nan
    return x


GAPS_SHA256 = "39fa63310c6bbb71c57ade76a306f1c0f8c5016b6da1c4bbfcbe17194765f4c4"
ONE_RANGE_SHA256 = "3d8f8eeb40cfca03220b429ab7d6b7f07bbad3abdf31c9f06c0525449553cee6"
MIXED_SHA256 = "a82e8c244456fead7505ccae72830d523a6c1a376019bd1d8a3088f1af7f6ead"

# The reference package's values (see the module's docstring). Summaries: [band].
GAPS_SUMMARY = {
    "spectral_power": [124.97990337318488, 58.763121134145685, 50.00130011617325, 120.67648763396164],
    "amplitude_env_mean": [241.12610509972615, 129.85724964457148, 98.15591384783608, 246.24067005435788],
    "FD": [1.8635031326675642],
    "rEEG_median": [80.44091710963286],
    "rEEG_lower_margin": [52.92559863388601],
    "rEEG_upper_margin": [117.17701244415849],
    "rEEG_CV": [0.24966905897056052],
    "rEEG_asymmetry": [0.1105768628637253],
    "connectivity_BSI": [0.12486980034439638, 0.11796185553009611, 0.1186059388607355, 0.13009037249037286],
    "connectivity_corr": [0.3818184687465474, 0.32725614590885466, 0.5323689114484127, 0.35598288367082864],
    "connectivity_coh_mean": [0.397267439766307, 0.37088418270873025, 0.4281590475987261, 0.38706400010197667],
}
GAPS_PER_CHANNEL = {  # [channel, in the order of CHANNELS][band]
    "spectral_power": [
        [113.67636160306364, 58.763121134145685, 95.65117593018607, 109.43775377456643],  # C3_O1
        [157.41524318472875, 71.75334593368166, 115.89891151825739, 145.74827995772884],  # C4_O2
        [100.47506300094197, 43.32901991507758, 37.256342319674516, 92.51567203797082],  # Cz_C3
        [130.65975618830404, 49.58353846982888, 45.63994322016403, 104.11838229477542],  # C4_Cz
        [119.01137186969818, 57.88583825893336, 50.00130011617325, 120.67648763396164],  # C3_T3
        [162.93172023288597, 66.71580835849424, 55.59777286230947, 135.10391782799127],  # C4_T4
        [124.97990337318488, 67.07080700389722, 48.36100433158955, 124.00402836777583],  # F3_C3
        [NAN, NAN, NAN, NAN],  # F4_C4
    ],
    "amplitude_env_mean": [
        [241.12610509972615, 131.33458025014778, 213.91375554575353, 256.5796931804553],  # C3_O1
        [308.2189131892418, 133.32703114827973, 229.74629471538137, 286.80315481950896],  # C4_O2
        [194.71810890427372, 84.77696395609583, 73.78604004790216, 182.27418970643268],  # Cz_C3
        [240.75017265599882, 98.61967142569947, 86.77836845143983, 203.71083424470788],  # C4_Cz
        [233.82617109880036, 114.67388606086641, 98.15591384783608, 246.24067005435788],  # C3_T3
        [303.58733608594616, 131.34131508814485, 109.65169399944483, 267.2495416902602],  # C4_T4
        [250.5994143337511, 129.85724964457148, 96.67439923217157, 242.52284112034445],  # F3_C3
        [NAN, NAN, NAN, NAN],  # F4_C4
    ],
    "FD": [[1.8317010401437464], [1.8412470014364715], [1.8561419607360348], [1.864047817011116],
           [1.8650819415838755], [1.8635031326675642], [1.8648995269071333], [NAN]],
    "rEEG_median": [[84.5523866219685], [93.35047917634631], [65.92145619240569], [74.05361518827577],
                    [80.44091710963286], [84.51365660410129], [79.96921225325161], [NAN]],
    "rEEG_lower_margin": [[54.87566521302935], [57.86365499610899], [43.70912198221832], [45.720572023802006],
                          [52.92559863388601], [56.9364792383072], [48.275667375320836], [NAN]],
    "rEEG_upper_margin": [[124.42071648297468], [127.44369470525598], [93.70776822110525], [105.88267316488482],
                          [114.9394909122113], [122.71135674297796], [117.17701244415849], [NAN]],
    "rEEG_CV": [[0.27136338848456465], [0.24664585103824865], [0.2424401246665091], [0.25396943234353636],
                [0.24966905897056052], [0.24948308190077312], [0.2673841773265332], [NAN]],
    "rEEG_asymmetry": [[0.14971836409203743], [-0.02047965629516306], [0.1105768628637253], [0.05050843498461506],
                       [0.11266339720530756], [0.16235366392876535], [0.08337118002584297], [NAN]],
}
# Per epoch (feats_median_ch), {epoch start in seconds: [band]}. Pairs left: C3_O1-C4_O2 and
# C3_T3-C4_T4 at 0 and 40 s; C3_T3-C4_T4 only at 8 and 84 s; C3_O1-C4_O2 only at 100 s;
# none at 88 s (F3_C3-F4_C4 never: F4_C4 has no sample).
GAPS_CONNECTIVITY_EPOCHS = {
    "connectivity_BSI": {
        0: [0.12363568819017046, 0.14611718272416066, 0.11701187143968315, 0.13857009636665546],
        8: [0.09047760416045675, 0.15540542071150404, 0.1227428509157802, 0.1803809921964379],
        40: [0.10938767346470886, 0.1357092467118228, 0.12000784149844879, 0.11949032082165807],
        84: [0.17244066190332336, 0.13459602432689527, 0.16585384682128407, 0.11763745068335461],
        88: [NAN, NAN, NAN, NAN],
        100: [0.1417428875311206, 0.2329745193307966, 0.06259937615214345, 0.13730823018264812],
    },
    "connectivity_corr": {
        0: [0.6615508903520964, 0.5346601998039929, 0.4398255546212937, 0.4479650913560745],
        8: [0.4937181989524102, 0.4159175912932167, 0.32780697909149575, 0.31009519240161565],
        40: [0.3978813702023368, 0.47529950977413493, 0.4874751771728639, 0.35520552153919727],
        84: [0.14575716968555075, 0.2564562286385497, 0.47646922220893667, 0.3425876254923143],
        88: [NAN, NAN, NAN, NAN],
        100: [0.16593944783466213, 0.2162981375747064, 0.728049137962906, 0.3752998556748335],
    },
    "connectivity_coh_mean": {
        0: [0.4829677393477395, 0.40580956463501733, 0.3652559132253785, 0.3560574007081878],
        8: [0.3984753009627745, 0.28610666787194267, 0.3488031973536776, 0.3651987120857487],
        40: [0.3941880028213859, 0.4132360076421948, 0.34751730419853866, 0.3693587936549547],
        84: [0.337373105799917, 0.13328785986679856, 0.38075367390591075, 0.3972089409276072],
        88: [NAN, NAN, NAN, NAN],
        100: [0.30742123783872305, 0.294548951421971, 0.4872424976734316, 0.4069227542590656],
    },
}
# rEEG_median of C4_Cz (no data from 10 to 80 s) in its two windows, {start in seconds: value}
GAPS_REEG_MEDIAN_C4_CZ = {0: 77.96012429242703, 64: 70.14710608412452}
ONE_RANGE_SUMMARY = {"rEEG_median": 97.79825328656142, "rEEG_lower_margin": 97.79825328656142,
                     "rEEG_upper_margin": 97.79825328656142, "rEEG_CV": 0.0, "rEEG_asymmetry": NAN}
# Both: C4_O2's values (C3_O1's epoch is not used: 600 missing is not below the limit 204)
MIXED_SUMMARY = {
    "spectral_power": [320.5900141518462, 120.18739270997045, 147.60083544564685, 262.5743761729659],
    "amplitude_env_mean": [539.4446916860095, 226.9307248684343, 281.5809071649126, 501.85629655057403],
}
REEG_GAP_MEDIAN = 78.98313015747644  # rEEG_median of reeg_gap_input, its first window (0-128 s)


def assert_close(new, expected, what):
    np.testing.assert_allclose(np.asarray(new, dtype=float), np.asarray(expected, dtype=float), rtol=RTOL,
                               atol=ATOL, equal_nan=True, err_msg=what)


# ---------------------------------------------------------------------------
# 1. The setting
# ---------------------------------------------------------------------------
def test_the_default_is_the_reference_rule():
    """Since 5b: the reference package's rule and threshold (its max_nan_percent,
    20); the original settings keep the original's rule and 50."""
    assert NEURAL_parameters.MISSING_DATA_RULES == ("reference", "original")
    defaults = NEURAL_parameters.NEURAL_parameters()
    assert (defaults["MISSING_DATA_RULE"], defaults["EPOCH_IGNORE_PRC_NANS"]) == ("reference", 20)
    original = neural_outputs.original_settings()
    assert (original["MISSING_DATA_RULE"], original["EPOCH_IGNORE_PRC_NANS"]) == ("original", 50)


def test_no_rule_means_the_reference_rule():
    """As HOP_RULE and FILTER_RULE: a group's settings passed directly to its
    feature function, without the key, get the reference package's rule."""
    assert NEURAL_parameters.missing_data_rule({}) == "reference"
    assert NEURAL_parameters.missing_data_rule(NEURAL_parameters.NEURAL_parameters()["spectral"]) == "reference"
    assert NEURAL_parameters.missing_data_rule({"MISSING_DATA_RULE": "original"}) == "original"


@pytest.mark.parametrize("rule", ["reference", "original"])
def test_every_group_computed_per_epoch_gets_the_rule(rule):
    groups = ("spectral", "FD", "amplitude", "rEEG", "connectivity")
    assert NEURAL_parameters.MISSING_DATA_GROUPS == neural_outputs.MISSING_DATA_GROUPS == groups
    params = settings(rule)
    for group in groups:
        assert NEURAL_parameters.group_settings(params, group)["MISSING_DATA_RULE"] == rule
        assert edge_cases.group_settings(params, group)["MISSING_DATA_RULE"] == rule
        assert neural_outputs.original_group(group)["MISSING_DATA_RULE"] == "original"
    assert "MISSING_DATA_RULE" not in NEURAL_parameters.group_settings(without_rule(params), "spectral")


def without_rule(params):
    params = dict(params)
    del params["MISSING_DATA_RULE"]
    return params


def direct_call(group, x, settings_of_group, feature=None):
    """The feature function of group on x (one channel; connectivity: x for
    C3_O1 and C4_O2), with the settings given."""
    if group == "connectivity":
        return connectivity_features.main_connectivity(np.array([x, x[::-1].copy()]), FS,
                                                       feature or "connectivity_corr", np.array(["C3_O1", "C4_O2"]),
                                                       settings_of_group)
    main = {"spectral": spectral_features.main_spectral, "FD": fd_features.main_fd,
            "amplitude": amplitude_features.main_amplitude, "rEEG": rEEG.main_rEEG}[group]
    default = {"spectral": "spectral_power", "FD": "FD", "amplitude": "amplitude_env_mean", "rEEG": "rEEG_median"}
    return main(x, FS, feature or default[group], settings_of_group)


@pytest.mark.parametrize("rule", ["Reference", "", None, 1])
@pytest.mark.parametrize("group", ["spectral", "FD", "amplitude", "rEEG", "connectivity"])
def test_an_unknown_rule_raises_in_the_feature_functions(group, rule):
    group_settings = dict(NEURAL_parameters.NEURAL_parameters()[group], MISSING_DATA_RULE=rule)
    x = clean(128, 1)[:, 0]
    with pytest.raises(ValueError, match=r"^params\['MISSING_DATA_RULE'\] must be 'reference' or 'original'; "
                                         r"got %s$" % repr(rule).replace("'", r"\'")):
        direct_call(group, x, group_settings)


# ---------------------------------------------------------------------------
# 2. The threshold, with the reference rule (tests/test_params.py: BAD_PARAMS too)
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("value", [NAN, np.inf, -np.inf, -1, -1e-9, 100.5, np.float64(101)])
def test_a_threshold_outside_0_to_100_raises_before_any_work(value, monkeypatch):
    calls = []
    monkeypatch.setattr(generate_all_features, "overlap_epochs", lambda *args, **kwargs: calls.append(args))
    with pytest.raises(ValueError, match=r"^params\['EPOCH_IGNORE_PRC_NANS'\] must be from 0 to 100 percent; "
                                         r"got "):
        run(clean(16, 2), CHANNELS[:2], ["amplitude_env_mean"], settings("reference", value))
    assert calls == []


@pytest.mark.parametrize("value", [True, "20"])
def test_a_threshold_that_is_not_a_number_raises(value):
    with pytest.raises(ValueError, match=r"params\['EPOCH_IGNORE_PRC_NANS'\] must be a number"):
        run(clean(16, 2), CHANNELS[:2], ["amplitude_env_mean"], settings("reference", value))


@pytest.mark.parametrize("value", [0, 100, 19.9, np.float16(20), np.int64(20), np.float32(100)])
def test_thresholds_from_0_to_100_are_accepted(value):
    NEURAL_parameters.check_missing_data_threshold(value)
    out = run(clean(16, 2), CHANNELS[:2], ["amplitude_env_mean"], settings("reference", value))
    assert np.isfinite(np.asarray(out[0])).all()


@pytest.mark.parametrize("value", [-1, 150, NAN])
def test_the_original_rule_accepts_any_number_as_before(value):
    """-1 and NaN: no epoch is used; 150: every epoch."""
    out = run(clean(16, 2), CHANNELS[:2], ["amplitude_env_mean"], settings("original", value))
    assert np.isfinite(np.asarray(out[0])).all() == (value == 150)


# ---------------------------------------------------------------------------
# 3. The gate: which ordinary epochs the spectral, FD and amplitude features use
# ---------------------------------------------------------------------------
# (samples of the epoch, threshold, missing samples, used with 'reference', used with 'original').
# 'reference': fewer missing than int(n * threshold // 100), always with none missing, never with
# all (the reference package's, recorded); 'original': less than threshold percent missing.
GATE = [
    (1024, 20, 0, True, True),
    (1024, 20, 203, True, True),
    (1024, 20, 204, False, True),  # 204 is not below the limit 204; 19.92 % is below 20 %
    (1024, 20, 205, False, False),
    (1024, 20, 1024, False, False),
    (1024, 19.9, 202, True, True),
    (1024, 19.9, 203, False, True),  # limit int(203.776) = 203
    (1024, 0, 0, True, False),  # no missing sample: used even at 0
    (1024, 0, 1, False, False),
    (1024, 100, 1023, True, True),
    (1024, 100, 1024, False, False),
    (15360, np.float16(20), 3071, True, True),  # 15360 * float16(20) overflows in float16
    (15360, np.float16(20), 3072, False, False),
]


@pytest.mark.parametrize("n, threshold, missing, reference, original", GATE,
                         ids=["%d-%r-%d" % (n, float(t), m) for n, t, m, _, _ in GATE])
def test_the_gate(n, threshold, missing, reference, original):
    x = np.zeros(n)
    x[:missing] = np.nan
    assert generate_all_features.epoch_is_used(x, threshold, "reference") == reference
    assert generate_all_features.epoch_is_used(x, threshold, "original") == original


@pytest.mark.parametrize("rule", ["reference", "original"])
@pytest.mark.parametrize("n, threshold, missing, reference, original", GATE,
                         ids=["%d-%r-%d" % (n, float(t), m) for n, t, m, _, _ in GATE])
def test_the_gate_in_generate_all_features(n, threshold, missing, reference, original, rule):
    """One epoch of 2 channels, the missing samples at the start of the first:
    its amplitude_env_mean is NaN unless the epoch is used. With 'original' a
    channel without any sample is dropped; with 'reference' it is kept."""
    x = clean(n // FS, 2)
    x[:missing, 0] = np.nan
    out = run(x, CHANNELS[:2], ["amplitude_env_mean"], settings(rule, threshold, EPOCH_LENGTH=n // FS,
                                                                  EPOCH_OVERLAP=0))
    cube = np.asarray(out[0], dtype=float)
    if rule == "original" and missing == n:
        assert cube.shape == (1, 1, 4) and np.isfinite(cube).all()  # only C4_O2 left
        return
    assert cube.shape == (2, 1, 4)
    used = reference if rule == "reference" else original
    assert np.isfinite(cube[0]).all() if used else np.isnan(cube[0]).all()
    # C4_O2, without a missing sample: used, but with the original rule not at threshold 0
    assert np.isfinite(cube[1]).all() == (rule == "reference" or threshold > 0)


# ---------------------------------------------------------------------------
# 4. Spectral and FD: an epoch with any missing sample is NaN (reference)
# ---------------------------------------------------------------------------
GAP_EPOCHS = [4, 5, 6, 7]  # the 16 s epochs (4 s apart) that hold 30 s


def one_missing_sample():
    x = clean(64)
    x[30 * FS, CHANNELS.index("C3_O1")] = np.nan
    return x


@pytest.mark.parametrize("feature", SPECTRAL + ["FD"])
def test_one_missing_sample_makes_its_epochs_nan(feature):
    x = one_missing_sample()
    new = np.asarray(run(x, CHANNELS, [feature], settings("reference"))[0], dtype=float)
    without = np.asarray(run(clean(64), CHANNELS, [feature], settings("reference"))[0], dtype=float)
    original = np.asarray(run(x, CHANNELS, [feature], settings("original"))[0], dtype=float)
    assert new.shape == (8, 13, without.shape[2])
    assert np.isnan(new[0, GAP_EPOCHS]).all()
    assert np.isfinite(np.delete(new[0], GAP_EPOCHS, axis=0)).all()
    assert np.isfinite(original[0, GAP_EPOCHS]).all()  # the original rule computes them without the sample
    # the other channels' values are those without the missing sample
    np.testing.assert_array_equal(new[1:], without[1:])
    if feature in SPECTRAL:  # computed from the epoch alone (FD: from the recording filtered around the gap)
        np.testing.assert_array_equal(np.delete(new[0], GAP_EPOCHS, axis=0),
                                      np.delete(without[0], GAP_EPOCHS, axis=0))


@pytest.mark.parametrize("feature", SPECTRAL + ["FD"])
def test_direct_calls_with_a_missing_sample(feature):
    """With the reference rule NaN in every band, without a warning, for a
    missing sample, and for an infinite one where the feature does not filter
    (FD's filter rejects infinity, as before: step d1 checks it up front);
    with the original rule values."""
    group = "FD" if feature == "FD" else "spectral"
    reference_settings = NEURAL_parameters.group_settings(settings("reference"), group)
    x = one_missing_sample()[16 * FS:32 * FS, 0]
    n_values = np.atleast_1d(direct_call(group, x, reference_settings, feature)).shape
    for value in (NAN, np.inf):
        y = x.copy()
        y[100] = value
        if group == "FD" and value == np.inf:
            with pytest.raises(ValueError, match="infinity is not a valid EEG sample"):
                direct_call(group, y, reference_settings, feature)
            continue
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            reference = np.atleast_1d(direct_call(group, y, reference_settings, feature))
        assert np.isnan(reference).all() and reference.shape == n_values
    y = x.copy()
    y[100] = np.nan
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        original = np.atleast_1d(direct_call(group, y, NEURAL_parameters.group_settings(settings("original"), group),
                                             feature))
    assert np.isfinite(original).all()


# ---------------------------------------------------------------------------
# 5. Amplitude
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("rule, expected", [("reference", 0.0), ("original", NAN)])
def test_the_envelope_sd_of_a_single_sample(rule, expected):
    """Threshold 100, 1,023 of 1,024 samples missing: the epoch is used; the
    sample SD of one value is 0 for the reference package, NaN for numpy's
    nanstd (ddof 1), with its warning."""
    x = clean(16, 2)
    x[:1023, 0] = np.nan
    caught = []
    cube = np.asarray(run(x, CHANNELS[:2], ["amplitude_env_SD"], settings(rule, 100), caught)[0], dtype=float)
    np.testing.assert_array_equal(cube[0, 0], [expected] * 4)
    assert ("Degrees of freedom <= 0 for slice." in caught) == (rule == "original")


@pytest.mark.parametrize("feature", AMPLITUDE)
def test_amplitude_without_any_sample(feature):
    """Called directly: NaN without a warning with the reference rule; with the
    original rule the envelope features fail as before (Hilbert transform of
    nothing), skewness and kurtosis are NaN."""
    x = np.full(1024, np.nan)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        value = amplitude_features.main_amplitude(
            x.copy(), FS, feature, NEURAL_parameters.group_settings(settings("reference"), "amplitude"))
    np.testing.assert_array_equal(value, [NAN] * 4)
    original = NEURAL_parameters.group_settings(settings("original"), "amplitude")
    if feature in ("amplitude_env_mean", "amplitude_env_SD"):
        with pytest.raises(ValueError, match="^Feature %s failed: " % feature) as raised:
            amplitude_features.main_amplitude(x.copy(), FS, feature, original)
        kind, text, functions = cause_of(raised.value)
        assert kind is ValueError and text == "N must be positive." and "hilbert" in functions
    else:
        np.testing.assert_array_equal(amplitude_features.main_amplitude(x.copy(), FS, feature, original), [NAN] * 4)


# ---------------------------------------------------------------------------
# 6. Connectivity: a pair with a missing sample is left out of the epoch
# ---------------------------------------------------------------------------
_OUTPUTS = {}


def gaps_outputs(feature, rule="reference", channels=tuple(CHANNELS)):
    """generate_all_features on gaps_input (its channels given), computed once."""
    key = (feature, rule, channels)
    if key not in _OUTPUTS:
        x = gaps_input()
        assert inputs.sha256(x) == GAPS_SHA256
        caught = []
        out = run(x[:, [CHANNELS.index(c) for c in channels]], channels, [feature], settings(rule), caught)
        _OUTPUTS[key] = (out, caught)
    return _OUTPUTS[key]


@pytest.mark.parametrize("feature", CONNECTIVITY)
def test_connectivity_of_the_gaps_input(feature):
    out, caught = gaps_outputs(feature)
    names = columns(out, feature)
    assert np.size(out[0]) == 0 and out[4].shape == (1, len(names))
    assert_close(out[2][feature], GAPS_SUMMARY[feature], "feat_st")
    assert_close(out[4][names].to_numpy(dtype=float)[0], GAPS_SUMMARY[feature], "feats_median_all")
    epochs = out[3][names].to_numpy(dtype=float)
    assert epochs.shape[0] == 45
    for start, expected in GAPS_CONNECTIVITY_EPOCHS[feature].items():
        assert_close(epochs[start // 4], expected, "epoch at %d s" % start)
    assert_close(out[2][feature], finite_median(epochs, 0), "feat_st and the epochs")


@pytest.mark.parametrize("feature", CONNECTIVITY)
def test_channels_without_a_pair_do_not_matter(feature):
    """Cz_C3 and C4_Cz (C4_Cz without data in whole epochs) are in no pair:
    the outputs are those without them."""
    paired = tuple(c for c in CHANNELS if c not in ("Cz_C3", "C4_Cz"))
    out, _ = gaps_outputs(feature)
    alone, _ = gaps_outputs(feature, channels=paired)
    for a, b in [(out[3], alone[3]), (out[4], alone[4])]:
        np.testing.assert_array_equal(a.to_numpy(dtype=float), b.to_numpy(dtype=float))
    np.testing.assert_array_equal(out[2][feature], alone[2][feature])


@pytest.mark.parametrize("feature", CONNECTIVITY)
def test_an_epoch_with_one_pair_left_is_that_pair_s(feature):
    """At 8 s C3_O1 has a gap and F4_C4 no sample: C3_T3-C4_T4 alone is left,
    so the epoch's values are those of that pair alone."""
    out, _ = gaps_outputs(feature)
    pair, _ = gaps_outputs(feature, channels=("C3_T3", "C4_T4"))
    row = 8 // 4
    np.testing.assert_allclose(out[3][columns(out, feature)].to_numpy(dtype=float)[row],
                               pair[3][columns(pair, feature)].to_numpy(dtype=float)[row], rtol=1e-12, atol=0)


@pytest.mark.parametrize("feature", CONNECTIVITY)
def test_no_pair_left_gives_nan_without_warnings(feature):
    """The epoch at 88 s: every pair has a missing sample."""
    x = gaps_input()[88 * FS:104 * FS].T.copy()
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        value = connectivity_features.main_connectivity(
            x, FS, feature, np.array(CHANNELS), NEURAL_parameters.group_settings(settings("reference"), "connectivity"))
    np.testing.assert_array_equal(value, [NAN] * 4)


@pytest.mark.parametrize("feature, kind, text, function", [
    ("connectivity_BSI", IndexError, "index 0 is out of bounds for axis 0 with size 0", "gen_STFT"),
    ("connectivity_coh_mean", ValueError, "operands could not be broadcast together with shapes (12,2049) (13,2049) ",
     "gen_cross_spectrum"),
])
def test_the_original_rule_fails_on_the_gaps_input(feature, kind, text, function):
    """Kept as they are (the original rule): BSI computes the spectrum of
    every channel, also of C4_Cz in an epoch without data; coherence takes a
    gap out of one channel of a pair only, so the two have different numbers
    of windows. Correlation has values."""
    with pytest.raises(ValueError, match="^Feature %s failed: " % feature) as raised:
        run(gaps_input(), CHANNELS, [feature], settings("original"))
    cause, message, functions = cause_of(raised.value)
    assert cause is kind and message == text and function in functions


@pytest.mark.parametrize("feature", CONNECTIVITY)
def test_a_paired_channel_without_data_in_an_epoch(feature):
    """tests/test_params.py's known failures with the original rule (C3_O1
    without data from 40 to 56 s): with the reference rule its pair is left
    out of the epochs that hold the gap, and the epoch at 40 s is that of the
    other pair alone."""
    x = clean(128, 6)[:, [0, 1, 4, 5]]  # C3_O1, C4_O2, C3_T3, C4_T4
    x[40 * FS:56 * FS, 0] = np.nan
    channels = ["C3_O1", "C4_O2", "C3_T3", "C4_T4"]
    out = run(x, channels, [feature], settings("reference"))
    pair = run(x[:, 2:], channels[2:], [feature], settings("reference"))
    values = out[3][columns(out, feature)].to_numpy(dtype=float)
    assert np.isfinite(values).all()
    np.testing.assert_allclose(values[10], pair[3][columns(pair, feature)].to_numpy(dtype=float)[10], rtol=1e-12,
                               atol=0)


# ---------------------------------------------------------------------------
# 6, 7. Channels and medians: the single-channel features of the gaps input
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("feature", ["spectral_power", "amplitude_env_mean", "FD"] + REEG)
def test_single_channel_features_of_the_gaps_input(feature):
    """F4_C4, without any sample, is kept (its values NaN); per channel and in
    the summary the reference package's values; every median is that of the
    finite values (written out here)."""
    out, _ = gaps_outputs(feature)
    cube = np.asarray(out[0], dtype=float)
    names = columns(out, feature)
    assert cube.shape == (8, 45, len(names))
    assert np.isnan(cube[CHANNELS.index("F4_C4")]).all()
    per_channel = finite_median(cube, 1)
    assert_close(per_channel, GAPS_PER_CHANNEL[feature], "per channel")
    assert_close(out[2][feature], GAPS_SUMMARY[feature], "feat_st")
    assert_close(out[4][names].to_numpy(dtype=float)[0], GAPS_SUMMARY[feature], "feats_median_all")
    np.testing.assert_array_equal(out[2][feature], finite_median(per_channel, 0))
    np.testing.assert_array_equal(out[3][names].to_numpy(dtype=float), finite_median(cube, 0))
    if feature == "rEEG_median":
        c4_cz = cube[CHANNELS.index("C4_Cz"), :, 0]
        for start, value in GAPS_REEG_MEDIAN_C4_CZ.items():
            assert_close(c4_cz[start // 4], value, "C4_Cz at %d s" % start)


def test_the_original_rule_drops_a_channel_without_any_sample():
    out, _ = gaps_outputs("amplitude_env_mean", "original")
    assert np.asarray(out[0]).shape == (7, 45, 4)


@pytest.mark.parametrize("rule", ["reference", "original"])
def test_a_channel_whose_epoch_is_not_used(rule):
    """mixed_input: C3_O1's only epoch has 600 of 1,024 samples missing, so
    neither rule uses it. With 'reference' the summary and both tables are
    C4_O2's values, the reference package's; with 'original' the summary is
    too (np.nanmedian), but the tables are NaN (np.median)."""
    x = mixed_input()
    assert inputs.sha256(x) == MIXED_SHA256
    for feature, expected in MIXED_SUMMARY.items():
        out = run(x, CHANNELS[:2], [feature], settings(rule))
        names = columns(out, feature)
        cube = np.asarray(out[0], dtype=float)
        assert np.isnan(cube[0]).all()
        assert_close(cube[1, 0], expected, "C4_O2")
        assert_close(out[2][feature], expected, "feat_st")
        for table in (out[3], out[4]):
            assert_close(table[names].to_numpy(dtype=float)[0], expected if rule == "reference" else [NAN] * 4,
                         "tables")
    out = run(x, CHANNELS[:2], ["connectivity_coh_mean"], settings("reference"))
    np.testing.assert_array_equal(out[2]["connectivity_coh_mean"], [NAN] * 4)


def planted(module, name, value, monkeypatch, first=1):
    """Replace module.name so that its first first calls return value in every band."""
    real = getattr(module, name)
    count = []

    def stand_in(*args, **kwargs):
        result = np.asarray(real(*args, **kwargs), dtype=float)
        count.append(1)
        return np.full(result.shape, value) if len(count) <= first else result

    monkeypatch.setattr(module, name, stand_in)


@pytest.mark.parametrize("rule", ["reference", "original"])
def test_an_infinite_epoch_value_is_left_out_of_every_median(rule, monkeypatch):
    """+inf as C3_O1's value in its first epoch (amplitude_env_mean): kept in
    feats_per_epochs; with 'reference' left out of the median over C3_O1's
    epochs, of the median over the channels of that epoch, and so of the
    summary, which equals feats_median_all's row."""
    planted(amplitude_features, "main_amplitude", np.inf, monkeypatch)
    out = run(clean(64, 4), CHANNELS[:4], ["amplitude_env_mean"], settings(rule))
    cube = np.asarray(out[0], dtype=float)
    assert np.isposinf(cube[0, 0]).all() and np.isfinite(cube[:, 1:]).all() and np.isfinite(cube[1:]).all()
    names = columns(out, "amplitude_env_mean")
    if rule == "reference":
        np.testing.assert_array_equal(out[3][names].to_numpy(dtype=float), finite_median(cube, 0))
        np.testing.assert_array_equal(out[2]["amplitude_env_mean"], finite_median(finite_median(cube, 1), 0))
    else:  # numpy's medians keep it
        np.testing.assert_array_equal(out[3][names].to_numpy(dtype=float)[0], np.median(cube[:, 0], axis=0))
        np.testing.assert_array_equal(out[2]["amplitude_env_mean"],
                                      np.nanmedian(np.nanmedian(cube, axis=1), axis=0))
    np.testing.assert_array_equal(out[4][names].to_numpy(dtype=float)[0], out[2]["amplitude_env_mean"])


def test_an_infinite_connectivity_epoch_is_left_out_of_the_summary(monkeypatch):
    planted(connectivity_features, "main_connectivity", np.inf, monkeypatch)
    out = run(clean(64, 4), CHANNELS[:4], ["connectivity_corr"], settings("reference"))
    epochs = out[3][columns(out, "connectivity_corr")].to_numpy(dtype=float)
    assert np.isposinf(epochs[0]).all() and np.isfinite(epochs[1:]).all()
    np.testing.assert_array_equal(out[2]["connectivity_corr"], finite_median(epochs, 0))
    np.testing.assert_array_equal(out[4][columns(out, "connectivity_corr")].to_numpy(dtype=float)[0],
                                  out[2]["connectivity_corr"])


# ---------------------------------------------------------------------------
# 8. A recording without any sample
# ---------------------------------------------------------------------------
def test_all_features_of_a_recording_without_any_sample():
    """With 'reference': every value NaN, the tables and columns those of a
    recording with samples, no warning."""
    caught = []
    empty = run(np.full((128 * FS, 4), np.nan), CHANNELS[:4], None, settings("reference"), caught)
    full = run(clean(128, 4), CHANNELS[:4], None, settings("reference"))
    assert caught == []
    assert empty[1] == full[1] and len(empty[1]) == 59
    assert list(empty[2]) == list(full[2]) == list(NEURAL_parameters.NEURAL_parameters()["FEATURE_SET_ALL"])
    assert np.shape(empty[0]) == np.shape(full[0])
    for a, b in [(empty[3], full[3]), (empty[4], full[4])]:
        assert list(a.columns) == list(b.columns) and a.shape == b.shape
        assert np.isnan(a.to_numpy(dtype=float)).all()
    assert all(np.isnan(np.asarray(v, dtype=float)).all() for v in empty[2].values())
    assert np.isnan(np.asarray(empty[0], dtype=float)).all()


@pytest.mark.parametrize("feature", NON_IBI)
def test_the_original_rule_fails_without_any_sample(feature):
    """Kept as it is: every channel is dropped, and nothing is left to compute."""
    kind = TypeError if feature.startswith("connectivity") else IndexError
    with pytest.raises(kind):
        run(np.full((128 * FS, 4), np.nan), CHANNELS[:4], [feature], settings("original"))


# ---------------------------------------------------------------------------
# 9. rEEG: no threshold; summaries of the finite ranges
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("rule", ["reference", "original"])
def test_a_mostly_missing_rEEG_window(rule):
    """70 of the first window's 128 s missing: the reference package has no
    threshold for rEEG (its value, recorded); the original's 50 % rule skips
    the window (tests/test_reeg_windows.py)."""
    caught = []
    values = np.asarray(run(reeg_gap_input(), ["C3_O1"], ["rEEG_median"], settings(rule, 50), caught)[0], dtype=float)
    assert_close(values[0, 0, 0], REEG_GAP_MEDIAN if rule == "reference" else NAN, "the window at 0 s")
    assert np.isfinite(values[0, 16, 0])


def test_a_single_rEEG_range():
    """Median and margins are the range's value, CV 0, asymmetry NaN (0 / 0),
    without a warning: the reference package's values."""
    x = one_range_input()
    assert inputs.sha256(x) == ONE_RANGE_SHA256
    caught = []
    out = run(x, ["C3_O1"], REEG, settings("reference"), caught)
    assert caught == []
    for feature, value in ONE_RANGE_SUMMARY.items():
        assert_close(out[2][feature], [value], feature)
        assert_close(out[4][columns(out, feature)].to_numpy(dtype=float)[0], [value], feature)


def test_no_rEEG_range():
    """No sample: NaN for every feature, without a warning (the reference
    package's), also when main_rEEG is called directly."""
    caught = []
    out = run(np.full((128 * FS, 1), np.nan), ["C3_O1"], REEG, settings("reference"), caught)
    assert caught == []
    assert all(np.isnan(out[2][feature]).all() for feature in REEG)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        for feature in REEG:
            value = rEEG.main_rEEG(np.full(128 * FS, np.nan), FS, feature,
                                   NEURAL_parameters.group_settings(settings("reference"), "rEEG"))
            np.testing.assert_array_equal(value, [NAN])


# ---------------------------------------------------------------------------
# 10. Every combination of the three rules
# ---------------------------------------------------------------------------
COMBINATIONS = [(hop, filt, missing) for hop in ("reference", "original") for filt in ("reference", "original")
                for missing in ("reference", "original")]


def synchronized_gaps():
    """128 s of 4 channels with gaps in every channel at once (NEURAL's artefact style)."""
    x = clean(128, 4)
    for first, last in [(5, 7.5), (40, 49), (100, 100.25)]:
        x[int(first * FS):int(last * FS)] = np.nan
    return x


def staggered_gaps():
    """128 s of 4 channels: C3_O1 without data from 40 to 41 s, 3 samples of C4_Cz at 70 s."""
    x = clean(128, 4)
    x[40 * FS:41 * FS, 0] = np.nan
    x[70 * FS:70 * FS + 3, 3] = np.nan
    return x


@pytest.mark.parametrize("hop, filt, missing", COMBINATIONS)
def test_every_combination_of_the_rules(hop, filt, missing):
    """With gaps in every channel at once, every rule computes every feature
    but IBI. With staggered gaps coherence fails with the original rule, whatever
    the others (the gap is taken out of one channel of a pair only:
    tests/test_hops.py); the others have values."""
    params = settings(missing, 50, HOP_RULE=hop, FILTER_RULE=filt)
    out = run(synchronized_gaps(), CHANNELS[:4], NON_IBI, params)
    assert list(out[2]) == NON_IBI
    others = [f for f in NON_IBI if f != "connectivity_coh_mean"]
    out = run(staggered_gaps(), CHANNELS[:4], others, params)
    assert all(np.isfinite(out[2][f]).all() for f in others)
    if missing == "reference":
        out = run(staggered_gaps(), CHANNELS[:4], ["connectivity_coh_mean"], params)
        assert np.isfinite(out[2]["connectivity_coh_mean"]).all()
        return
    with pytest.raises(ValueError, match="^Feature connectivity_coh_mean failed: ") as raised:
        run(staggered_gaps(), CHANNELS[:4], ["connectivity_coh_mean"], params)
    cause, message, functions = cause_of(raised.value)
    assert cause is ValueError and message.startswith("operands could not be broadcast together with shapes")
    assert "gen_cross_spectrum" in functions


# ---------------------------------------------------------------------------
# 11. The reference fixtures with the reference rule passed explicitly
# ---------------------------------------------------------------------------
REFERENCE_RULE_COMPARISONS = sorted(c for c in defaults.MANIFEST if c[0] == defaults.WITH_NAN
                                    and not c[1].startswith("IBI"))


def test_the_comparisons_with_the_reference_rule():
    """The 54 comparisons of the input with missing samples, but IBI (step 6),
    with all 39 that need step 5 (the 37 that were expected failures at the
    default before 5b, and the 2 a median hid). Since 5b none is an expected
    failure at the default either (test_neural_eeg_features_defaults); here the
    rule is passed explicitly, so these do not depend on the default."""
    assert len(REFERENCE_RULE_COMPARISONS) == 54
    needs_5 = {c for c in defaults.MANIFEST if "5" in defaults.needs(c[1], c[0])}
    assert len(needs_5) == 39 and needs_5 <= set(REFERENCE_RULE_COMPARISONS)
    assert "5" in defaults.DONE and not [c for c in REFERENCE_RULE_COMPARISONS if defaults.remaining_changes(*c)]
    assert not set(REFERENCE_RULE_COMPARISONS) & set(defaults.EXPECTED_MISMATCHES)
    assert not {(case, feature) for case, feature, level in REFERENCE_RULE_COMPARISONS} & set(defaults.KNOWN_FAILURES)


@pytest.fixture(scope="module")
def with_the_reference_rule():
    """generate_all_features on the input with missing samples, one feature per
    call, with the defaults and the reference rule (threshold 20), each once."""
    computed = {}
    x, rate = inputs.make_input(defaults.WITH_NAN)
    assert rate == FS

    def get(feature):
        if feature not in computed:
            computed[feature] = run(x, CHANNELS, [feature], settings("reference", 20))
        return computed[feature]

    return get


@pytest.mark.parametrize("case, feature, level", REFERENCE_RULE_COMPARISONS)
def test_the_reference_rule_matches_the_reference_package(case, feature, level, with_the_reference_rule):
    defaults.check(case, feature, level, with_the_reference_rule(feature), rule="reference")


@pytest.mark.parametrize("feature", NON_IBI)
def test_both_rules_are_the_same_without_missing_samples(feature):
    """Without any missing sample both rules give exactly the same outputs;
    connectivity_corr the same to rounding, as the reference rule computes it
    with the reference package's formula and the original rule with
    scipy.stats.pearsonr (step c)."""
    x = clean(128)
    new, old = (run(x, CHANNELS, [feature], settings(rule, 50)) for rule in ("reference", "original"))
    same = np.testing.assert_array_equal
    if feature == "connectivity_corr":
        def same(a, b):
            np.testing.assert_allclose(a, b, rtol=0, atol=1e-15)
    same(np.asarray(new[0], dtype=float), np.asarray(old[0], dtype=float))
    assert new[1] == old[1] and list(new[2]) == list(old[2])
    same(new[2][feature], old[2][feature])
    for a, b in [(new[3], old[3]), (new[4], old[4])]:
        assert list(a.columns) == list(b.columns)
        same(a.to_numpy(dtype=float), b.to_numpy(dtype=float))


# ---------------------------------------------------------------------------
# 12. A channel or window without any sample is not filtered (reference rule)
# ---------------------------------------------------------------------------
def no_filter_of_empty_samples(monkeypatch):
    """Make both filters fail on samples without a finite value (the guard
    must come first); return the list of their calls."""
    calls = []

    def guarded(name):
        real = getattr(utils, name)

        def call(x, *args, **kwargs):
            calls.append(name)
            assert not utils.no_finite_sample(x), "%s called on samples without a finite value" % name
            return real(x, *args, **kwargs)

        monkeypatch.setattr(utils, name, call)

    guarded("filter_butterworth_withnans")
    guarded("bandpass_recording")
    return calls


def fill_settings(filter_rule, fill):
    params = settings("reference", FILTER_RULE=filter_rule)
    for group in ("amplitude", "rEEG"):
        params[group]["FILTER_REPLACE_ARTEFACTS"] = fill
    return params


@pytest.mark.parametrize("fill", ["nans", "zeros"])
@pytest.mark.parametrize("filter_rule", ["reference", "original"])
@pytest.mark.parametrize("feature", REEG + AMPLITUDE)
def test_a_channel_without_any_sample_is_left_out(feature, filter_rule, fill, monkeypatch):
    """128 s, C3_O1 without any sample and C4_O2 clean: C3_O1's values are
    NaN, without filtering it, and every summary is C4_O2's alone. Before,
    with the original filter, rEEG failed (IndexError, 'nans') or gave C3_O1
    a range of 0 that halved the summary ('zeros')."""
    x = clean(128, 2)
    x[:, 0] = np.nan
    params = fill_settings(filter_rule, fill)
    calls = no_filter_of_empty_samples(monkeypatch)
    caught = []
    out = run(x, CHANNELS[:2], [feature], params, caught)
    alone = run(x[:, 1:], CHANNELS[1:2], [feature], params)
    assert calls and caught == []
    cube = np.asarray(out[0], dtype=float)
    assert np.isnan(cube[0]).all() and np.isfinite(cube[1]).any()  # rEEG: rows past its windows are NaN
    np.testing.assert_array_equal(cube[1], np.asarray(alone[0], dtype=float)[0])
    np.testing.assert_array_equal(out[2][feature], alone[2][feature])
    for a, b in [(out[3], alone[3]), (out[4], alone[4])]:
        assert list(a.columns) == list(b.columns)
        np.testing.assert_array_equal(a.to_numpy(dtype=float), b.to_numpy(dtype=float))


@pytest.mark.parametrize("fill", ["nans", "zeros"])
@pytest.mark.parametrize("filter_rule", ["reference", "original"])
def test_an_rEEG_window_without_any_sample(filter_rule, fill, monkeypatch):
    """192 s of C3_O1 without data from 0 to 128 s: the first rEEG window
    (0-128 s) is NaN, without filtering it; the second (64-192 s) has a value."""
    x = clean(192, 1)
    x[:128 * FS] = np.nan
    calls = no_filter_of_empty_samples(monkeypatch)
    values = np.asarray(run(x, ["C3_O1"], ["rEEG_median"], fill_settings(filter_rule, fill))[0], dtype=float)
    assert calls
    assert np.isnan(values[0, 0, 0]) and np.isfinite(values[0, 16, 0])  # its rows: 0 and 16


@pytest.mark.parametrize("fill", ["nans", "zeros"])
@pytest.mark.parametrize("filter_rule", ["reference", "original"])
@pytest.mark.parametrize("feature", REEG + AMPLITUDE)
def test_a_direct_call_without_any_sample(feature, filter_rule, fill, monkeypatch):
    """main_rEEG and main_amplitude on samples that are all NaN: NaN for each
    band (the shape of their output on samples), without filtering them (the
    settings check filters finite stand-in samples) and without a warning."""
    group = "rEEG" if feature.startswith("rEEG") else "amplitude"
    group_settings = NEURAL_parameters.group_settings(fill_settings(filter_rule, fill), group)
    x = clean(128, 1)[:, 0]
    expected = direct_call(group, x, group_settings, feature)
    no_filter_of_empty_samples(monkeypatch)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        value = direct_call(group, np.full(len(x), np.nan), group_settings, feature)
    assert np.shape(value) == np.shape(expected) and np.isnan(value).all()


@pytest.mark.parametrize("group", ["rEEG", "amplitude"])
def test_infinity_without_any_finite_sample(group):
    """Samples that are all +/-inf: the reference filter called directly
    rejects them, as when some samples are finite (utils.check_finite_samples);
    with the original filter they are NaN."""
    x = np.full(128 * FS, np.inf)
    x[::2] = np.nan
    with pytest.raises(ValueError, match=r"^Channel 'x': infinity is not a valid EEG sample"):
        direct_call(group, x, NEURAL_parameters.group_settings(settings("reference", FILTER_RULE="reference"), group))
    value = direct_call(group, x, NEURAL_parameters.group_settings(settings("reference", FILTER_RULE="original"), group))
    assert np.isnan(value).all()


# ---------------------------------------------------------------------------
# 13. The settings checks of the reference rule: once before any epoch, and
# before every shortcut of a feature function (utils.check_feature_settings)
# ---------------------------------------------------------------------------
BOTH = ("reference", "original")
PAIR = ("C3_O1", "C4_O2")
SAME_SIDE = ("C3_O1", "C3_T3")  # both left: no pair
# The FD band just below and at Nyquist at 64 Hz, as numpy arrays: their reprs
# are the same, so a check keyed on the settings' repr would mix them up.
NEAR = np.array([1, 31.9999999999])
AT = np.array([1, 32.0])
AT_TEXT = "params['FD']['freq_bands'][0] [1, 32] Hz: the upper edge must be "


def with_changes(rule, group, changes, **top):
    params = settings(rule, **top)
    params[group].update(changes)
    return params


def recordings(seconds=128):
    """seconds of C3_O1 and C4_O2: complete, without any sample, and with a
    missing sample in every second of both channels (every epoch is skipped)."""
    complete = clean(seconds, 2)
    gappy = complete.copy()
    gappy[::FS] = np.nan
    return {"complete": complete, "no sample": np.full(complete.shape, np.nan), "gappy": gappy}


# Settings the calculation rejects on a complete recording: {name: (group,
# changes of params[group], features, filter rules)}.
UNUSABLE = {
    "spectral band above Nyquist": ("spectral", {"freq_bands": [[1, 40]]}, ["spectral_power", "spectral_diff"], BOTH),
    "spectral total band above Nyquist": ("spectral", {"total_freq_bands": [1, 40]}, ["spectral_edge_frequency"],
                                          BOTH),
    "spectral window name": ("spectral", {"window_type": "nope"}, ["spectral_flatness", "spectral_diff"], BOTH),
    "FD band at Nyquist": ("FD", {"freq_bands": AT}, ["FD"], BOTH),
    "FD band from 0 Hz, band-pass filter": ("FD", {"freq_bands": [0, 20]}, ["FD"], ("reference",)),
    "amplitude band from -1 Hz": ("amplitude", {"freq_bands": [[-1, 20]]}, ["amplitude_env_mean"], BOTH),
    "amplitude band above Nyquist": ("amplitude", {"freq_bands": [[1, 40]]}, ["amplitude_skew"], BOTH),
    "rEEG band above Nyquist": ("rEEG", {"freq_bands": [1, 40]}, ["rEEG_median"], BOTH),
    "connectivity band above Nyquist": ("connectivity", {"freq_bands": [[1, 40]]}, ["connectivity_BSI"], BOTH),
    "correlation band from -1 Hz": ("connectivity", {"freq_bands": [[-1, 20]]}, ["connectivity_corr"], BOTH),
    "connectivity window name": ("connectivity", {"window_type": "nope"}, ["connectivity_coh_mean"], BOTH),
    "rEEG window name, ordinary epochs": ("rEEG", {"window_type": "nope", "EPOCH_LENGTH": None, "EPOCH_OVERLAP": None},
                                          ["rEEG_median"], BOTH),
}
# Settings the calculation accepts, which an over-eager check would reject.
USABLE = {
    "[0, 20] Hz low-pass, original filter": [
        ("amplitude", {"freq_bands": [[0, 20]]}, "amplitude_env_mean"), ("FD", {"freq_bands": [0, 20]}, "FD"),
        ("rEEG", {"freq_bands": [0, 20]}, "rEEG_median"),
        ("connectivity", {"freq_bands": [[0, 20]]}, "connectivity_corr")],
    "an unused window name, Bartlett PSD": [
        ("spectral", {"method": "bartlett-PSD", "window_type": "nope"}, f)
        for f in ("spectral_flatness", "spectral_entropy", "spectral_edge_frequency")] + [
        ("connectivity", {"method": "bartlett-PSD", "window_type": "nope"}, f)
        for f in ("connectivity_BSI", "connectivity_coh_mean")],
    "an unused window name, periodogram": [
        ("spectral", {"method": "periodogram", "window_type": "nope"}, "spectral_flatness"),
        ("spectral", {"window_type": "nope"}, "spectral_power"),
        ("connectivity", {"method": "periodogram", "window_type": "nope"}, "connectivity_BSI")],
    # two 8 s Bartlett windows in a 16 s epoch: the threshold 1 - alpha ** (1 / (2 - 1)) is real
    "a negative coherence alpha with two windows": [
        ("connectivity", {"coherence_zero_alpha": -1, "L_window": 8, "method": "bartlett-PSD"},
         "connectivity_coh_mean")],
    "an rEEG window name in capitals, ordinary epochs": [
        ("rEEG", {"window_type": "HAMM", "EPOCH_LENGTH": None, "EPOCH_OVERLAP": None}, "rEEG_median")],
}


@pytest.mark.parametrize("name, feature, filter_rule", [
    (name, feature, filter_rule) for name, (_, _, features, rules) in UNUSABLE.items()
    for feature in features for filter_rule in rules])
def test_an_unusable_setting_raises_before_any_epoch(name, feature, filter_rule, monkeypatch):
    """With the reference rule: ValueError with the same text on complete,
    empty and gappy recordings, before any epoch is cut."""
    group, changes, _, _ = UNUSABLE[name]
    params = with_changes("reference", group, changes, FILTER_RULE=filter_rule)
    cut = []
    real = generate_all_features.overlap_epochs
    monkeypatch.setattr(generate_all_features, "overlap_epochs", lambda *a, **k: cut.append(1) or real(*a, **k))
    texts = set()
    for x in recordings().values():
        with pytest.raises(ValueError) as raised:
            run(x, PAIR, [feature], params)
        texts.add(str(raised.value))
    assert len(texts) == 1 and cut == []
    assert texts.pop().startswith("params[%r]" % group)


@pytest.mark.parametrize("name, group, changes, feature", [
    (name, *case) for name, cases in USABLE.items() for case in cases])
def test_a_usable_setting_is_not_rejected(name, group, changes, feature):
    """With the reference rule and the original filter: computed on a
    complete recording (no error), NaN without error on the others."""
    params = with_changes("reference", group, changes, FILTER_RULE="original")
    for x in recordings().values():
        run(x, PAIR, [feature], params)


def fd_call(band, recording, filter_rule="original"):
    """generate_all_features: FD with params['FD']['freq_bands'] = band."""
    return run(recording, PAIR, ["FD"], with_changes("reference", "FD", {"freq_bands": band},
                                                     FILTER_RULE=filter_rule))


def fd_direct(band, x, filter_rule):
    group_settings = NEURAL_parameters.group_settings(
        with_changes("reference", "FD", {"freq_bands": band}, FILTER_RULE=filter_rule), "FD")
    return fd_features.main_fd(x.copy(), FS, "FD", group_settings)


@pytest.mark.parametrize("filter_rule", BOTH)
def test_fd_at_nyquist_is_rejected_after_a_usable_band(filter_rule):
    """No memory of checked settings: np.array([1, 32]) Hz at 64 Hz is
    rejected on a recording without any sample after
    np.array([1, 31.9999999999]) Hz (the same repr) was accepted."""
    assert repr(NEAR) == repr(AT)
    empty = np.full((128 * FS, 2), np.nan)
    fd_call(NEAR, empty, filter_rule)
    with pytest.raises(ValueError, match="^" + re.escape(AT_TEXT)):
        fd_call(AT, empty, filter_rule)
    fd_call(NEAR, empty, filter_rule)


@pytest.mark.parametrize("filter_rule", BOTH)
def test_fd_at_nyquist_direct_call_with_a_gap(filter_rule):
    """main_fd called directly on 16 s with one missing sample: NaN with
    np.array([1, 31.9999999999]) Hz; with np.array([1, 32]) Hz the error of
    the complete samples, after and before the usable band."""
    x = clean(16, 1)[:, 0]
    gap = x.copy()
    gap[100] = np.nan
    with pytest.raises(ValueError) as complete:
        fd_direct(AT, x, filter_rule)
    np.testing.assert_array_equal(fd_direct(NEAR, gap, filter_rule), [NAN])
    for _ in range(2):
        with pytest.raises(ValueError) as gappy:
            fd_direct(AT, gap, filter_rule)
        if filter_rule == "reference":  # the band-pass filter's own check, on both
            assert str(gappy.value) == str(complete.value)
        else:  # scipy's, inside the original filter, on the complete samples
            assert str(gappy.value).startswith(AT_TEXT) and "0 < Wn < 1" in str(complete.value)
        np.testing.assert_array_equal(fd_direct(NEAR, gap, filter_rule), [NAN])


def test_fd_at_nyquist_is_rejected_in_a_fresh_process():
    """The same rejection as the first call of a new interpreter."""
    script = ("import numpy as np, test_missing_data as t\n"
              "try:\n"
              "    t.fd_call(t.AT, np.full((128 * t.FS, 2), np.nan))\n"
              "except ValueError as error:\n"
              "    print(error)\n")
    done = subprocess.run([sys.executable, "-c", script], capture_output=True, text=True,
                          env=dict(os.environ, PYTHONPATH=os.pathsep.join(p for p in sys.path if p)), check=True)
    assert done.stdout.startswith(AT_TEXT)


@pytest.mark.parametrize("filter_rule", BOTH)
def test_fd_just_below_nyquist_works(filter_rule):
    """np.array([1, 31.9999999999]) Hz is usable: values on a complete
    recording, NaN without any sample."""
    for x, finite in [(clean(128, 2), True), (np.full((128 * FS, 2), np.nan), False)]:
        out = fd_call(NEAR, x, filter_rule)
        assert np.isfinite(out[2]["FD"]).all() == finite and np.isnan(out[2]["FD"]).all() != finite


@pytest.mark.parametrize("band", [[0, 20], [1, 40]])
def test_filtered_samples_given_are_not_checked_again(band):
    """main_fd with the reference filter and its filtered samples given does
    not filter, so it does not check the band (utils.check_bandpass) on
    complete samples; nor with a missing sample: NaN, not an error."""
    group_settings = NEURAL_parameters.group_settings(
        with_changes("reference", "FD", {"freq_bands": band}, FILTER_RULE="reference"), "FD")
    x = clean(16, 1)[:, 0]
    filtered = [x.copy()]
    assert np.isfinite(fd_features.main_fd(x.copy(), FS, "FD", group_settings, filtered=filtered)).all()
    x[100] = np.nan
    np.testing.assert_array_equal(fd_features.main_fd(x, FS, "FD", group_settings, filtered=filtered), [NAN])


def test_the_original_rule_does_not_check_up_front(monkeypatch):
    """With the original rule, as before: only the settings of
    check_original_rule_settings (the parity matrix below) are checked before
    the epochs, not the bands (an unusable band of the original filter raises
    when an epoch is filtered)."""
    called = []
    monkeypatch.setattr(generate_all_features, "check_reference_settings", lambda *a: called.append(a))
    with pytest.raises(ValueError, match="^Digital filter critical frequencies must be 0 < Wn < 1$"):
        run(clean(128, 2), PAIR, ["FD"], with_changes("original", "FD", {"freq_bands": AT}, FILTER_RULE="original"))
    run(clean(128, 2), PAIR, ["FD"], settings("reference"))
    assert len(called) == 1


# ---------------------------------------------------------------------------
# Parity: a setting is rejected up front exactly when the calculation raises
# on a recording that exercises it (complete_recording: a valid hemisphere
# pair, non-flat signal), with the settings checks of 5a and step d bypassed
# (settings_checks_bypassed); the one deliberate exception is
# PARITY_EXCEPTIONS. On a recording that never reaches the calculation a
# setting is rejected all the same (test_rejected_regardless_of_the_data).
# Every settings key that a feature's calculation reads is here (PARITY_KEYS),
# with usable and unusable values. The keys of
# utils.check_calculation_settings (CALCULATION_KEYS, left to step d1 until
# step d) are checked with either missing-data rule; the others with the
# reference rule (with 'original' they are not checked up front, as before).
# No key is left out.
# ---------------------------------------------------------------------------
PARITY_FEATURES = {"spectral": SPECTRAL, "FD": ["FD"], "amplitude": ["amplitude_env_mean"], "rEEG": ["rEEG_median"],
                   "connectivity": CONNECTIVITY}
PARITY_BANDS = [[1, 40], [1, 32], [1, 31.9999999999], [0, 20], [-1, 20], [20, 10], [0, 40], [1, np.inf],
                [np.nan, 20]]
METHODS = ["PSD", "bartlett-PSD", "periodogram", "robust-PSD"]
WINDOWS = ["nope", "HAMM", 7]
REEG_WINDOWS = ["nope", "HAMM", 7, None, "hann"]
# rEEG on its own 128 s windows (the default) or on the ordinary epochs
REEG_EPOCHS = {"own windows": {}, "ordinary epochs": {"EPOCH_LENGTH": None, "EPOCH_OVERLAP": None}}
# The keys of params[group] and of params that each group's calculation reads
# (its feature function and generate_all_features), each varied here.
TOP_KEYS = ["EPOCH_LENGTH", "EPOCH_OVERLAP", "EPOCH_IGNORE_PRC_NANS", "HOP_RULE", "FILTER_RULE", "MISSING_DATA_RULE"]
PARITY_KEYS = {
    "spectral": ["method", "L_window", "window_type", "overlap", "n_fft", "freq_bands", "total_freq_bands", "SEF"],
    "FD": ["FILTER_REPLACE_ARTEFACTS", "method", "freq_bands", "qmax"],
    "amplitude": ["FILTER_REPLACE_ARTEFACTS", "freq_bands"],
    "rEEG": ["FILTER_REPLACE_ARTEFACTS", "L_window", "window_type", "overlap", "APPLY_LOG_LINEAR_SCALE", "freq_bands",
             "EPOCH_LENGTH", "EPOCH_OVERLAP"],
    "connectivity": ["FILTER_REPLACE_ARTEFACTS", "method", "freq_bands", "L_window", "overlap", "window_type",
                     "n_fft", "coherence_zero_level", "coherence_zero_alpha", "coherence_surr_iter"]}
# The keys checked with either missing-data rule (utils.check_calculation_settings;
# the step-d1 list): the methods, Higuchi's qmax, the coherence threshold, the
# original filter's fill and amplitude band layout, the windows with the
# original hop rule. Each is varied with both rules.
CALCULATION_KEYS = {("spectral", "method"), ("FD", "method"), ("connectivity", "method"), ("FD", "qmax"),
                    ("connectivity", "coherence_zero_level"), ("connectivity", "coherence_surr_iter"),
                    ("connectivity", "coherence_zero_alpha"), ("amplitude", "freq_bands")} | {
    (group, "FILTER_REPLACE_ARTEFACTS") for group in ("FD", "amplitude", "rEEG", "connectivity")} | {
    (group, key) for group in ("spectral", "connectivity", "rEEG") for key in ("L_window", "overlap")}
ORIGINAL_HOP = {"HOP_RULE": "original"}
REFERENCE = ("reference",)  # the missing-data rules a case runs with: the reference rule only, or BOTH
# Hz: between two bins of the coherence's 4096-point FFT at 64 Hz (0.5 and
# 0.515625 Hz), and a band the original filter can design
NO_BIN = [0.501, 0.51]
# The one deliberate exception to the parity rule, (feature, key, value):
# coherence_zero_level 'surr' is rejected up front whatever the bands (and
# with or without a pair: the check does not read the channels), also where
# the calculation returns NaN because it computes no surrogate threshold (no
# band with an FFT bin, no pair). The surrogate threshold never produced a
# value: an IndexError wherever it was computed (tests/test_params.py), NaN
# elsewhere. test_surrogates_are_rejected_where_the_calculation_gives_nan.
PARITY_EXCEPTIONS = [("connectivity_coh_mean", "coherence_zero_level", "surr")]


def parity_exception(feature, changes):
    return any(feature == name and isinstance(changes.get(key), str) and changes.get(key) == value
               for name, key, value in PARITY_EXCEPTIONS)


def parity_settings():
    """[(label, group, changes of params[group], changes of params, the
    missing-data rules to run it with)]."""
    cases = []
    for group in PARITY_FEATURES:
        flat = group in ("FD", "rEEG")
        for band in PARITY_BANDS:
            cases.append(("bands %s" % band, group, {"freq_bands": band if flat else [band]}, {}, REFERENCE))
        cases += [("HOP_RULE", group, {}, {"HOP_RULE": "sos"}, REFERENCE),
                  ("HOP_RULE original", group, {}, ORIGINAL_HOP, BOTH),
                  ("FILTER_RULE", group, {}, {"FILTER_RULE": "sos"}, REFERENCE),
                  ("MISSING_DATA_RULE", group, {}, {"MISSING_DATA_RULE": "sos"}, REFERENCE)]
        cases += [("%s %r" % (key, value), group, {}, {key: value}, REFERENCE)
                  for key, values in (("EPOCH_LENGTH", [0.01, 8, 1000]), ("EPOCH_OVERLAP", [150, 0, 99]),
                                      ("EPOCH_IGNORE_PRC_NANS", [150, "x", 0, 100]))
                  for value in values]
        if group != "spectral":  # the groups with the setting: any string, not None, with the original filter
            cases += [("FILTER_REPLACE_ARTEFACTS %r" % (value,), group, {"FILTER_REPLACE_ARTEFACTS": value}, {}, BOTH)
                      for value in (None, "nope")]
        if group in ("amplitude", "FD", "rEEG"):  # no band to filter: any fill
            cases.append(("FILTER_REPLACE_ARTEFACTS None, no band", group,
                          {"FILTER_REPLACE_ARTEFACTS": None, "freq_bands": []}, {}, BOTH))
    for band in ([1, 40], [0, 20], [20, 10]):
        cases.append(("total band %s" % band, "spectral", {"total_freq_bands": band}, {}, REFERENCE))
    for value in ("x", None, 2):
        cases.append(("SEF %r" % (value,), "spectral", {"SEF": value}, {}, REFERENCE))
    for group in ("spectral", "connectivity"):
        levels = ["analytic"] if group == "connectivity" else [None]
        for method in METHODS:
            for window in WINDOWS:
                for level in levels:
                    changes = {"method": method, "window_type": window}
                    if level is not None:
                        changes.update(coherence_zero_level=level)
                    cases.append(("%s %s %s" % (method, window, level or ""), group, changes, {}, REFERENCE))
        cases += [("L_window 0.01", group, {"L_window": 0.01}, {}, REFERENCE),
                  ("overlap 150", group, {"overlap": 150}, {}, REFERENCE),
                  ("n_fft 1", group, {"n_fft": 1}, {}, REFERENCE)]
        cases += [("method %r" % method, group, {"method": method}, {}, BOTH) for method in ("nope", "psd")]
        # with the original hop rule: windows of 0, 1, 2, -64 and 2048 samples;
        # an overlap of 100 % and 150 %; no window and an FFT of 4096 points
        cases += [("L_window %r, original hop" % (value,), group, {"L_window": value}, ORIGINAL_HOP, BOTH)
                  for value in (0.01, 1 / FS, 2 / FS, -1, 32)]
        cases += [("overlap %r, original hop" % (value,), group, {"overlap": value}, ORIGINAL_HOP, BOTH)
                  for value in (100, 150)]
        cases.append(("L_window 0, Bartlett, original hop", group, {"L_window": 0, "method": "bartlett-PSD"},
                      ORIGINAL_HOP, BOTH))
    # coherence_zero_alpha: whether a negative one fails depends on the number
    # of windows (13 by default, 2 with 8 s Bartlett windows) and the hop rule;
    # generate_all_features rejects a non-number with either rule (the
    # structure check), a direct call in the calculation
    # (an array of two values breaks the threshold's comparison on a pair:
    # test_coherence_alpha_must_be_a_single_real_number)
    for value in (0, 2, np.nan, "x", None, -1, np.array([0.05, 0.05])):
        cases.append(("coherence_zero_alpha %r" % (value,), "connectivity", {"coherence_zero_alpha": value}, {}, BOTH))
    cases += [("coherence_zero_alpha -1, two 8 s Bartlett windows", "connectivity",
               {"coherence_zero_alpha": -1, "L_window": 8, "method": "bartlett-PSD"}, {}, BOTH),
              ("coherence_zero_alpha -1, original hop", "connectivity", {"coherence_zero_alpha": -1}, ORIGINAL_HOP,
               BOTH)]
    for mode, epochs in REEG_EPOCHS.items():
        cases += [("rEEG window %r, %s" % (window, mode), "rEEG", dict(epochs, window_type=window), {}, REFERENCE)
                  for window in REEG_WINDOWS]
        cases += [("rEEG L_window %r, %s" % (value, mode), "rEEG", dict(epochs, L_window=value), {}, REFERENCE)
                  for value in (0.01, 1, 200)]
        cases += [("rEEG overlap %r, %s" % (value, mode), "rEEG", dict(epochs, overlap=value), {}, BOTH)
                  for value in (150, 50)]
        cases += [("rEEG log scale %r, %s" % (value, mode), "rEEG", dict(epochs, APPLY_LOG_LINEAR_SCALE=value), {},
                   REFERENCE) for value in (1, "x", np.array([1, 2]))]
        cases += [("rEEG window %r, original hop, %s" % (window, mode), "rEEG", dict(epochs, window_type=window),
                   ORIGINAL_HOP, REFERENCE) for window in ("nope", "hamm")]
        # with the original hop rule: a hop of 0 (one 'hamm' sample, no 'rect'
        # sample), a negative window ('rect' fails, 'hamm' is empty), one sample
        cases += [("rEEG %s L_window %r, original hop, %s" % (window, value, mode), "rEEG",
                   dict(epochs, window_type=window, L_window=value), ORIGINAL_HOP, BOTH)
                  for window, value in (("rect", 0.01), ("hamm", 1 / FS), ("rect", 1 / FS), ("rect", -1), ("hamm", -1))]
    for length, overlap in ((64, 0), (64, 99), (None, 50), (0.01, 50), (1000, 50), (64, 150)):
        cases.append(("rEEG epochs %r s, %r %%" % (length, overlap), "rEEG",
                      {"EPOCH_LENGTH": length, "EPOCH_OVERLAP": overlap}, {}, REFERENCE))
    # FD's method, any other than these fails; Higuchi's qmax: at least 2 and its
    # largest scale (512 for 512 to 607) at most half the 16 s epoch (1024 samples)
    cases += [("method %r" % (value,), "FD", {"method": value}, {}, BOTH) for value in ("nope", "KATZ", "katz", None)]
    cases += [("qmax %r" % (value,), "FD", {"qmax": value}, {}, BOTH)
              for value in (0, 1, 2, 6.5, 607, 608, np.inf, np.nan)]
    # the epoch's own length (8 s, 512 samples), not the default's: qmax 607
    # (largest scale 512) fails; alpha -1 with 4 s Bartlett windows (2 per
    # epoch, 4 per 16 s epoch) gives a threshold
    cases += [("qmax 607, 8 s epochs", "FD", {"qmax": 607}, {"EPOCH_LENGTH": 8}, BOTH),
              ("coherence_zero_alpha -1, 4 s Bartlett windows, 8 s epochs", "connectivity",
               {"coherence_zero_alpha": -1, "method": "bartlett-PSD"}, {"EPOCH_LENGTH": 8}, BOTH)]
    # the coherence threshold: 'analytic' or '' (none); 'surr' fails wherever a
    # surrogate threshold is computed, and is rejected also where none is (a
    # band without an FFT bin: PARITY_EXCEPTIONS)
    cases += [("zero level %r" % (level,), "connectivity", {"coherence_zero_level": level}, {}, BOTH)
              for level in ("nope", "ANALYTIC", "")]
    # a band with a bin of the 4096-point FFT (n_fft: 0.53125 Hz) and none of
    # a 256-point one (the 4 s window's length): it has a bin, 'nope' fails
    cases.append(("zero level 'nope', a bin of n_fft only", "connectivity",
                  {"coherence_zero_level": "nope", "freq_bands": [[0.52, 0.54]]}, {}, BOTH))
    cases += [("zero level '', periodogram", "connectivity", {"coherence_zero_level": "", "method": "periodogram"}, {},
               BOTH),
              ("zero level surr", "connectivity", {"coherence_zero_level": "surr", "coherence_surr_iter": 2}, {},
               BOTH),
              ("surr_iter 0, zero level surr", "connectivity",
               {"coherence_zero_level": "surr", "coherence_surr_iter": 0}, {}, BOTH),
              ("zero level surr, no band bin", "connectivity",
               {"coherence_zero_level": "surr", "coherence_surr_iter": 2, "freq_bands": [NO_BIN]}, {}, BOTH),
              ("surr_iter x", "connectivity", {"coherence_surr_iter": "x"}, {}, BOTH),
              # a flat band: one band for the band-pass filter, not for the original filter
              ("flat band", "amplitude", {"freq_bands": [1, 20]}, {}, BOTH),
              ("flat band from 0 Hz", "amplitude", {"freq_bands": [0, 20]}, {}, BOTH)]
    return cases


PARITY_CASES = [(label, group, changes, top, missing_rule, feature, filter_rule)
                for label, group, changes, top, rules in parity_settings() for missing_rule in rules
                for feature in PARITY_FEATURES[group] for filter_rule in BOTH]


def test_every_key_a_calculation_reads_is_in_the_parity_matrix():
    """Each key of params[group] (NEURAL_parameters()) and each top-level key
    that a group's calculation reads is varied in the parity matrix, by its
    path: params[group][key] and params[key] are different settings (rEEG's
    'EPOCH_LENGTH' is not the top-level one). Each key of CALCULATION_KEYS
    (the step-d1 list) is varied with both missing-data rules: none is left
    out of the parity check."""
    defaults = NEURAL_parameters.NEURAL_parameters()
    varied = {}  # path: the missing-data rules it is varied with
    for label, group, changes, top, rules in parity_settings():
        for path in {(group, key) for key in changes} | {(group, None, key) for key in top}:
            varied.setdefault(path, set()).update(rules)
    for group, keys in PARITY_KEYS.items():
        assert set(keys) == set(defaults[group]), group
        paths = {(group, key) for key in keys} | {(group, None, key) for key in TOP_KEYS}
        assert paths <= set(varied), sorted(paths - set(varied), key=str)
    assert CALCULATION_KEYS <= {(path[0], path[-1]) for path in varied}
    assert all(varied[path] == set(BOTH) for path in CALCULATION_KEYS), sorted(
        (path, varied[path]) for path in CALCULATION_KEYS)


class EpochCut(Exception):
    pass


def complete_recording(group):
    """(samples x channels, labels): a recording that exercises every
    setting of group, the clean input, two non-flat channels labelled as a
    left/right hemisphere pair (the parity rule is defined on such
    recordings; on one that never reaches a calculation, e.g. no pair or flat
    channels, a setting is still rejected: test_rejected_regardless_of_the_data).
    Checked here; each test calls it outside any 'except', so a recording
    that fails the check fails the test."""
    x, labels = clean(128 if group == "rEEG" else 16, 2), PAIR
    assert np.ptp(x, axis=0).min() > 0, "a flat channel"
    assert np.shape(connectivity_features.infer_channel_pairs(list(labels))) == (2, 1), "not one left/right pair"
    return x, labels


def rejected_up_front(recording, feature, params, monkeypatch):
    """True if generate_all_features raises on recording (samples, labels)
    before it cuts any epoch."""
    def cut(*args, **kwargs):
        raise EpochCut()

    with monkeypatch.context() as m:
        m.setattr(generate_all_features, "overlap_epochs", cut)
        m.setattr(generate_all_features, "reeg_window_samples", cut)
        try:
            run(*recording, [feature], params)
        except EpochCut:
            return False
        except Exception:  # noqa: BLE001 (any error before an epoch)
            return True
    return False


def raises(call):
    try:
        with warnings.catch_warnings(), contextlib.redirect_stdout(io.StringIO()):
            warnings.simplefilter("ignore")
            call()
    except Exception:  # noqa: BLE001 (any error)
        return True
    return False


def parity_params(changes, top, group, filter_rule, missing_rule="reference"):
    params = with_changes(missing_rule, group, changes, FILTER_RULE=filter_rule)
    params.update(top)
    return params


# The settings checks of 5a and step d, which the parity tests bypass: the two
# entry points of generate_all_features, and utils.check_feature_settings
# (also called by the feature functions before a shortcut),
# check_calculation_settings, check_original_hop_windows (also called by
# generate_all_features.check_reeg_window_settings) and check_coherence_alpha
# (also called by main_connectivity before computing), each replaced where it is
# defined, so for every caller that looks it up there. Their helpers are
# called by nothing else. The checks that were there before step 5 (the
# structure check, the epoch, window and FFT-length limits of the reference
# package, the band-pass filter's own band check) are not bypassed: here they
# belong to the calculation, as in 5a.
SETTINGS_CHECKS = [(generate_all_features, "check_reference_settings"),
                   (generate_all_features, "check_original_rule_settings"), (utils, "check_feature_settings"),
                   (utils, "check_calculation_settings"), (utils, "check_original_hop_windows"),
                   (utils, "check_coherence_alpha")]
CHECK_HELPERS = [(utils, name) for name in ("_window_type_used", "_check_original_filter_band", "_spectrum_method",
                                             "_original_hop_window_problem", "_higuchi_problem",
                                             "_coherence_threshold_problem", "_single_real_number")]
# The code of each, taken at import (before any test replaces one), for the guard
CHECK_CODE = {getattr(module, name).__code__: name for module, name in SETTINGS_CHECKS + CHECK_HELPERS}


@contextlib.contextmanager
def settings_checks_bypassed(monkeypatch):
    """The settings checks of 5a and step d bypassed (SETTINGS_CHECKS: each
    replaced by a function that does nothing), with a guard: AssertionError if
    the code of any of them or of their helpers (CHECK_CODE) runs anyway
    while bypassed, e.g. through another name for it. The guard watches only
    these code objects (sys.monitoring), so it costs nothing elsewhere."""
    events = sys.monitoring.events
    tool = next((i for i in range(6) if sys.monitoring.get_tool(i) is None), None)
    assert tool is not None, "no free sys.monitoring tool id for the guard"
    ran = []
    sys.monitoring.use_tool_id(tool, "settings checks bypassed")
    try:
        sys.monitoring.register_callback(tool, events.PY_START, lambda code, offset: ran.append(CHECK_CODE[code]))
        for code in CHECK_CODE:
            sys.monitoring.set_local_events(tool, code, events.PY_START)
        with monkeypatch.context() as m:
            for module, name in SETTINGS_CHECKS:
                m.setattr(module, name, lambda *args, **kwargs: None)
            yield
    finally:
        for code in CHECK_CODE:
            sys.monitoring.set_local_events(tool, code, 0)
        sys.monitoring.register_callback(tool, events.PY_START, None)
        sys.monitoring.free_tool_id(tool)
    assert not ran, "settings checks ran while bypassed: %s" % sorted(set(ran))


@pytest.mark.parametrize("label, group, changes, top, missing_rule, feature, filter_rule", PARITY_CASES)
def test_rejected_up_front_exactly_when_the_calculation_rejects(label, group, changes, top, missing_rule, feature,
                                                               filter_rule, monkeypatch):
    """The parity rule: a setting is rejected up front exactly when the
    calculation raises on a recording that exercises it (complete_recording:
    a valid hemisphere pair, non-flat signal). With the missing-data rule of
    the case, generate_all_features raises before any epoch is cut exactly
    when, with every settings check of 5a and step d bypassed
    (settings_checks_bypassed, which fails if one runs anyway), it raises at
    all. The one exception (PARITY_EXCEPTIONS) is rejected up front whatever
    the calculation gives."""
    params = parity_params(changes, top, group, filter_rule, missing_rule)
    recording = complete_recording(group)
    up_front = rejected_up_front(recording, feature, params, monkeypatch)
    with settings_checks_bypassed(monkeypatch):
        calculation = raises(lambda: run(*recording, [feature], params))
    if parity_exception(feature, changes):
        assert up_front
    else:
        assert up_front == calculation


def shortcut_inputs(group):
    """{name: (x, labels)}: the samples that make the feature function of
    group return NaN without computing, with the reference rule."""
    x, labels = complete_recording(group)
    one = x[:, 0].copy()
    if group in ("spectral", "FD"):
        one[100] = np.nan
        return {"one missing sample": (one, None)}
    if group in ("amplitude", "rEEG"):
        return {"no finite sample": (np.full(one.shape, np.nan), None)}
    gapped = x.T.copy()
    gapped[0, 100] = np.nan
    return {"no pair left": (gapped, labels), "one channel": (x.T[:1].copy(), labels[:1]),
            "no labels": (x.T.copy(), None), "no pair": (x.T.copy(), SAME_SIDE)}


def direct(group, feature, x, labels, group_settings):
    if group == "connectivity":
        return connectivity_features.main_connectivity(
            x.copy(), FS, feature, None if labels is None else np.array(labels), dict(group_settings))
    main = {"spectral": spectral_features.main_spectral, "FD": fd_features.main_fd,
            "amplitude": amplitude_features.main_amplitude, "rEEG": rEEG.main_rEEG}[group]
    return main(x.copy(), FS, feature, dict(group_settings))


@pytest.mark.parametrize("label, group, changes, top, missing_rule, feature, filter_rule",
                         [case for case in PARITY_CASES if case[4] == "reference"])
def test_a_direct_call_rejects_on_a_shortcut_exactly_as_on_complete_samples(label, group, changes, top, missing_rule,
                                                                            feature, filter_rule, monkeypatch):
    """With the reference rule, a feature function called directly raises
    on each shortcut input (missing samples, no pair) exactly when the
    calculation raises on complete samples that exercise the setting
    (complete_recording) with every settings check of 5a and step d bypassed
    (settings_checks_bypassed). The one exception
    (PARITY_EXCEPTIONS) is rejected on each shortcut whatever the calculation
    gives."""
    group_settings = dict(NEURAL_parameters.NEURAL_parameters()[group], MISSING_DATA_RULE="reference",
                          FILTER_RULE=filter_rule)
    group_settings.update(changes)
    group_settings.update(top)
    x, labels = complete_recording(group)
    complete = (x.T.copy(), labels) if group == "connectivity" else (x[:, 0].copy(), None)
    with settings_checks_bypassed(monkeypatch):
        expected = raises(lambda: direct(group, feature, *complete, group_settings))
    if parity_exception(feature, changes):
        expected = True
    for case, (samples, labels) in shortcut_inputs(group).items():
        assert raises(lambda: direct(group, feature, samples, labels, group_settings)) == expected, case


def rng_unchanged(call):
    """call's result, after checking that it leaves numpy's global random
    state as it was."""
    np.random.seed(12345)
    before = np.random.get_state()
    result = call()
    after = np.random.get_state()
    assert before[0] == after[0] and np.array_equal(before[1], after[1]) and before[2:] == after[2:]
    return result


def rejects_surrogates(call):
    """call raises the settings check's ValueError for coherence_zero_level
    'surr'."""
    with pytest.raises(ValueError, match=re.escape("params['connectivity']['coherence_zero_level'] must be 'analytic' "
                                                   "or '' (no threshold); 'surr' (the surrogate threshold) is not "
                                                   "supported, as it never produced a value; got 'surr'")):
        call()


# Where the calculation computes no surrogate threshold and returns NaN for
# 'surr', as before step d: (channel labels, changes of params['connectivity'],
# the NaN of a direct call)
WITHOUT_THRESHOLD = {"no pair": (SAME_SIDE, {}, [NAN] * 4),
                     "no band with an FFT bin": (PAIR, {"freq_bands": [NO_BIN]}, [NAN])}


@pytest.mark.parametrize("rule", ["original", "reference"])
@pytest.mark.parametrize("case", list(WITHOUT_THRESHOLD))
def test_surrogates_are_rejected_where_the_calculation_gives_nan(case, rule, monkeypatch):
    """coherence_zero_level 'surr', the one exception to the parity rule
    (PARITY_EXCEPTIONS): two channels on the same side, or a pair whose only
    band has no FFT bin, where the calculation returns NaN without a surrogate
    (as before step d). generate_all_features rejects it before any epoch with
    either rule. A direct call on complete samples, which is not checked,
    gives the calculation's NaN, as before; with the reference rule its
    no-pair shortcut rejects it. Each without any surrogate and with numpy's
    global random state unchanged."""
    labels, changes, nan = WITHOUT_THRESHOLD[case]
    made = []
    real = connectivity_features.rand_phase
    monkeypatch.setattr(connectivity_features, "rand_phase", lambda *a, **k: made.append(1) or real(*a, **k))
    params = with_changes(rule, "connectivity", dict(changes, coherence_zero_level="surr", coherence_surr_iter=3))
    x = clean(128, 2)

    def call():
        return connectivity_features.main_connectivity(x[:16 * FS].T.copy(), FS, "connectivity_coh_mean",
                                                       np.array(labels),
                                                       NEURAL_parameters.group_settings(params, "connectivity"))

    if rule == "reference" and labels == SAME_SIDE:
        rng_unchanged(lambda: rejects_surrogates(call))
    else:
        np.testing.assert_array_equal(rng_unchanged(call), nan)
    rng_unchanged(lambda: rejects_surrogates(lambda: run(x, labels, ["connectivity_coh_mean"], params)))
    with settings_checks_bypassed(monkeypatch):  # the calculation itself: NaN, as before step d
        out = rng_unchanged(lambda: run(x, labels, ["connectivity_coh_mean"], params))
    np.testing.assert_array_equal(out[2]["connectivity_coh_mean"], nan)  # NaN for each band
    assert made == []


def test_no_pair_left_runs_no_surrogate(monkeypatch):
    """With the reference rule, the only pair missing a sample in the epoch,
    coherence_zero_level 'surr': rejected on the shortcut as on complete
    samples, without any surrogate, numpy's global random state unchanged."""
    made = []
    monkeypatch.setattr(connectivity_features, "rand_phase", lambda *a, **k: made.append(1))
    params = with_changes("reference", "connectivity", {"coherence_zero_level": "surr", "coherence_surr_iter": 3})
    x = clean(16, 2).T.copy()
    x[0, 100] = np.nan
    rng_unchanged(lambda: rejects_surrogates(lambda: connectivity_features.main_connectivity(
        x, FS, "connectivity_coh_mean", np.array(PAIR), NEURAL_parameters.group_settings(params, "connectivity"))))
    assert made == []


# Settings rejected up front also where the recording never reaches the
# calculation that reads them, as neural_eeg_features 0.6.1 checks its
# settings whatever the data: (label, channels, samples, missing-data rule,
# feature, group, changes of params[group], the start of the message)
REGARDLESS_OF_DATA = [("two channels on the same side, zero level 'nope', %s rule" % rule, SAME_SIDE, "clean", rule,
                       "connectivity_coh_mean", "connectivity", {"coherence_zero_level": "nope"},
                       "params['connectivity']['coherence_zero_level'] must be 'analytic' or ''") for rule in BOTH]
REGARDLESS_OF_DATA.append(("a pair of zero channels, qmax 1, reference rule", PAIR, "zero", "reference", "FD", "FD",
                           {"qmax": 1}, "params['FD']['qmax'] must be a number from 2"))


def test_rejected_regardless_of_the_data(monkeypatch):
    """The parity rule is defined on recordings that exercise a setting
    (complete_recording: a valid hemisphere pair, non-flat signal); on others
    a setting is rejected all the same. Two channels on the same side (no
    pair: no coherence is computed) with coherence_zero_level 'nope', and a
    pair of zero channels (flat: FD is NaN before Higuchi) with qmax 1:
    generate_all_features rejects them before any epoch, naming the setting,
    although its calculation, with every settings check bypassed, gives NaN
    here, as before step d; on a recording that exercises them the
    calculation raises."""
    for label, channels, samples, rule, feature, group, changes, message in REGARDLESS_OF_DATA:
        params = with_changes(rule, group, changes)
        x = clean(16, 2) if samples == "clean" else np.zeros((16 * FS, 2))
        exercising = complete_recording(group)
        with pytest.raises(ValueError, match=re.escape(message)):
            run(x, channels, [feature], params)
        with settings_checks_bypassed(monkeypatch):
            assert np.isnan(run(x, channels, [feature], params)[2][feature]).all(), label
            assert raises(lambda: run(*exercising, [feature], params)), label


def test_coherence_alpha_must_be_a_single_real_number():
    """With the analytic threshold, coherence_zero_alpha must be one real
    number: a Python or NumPy scalar of any real type (NaN included), as
    neural_eeg_features 0.6.1 checks its alpha. Anything else is rejected
    before computing, naming the setting: by generate_all_features (its
    structure check, as before step 5) and, with the reference rule, by a
    direct call's shortcut (two channels on the same side, a missing sample),
    where the calculation would give NaN without reading it, and by every
    direct call on a pair before computing, with either missing-data rule and
    either hop rule (a review's call: two finite 1,024-sample channels at
    64 Hz, C3_O1 and C4_O2, alpha np.array([.05, .05]), where the calculation
    failed with a broadcast error). An array of two values breaks the
    calculation on a pair (the parity matrix has it); True and a one-element
    array compute there, and are rejected all the same."""
    x = clean(16, 2).T.copy()
    gapped = x.copy()
    gapped[0, 100] = np.nan
    shortcuts = [(x, SAME_SIDE), (gapped, PAIR)]
    defaults = NEURAL_parameters.NEURAL_parameters()["connectivity"]
    for alpha in (np.array([0.05, 0.05]), [0.05, 0.05], np.array([0.05]), True, np.bool_(True), 0.05 + 0j, "x", None):
        message = re.escape("params['connectivity']['coherence_zero_alpha'] must be a single real number (a Python "
                            "or NumPy scalar, not True or False, an array or a list); got %r" % (alpha,))
        for bands in ({}, {"freq_bands": [NO_BIN]}):  # also where no band has an FFT bin
            settings = dict(defaults, MISSING_DATA_RULE="reference", coherence_zero_alpha=alpha, **bands)
            for samples, labels in shortcuts:
                with pytest.raises(ValueError, match=message):
                    direct("connectivity", "connectivity_coh_mean", samples, labels, settings)
        assert x.shape == (2, 1024) and np.isfinite(x).all() and PAIR == ("C3_O1", "C4_O2")
        for rule in BOTH:
            for hop_rule in BOTH:
                settings = dict(defaults, MISSING_DATA_RULE=rule, HOP_RULE=hop_rule, coherence_zero_alpha=alpha)
                with pytest.raises(ValueError, match=message) as raised:
                    direct("connectivity", "connectivity_coh_mean", x, PAIR, settings)
                assert raised.value.__cause__ is None, (rule, hop_rule)  # before computing
        for rule in BOTH:
            with pytest.raises(ValueError, match=re.escape("params['connectivity']['coherence_zero_alpha']")):
                run(x.T, PAIR, ["connectivity_coh_mean"], with_changes(rule, "connectivity",
                                                                       {"coherence_zero_alpha": alpha}))
    for alpha in (0.05, 1, np.float32(0.05), np.float16(0.5), np.int64(0), np.nan):
        settings = dict(defaults, MISSING_DATA_RULE="reference", coherence_zero_alpha=alpha)
        for samples, labels in shortcuts:
            assert np.isnan(direct("connectivity", "connectivity_coh_mean", samples, labels, settings)).all()
        assert np.isfinite(direct("connectivity", "connectivity_coh_mean", x, PAIR, settings)).all(), repr(alpha)
        for rule in BOTH:
            out = run(x.T, PAIR, ["connectivity_coh_mean"], with_changes(rule, "connectivity",
                                                                         {"coherence_zero_alpha": alpha}))
            assert np.isfinite(out[2]["connectivity_coh_mean"]).all(), (repr(alpha), rule)
