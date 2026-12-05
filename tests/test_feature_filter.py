"""The feature filter of neural_eeg_features 0.6.1, params['FILTER_RULE'] =
'reference' (step 4; docs/CHANGES_vs_neural_eeg_features_0.6.1.md): each
channel's whole recording band-pass filtered once per band (NaN set to 0, a
Tukey taper with alpha 0.05, a zero-phase Butterworth band-pass of design
order 21 in second-order sections, NaN restored), and the epochs cut from it.
Used by the amplitude, FD and rEEG features and connectivity_corr. It is the
default (since commit 4c); 'original' keeps the original NEURAL's per-epoch
filters, which these tests also check are unchanged. The comparisons with the
reference fixtures at 64 and 256 Hz are in tests/test_neural_eeg_features_defaults.py.

Recorded values of the reference package (tests/feature_filter_reference_0.6.1.json,
made by tests/make_feature_filter_reference.py with the reference package; it is
not needed here): its filter design and filtered samples, which also run in CI
on every platform, so that a difference in the design or in the filtering
shows as such; and its feature values at 63.93, 127.99 and 100 Hz.
"""
import contextlib
import copy
import hashlib
import io
import json
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from scipy import signal, stats

import edge_cases
import make_feature_filter_reference as recorder
import make_reference_neural_eeg_features as generator
import neural_eeg_features_inputs as inputs
import neural_outputs
import test_neural_eeg_features_defaults as defaults
from NEURAL_py_EEG import (IBI_features, NEURAL_parameters as P, amplitude_features, connectivity_features,
                           fd_features, generate_all_features as G, preprocessing_EEG, rEEG, spectral_features,
                           utils)

RECORDED = json.loads((Path(__file__).parent / recorder.OUTPUT_NAME).read_text(encoding="utf-8"))
RTOL, ATOL = neural_outputs.RTOL, neural_outputs.ATOL

FILTERED = ["amplitude_skew", "amplitude_kurtosis", "amplitude_env_mean", "amplitude_env_SD", "FD",
            "connectivity_corr", "rEEG_median", "rEEG_lower_margin", "rEEG_upper_margin", "rEEG_CV",
            "rEEG_asymmetry"]
NOT_FILTERED = ["spectral_power", "spectral_relative_power", "spectral_flatness", "spectral_diff", "spectral_entropy",
                "spectral_edge_frequency", "connectivity_BSI", "connectivity_coh_mean"]
IBI = ["IBI_length_max", "IBI_length_median", "IBI_burst_prc", "IBI_burst_number"]
X64 = inputs.make_input("64 Hz")[0]  # 300 s, 8 channels
SHORT = X64[:140 * 64]  # 140 s: enough for one rEEG window
MAIN = {"amplitude": amplitude_features.main_amplitude, "FD": fd_features.main_fd, "rEEG": rEEG.main_rEEG}

# The largest fraction of the tolerance (ATOL + RTOL * |reference|) used per
# feature in the comparisons with the reference package; printed at the end
# (tests/conftest.py), so that a drift on another platform shows before it fails.
TOLERANCE_USED = {}


def settings(rule="reference", **changes):
    """NEURAL_parameters() with FILTER_RULE = rule and changes: 'key' or
    'group__key' = value."""
    params = P.NEURAL_parameters()
    params["FILTER_RULE"] = rule
    for name, value in changes.items():
        if "__" in name:
            group, key = name.split("__")
            params[group][key] = value
        else:
            params[name] = value
    return params


def data_of(x, rate=64, labels=None, frame=None):
    labels = list(inputs.CHANNELS if labels is None else labels)
    frame = pd.DataFrame(x, columns=labels) if frame is None else frame
    return {"eeg_data": frame, "Fs": rate, "ch_labels": labels}


@contextlib.contextmanager
def quiet():
    with warnings.catch_warnings(), contextlib.redirect_stdout(io.StringIO()):
        warnings.simplefilter("ignore")
        yield


def run(feat_set, params=None, x=SHORT, rate=64, data=None):
    with quiet():
        return G.generate_all_features(copy.deepcopy(data_of(x, rate) if data is None else data),
                                       feat_set=feat_set, params=params)


def summary(out, feature):
    names = [n for n in out[1] if n.startswith(feature + "__")]
    return out[4][names].to_numpy(dtype=float)[0]


def per_epoch(out, feature):
    """[channel][epoch][band], or [epoch][band] for connectivity."""
    if feature.startswith("connectivity"):
        return out[3][[n for n in out[1] if n.startswith(feature + "__")]].to_numpy(dtype=float)
    return np.asarray(out[0], dtype=float)


def within(new, expected, what, feature, scale=None):
    """assert_allclose with the regression tolerance; records the fraction of
    the tolerance used (TOLERANCE_USED). scale: an absolute tolerance instead
    (the filtered samples)."""
    new, expected = np.asarray(new, dtype=float), neural_outputs.to_array(expected)
    assert new.shape == expected.shape, "%s: shape %s, recorded %s" % (what, new.shape, expected.shape)
    assert np.array_equal(np.isnan(new), np.isnan(expected)), "%s: NaN in other places" % what
    tolerance = (scale if scale is not None else ATOL + RTOL * np.abs(expected))
    finite = ~np.isnan(expected)
    used = np.abs(new - expected)[finite] / np.broadcast_to(tolerance, expected.shape)[finite]
    if used.size:
        TOLERANCE_USED[feature] = max(TOLERANCE_USED.get(feature, 0.0), float(used.max()))
    assert (used <= 1).all(), "%s: %d values outside the tolerance, worst %.3g times it" % (
        what, int((used > 1).sum()), float(used.max()))


@pytest.fixture
def filter_calls(monkeypatch):
    """Every call of utils.bandpass_recording: (Fs, low, high, samples)."""
    calls = []
    real = utils.bandpass_recording

    def counted(x, Fs, low, high):
        calls.append((Fs, low, high, len(x)))
        return real(x, Fs, low, high)

    monkeypatch.setattr(utils, "bandpass_recording", counted)
    return calls


@pytest.fixture
def original_filter_calls(monkeypatch):
    calls = []
    real = utils.filter_butterworth_withnans

    def counted(*args, **kwargs):
        calls.append(args[1:4])
        return real(*args, **kwargs)

    monkeypatch.setattr(utils, "filter_butterworth_withnans", counted)
    return calls


# ---------------------------------------------------------------------------
# The setting
# ---------------------------------------------------------------------------
def test_the_default_is_the_reference_filter():
    """Also for a group's dictionary without the key (as HOP_RULE); the
    original settings select the original filter explicitly."""
    assert P.FILTER_RULES == ("reference", "original")
    assert P.NEURAL_parameters()["FILTER_RULE"] == "reference"
    assert neural_outputs.original_settings()["FILTER_RULE"] == "original"
    assert P.filter_rule({}) == P.filter_rule(P.NEURAL_parameters()["amplitude"]) == "reference"
    assert neural_outputs.FILTER_GROUPS == P.FILTER_GROUPS


def test_group_settings_carry_the_rule():
    for rule in P.FILTER_RULES:
        params = settings(rule)
        before = copy.deepcopy(params)
        for group in P.FILTER_GROUPS:
            assert P.group_settings(params, group)["FILTER_RULE"] == rule
            assert edge_cases.group_settings(params, group)["FILTER_RULE"] == rule
            assert P.filter_rule(P.group_settings(params, group)) == rule
        assert "FILTER_RULE" not in P.group_settings(params, "spectral")
        assert params == before
    original = neural_outputs.original_settings()
    for group in ("spectral", "rEEG", "connectivity"):  # (original_group also gives amplitude and FD the hop rule)
        assert neural_outputs.original_group(group) == P.group_settings(original, group)
    for group in P.FILTER_GROUPS:
        assert neural_outputs.original_group(group)["FILTER_RULE"] == "original"


@pytest.mark.parametrize("rule", ["Reference", "", "orig", None, 1, True, ["reference"]])
def test_an_unknown_rule_raises(rule, monkeypatch):
    """For every request, before anything is computed; also in a feature
    function called directly (each reads the rule first)."""
    message = "params['FILTER_RULE'] must be 'reference' or 'original'; got %r" % (rule,)
    calls = []
    for module, name in ((G, "overlap_epochs"), (IBI_features, "main_IBI"), (utils, "bandpass_recording")):
        monkeypatch.setattr(module, name, lambda *args, **kwargs: calls.append(args))
    edited = settings(rule)
    monkeypatch.setattr(P, "NEURAL_parameters", lambda: copy.deepcopy(edited))
    for feat_set in (["spectral_power"], ["IBI_burst_prc"], ["amplitude_skew"], [], None):
        with pytest.raises(ValueError) as error:
            run(feat_set, x=SHORT)
        assert str(error.value) == message
    x = SHORT[:2048, 0].copy()
    for call in (lambda: amplitude_features.main_amplitude(x, 64, "amplitude_skew", {"freq_bands": [[1, 4]],
                                                                                    "FILTER_RULE": rule}),
                 lambda: fd_features.main_fd(x, 64, "FD", dict(P.group_settings(edited, "FD"))),
                 lambda: rEEG.main_rEEG(x, 64, "rEEG_CV", P.group_settings(edited, "rEEG")),
                 lambda: connectivity_features.main_connectivity(SHORT[:2048].T.copy(), 64, "connectivity_corr",
                                                                 np.array(inputs.CHANNELS),
                                                                 P.group_settings(edited, "connectivity"))):
        with pytest.raises(ValueError) as error:
            with quiet():
                call()
        assert str(error.value) == message
    assert calls == []


def test_a_params_without_the_rule_is_reported():
    params = P.NEURAL_parameters()
    del params["FILTER_RULE"]
    with pytest.raises(ValueError, match=r"params\['FILTER_RULE'\] is missing"):
        run(["amplitude_skew"], params)
    with pytest.raises(ValueError, match=r"params\['FILTER_RULE'\] must be a string, not a number"):
        run(["amplitude_skew"], settings(1))


@pytest.mark.parametrize("feature", FILTERED)
def test_an_edited_default_reaches_every_call(feature, monkeypatch):
    """An edited NEURAL_parameters() reaches generate_all_features(params=None)
    and the feature functions called without settings (None or {})."""
    group = feature.split("_")[0]
    x = SHORT[:, :2] if group == "connectivity" else SHORT[:1024, 0]
    labels = np.array(inputs.CHANNELS[:1] + ["C4_O2"])

    def direct(params):
        with quiet():
            if group == "connectivity":
                return connectivity_features.main_connectivity(x.T.copy(), 64, feature, labels, params)
            return MAIN[group](x.copy(), 64, feature, params)

    before_call, before_direct = summary(run([feature]), feature), [direct(None), direct({})]
    edited = settings("original")
    monkeypatch.setattr(P, "NEURAL_parameters", lambda: copy.deepcopy(edited))
    assert not np.allclose(summary(run([feature]), feature), before_call, rtol=1e-6, atol=0)
    assert np.array_equal(summary(run([feature]), feature), summary(run([feature], settings("original")), feature))
    expected = direct(P.group_settings(edited, group))
    for nothing, before in zip((None, {}), before_direct):
        after = direct(nothing)
        assert np.array_equal(after, expected, equal_nan=True)
        assert not np.allclose(after, before, rtol=1e-6, atol=0)


# ---------------------------------------------------------------------------
# The filter itself
# ---------------------------------------------------------------------------
def test_recorded_values_come_from_the_reference_package():
    made_with = RECORDED["made_with"]
    assert made_with["package"] == "neural_eeg_features" and made_with["version"] == generator.VERSION == "0.6.1"
    assert made_with["module_sha256"] == generator.PINNED_SHA256
    script = Path(recorder.__file__).read_bytes().replace(b"\r\n", b"\n")
    assert made_with["generator"] == recorder.GENERATOR
    assert made_with["generator_sha256"] == hashlib.sha256(script).hexdigest(), \
        "the generator changed since the values were recorded: remake them (see its header)"
    for name, entry in RECORDED["features"].items():
        x, rate = recorder.make_input(name)
        assert entry["sha256"] == inputs.sha256(x) and entry["samples"] == len(x)


@pytest.mark.parametrize("rate", recorder.SOS_RATES)
@pytest.mark.parametrize("band", recorder.BANDS, ids=lambda band: "%g-%g Hz" % band)
def test_the_design_is_the_reference_packages(rate, band):
    """The second-order sections, each row within 1e-12 of its largest
    coefficient (the poles are close to the unit circle: a design
    difference shows here before it shows in the features)."""
    sos = utils.bandpass_sos(rate, *band)
    recorded = np.array(RECORDED["sos"]["%g" % rate]["%g-%g" % band])
    assert sos.shape == recorded.shape == (21, 6)
    scale = np.abs(recorded).max(axis=1, keepdims=True)
    assert (np.abs(sos - recorded) <= 1e-12 * scale).all()
    np.testing.assert_array_equal(sos, signal.butter(21, band, btype="bandpass", fs=rate, output="sos"))
    assert utils.bandpass_pad_length(rate, *band) == 129


def test_the_design_is_cached_and_copied():
    a = utils.bandpass_sos(np.float32(64), np.int64(1), 20.0)
    a[:] = 0
    b = utils.bandpass_sos(64, 1, 20)
    assert b is not a and np.abs(b).max() > 0
    np.testing.assert_array_equal(b, utils.bandpass_sos(64.0, 1.0, 20.0))


# The largest |value| of a whole filtered signal, as a multiple of the largest
# recorded one (every 97th or 9th sample): at most 1.80 for the recorded
# channels and bands (1.19 for the short arrays). A bound on the samples
# between the recorded ones.
PEAK_BOUND = 2.5


def check_filtered(y, x, recorded, step, what):
    """The recorded samples (every step-th) within 1e-9 of the largest
    recorded value: a tolerance from the reference package's values, not from
    y's. The whole of y separately: NaN exactly where x is NaN, and no value
    above PEAK_BOUND times the largest recorded one."""
    recorded_peak = float(np.nanmax(np.abs(neural_outputs.to_array(recorded))))
    within(y[::step], recorded, what, "bandpass", scale=1e-9 * recorded_peak)
    np.testing.assert_array_equal(np.isnan(y), np.isnan(x), err_msg=what)
    assert np.nanmax(np.abs(y)) <= PEAK_BOUND * recorded_peak, "%s: largest value %g, recorded %g" % (
        what, np.nanmax(np.abs(y)), recorded_peak)


@pytest.mark.parametrize("name", list(recorder.BANDPASS_CHANNELS))
def test_filtered_samples_are_the_reference_packages(name):
    """Every 97th sample of the filtered channel within 1e-9 of the largest
    recorded value (NaN in the same places); every sample bounded."""
    x, rate, bands = recorder.channel(name)
    for band in bands:
        recorded = RECORDED["bandpass"]["channels"][name]["%g-%g" % tuple(band)]
        check_filtered(utils.bandpass_recording(x, rate, *band), x, recorded, RECORDED["bandpass"]["step"],
                       "%s %s" % (name, band))


@pytest.mark.parametrize("rate", recorder.SHORT_RATES)
def test_filtered_short_arrays_with_nan_are_the_reference_packages(rate):
    x = recorder.short_array()
    check_filtered(utils.bandpass_recording(x, rate, 1, 20), x, RECORDED["bandpass"]["short"]["%g" % rate],
                   RECORDED["bandpass"]["short_step"], "short array at %g Hz" % rate)


def test_the_written_out_definition_is_the_same_bit_for_bit():
    """tests/test_neural_eeg_features_defaults.py writes out the reference
    package's filter independently (its reference_style_bandpass)."""
    for x, rate in ((recorder.short_array(), 63.93), (X64[:, 3], 64), (inputs.make_input("256 Hz")[0][:, 0], 256)):
        for band in recorder.BANDS:
            defaults.assert_same_bits(utils.bandpass_recording(x, rate, *band),
                                      defaults.reference_style_bandpass(x, rate, *band))


def test_nan_and_special_inputs():
    x = recorder.short_array()
    before = x.copy()
    y = utils.bandpass_recording(x, 64, 1, 20)
    np.testing.assert_array_equal(x, before)  # the input is not changed
    assert np.array_equal(np.isnan(y), np.isnan(x)) and np.isfinite(y[~np.isnan(x)]).all()
    # NaN are zeros to the filter: the same as filtering the zero-filled array
    np.testing.assert_array_equal(y[~np.isnan(x)], utils.bandpass_recording(np.nan_to_num(x), 64, 1, 20)[~np.isnan(x)])
    assert np.isnan(utils.bandpass_recording(np.full(500, np.nan), 64, 1, 20)).all()
    constant = utils.bandpass_recording(np.full(1000, 5.0), 64, 1, 20)
    assert np.abs(constant[300:700]).max() < 0.01 * 5  # a constant is removed (but for the taper's ringing)
    integers = utils.bandpass_recording(list(range(300)), 64, 1, 20)  # any array-like, as float
    np.testing.assert_array_equal(integers, utils.bandpass_recording(np.arange(300.0), 64, 1, 20))
    series = pd.Series(x, index=np.arange(1000)[::-1])  # by position, whatever the index
    np.testing.assert_array_equal(utils.bandpass_recording(series, 64, 1, 20), y)


def test_filter_bands():
    assert utils.filter_bands([]) == []
    assert utils.filter_bands([1, 20]) == [(1, 20)]
    assert utils.filter_bands([0.5, 4, 30]) == [(0.5, 4)]  # a flat list: its first two values, as main_fd
    assert utils.filter_bands([[0.5, 4], [4, 7]]) == [(0.5, 4), (4, 7)]
    bands = utils.filter_bands(np.array([[np.float32(0.5), 4]]))
    assert bands == [(0.5, 4)] and all(type(v) is float for v in bands[0])


# ---------------------------------------------------------------------------
# Whole recording first, then epochs
# ---------------------------------------------------------------------------
def by_hand(feature, x, rate, params):
    """Per-epoch values from the filtered whole recording of each channel
    (utils.bandpass_recording), cut into the epochs (or rEEG windows) by
    position: [channel][epoch][band], or [epoch][band] for connectivity_corr.
    amplitude_skew and connectivity_corr are written out (scipy.stats.skew
    without bias, absolute; Pearson's r of the squared Hilbert envelopes); the
    others use the feature's own function, so for them this checks the wiring
    only (whole recording, then epochs). Their values are checked against the
    reference package in test_matches_the_reference_package_at_other_rates
    and tests/test_neural_eeg_features_defaults.py, and FD's kernels against
    frozen values in tests/test_fd_bands.py."""
    group = feature.split("_")[0]
    bands = utils.filter_bands(params[group]["freq_bands"])
    filtered = [[utils.bandpass_recording(x[:, c], rate, *band) for band in bands] for c in range(x.shape[1])]
    if group == "rEEG":
        windows = G.reeg_windows(len(x), rate, params)
        rows = G.reeg_window_rows(windows, len(x), rate, params)
        n_rows = G.get_max_num_epochs(params, len(x), rate)
        result = np.full((x.shape[1], n_rows, len(bands)), np.nan)
        reeg = params["rEEG"]
        for c in range(x.shape[1]):
            for (start, stop), row in zip(windows, rows):
                for b in range(len(bands)):
                    trace = rEEG.gen_rEEG(filtered[c][b][start:stop], reeg["overlap"], reeg["L_window"],
                                          reeg["window_type"], rate, reeg["APPLY_LOG_LINEAR_SCALE"])
                    result[c, row, b] = getattr(rEEG, feature)(trace)
        return result
    hop, length = utils.gen_epoch_window(params["EPOCH_OVERLAP"], params["EPOCH_LENGTH"], "rect", rate)[:2]
    starts = range(0, len(x) - length + 1, hop)
    if group == "connectivity":
        ipairs = connectivity_features.channel_hemisphere_pairs(np.array(inputs.CHANNELS))
        result = np.full((len(starts), len(bands)), np.nan)
        for e, start in enumerate(starts):
            for b in range(len(bands)):
                pairs = []
                for left, right in ipairs.T:
                    x1, x2 = filtered[left][b][start:start + length], filtered[right][b][start:start + length]
                    keep = ~(np.isnan(x1) | np.isnan(x2))
                    env = [np.abs(signal.hilbert(v[keep])) ** 2 for v in (x1, x2)]
                    pairs.append(stats.pearsonr(env[0], env[1])[0])
                result[e, b] = np.median(pairs)
        return result
    result = np.full((x.shape[1], len(starts), len(bands)), np.nan)
    for c in range(x.shape[1]):
        for e, start in enumerate(starts):
            for b in range(len(bands)):
                y = filtered[c][b][start:start + length]
                if group == "FD":
                    result[c, e, b] = fd_features.fd_higuchi(y, params["FD"]["qmax"])
                elif feature == "amplitude_skew":
                    result[c, e, b] = abs(stats.skew(y[~np.isnan(y)], bias=False))
                else:
                    result[c, e, b] = getattr(amplitude_features, feature)(y[~np.isnan(y)])
    return result


@pytest.mark.parametrize("feature", ["amplitude_env_SD", "amplitude_skew", "FD", "connectivity_corr", "rEEG_CV"])
def test_values_come_from_the_filtered_whole_recording(feature):
    params = settings()
    out = run([feature], params)
    np.testing.assert_allclose(per_epoch(out, feature), by_hand(feature, SHORT, 64, params), rtol=1e-12, atol=0)


@pytest.mark.parametrize("feature", ["amplitude_env_mean", "FD", "connectivity_corr", "rEEG_median"])
def test_a_sample_outside_an_epoch_changes_it_with_the_reference_filter_only(feature):
    """A change in the second just after the first epoch (or the first rEEG
    window: 0 to 128 s) changes that epoch's value with the reference filter
    (whole recording, then epochs), and leaves it exactly as it was with the
    original one (each epoch on its own)."""
    changed = SHORT.copy()
    start = 8200 if feature.startswith("rEEG") else 1100
    changed[start:start + 64] += 50.0
    first = (lambda values: values[0]) if feature.startswith("connectivity") else (lambda values: values[:, 0])
    for rule in P.FILTER_RULES:
        a, b = (first(per_epoch(run([feature], settings(rule), x=x), feature)) for x in (SHORT, changed))
        assert np.array_equal(a, b) == (rule == "original"), rule


def test_each_channel_and_band_is_filtered_once_per_call(filter_calls, original_filter_calls):
    """48 filters (8 channels x the 6 distinct bands) for all 19 non-IBI
    features, of the whole recording; none of the original filters."""
    run(FILTERED + NOT_FILTERED, settings())
    assert sorted(set(call[1:3] for call in filter_calls)) == sorted(recorder.BANDS)
    assert len(filter_calls) == len(set(filter_calls)) * 8 == 48
    assert all(call[0] == 64 and call[3] == len(SHORT) for call in filter_calls)
    assert original_filter_calls == []


def test_features_that_do_not_filter_do_not(filter_calls, original_filter_calls):
    out_reference = run(NOT_FILTERED, settings())
    run(IBI, settings())
    assert filter_calls == [] and original_filter_calls == []
    out_original = run(NOT_FILTERED, settings("original"))
    for a, b in zip(out_reference[3:], out_original[3:]):
        assert a.equals(b)


@pytest.mark.parametrize("params", ["original settings", "defaults with 'original'"])
def test_the_original_rule_never_uses_the_new_filter(params, filter_calls):
    params = {"original settings": neural_outputs.original_settings(),
              "defaults with 'original'": settings("original")}[params]
    run(FILTERED, params)
    assert filter_calls == []


# What each kind of row index does in test_filtered_epochs_are_cut_like_the_raw_ones
# (the same with pandas 2.3.3 and 3): None, every feature is computed; else the
# error both rules stop with, and the NEURAL function it is raised in (integers
# that do not start at 0 are taken as labels, as pandas < 3 did, and the first
# epoch's labels are not there).
EXPECTED_INDEX_OUTCOMES = {
    "default 0, 1, 2, ...": None,
    "datetime": None,
    "text": None,
    "integers in reverse order": None,
    "integers from 1000": {"error": "KeyError", "in_neural_function": "overlap_epochs"},
}


def index_outcome(compute):
    """edge_cases.outcome, except that an AssertionError is raised (an
    assertion is a failed check, never an outcome to compare)."""
    try:
        return compute()
    except AssertionError:
        raise
    except Exception as error:  # noqa: BLE001 - recorded as edge_cases.outcome records it
        def again():
            raise error  # with its own traceback: the NEURAL function it came from

        return edge_cases.outcome(again)


@pytest.mark.parametrize("kind", edge_cases.INDEX_KINDS)
def test_filtered_epochs_are_cut_like_the_raw_ones(kind, monkeypatch):
    """With the filter replaced by the identity, every feature function gets
    as filtered samples exactly its raw epoch (or rEEG window), for every kind
    of row index: datetime and text pick by position, integers by label (as
    pandas < 3 did), and where the raw epochs fail, the run fails the same way,
    as pinned in EXPECTED_INDEX_OUTCOMES. Every comparison is recorded (not
    asserted inside the run, where an error would only become the run's
    outcome) and every one must be equal; an AssertionError in the run is
    raised."""
    monkeypatch.setattr(utils, "bandpass_recording", lambda x, Fs, low, high: np.array(x, dtype=float))
    compared = []  # (feature, band, equal) for every band of every call with filtered samples

    def record(feat_name, x, filtered):
        for b, band in enumerate(filtered):
            band = np.asarray(band, dtype=float)
            compared.append((feat_name, b, band.shape == np.shape(x) and np.array_equal(band, x, equal_nan=True)))

    def spy(main):
        def wrapped(x, Fs, feat_name, params=None, filtered=None):
            if filtered is not None:
                record(feat_name, x, filtered)
            return main(x, Fs, feat_name, params, filtered)
        return wrapped

    def spy_connectivity(x, Fs, feat_name, ch_labels, params=None, filtered=None):
        if filtered is not None:
            record(feat_name, x, filtered)
        return real_connectivity(x, Fs, feat_name, ch_labels, params, filtered)

    real_connectivity = connectivity_features.main_connectivity
    for module, name in ((amplitude_features, "main_amplitude"), (fd_features, "main_fd"), (rEEG, "main_rEEG")):
        monkeypatch.setattr(module, name, spy(getattr(module, name)))
    monkeypatch.setattr(connectivity_features, "main_connectivity", spy_connectivity)
    x = SHORT.copy()
    x[50 * 64:52 * 64, 0] = np.nan
    frame = edge_cases.with_index(pd.DataFrame(x, columns=inputs.CHANNELS), kind, 64)
    features = ["amplitude_skew", "FD", "rEEG_median", "connectivity_corr"]
    reference = index_outcome(lambda: [summary(run([f], settings(), data=data_of(None, frame=frame)), f)
                                       for f in features])
    monkeypatch.setattr(utils, "bandpass_recording", None)  # the original rule must not use it
    original = index_outcome(lambda: [summary(run([f], settings("original"), data=data_of(None, frame=frame)), f)
                                      for f in features])
    unequal = [(feature, band) for feature, band, equal in compared if not equal]
    assert unequal == [], "filtered samples that are not the raw epoch: %d of %d, e.g. %s" % (
        len(unequal), len(compared), unequal[:3])
    expected = EXPECTED_INDEX_OUTCOMES[kind]
    if expected is not None:  # the raw epochs fail with this index (pandas < 3 rules): so must these
        assert original == reference == expected, (reference, original)
        assert compared == []
    else:
        assert not isinstance(reference, dict) and not isinstance(original, dict), (reference, original)
        assert len(reference) == len(original) == len(features)
        assert set(feature for feature, band, equal in compared) == set(features)
        # every band of every epoch (140 s: 32 epochs, none skipped): 8 channels x 32 epochs x 4 bands
        # (amplitude) or 1 band (FD), 8 channels x 1 rEEG window, 32 epochs x 4 bands (connectivity_corr)
        counts = {f: sum(1 for feature, band, equal in compared if feature == f) for f in features}
        assert counts == {"amplitude_skew": 8 * 32 * 4, "FD": 8 * 32, "rEEG_median": 8,
                          "connectivity_corr": 32 * 4}, counts


# ---------------------------------------------------------------------------
# Missing samples
# ---------------------------------------------------------------------------
def test_nan_gaps_inside_at_the_ends_and_across_epochs():
    """NaN runs at the start, across epochs and at the end; a channel without
    any sample. The epochs used are decided on the raw samples, as with the
    original filter, so both filter rules have values in the same places, with
    either missing-data rule. With the original NEURAL's (EPOCH_IGNORE_PRC_NANS
    50, in percent) the epochs with 10 or 14 of their 16 s missing are skipped
    and the empty channel is dropped before filtering, as before. At the
    defaults (the reference package's rule, since 5b; 20 %: an epoch of 1,024
    samples is used with fewer than int(1024 * 20 // 100) = 204 missing)
    amplitude skips the epochs with more (200 missing at the end: used), FD
    has NaN for any missing sample, and the empty channel is kept as a row of
    NaN."""
    x = SHORT.copy()
    x[:300, 0] = np.nan  # 300 samples: epoch 0 (and 44 in epoch 1)
    x[30 * 64:46 * 64, 1] = np.nan  # 16 s: epochs 4 to 11 hold a part, 6 to 9 more than half
    x[-200:, 2] = np.nan  # the last epoch (31)
    x[:, 7] = np.nan
    nan_rows = {  # (rule, feature): {channel: the epochs with NaN (band 0)}
        ("original", "amplitude_env_mean"): {1: [6, 7, 8, 9]},
        ("original", "FD"): {1: [6, 7, 8, 9]},
        ("reference", "amplitude_env_mean"): {0: [0], 1: list(range(5, 11)), 7: list(range(32))},
        ("reference", "FD"): {0: [0, 1], 1: list(range(4, 12)), 2: [31], 7: list(range(32))},
    }
    for missing, threshold in (("original", 50), ("reference", 20)):
        params = settings(MISSING_DATA_RULE=missing, EPOCH_IGNORE_PRC_NANS=threshold)
        original = settings("original", MISSING_DATA_RULE=missing, EPOCH_IGNORE_PRC_NANS=threshold)
        if missing == "reference":
            assert params == settings()  # the defaults
        for feature in ["amplitude_env_mean", "FD", "rEEG_CV", "connectivity_corr"]:
            new = per_epoch(run([feature], params, x=x), feature)
            old = per_epoch(run([feature], original, x=x), feature)
            assert np.array_equal(np.isnan(new), np.isnan(old)), (missing, feature)
            if feature in ("amplitude_env_mean", "FD"):
                assert new.shape[0] == (7 if missing == "original" else 8)  # the empty channel dropped or kept
                rows = {c: np.flatnonzero(np.isnan(new[c, :, 0])).tolist() for c in range(new.shape[0])}
                assert {c: r for c, r in rows.items() if r} == nan_rows[missing, feature], (missing, feature)
        new = per_epoch(run(["amplitude_env_mean"], params, x=x), "amplitude_env_mean")[:7]
        expected = by_hand("amplitude_env_mean", x[:, :7], 64, params)
        used = ~np.isnan(new)
        np.testing.assert_allclose(new[used], expected[used], rtol=1e-12, atol=0)


def test_connectivity_corr_with_missing_samples_in_one_channel_of_a_pair():
    """The NaN places of each filtered channel (1-D indices, also when there
    are none). With the original missing-data rule the samples missing in
    either channel of a pair are left out; at the defaults (the reference
    package's rule, since 5b) the pair is left out of the epoch, so the value
    is that of the other channels alone."""
    x = SHORT[:1024].T.copy()
    x[0, 100:150] = np.nan
    labels = np.array(inputs.CHANNELS)
    params = P.group_settings(settings(MISSING_DATA_RULE="original", EPOCH_IGNORE_PRC_NANS=50), "connectivity")
    new = connectivity_features.main_connectivity(x, 64, "connectivity_corr", labels, params)
    expected = by_hand("connectivity_corr", x.T, 64, dict(settings(), EPOCH_LENGTH=16))[0]
    np.testing.assert_allclose(new, expected, rtol=1e-12)

    params = P.group_settings(settings(), "connectivity")
    pair = [p for p in connectivity_features.channel_hemisphere_pairs(labels).T.tolist() if 0 in p][0]
    others = [c for c in range(len(labels)) if c not in pair]
    np.testing.assert_array_equal(connectivity_features.main_connectivity(x, 64, "connectivity_corr", labels, params),
                                  connectivity_features.main_connectivity(x[others], 64, "connectivity_corr",
                                                                          labels[others], params))


# ---------------------------------------------------------------------------
# Direct calls
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("feature", FILTERED)
def test_a_direct_call_filters_its_array_as_the_whole_recording(feature):
    group = feature.split("_")[0]
    params = P.group_settings(settings(), group)
    bands = utils.filter_bands(params["freq_bands"])
    labels = np.array(inputs.CHANNELS)
    if group == "connectivity":
        x = SHORT[:2048].T.copy()
        given = [[utils.bandpass_recording(x[c], 64, *band) for c in range(8)] for band in bands]
        call = lambda filtered: connectivity_features.main_connectivity(x, 64, feature, labels, params, filtered)
    else:
        x = SHORT[:2048, 0].copy()
        given = [utils.bandpass_recording(x, 64, *band) for band in bands]
        call = lambda filtered: MAIN[group](x, 64, feature, params, filtered)
    before = x.copy()
    with quiet():
        direct, with_filtered = call(None), call(given)
        without_rule = (connectivity_features.main_connectivity(x, 64, feature, labels, dict(params, FILTER_RULE="original"))
                        if group == "connectivity" else MAIN[group](x, 64, feature, dict(params, FILTER_RULE="original")))
        missing_key = (connectivity_features.main_connectivity(x, 64, feature, labels,
                                                               {k: v for k, v in params.items() if k != "FILTER_RULE"})
                       if group == "connectivity" else
                       MAIN[group](x, 64, feature, {k: v for k, v in params.items() if k != "FILTER_RULE"}))
    np.testing.assert_array_equal(direct, with_filtered)
    np.testing.assert_array_equal(x, before)
    np.testing.assert_array_equal(missing_key, direct)  # no key: the reference rule (since 4c)
    assert not np.allclose(direct, without_rule, rtol=1e-6, atol=0)


def test_the_original_rule_ignores_filtered_samples():
    x = SHORT[:2048, 0].copy()
    params = P.group_settings(settings("original"), "amplitude")
    junk = [np.zeros(2048)] * 4
    np.testing.assert_array_equal(amplitude_features.main_amplitude(x, 64, "amplitude_env_mean", params, junk),
                                  amplitude_features.main_amplitude(x, 64, "amplitude_env_mean", params))


def test_empty_bands_mean_no_filter_under_both_rules(filter_calls, original_filter_calls):
    x = SHORT[:2048, 0].copy()
    for rule in P.FILTER_RULES:
        params = dict(P.group_settings(settings(rule), "amplitude"), freq_bands=[])
        np.testing.assert_array_equal(amplitude_features.main_amplitude(x, 64, "amplitude_skew", params),
                                      [amplitude_features.amplitude_skew(x)])
        assert fd_features.main_fd(x, 64, "FD", dict(P.group_settings(settings(rule), "FD"), freq_bands=[])) \
            == fd_features.fd_higuchi(x, 6)
    assert filter_calls == [] and original_filter_calls == []


def test_numpy_numbers_for_the_bands_and_the_rate():
    plain = run(["amplitude_env_mean"], settings())
    numpy_params = settings(amplitude__freq_bands=np.array([[0.5, 4], [4, 7], [7, 13], [13, 30]], dtype=np.float32))
    with quiet():
        numpy_out = G.generate_all_features(data_of(SHORT, np.int16(64)), feat_set=["amplitude_env_mean"],
                                            params=numpy_params)
    np.testing.assert_array_equal(per_epoch(numpy_out, "amplitude_env_mean"), per_epoch(plain, "amplitude_env_mean"))


def test_params_are_not_changed():
    params = settings()
    before = copy.deepcopy(params)
    run(FILTERED, params)
    assert params == before


# ---------------------------------------------------------------------------
# Limits: checked before any feature is computed, with the reference rule only
# ---------------------------------------------------------------------------
LIMITS = [
    ("low edge 0", dict(amplitude__freq_bands=[[0, 4], [4, 7]]), "amplitude_skew",
     r"^params\['amplitude'\]\['freq_bands'\]\[0\] \[0, 4\] Hz: the lower edge must be above 0 Hz"),
    ("high edge at Nyquist", dict(FD__freq_bands=[0.5, 32]), "FD",
     r"^params\['FD'\]\['freq_bands'\]\[0\] \[0.5, 32\] Hz: the upper edge must be below the Nyquist"),
    ("upper below lower", dict(rEEG__freq_bands=[20, 1]), "rEEG_CV",
     r"^params\['rEEG'\]\['freq_bands'\]\[0\] \[20, 1\] Hz: the upper edge must be above the lower edge"),
    ("connectivity_corr low edge 0", dict(connectivity__freq_bands=[[0.5, 4], [0, 7]]), "connectivity_corr",
     r"^params\['connectivity'\]\['freq_bands'\]\[1\] \[0, 7\] Hz: the lower edge must be above 0 Hz"),
]


@pytest.fixture
def no_work(monkeypatch):
    calls = []
    for module, name in ((utils, "bandpass_recording"), (amplitude_features, "main_amplitude"),
                         (fd_features, "main_fd"), (rEEG, "main_rEEG"), (connectivity_features, "main_connectivity"),
                         (spectral_features, "main_spectral")):
        monkeypatch.setattr(module, name, lambda *args, **kwargs: calls.append(args))
    return calls


@pytest.mark.parametrize("changes, feature, message", [l[1:] for l in LIMITS], ids=[l[0] for l in LIMITS])
def test_unusable_bands_raise_before_any_feature(changes, feature, message, no_work):
    with pytest.raises(ValueError, match=message):
        run(["spectral_power", feature], settings(**changes))
    assert no_work == []


@pytest.mark.parametrize("changes, feature", [LIMITS[i][1:3] for i in (0, 3)], ids=[LIMITS[i][0] for i in (0, 3)])
def test_the_original_rule_keeps_accepting_them(changes, feature):
    """A low edge of 0 is a low-pass filter in the original filter."""
    assert np.isfinite(summary(run([feature], settings("original", **changes)), feature)).all()


def test_too_short_for_the_filter(no_work):
    """More samples than the filter pads (129): at 8 Hz a 16 s epoch has 128."""
    x = SHORT[:128]
    with pytest.raises(ValueError, match=r"^params\['amplitude'\]\['freq_bands'\]\[0\] \[0.5, 3\] Hz: the band-pass "
                                         r"filter needs more than 129 samples \(params\['FILTER_RULE'\] = "
                                         r"'reference'\); the recording has 128$"):
        run(["amplitude_skew"], settings(amplitude__freq_bands=[[0.5, 3]]), x=x, rate=8)
    assert no_work == []


def test_long_enough_for_the_filter():
    x = SHORT[:130]
    params = settings(EPOCH_LENGTH=16, amplitude__freq_bands=[[0.5, 3]])
    out = run(["amplitude_skew"], params, x=x, rate=8.125)  # 130 samples, one 16 s epoch
    assert np.isfinite(summary(out, "amplitude_skew")).all()


def test_infinite_samples_raise_naming_the_channel(no_work):
    x = SHORT.copy()
    x[1000, 4] = np.inf
    for feature in ["amplitude_skew", "FD", "rEEG_CV", "connectivity_corr"]:
        with pytest.raises(ValueError, match=r"^Channel 'C3_T3': infinity is not a valid EEG sample; use NaN"):
            run(["spectral_power", feature], settings(), x=x)
    assert no_work == []


def test_infinite_samples_only_for_features_that_filter():
    """Features that do not filter are computed as before; with the original
    filter rule, the original filter fails as before (IndexError: an infinity
    turns its epoch into NaN, which it cannot fill)."""
    x = SHORT.copy()
    x[1000, 4] = -np.inf
    out = run(["spectral_power"], settings(), x=x)
    assert out[4].equals(run(["spectral_power"], settings("original"), x=x)[4])
    with pytest.raises(IndexError):
        run(["amplitude_skew"], settings("original"), x=x)


def call_directly(entry_point, x, bands):
    """One feature function called directly with the reference rule and no
    filtered samples: x is (samples, channels); bands its group's 'freq_bands'."""
    labels = np.array(inputs.CHANNELS)
    if entry_point in ("main_connectivity", "connectivity_corr"):
        params = dict(P.group_settings(settings(), "connectivity"), freq_bands=bands)
        if entry_point == "main_connectivity":
            return connectivity_features.main_connectivity(x.T.copy(), 64, "connectivity_corr", labels, params)
        ileft, iright = connectivity_features.channel_hemispheres(labels)
        ipairs = connectivity_features.channel_hemisphere_pairs(labels)
        freq_bands = np.array(bands)
        return connectivity_features.connectivity_corr(x.T.copy(), 64, params, len(labels), ileft, iright, ipairs,
                                                       len(freq_bands), freq_bands, "connectivity_corr")
    group, feature = {"main_amplitude": ("amplitude", "amplitude_skew"), "main_fd": ("FD", "FD"),
                      "main_rEEG": ("rEEG", "rEEG_median")}[entry_point]
    params = dict(P.group_settings(settings(), group), freq_bands=bands)
    return MAIN[group](x[:, 6].copy(), 64, feature, params)


# entry point: (its band list's name in the messages, the infinite channel's name, a band layout)
DIRECT = {
    "main_amplitude": ("amplitude freq_bands", "'x'", lambda low, high: [[low, high]]),
    "main_fd": ("FD freq_bands", "'x'", lambda low, high: [low, high]),
    "main_rEEG": ("rEEG freq_bands", "'x'", lambda low, high: [low, high]),
    "main_connectivity": ("connectivity freq_bands", "'F3_C3'", lambda low, high: [[low, high]]),
    "connectivity_corr": ("connectivity freq_bands", "6", lambda low, high: [[low, high]]),  # no labels: its row
}


@pytest.mark.parametrize("fault", ["infinite sample", "low edge 0", "high edge at Nyquist", "too short"])
@pytest.mark.parametrize("entry_point", list(DIRECT))
def test_direct_calls_check_the_limits(entry_point, fault, filter_calls):
    """The same named ValueErrors as generate_all_features, before anything
    is filtered (before, connectivity_corr called directly failed in hilbert
    with 'N must be positive' on an infinite sample, and SciPy's own errors
    reported unusable bands and lengths)."""
    name, channel, layout = DIRECT[entry_point]
    x = SHORT[:2048].copy()
    bands = layout(4, 7)
    if fault == "infinite sample":
        x[10, 6] = np.nan
        x[11, 6] = np.inf
        message = r"^Channel %s: infinity is not a valid EEG sample; use NaN" % channel
    elif fault == "low edge 0":
        bands = layout(0, 7)
        message = r"^%s\[0\] \[0, 7\] Hz: the lower edge must be above 0 Hz" % name
    elif fault == "high edge at Nyquist":
        bands = layout(4, 32)
        message = r"^%s\[0\] \[4, 32\] Hz: the upper edge must be below the Nyquist frequency" % name
    else:
        x = x[:129]
        message = (r"^%s\[0\] \[4, 7\] Hz: the band-pass filter needs more than 129 samples "
                   r"\(params\['FILTER_RULE'\] = 'reference'\); the recording has 129$" % name)
    with pytest.raises(ValueError, match=message), quiet():
        call_directly(entry_point, x, bands)
    assert filter_calls == []
    if fault == "too short":  # one more sample is enough
        with quiet():
            assert np.isfinite(call_directly(entry_point, SHORT[:130].copy(), bands)).all()


# ---------------------------------------------------------------------------
# FILTER_REPLACE_ARTEFACTS, and preprocessing
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("feature", ["amplitude_env_mean", "FD", "rEEG_median", "connectivity_corr"])
def test_filter_replace_artefacts_only_with_the_original_rule(feature):
    """FILTER_REPLACE_ARTEFACTS (how the original per-epoch filter fills the
    missing samples) acts only with the original filter rule; and with the
    reference missing-data rule (the default since 5b) for amplitude and rEEG
    only: FD and connectivity_corr then never filter an epoch or a pair with a
    missing sample."""
    x = SHORT.copy()
    x[20 * 64:22 * 64, :] = np.nan
    group = feature.split("_")[0]
    for missing in P.MISSING_DATA_RULES:
        for rule in P.FILTER_RULES:
            values = [per_epoch(run([feature], settings(rule, MISSING_DATA_RULE=missing,
                                                        **{group + "__FILTER_REPLACE_ARTEFACTS": mode}), x=x), feature)
                      for mode in ("nans", "zeros")]
            acts = rule == "original" and (missing == "original" or group in ("amplitude", "rEEG"))
            assert np.array_equal(values[0], values[1], equal_nan=True) != acts, (missing, rule)


def test_preprocessing_does_not_depend_on_the_rule(monkeypatch, tmp_path):
    """Its filters are not feature filters (as in the reference package):
    main_preprocessing and remove_artefacts give the same with either rule
    as the default."""
    import synthetic_edf

    path = tmp_path / "artefacts.edf"
    path.write_bytes(synthetic_edf.make_edf("artefacts"))
    results = []
    for rule in P.FILTER_RULES:
        edited = settings(rule)
        monkeypatch.setattr(P, "NEURAL_parameters", lambda: copy.deepcopy(edited))
        with quiet():
            data, removed = neural_outputs.preprocess(path)
        results.append((data["eeg_data"], removed))
        ref, bip = edge_cases.nan_inputs()
        cleaned, removed_nan = edge_cases.remove_artefacts(ref, bip)
        results[-1] += (cleaned,)
    assert results[0][0].equals(results[1][0]) and results[0][2].equals(results[1][2])
    assert neural_outputs.artefact_report(results[0][1]) == neural_outputs.artefact_report(results[1][1])


# ---------------------------------------------------------------------------
# Against the reference package
# ---------------------------------------------------------------------------
@pytest.fixture(scope="module")
def recorded_rates():
    """generate_all_features with the reference filter, one call per feature,
    on the recorded inputs at 63.93, 127.99 and 100 Hz."""
    computed = {}

    def get(name, feature):
        if (name, feature) not in computed:
            x, rate = recorder.make_input(name)
            computed[name, feature] = run([feature], settings(), x=x, rate=rate)
        return computed[name, feature]

    return get


# The ordinary 16 s epochs, every 4 s, of each recorded input (200 s), as the
# reference package counted them (its epoch_count): one row each in every
# per-epoch table.
ORDINARY_EPOCHS_AT = {"63.93 Hz": 46, "127.99 Hz": 46, "100 Hz": 47}
# The row of each rEEG window (128 s, every 64 s; two per input): that of the
# last ordinary epoch starting at or before it (windows at 0 s and 63.57, 63.75
# and 64 s; ordinary epochs every 4.0044, 4.0003 and 4 s).
REEG_ROWS_AT = {"63.93 Hz": [0, 15], "127.99 Hz": [0, 15], "100 Hz": [0, 16]}


@pytest.mark.parametrize("feature", FILTERED)
@pytest.mark.parametrize("name", list(recorder.INPUTS))
def test_matches_the_reference_package_at_other_rates(name, feature, recorded_rates):
    """Every returned table first (defaults.check_tables: exactly the
    reference's bands as columns, one summary row, one row per ordinary epoch,
    the cube's dimensions, the summaries agreeing with their tables); then the
    summary, per channel and the recorded epochs (every rEEG window, in the
    rows of the ordinary epochs starting with them: at 63.93 Hz a window of
    8128 samples, not 8183)."""
    entry = RECORDED["features"][name]["values"][feature]
    out = recorded_rates(name, feature)
    rate = recorder.INPUTS[name][0]
    columns = defaults.column_names(feature, entry)
    assert RECORDED["features"][name]["values"]["FD"]["epochs"]["epoch_count"] == ORDINARY_EPOCHS_AT[name]
    defaults.check_tables(out, feature, columns, recorder.make_input(name)[0].shape[1], ORDINARY_EPOCHS_AT[name])
    bands = list(entry["bands"])
    within(summary(out, feature), [entry["summary"][b] for b in bands], "%s %s summary" % (name, feature), feature)
    epochs = entry["epochs"]
    values = per_epoch(out, feature)
    if feature.startswith("connectivity"):
        assert values.shape[0] == epochs["epoch_count"]
        rows = defaults.epoch_rows(epochs["start_seconds"], rate)
        within(values[rows].T, [epochs["values"][b] for b in bands], "%s %s epochs" % (name, feature), feature)
        return
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        per_channel = np.nanmedian(values, axis=1)
    within(per_channel.T, [entry["per_channel"][b] for b in bands], "%s %s per channel" % (name, feature), feature)
    if feature.startswith("rEEG"):
        windows = G.reeg_windows(len(recorder.make_input(name)[0]), rate, P.NEURAL_parameters())
        np.testing.assert_allclose([start / rate for start, stop in windows], epochs["start_seconds"], rtol=0,
                                   atol=1e-9)
        # the rows, not from generate_all_features (reeg_window_rows): written out, and derived from the
        # reference package's own times (the ordinary epochs' hop: its second ordinary epoch's start)
        rows = REEG_ROWS_AT[name]
        hop_seconds = RECORDED["features"][name]["values"]["FD"]["epochs"]["start_seconds"][1]
        assert [int(np.floor(start / hop_seconds + 1e-9)) for start in epochs["start_seconds"]] == rows
        assert np.isnan(np.delete(values, rows, axis=1)).all()
    else:
        assert values.shape[1] == epochs["epoch_count"]
        rows = defaults.epoch_rows(epochs["start_seconds"], rate)
    within(np.moveaxis(values[:, rows], 2, 0), [epochs["values"][b] for b in bands],
           "%s %s epochs" % (name, feature), feature)
