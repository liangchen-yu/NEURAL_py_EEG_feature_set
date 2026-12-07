"""generate_all_features(..., params): settings passed explicitly.

- params=None uses NEURAL_parameters(), exactly as before; passing
  NEURAL_parameters() itself gives the same outputs.
- Every setting that generate_all_features or a feature group reads comes
  from params: changing one changes the feature as the feature function,
  called directly with the same settings, says it should; an untouched
  NEURAL_parameters() still gives the defaults.
- params is not changed by a call, and calls with different params do not
  affect each other (each feature call gets its own copy of its group).
- params without the structure of NEURAL_parameters() (a key missing, an
  unknown key, a value of the wrong kind) raises ValueError naming the
  setting, before any feature is computed.
- neural_outputs.original_settings() (the original NEURAL's settings, which
  the regression tests pass) has that structure and differs from the defaults
  only as listed (CHANGED_DEFAULTS).

Input: the deterministic synthetic EEG of synthetic_edf.py (tests/
edge_cases.py), 4 bipolar channels (2 left/right pairs), 128 s at 64 Hz.
"""
import contextlib
import copy
import inspect
import io
import traceback
import warnings

import numpy as np
import pytest

import edge_cases
import neural_outputs
from NEURAL_py_EEG import (IBI_features, NEURAL_parameters, amplitude_features, connectivity_features,
                           fd_features, generate_all_features, rEEG, spectral_features, utils)

FS = 64
CHANNELS = ["F3_C3", "F4_C4", "C3_O1", "C4_O2"]
MAIN = {"spectral": spectral_features.main_spectral, "amplitude": amplitude_features.main_amplitude,
        "rEEG": rEEG.main_rEEG, "FD": fd_features.main_fd}
PRISTINE_DEFAULTS = NEURAL_parameters.NEURAL_parameters()


def make_data(with_nan=False, seconds=128):
    bip = edge_cases.bipolar(edge_cases.referential(seconds=seconds))[CHANNELS].iloc[::4].reset_index(drop=True)
    if with_nan:
        bip.iloc[40 * FS:40 * FS + 100, 0] = np.nan
        # 1.6 s in channel F3_C3: in the four 16 s epochs that start at 28, 32, 36 and 40 s
    return {"eeg_data": bip, "Fs": FS, "ch_labels": list(CHANNELS)}


DATA = make_data()
DATA_NAN = make_data(with_nan=True)


def run(feat_set, params=None, data=DATA):
    """generate_all_features; params=None makes the call without it."""
    settings = {} if params is None else {"params": params}
    with warnings.catch_warnings(), contextlib.redirect_stdout(io.StringIO()):
        warnings.simplefilter("ignore")
        return generate_all_features.generate_all_features(copy.deepcopy(data), feat_set=feat_set, **settings)


def assert_same_outputs(a, b):
    """All five outputs of generate_all_features exactly equal (NaN = NaN)."""
    per_a, names_a, st_a, ch_a, all_a = a
    per_b, names_b, st_b, ch_b, all_b = b
    assert np.array_equal(np.asarray(per_a), np.asarray(per_b), equal_nan=True)
    assert names_a == names_b
    assert list(st_a) == list(st_b)
    for key in st_a:
        assert np.array_equal(np.asarray(st_a[key]), np.asarray(st_b[key]), equal_nan=True), key
    for x, y in ((ch_a, ch_b), (all_a, all_b)):
        assert list(x.columns) == list(y.columns) and x.shape == y.shape
        assert np.array_equal(x.to_numpy(dtype=float), y.to_numpy(dtype=float), equal_nan=True)


def requested_bands(feature, params):
    """The (low, high) edges of the bands a feature that filters is asked for,
    read here from params, not through NEURAL's own band selection
    (generate_all_features.feature_filter_bands), so that a feature filtered
    in other bands than requested fails the comparison: each row of its
    group's 'freq_bands'; FD's and rEEG's flat [low, high] is one band; none
    for the features that do not filter."""
    group = feature.split("_")[0]
    if group not in ("amplitude", "FD", "rEEG") and feature != "connectivity_corr":
        return []
    rows = params[group]["freq_bands"]
    if len(rows) and np.ndim(rows) == 1:
        rows = [rows]
    return [(float(row[0]), float(row[1])) for row in rows]


def direct(feature, params, data=DATA):
    """The per-epoch values of one feature computed directly with its group's
    main_* function and the epochs of params, as generate_all_features does:
    [channel][epoch][band], or [epoch][band] for connectivity. With the
    reference filter (FILTER_RULE, the default since step 4), the function also
    gets each requested band's samples of the epoch (requested_bands), cut from
    the channel's whole recording filtered by utils.bandpass_recording."""
    group = feature.split("_")[0]
    eeg = data["eeg_data"]
    epochs = [generate_all_features.overlap_epochs(eeg[c], FS, params["EPOCH_LENGTH"], params["EPOCH_OVERLAP"],
                                                   hop_rule=params["HOP_RULE"])
              for c in CHANNELS]
    bands = requested_bands(feature, params) if params["FILTER_RULE"] == "reference" else []
    whole = [[utils.bandpass_recording(eeg[c].to_numpy(dtype=float), FS, *band) for band in bands] for c in CHANNELS]
    filtered = [[generate_all_features.overlap_epochs(y, FS, params["EPOCH_LENGTH"], params["EPOCH_OVERLAP"],
                                                      hop_rule=params["HOP_RULE"]) for y in channel]
                for channel in whole]  # [channel][band][epoch][sample]

    def extra(c, e=None, window=None):
        """The filtered samples for main_*: none with the original filter."""
        if not bands:
            return {}
        if c is None:  # connectivity: [band][channel] of epoch e
            return {"filtered": [[filtered[k][b][e] for k in range(len(CHANNELS))] for b in range(len(bands))]}
        if window is not None:  # an rEEG window (start, stop)
            return {"filtered": [whole[c][b][window[0]:window[1]] for b in range(len(bands))]}
        return {"filtered": [filtered[c][b][e] for b in range(len(bands))]}
    n_bands = generate_all_features.size_feature(feature, params)

    def used(x):
        """Whether generate_all_features computes the feature for x (an epoch,
        an rEEG window or, for connectivity, an epoch of every channel), by
        params' missing-data rule, written out: with 'reference' (as
        neural_eeg_features 0.6.1, extraction._usable) fewer missing samples
        than the whole-number limit int(n * threshold // 100), always with none
        missing and never with all, and no threshold for rEEG and connectivity
        (the feature leaves out the missing values or pairs itself); with
        'original' less than the threshold in percent, for every group."""
        missing = np.count_nonzero(np.isnan(x))
        if params["MISSING_DATA_RULE"] == "reference":
            if group in ("rEEG", "connectivity"):
                return True
            limit = int(x.size * params["EPOCH_IGNORE_PRC_NANS"] // 100)
            return missing < x.size and (missing == 0 or missing < limit)
        return 100 * missing / x.size < params["EPOCH_IGNORE_PRC_NANS"]

    with warnings.catch_warnings(), contextlib.redirect_stdout(io.StringIO()):
        warnings.simplefilter("ignore")
        if group == "connectivity":
            result = np.full((len(epochs[0]), n_bands), np.nan)
            for e in range(len(epochs[0])):
                x = np.array([epochs[c][e] for c in range(len(CHANNELS))])
                if used(x):
                    result[e] = connectivity_features.main_connectivity(
                        x, FS, feature, np.array(CHANNELS), NEURAL_parameters.group_settings(params, "connectivity"),
                        **extra(None, e))
            return result
        result = np.full((len(CHANNELS), len(epochs[0]), n_bands), np.nan)
        windows = generate_all_features.reeg_windows(len(eeg), FS, params) if group == "rEEG" else None
        if windows is not None:  # rEEG's own windows, each in the row of the ordinary epoch it starts with
            rows = generate_all_features.reeg_window_rows(windows, len(eeg), FS, params)
            for c, channel in enumerate(CHANNELS):
                for (start, stop), row in zip(windows, rows):
                    x = eeg[channel].to_numpy(dtype=float)[start:stop]
                    if used(x):
                        result[c, row] = MAIN[group](x, FS, feature, NEURAL_parameters.group_settings(params, group),
                                                     **extra(c, window=(start, stop)))
            return result
        for c in range(len(CHANNELS)):
            for e, x in enumerate(epochs[c]):
                if used(x):
                    result[c, e] = MAIN[group](x, FS, feature, NEURAL_parameters.group_settings(params, group),
                                               **extra(c, e))
        return result


def per_epoch_values(feature, out):
    """generate_all_features' per-epoch values in the layout of direct()."""
    per_epochs, names, feat_st, median_ch, median_all = out
    if feature.startswith("connectivity"):
        return median_ch[[n for n in names if n.startswith(feature + "__")]].to_numpy(dtype=float)
    return np.asarray(per_epochs, dtype=float)


# ---------------------------------------------------------------------------
# params=None and the defaults
# ---------------------------------------------------------------------------
def test_params_none_equals_explicit_defaults():
    features = neural_outputs.non_ibi_features()
    assert_same_outputs(run(features), run(features, NEURAL_parameters.NEURAL_parameters()))


# The defaults changed to those of neural_eeg_features 0.6.1 so far:
# (group or None, key): (original value, current default)
CHANGED_DEFAULTS = {
    ("rEEG", "freq_bands"): ([[0.5, 4], [4, 7], [7, 13], [13, 30]], [1, 20]),
    ("rEEG", "EPOCH_LENGTH"): (None, 128),
    ("rEEG", "EPOCH_OVERLAP"): (None, 50),
    (None, "EPOCH_LENGTH"): (64, 16),
    (None, "EPOCH_OVERLAP"): (50, 75),
    ("spectral", "L_window"): (2, 4),
    ("spectral", "window_type"): ("hamm", "blackmanharris"),
    ("spectral", "overlap"): (50, 75),
    ("spectral", "n_fft"): (None, 4096),
    ("connectivity", "method"): ("bartlett-PSD", "PSD"),
    ("connectivity", "L_window"): (8, 4),
    ("connectivity", "window_type"): ("hamm", "blackmanharris"),
    ("connectivity", "n_fft"): (None, 4096),
    (None, "HOP_RULE"): ("original", "reference"),
    (None, "FILTER_RULE"): ("original", "reference"),
    (None, "MISSING_DATA_RULE"): ("original", "reference"),
    (None, "EPOCH_IGNORE_PRC_NANS"): (50, 20),
}


def test_original_settings_differ_from_the_defaults_only_as_listed():
    """The settings written out in neural_outputs.original_settings() (those
    of the original NEURAL, commit 78c9425) have the structure of this
    repository's defaults and equal them except for the defaults changed to
    those of neural_eeg_features 0.6.1 (CHANGED_DEFAULTS; each change of
    step 3 adds its own)."""
    original = neural_outputs.original_settings()
    NEURAL_parameters.check_parameters(original)
    default = NEURAL_parameters.NEURAL_parameters()
    for (group, key), (old, new) in CHANGED_DEFAULTS.items():
        where_original = original if group is None else original[group]
        where_default = default if group is None else default[group]
        assert (where_original[key], where_default[key]) == (old, new), (group, key)
        where_original[key] = where_default[key]
    assert original == default


# ---------------------------------------------------------------------------
# Every setting reaches its features
# ---------------------------------------------------------------------------
def change(**settings):
    """params = NEURAL_parameters() with settings changed: a key "group.name"
    is params[group][name], a key "name" is params[name]."""
    params = NEURAL_parameters.NEURAL_parameters()
    for key, value in settings.items():
        if "." in key:
            group, name = key.split(".")
            params[group][name] = value
        else:
            params[key] = value
    return params


def original_rule(**settings):
    """change(**settings) with the original NEURAL's missing-data rule and its
    threshold (MISSING_DATA_RULE 'original', EPOCH_IGNORE_PRC_NANS 50): the
    defaults before step 5b, for the pins of that rule's behaviour."""
    return change(MISSING_DATA_RULE="original", EPOCH_IGNORE_PRC_NANS=50, **settings)


def written_out_label(edge):
    """A band edge in a column name, written out here (not
    generate_all_features.band_edge_label, whose labels test_band_edge_label
    checks against literals): 0.5 as '05', a whole number as an integer, any
    other value with 'p' for the decimal point."""
    edge = float(edge)
    if edge == 0.5:
        return "05"
    return str(int(edge)) if edge == int(edge) else repr(edge).replace(".", "p")


def written_out_names(feature, params):
    """A feature's column names from its bands in params: spectral_edge_frequency
    the spectral total band; a flat [low, high, ...] is one band; else one per
    row."""
    group = feature.split("_")[0]
    bands = (params["spectral"]["total_freq_bands"] if feature == "spectral_edge_frequency"
             else params[group]["freq_bands"])
    rows = [bands[:2]] if np.ndim(bands) == 1 else bands
    return ["%s__%s_%s" % (feature, written_out_label(low), written_out_label(high)) for low, high in
            (row[:2] for row in rows)]


def test_written_out_names():
    assert written_out_names("spectral_power", NEURAL_parameters.NEURAL_parameters()) == [
        "spectral_power__05_4", "spectral_power__4_7", "spectral_power__7_13", "spectral_power__13_30"]
    assert written_out_names("spectral_edge_frequency", NEURAL_parameters.NEURAL_parameters()) == [
        "spectral_edge_frequency__05_30"]
    assert written_out_names("FD", change(**{"FD.freq_bands": [1, 20]})) == ["FD__1_20"]
    assert written_out_names("rEEG_CV", change(**{"rEEG.freq_bands": [[0.25, 4.1]]})) == ["rEEG_CV__0p25_4p1"]


TWO_BANDS = [[0.5, 4], [4, 30]]
# (feature, settings, data): each setting changes the feature's values
SETTINGS_CASES = [
    ("spectral_flatness", {"spectral.L_window": 2}, DATA),
    ("spectral_flatness", {"spectral.n_fft": None}, DATA),
    ("spectral_entropy", {"spectral.n_fft": 512}, DATA),
    ("spectral_diff", {"spectral.n_fft": 8192}, DATA),
    ("spectral_edge_frequency", {"spectral.n_fft": 1000}, DATA),
    ("connectivity_coh_mean", {"HOP_RULE": "original"}, DATA),  # the nominal window count
    ("connectivity_BSI", {"HOP_RULE": "original", "connectivity.overlap": 45}, DATA),
    ("spectral_diff", {"HOP_RULE": "original", "spectral.overlap": 44}, DATA),
    # the original NEURAL's windows
    ("spectral_entropy", {"spectral.L_window": 2, "spectral.window_type": "hamm", "spectral.overlap": 50,
                          "spectral.n_fft": None}, DATA),
    ("spectral_entropy", {"spectral.method": "robust-PSD"}, DATA),
    ("spectral_diff", {"spectral.overlap": 50}, DATA),
    ("spectral_diff", {"spectral.window_type": "hann"}, DATA),
    ("spectral_relative_power", {"spectral.total_freq_bands": [1, 25]}, DATA),
    ("spectral_edge_frequency", {"spectral.SEF": 0.8}, DATA),
    ("spectral_edge_frequency", {"spectral.total_freq_bands": [1, 25]}, DATA),
    ("spectral_power", {"spectral.freq_bands": TWO_BANDS}, DATA),
    ("amplitude_env_mean", {"amplitude.freq_bands": TWO_BANDS}, DATA),
    ("amplitude_skew", {"amplitude.FILTER_REPLACE_ARTEFACTS": "zeros", "FILTER_RULE": "original"}, DATA_NAN),
    ("rEEG_median", {"rEEG.L_window": 4}, DATA),
    ("rEEG_CV", {"rEEG.overlap": 50}, DATA),
    ("rEEG_upper_margin", {"rEEG.window_type": "hann"}, DATA),
    ("rEEG_lower_margin", {"rEEG.freq_bands": TWO_BANDS}, DATA),
    ("rEEG_asymmetry", {"rEEG.FILTER_REPLACE_ARTEFACTS": "zeros", "FILTER_RULE": "original"}, DATA_NAN),
    ("rEEG_median", {"rEEG.EPOCH_LENGTH": 64}, DATA),  # 3 windows (0, 32, 64 s) instead of 1
    ("rEEG_CV", {"rEEG.EPOCH_LENGTH": 64, "rEEG.EPOCH_OVERLAP": 0}, DATA),  # 2 windows (0, 64 s)
    ("rEEG_median", {"rEEG.EPOCH_LENGTH": None, "rEEG.EPOCH_OVERLAP": None}, DATA),  # the ordinary epochs
    ("FD", {"FD.method": "katz"}, DATA),
    ("FD", {"FD.qmax": 10}, DATA),
    ("FD", {"FD.freq_bands": [1, 20]}, DATA),
    # (FD and connectivity_corr with the original missing-data rule too: with the reference rule they
    # never filter an epoch or pair with a missing sample, so the fill cannot act)
    ("FD", {"FD.FILTER_REPLACE_ARTEFACTS": "zeros", "FILTER_RULE": "original", "MISSING_DATA_RULE": "original"},
     DATA_NAN),
    ("connectivity_BSI", {"connectivity.method": "bartlett-PSD"}, DATA),
    ("connectivity_BSI", {"connectivity.method": "robust-PSD"}, DATA),
    ("connectivity_BSI", {"connectivity.L_window": 8}, DATA),
    ("connectivity_BSI", {"connectivity.n_fft": None}, DATA),
    ("connectivity_BSI", {"connectivity.freq_bands": TWO_BANDS}, DATA),
    # the original NEURAL's windows
    ("connectivity_BSI", {"connectivity.method": "bartlett-PSD", "connectivity.L_window": 8,
                          "connectivity.window_type": "hamm", "connectivity.n_fft": None}, DATA),
    ("connectivity_coh_mean", {"connectivity.method": "bartlett-PSD", "connectivity.L_window": 8,
                               "connectivity.window_type": "hamm", "connectivity.n_fft": None}, DATA),
    ("connectivity_coh_mean", {"connectivity.method": "bartlett-PSD"}, DATA),
    ("connectivity_coh_mean", {"connectivity.L_window": 2}, DATA),
    ("connectivity_coh_mean", {"connectivity.n_fft": 512}, DATA),
    ("connectivity_coh_mean", {"connectivity.coherence_zero_alpha": 0.5}, DATA),
    ("connectivity_coh_mean", {"connectivity.freq_bands": TWO_BANDS}, DATA),
    ("connectivity_corr", {"connectivity.freq_bands": TWO_BANDS}, DATA),
    ("connectivity_corr", {"connectivity.FILTER_REPLACE_ARTEFACTS": "zeros", "FILTER_RULE": "original",
                           "MISSING_DATA_RULE": "original"}, DATA_NAN),
    ("spectral_power", {"EPOCH_LENGTH": 32}, DATA),
    ("amplitude_env_SD", {"EPOCH_OVERLAP": 50}, DATA),
    ("FD", {"EPOCH_LENGTH": 64, "EPOCH_OVERLAP": 50}, DATA),  # the original NEURAL's epochs
    ("connectivity_BSI", {"EPOCH_LENGTH": 32, "EPOCH_OVERLAP": 25}, DATA),
    # the original NEURAL's filters (FILTER_REPLACE_ARTEFACTS acts only with them: its cases above)
    ("amplitude_env_SD", {"FILTER_RULE": "original"}, DATA_NAN),
    ("FD", {"FILTER_RULE": "original"}, DATA),
    ("rEEG_median", {"FILTER_RULE": "original"}, DATA),
    ("connectivity_corr", {"FILTER_RULE": "original"}, DATA),
    # the missing-data threshold with the reference package's rule, the default since 5b (the 1.6 s
    # gap of F3_C3 in DATA_NAN, 100 of an epoch's 1,024 samples; 1 % gives a limit of 10, 20 % 204):
    # it gates the spectral, FD and amplitude features only, and spectral and FD are NaN for any gap
    # anyway, so it shows in amplitude; that it does not reach rEEG and connectivity:
    # test_the_threshold_does_not_reach_rEEG_or_connectivity_with_the_reference_rule
    ("amplitude_env_mean", {"EPOCH_IGNORE_PRC_NANS": 1}, DATA_NAN),
    # the original NEURAL's missing-data rule, and its threshold in percent
    ("spectral_entropy", {"MISSING_DATA_RULE": "original"}, DATA_NAN),
    ("spectral_entropy", {"MISSING_DATA_RULE": "original", "EPOCH_IGNORE_PRC_NANS": 0.1}, DATA_NAN),
    ("amplitude_env_SD", {"MISSING_DATA_RULE": "original", "EPOCH_IGNORE_PRC_NANS": 1}, DATA_NAN),
    ("FD", {"MISSING_DATA_RULE": "original"}, DATA_NAN),
    ("rEEG_median", {"MISSING_DATA_RULE": "original", "rEEG.EPOCH_LENGTH": None,
                     "rEEG.EPOCH_OVERLAP": None, "EPOCH_IGNORE_PRC_NANS": 1}, DATA_NAN),
    ("connectivity_corr", {"MISSING_DATA_RULE": "original"}, DATA_NAN),
    ("connectivity_BSI", {"MISSING_DATA_RULE": "original", "EPOCH_IGNORE_PRC_NANS": 1}, DATA_NAN),
]


@pytest.mark.parametrize("feature, settings, data", SETTINGS_CASES,
                         ids=["%s %s" % (f, ",".join("%s=%s" % kv for kv in s.items())) for f, s, d in SETTINGS_CASES])
def test_setting_reaches_the_feature(feature, settings, data):
    params = change(**settings)
    out = run([feature], params, data)
    expected = direct(feature, params, data)
    new = per_epoch_values(feature, out)
    # The values follow the setting, exactly as the feature function computes them with it ...
    np.testing.assert_array_equal(new, expected)
    names = out[1]
    assert names == written_out_names(feature, params)
    # ... and differ from those with the defaults (with the case's filter and missing-data rule where
    # it sets them with another setting: FILTER_REPLACE_ARTEFACTS acts only with the original filter,
    # and the threshold of the original rule is compared with that rule).
    rules = {key: settings[key] for key in ("FILTER_RULE", "MISSING_DATA_RULE") if key in settings}
    default = run([feature], change(**rules) if rules and len(settings) > len(rules) else None, data)
    old = per_epoch_values(feature, default)
    assert names != default[1] or new.shape != old.shape or not np.array_equal(new, old, equal_nan=True)
    # An untouched NEURAL_parameters() still gives the defaults.
    assert NEURAL_parameters.NEURAL_parameters() == PRISTINE_DEFAULTS


def test_the_threshold_does_not_reach_rEEG_or_connectivity_with_the_reference_rule():
    """With the reference package's missing-data rule (the default since 5b)
    EPOCH_IGNORE_PRC_NANS gates the spectral, FD and amplitude features only:
    rEEG (here on the ordinary epochs) and connectivity_BSI give identical
    outputs at 1 % and at 20 % on DATA_NAN, whose 1.6 s gap in F3_C3 (100 of an
    epoch's 1,024 samples) is above the limit at 1 % (10) and below it at 20 %
    (204). The epochs that hold the gap have values."""
    gap = [7, 8, 9, 10]  # the 16 s epochs that start at 28, 32, 36 and 40 s
    for feature, settings in [("rEEG_median", {"rEEG.EPOCH_LENGTH": None, "rEEG.EPOCH_OVERLAP": None}),
                              ("connectivity_BSI", {})]:
        outs = [run([feature], change(MISSING_DATA_RULE="reference", EPOCH_IGNORE_PRC_NANS=threshold, **settings),
                    DATA_NAN) for threshold in (1, 20)]
        assert_same_outputs(outs[0], outs[1])
        values = per_epoch_values(feature, outs[0])  # [channel][epoch][band], or [epoch][band] for BSI
        assert np.isfinite(values[0, gap] if feature == "rEEG_median" else values[gap]).all(), feature


SURROGATES = {"connectivity.coherence_zero_level": "surr", "connectivity.coherence_surr_iter": 3}


def coherence_of_first_epoch(params):
    """main_connectivity called directly on DATA's first 16 s epoch: complete
    samples, so no settings check before the calculation."""
    x = DATA["eeg_data"][CHANNELS].to_numpy()[:16 * FS].T.copy()
    with warnings.catch_warnings(), contextlib.redirect_stdout(io.StringIO()):
        warnings.simplefilter("ignore")
        return connectivity_features.main_connectivity(x, FS, "connectivity_coh_mean", np.array(CHANNELS),
                                                       NEURAL_parameters.group_settings(params, "connectivity"))


def test_surrogate_settings_reach_the_coherence(monkeypatch):
    """coherence_zero_level 'surr' and coherence_surr_iter reach
    connectivity_coh in a direct call: it asks rand_phase for that many
    surrogates. The surrogate threshold then fails (see the next test), so
    generate_all_features rejects 'surr' up front, before any surrogate."""
    calls = []
    real = connectivity_features.rand_phase
    monkeypatch.setattr(connectivity_features, "rand_phase",
                        lambda x, N_iter=1: calls.append(N_iter) or real(x, N_iter))
    params = change(**SURROGATES)
    with pytest.raises(ValueError, match=r"\['coherence_zero_level'\] must be 'analytic' or ''"):
        run(["connectivity_coh_mean"], params)
    assert calls == []
    with pytest.raises(ValueError, match="connectivity_coh_mean"):
        coherence_of_first_epoch(params)
    assert calls == [3, 3]  # the two channels of the first pair, then the failure


def test_the_surrogate_threshold_fails_in_the_calculation():
    """coherence_zero_level 'surr' fails in connectivity_coh, as in the
    original: a threshold of shape (1, N) used as an index. A direct call
    reports it as a ValueError, the IndexError being the cause."""
    with pytest.raises(ValueError, match="connectivity_coh_mean") as raised:
        coherence_of_first_epoch(change(**SURROGATES))
    assert isinstance(raised.value.__context__, IndexError)


@pytest.mark.parametrize("rule", ["reference", "original"])
def test_no_coherence_threshold_is_the_analytic_one_at_alpha_1(rule):
    """coherence_zero_level '' (no threshold, as neural_eeg_features 0.6.1's
    'none'; before step d it failed wherever a coherence was computed:
    '.lower' was compared without being called) gives the outputs of the
    analytic threshold at coherence_zero_alpha 1, which is 0: no coherence is
    below it. Not those of the default threshold. With one window per epoch (16 s windows) both are
    NaN with the reference hop rule (the default), as the reference package's
    'none' (fewer than two windows)."""
    outs = [run(["connectivity_coh_mean"], change(MISSING_DATA_RULE=rule, **{
        "connectivity.coherence_zero_level": level, "connectivity.coherence_zero_alpha": alpha}))
        for level, alpha in (("", 0.05), ("analytic", 1), ("analytic", 0.05))]
    assert_same_outputs(outs[0], outs[1])
    values = [per_epoch_values("connectivity_coh_mean", out) for out in outs]
    assert np.isfinite(values[0]).all() and not np.array_equal(values[0], values[2])
    one = [run(["connectivity_coh_mean"], change(MISSING_DATA_RULE=rule, **{
        "connectivity.coherence_zero_level": level, "connectivity.coherence_zero_alpha": 1,
        "connectivity.L_window": 16})) for level in ("", "analytic")]
    assert_same_outputs(one[0], one[1])
    assert np.isnan(per_epoch_values("connectivity_coh_mean", one[0])).all()


# One real failure of each group's calculation, met by a direct call with
# complete samples (no settings check first): (feature, its group's settings,
# the name in the message, the error it causes, a part of its message)
FAILURES = {
    "spectral": ("spectral_flatness", {"method": "nope"}, "spectral_flatness", ValueError, "Unknown spectral method"),
    "FD": ("FD", {"qmax": 1}, "fd_higuchi", np.linalg.LinAlgError, "SVD did not converge"),
    "amplitude": ("amplitude_nope", {}, "amplitude_nope", NameError, "'amplitude_nope' is not defined"),
    "rEEG": ("rEEG_nope", {}, "rEEG_nope", NameError, "'rEEG_nope' is not defined"),
    "connectivity": ("connectivity_coh_mean", {"coherence_zero_level": "surr", "coherence_surr_iter": 2},
                     "connectivity_coh_mean", IndexError, "too many indices for array")}


@pytest.mark.parametrize("rule", ["reference", "original"])
@pytest.mark.parametrize("group", list(FAILURES))
def test_a_failure_names_the_feature_and_its_cause(group, rule):
    """A feature function reports an error of its calculation as a ValueError,
    as before (for a caller that catches it), that names the feature and the
    error, raised from it: "Feature <name> failed: <type>: <message>". Before
    step d it read "Feature function not found: <name>", whatever had failed.
    One real failure per group, with either missing-data rule and either
    filter (FD, amplitude and rEEG catch it in one place per filter)."""
    feature, changes, name, kind, text = FAILURES[group]
    x = DATA["eeg_data"][CHANNELS].to_numpy()[:16 * FS]
    for filter_rule in ("reference", "original"):
        settings = NEURAL_parameters.group_settings(change(
            MISSING_DATA_RULE=rule, FILTER_RULE=filter_rule,
            **{group + "." + key: value for key, value in changes.items()}), group)
        quiet = contextlib.redirect_stdout(io.StringIO())
        with pytest.raises(ValueError) as raised, warnings.catch_warnings(), quiet:
            warnings.simplefilter("ignore")
            if group == "connectivity":
                connectivity_features.main_connectivity(x.T.copy(), FS, feature, np.array(CHANNELS), settings)
            else:
                MAIN[group](x[:, 0].copy(), FS, feature, settings)
        cause = raised.value.__cause__
        assert type(cause) is kind and text in str(cause), filter_rule
        assert str(raised.value) == "Feature %s failed: %s: %s" % (name, kind.__name__, cause), filter_rule


# For each group: (its module, a function of its calculation that the empty
# error replaces there, the feature that reaches it, the name in the message)
EMPTY_ERRORS = {"spectral": (spectral_features, "spectral_flatness", "spectral_flatness", "spectral_flatness"),
                "FD": (fd_features, "_band_fd", "FD", "fd_higuchi"),
                "amplitude": (amplitude_features, "_band_value", "amplitude_env_mean", "amplitude_env_mean"),
                "rEEG": (rEEG, "_summary", "rEEG_median", "rEEG_median"),
                "connectivity": (connectivity_features, "connectivity_BSI", "connectivity_BSI", "connectivity_BSI")}


def test_an_error_without_a_message_keeps_the_template(monkeypatch):
    """An error of the calculation without a message (RuntimeError()) gives
    "Feature <name> failed: RuntimeError: ", the template of
    test_a_failure_names_the_feature_and_its_cause with an empty message,
    raised from it. Each group, with either missing-data rule and filter."""
    x = DATA["eeg_data"][CHANNELS].to_numpy()[:16 * FS]

    def fail(*args, **kwargs):
        raise RuntimeError()

    for group, (module, function, feature, name) in EMPTY_ERRORS.items():
        with monkeypatch.context() as m:
            m.setattr(module, function, fail)
            for rule in ("reference", "original"):
                for filter_rule in ("reference", "original"):
                    settings = NEURAL_parameters.group_settings(change(MISSING_DATA_RULE=rule,
                                                                       FILTER_RULE=filter_rule), group)
                    with (pytest.raises(ValueError) as raised, warnings.catch_warnings(),
                          contextlib.redirect_stdout(io.StringIO())):
                        warnings.simplefilter("ignore")
                        if group == "connectivity":
                            connectivity_features.main_connectivity(x.T.copy(), FS, feature, np.array(CHANNELS),
                                                                    settings)
                        else:
                            MAIN[group](x[:, 0].copy(), FS, feature, settings)
                    assert type(raised.value.__cause__) is RuntimeError, (group, rule, filter_rule)
                    assert str(raised.value) == "Feature %s failed: RuntimeError: " % name, (group, rule, filter_rule)


def with_gap(channels, channel, start, seconds):
    """DATA's channels, with NaN in one of them from start for seconds."""
    eeg = DATA["eeg_data"][channels].copy()
    eeg.iloc[start * FS:int((start + seconds) * FS), channels.index(channel)] = np.nan
    return {"eeg_data": eeg, "Fs": FS, "ch_labels": list(channels)}


CONNECTIVITY = ["connectivity_BSI", "connectivity_corr", "connectivity_coh_mean"]
OTHER_PAIR = ["F3_C3", "F4_C4"]


def epochs_with(values, first, last):
    """The rows (16 s epochs every 4 s) that hold a part of the gap [first, last) s."""
    return [e for e in range(len(values)) if 4 * e < last and 4 * e + 16 > first]


def other_pair_alone(feature):
    """per_epoch_values of feature at the defaults on F3_C3 and F4_C4 alone (no gap)."""
    return per_epoch_values(feature, run([feature], None, {"eeg_data": DATA["eeg_data"][OTHER_PAIR], "Fs": FS,
                                                           "ch_labels": OTHER_PAIR}))


def run_quietly(feature, params, data):
    """per_epoch_values of run([feature], params, data), with no RuntimeWarning."""
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        out = generate_all_features.generate_all_features(data, feat_set=[feature], params=params)
    assert not [w for w in caught if issubclass(w.category, RuntimeWarning)]
    return per_epoch_values(feature, out)


def assert_cause(error, kind, message, function):
    """error's cause (the error it was raised while handling) is exactly of
    kind, with message in its text, raised in function."""
    cause = error.__context__
    assert type(cause) is kind and message in str(cause), repr(cause)
    assert function in [frame.name for frame in traceback.extract_tb(cause.__traceback__)], repr(cause)


@pytest.mark.parametrize("feature", CONNECTIVITY)
@pytest.mark.parametrize("rule", ["original rule", "defaults"])
@pytest.mark.parametrize("channel", ["C3_O1", "C4_O2"])
def test_a_channel_without_data_in_an_epoch(channel, rule, feature):
    """A channel with no sample left in an epoch. With the original
    missing-data rule (the default before 5b), in an epoch kept by its 50 %
    rule, the connectivity features fail, as before 3d: with 16 s epochs a gap
    of 16 s is enough, with the original settings (64 s) one of 64 s; the
    features that are computed per channel skip such an epoch of that channel.
    (Coherence needs less than that to fail:
    test_known_coherence_failure_with_missing_samples_with_the_original_rule.)
    At the defaults (the reference package's rule, since 5b) the pair of a
    channel with a missing sample is left out of the epoch, and nothing fails:
    the epochs that hold a part of the gap (rows 7 to 13) have exactly the
    values of a run on the other pair alone; BSI and coherence (no filter) of
    the others are exactly those without the gap."""
    if rule == "defaults":
        values = per_epoch_values(feature, run([feature], None, with_gap(CHANNELS, channel, 40, 16)))
        gap = epochs_with(values, 40, 56)
        assert gap == list(range(7, 14))
        np.testing.assert_array_equal(values[gap], other_pair_alone(feature)[gap])
        assert np.isfinite(values).all()
        if feature != "connectivity_corr":  # correlation filters the whole recording: the gap changes its neighbours
            np.testing.assert_array_equal(np.delete(values, gap, axis=0),
                                          np.delete(per_epoch_values(feature, run([feature])), gap, axis=0))
        return
    for settings, start, seconds in [(original_rule(), 40, 16), (neural_outputs.original_settings(), 32, 64)]:
        data = with_gap(CHANNELS, channel, start, seconds)
        with pytest.raises(ValueError, match="Feature %s failed: " % feature) as raised:
            run([feature], settings, data)
        cause = raised.value.__context__
        if feature == "connectivity_coh_mean":
            # coherence already fails at the first epoch that holds a part of the gap (unequal numbers of windows)
            assert type(cause) is ValueError
        elif feature == "connectivity_corr" and seconds == 16:
            # since step 4: the reference filter (whole recording) keeps the gap's NaN, and the pair has no
            # sample left for the envelope; the original filter fails on the all-NaN epoch itself (IndexError)
            assert type(cause) is ValueError and str(cause) == "N must be positive."
            assert "hilbert" in [frame.name for frame in traceback.extract_tb(cause.__traceback__)]
        else:
            assert type(cause) is IndexError
        assert np.isfinite(run(["spectral_power"], settings, data)[2]["spectral_power"]).all()


@pytest.mark.parametrize("feature", ["connectivity_BSI", "connectivity_corr"])
def test_an_epoch_with_one_of_two_channels_missing(feature):
    """With the original missing-data rule and its 50 %: with two channels,
    one without data in an epoch is 50 % of its samples, and the 50 % rule
    skips the epoch (a NaN row); nothing fails. With three channels it is a
    third, and the epoch is kept: the failure above. (Coherence fails at the
    epochs that hold a part of the gap: next test.) At the defaults, with the
    two channels or with a third that has no pair (F3_C3), the epochs that hold
    a part of the gap have no pair left, so they are NaN, without an error; the
    others have values."""
    pair = ["C3_O1", "C4_O2"]
    values = per_epoch_values(feature, run([feature], original_rule(), with_gap(pair, "C3_O1", 40, 16)))
    skipped = [10]  # the epoch starting at 40 s
    assert np.flatnonzero(np.isnan(values).all(axis=1)).tolist() == skipped
    assert np.isfinite(np.delete(values, skipped, axis=0)).all()
    with pytest.raises(ValueError, match="Feature %s failed: " % feature) as raised:
        run([feature], original_rule(), with_gap(["F3_C3"] + pair, "C3_O1", 40, 16))
    # the failure behind it, exactly (not any error wrapped in the same message): BSI finds no window
    # in the empty channel; corr has no sample left in the pair for the Hilbert transform
    expected = {"connectivity_BSI": (IndexError, "index 0 is out of bounds for axis 0 with size 0", "gen_STFT"),
                "connectivity_corr": (ValueError, "N must be positive.", "hilbert")}[feature]
    assert_cause(raised.value, *expected)

    for channels in (pair, ["F3_C3"] + pair):
        values = run_quietly(feature, None, with_gap(channels, "C3_O1", 40, 16))
        gap = epochs_with(values, 40, 56)
        assert np.flatnonzero(np.isnan(values).all(axis=1)).tolist() == gap == list(range(7, 14))
        assert np.isfinite(np.delete(values, gap, axis=0)).all()


@pytest.mark.parametrize("channel", ["C3_O1", "C4_O2"])
@pytest.mark.parametrize("seconds", [1 / FS, 1, 16])
def test_known_coherence_failure_with_missing_samples_with_the_original_rule(channel, seconds):
    """With the original missing-data rule only (the default before 5b): the
    missing samples are removed from each channel of a pair on its own, so
    with a gap in one of them, of a single sample (of 1,024) already, the two
    have different numbers of 4 s windows (12 and 13), which
    gen_cross_spectrum cannot multiply. Coherence then fails, and with it a
    call with all features. (With the original settings, 64 s epochs and 8 s
    Bartlett windows, it takes more than 7 samples: 7 windows and 8.) The other
    two connectivity features have values there. At the defaults (the
    reference package's rule, since 5b) the same inputs give no error: the
    epochs that hold a part of the gap have no pair left and are NaN, without
    a warning; every other epoch is exactly that of the input without the
    gap."""
    pair, feature = ["C3_O1", "C4_O2"], "connectivity_coh_mean"
    data = with_gap(pair, channel, 41, seconds)

    def cause(settings):
        with pytest.raises(ValueError, match="Feature connectivity_coh_mean failed: ") as raised:
            run([feature], settings, data)
        return str(raised.value.__context__)

    # windows left of the gap's channel in the first epoch that holds a part of it (it starts at 28 s)
    windows = {1 / FS: 12, 1: 12, 16: 10}[seconds]
    assert "operands could not be broadcast together" in cause(original_rule())
    assert "(%d,2049)" % windows in cause(original_rule()) and "(13,2049)" in cause(original_rule())
    original = neural_outputs.original_settings()
    if seconds < 1:
        assert np.isfinite(per_epoch_values(feature, run([feature], original, data))).all()
    else:
        assert "operands could not be broadcast together" in cause(original)
    if seconds < 16:
        for other in ("connectivity_BSI", "connectivity_corr"):
            assert np.isfinite(per_epoch_values(other, run([other], original_rule(), data))).all()

    values = run_quietly(feature, None, data)
    gap = epochs_with(values, 41, 41 + seconds)
    assert gap == list(range(7, 11 if seconds < 16 else 15))
    assert np.isnan(values[gap]).all()
    clean = per_epoch_values(feature, run([feature], None, {"eeg_data": DATA["eeg_data"][pair], "Fs": FS,
                                                            "ch_labels": pair}))
    np.testing.assert_array_equal(np.delete(values, gap, axis=0), np.delete(clean, gap, axis=0))
    assert np.isfinite(np.delete(values, gap, axis=0)).all()


def test_coherence_of_16_s_epochs():
    """A 16 s epoch holds 13 of the default 4 s windows, so the analytic
    threshold is 1 - 0.05 ** (1 / (13 - 1)) = 0.2209, and every clean epoch has
    coherence in every band (the reference package's values:
    tests/test_connectivity_windows.py). Samples missing in both channels of a
    pair (as artefact removal leaves them): with the original missing-data
    rule they give the two the same number of windows, fewer than 13; a pair
    left with fewer than two is NaN, without a warning, and left out of the
    median over the pairs. At the defaults (the reference package's rule,
    since 5b) the pair is left out of every epoch that holds a part of the
    gap, without a warning."""
    pair, feature = ["C3_O1", "C4_O2"], "connectivity_coh_mean"
    count = connectivity_features.coherence_window_count(16 * FS, FS, NEURAL_parameters.NEURAL_parameters()["connectivity"])
    assert count == 13 and round(1 - 0.05 ** (1 / (count - 1)), 4) == 0.2209
    data = {"eeg_data": DATA["eeg_data"][pair], "Fs": FS, "ch_labels": pair}
    clean = per_epoch_values(feature, run([feature], None, data))
    assert clean.shape == (29, 4) and (clean > 0).all()

    def both_missing(channels, start, seconds, params):
        eeg = DATA["eeg_data"][channels].copy()
        eeg.loc[eeg.index[start * FS:(start + seconds) * FS], pair] = np.nan
        return run_quietly(feature, params, {"eeg_data": eeg, "Fs": FS, "ch_labels": channels})

    values = both_missing(pair, 41, 1, original_rule())  # in the epochs starting at 28, 32, 36 and 40 s
    assert np.isfinite(values).all()
    assert np.flatnonzero((values != clean).any(axis=1)).tolist() == [7, 8, 9, 10]
    # 12 of the 16 s of the epoch at 40 s (3 of the 8 channel-quarters): one window left in this pair
    values = both_missing(CHANNELS, 41, 12, original_rule())
    alone = other_pair_alone(feature)
    np.testing.assert_array_equal(values[10], alone[10])
    assert np.isfinite(values).all()

    # the defaults: no pair left in those epochs (two channels), or only the other pair (four)
    values = both_missing(pair, 41, 1, None)
    gap = [7, 8, 9, 10]
    assert np.flatnonzero(np.isnan(values).any(axis=1)).tolist() == gap and np.isnan(values[gap]).all()
    np.testing.assert_array_equal(np.delete(values, gap, axis=0), np.delete(clean, gap, axis=0))
    values = both_missing(CHANNELS, 41, 12, None)
    gap = epochs_with(values, 41, 53)
    assert gap == list(range(7, 14))
    np.testing.assert_array_equal(values[gap], alone[gap])
    assert np.isfinite(values).all()


def test_coherence_of_clean_epochs_at_a_non_integer_rate():
    """At 63.93 Hz a 16 s epoch (1,022 samples) has 13 of the default windows
    (255 samples, hop 63), as at 64 Hz, and every band has coherence in every
    row. With the original's 8 s Bartlett windows it has two, but the nominal
    count of the original hop rule is one, even with no missing samples: the
    threshold divides by zero and every value is 0, as before (two with the
    reference count)."""
    rate = 63.93
    data = make_data(seconds=300)
    data["eeg_data"] = data["eeg_data"].iloc[:round(300 * rate)]
    data["Fs"] = rate
    assert np.isfinite(data["eeg_data"].to_numpy()).all()

    feature = "connectivity_coh_mean"
    bartlett = {"connectivity.method": "bartlett-PSD", "connectivity.L_window": 8, "connectivity.n_fft": None}
    count = connectivity_features.coherence_window_count
    assert count(1022, rate, change()["connectivity"]) == 13 and count(1022, rate, change(**bartlett)["connectivity"]) == 2

    def result(**settings):
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            out = generate_all_features.generate_all_features(data, feat_set=[feature], params=change(**settings))
        values = per_epoch_values(feature, out)
        assert values.shape == (71, 4) and np.isfinite(values).all()
        runtime = [w for w in caught if issubclass(w.category, RuntimeWarning)]
        return values, len([w for w in runtime if "divide by zero" in str(w.message)]), len(runtime)

    values, divide, warned = result()
    assert (values > 0.1).all() and warned == 0
    values, divide, warned = result(**bartlett)
    assert (values > 0).any(axis=1).all() and warned == 0
    values, divide, warned = result(HOP_RULE="original", **bartlett)
    assert (values == 0).all() and divide == 142  # one warning per pair per epoch


def test_known_failure_with_staggered_pair_gaps_with_the_original_rule():
    """With the original missing-data rule only (the default before 5b): the
    40 s epoch passes its aggregate NaN check, but connectivity_corr gives
    hilbert an empty array after removing either channel's NaNs, so a call
    with all features fails (with 64 s epochs and 50 % overlap it does not).
    At the defaults (the reference package's rule, since 5b) the pair is left
    out of the epochs that hold a part of either gap ([40, 56) s): they have
    the values of the other pair alone, and every feature has values."""
    data = with_gap(CHANNELS, "C3_O1", 40, 8)
    edge_cases.set_values(data["eeg_data"], "C4_O2", 48 * FS, 56 * FS, np.nan)
    with pytest.raises(ValueError, match="Feature connectivity_corr failed: ") as raised:
        run(None, original_rule(), data)
    cause = raised.value.__context__
    assert isinstance(cause, ValueError) and str(cause) == "N must be positive."
    longer = run(None, original_rule(EPOCH_LENGTH=64, EPOCH_OVERLAP=50), data)
    assert np.isfinite(per_epoch_values("connectivity_corr", longer)).all()

    out = run(None, None, data)
    for feature in CONNECTIVITY:
        values = per_epoch_values(feature, out)
        gap = epochs_with(values, 40, 56)
        assert gap == list(range(7, 14))
        np.testing.assert_array_equal(values[gap], other_pair_alone(feature)[gap])
        assert np.isfinite(values).all()
    assert np.isfinite(per_epoch_values("connectivity_corr", run(None, change(EPOCH_LENGTH=64, EPOCH_OVERLAP=50),
                                                                 data))).all()


def test_feature_set_all_is_read_from_params():
    """feat_set=None computes the features of params['FEATURE_SET_ALL'], and
    the columns follow its order (the default order has spectral_power
    first)."""
    power = ["spectral_power__05_4", "spectral_power__4_7", "spectral_power__7_13", "spectral_power__13_30"]
    params = change(FEATURE_SET_ALL=["FD", "spectral_power"])
    per_epochs, names, feat_st, median_ch, median_all = run(None, params)
    assert names == ["FD__05_30"] + power
    assert list(feat_st) == ["FD", "spectral_power"] and list(median_all.columns) == names
    assert run(["spectral_power", "FD"])[1] == power + ["FD__05_30"]


def test_ibi_reads_no_settings():
    """The IBI features take no settings (main_IBI has no params), so params
    leaves them unchanged."""
    assert "params" not in inspect.signature(IBI_features.main_IBI).parameters
    params = change(EPOCH_LENGTH=32, EPOCH_OVERLAP=75, **{"spectral.L_window": 2})
    data = {"eeg_data": DATA["eeg_data"][CHANNELS[:1]], "Fs": FS, "ch_labels": CHANNELS[:1]}
    new, old = run(["IBI_burst_prc"], params, data), run(["IBI_burst_prc"], None, data)
    # feat_st and feats_median_all hold the IBI values (feats_median_ch has a
    # row per epoch, so its number of rows follows the epoch settings; the IBI
    # columns are NaN there)
    assert new[1] == old[1] and np.array_equal(new[2]["IBI_burst_prc"], old[2]["IBI_burst_prc"], equal_nan=True)
    assert np.array_equal(new[4].to_numpy(dtype=float), old[4].to_numpy(dtype=float), equal_nan=True)


@pytest.mark.parametrize("setting", [{"connectivity.window_type": "hann"}, {"connectivity.overlap": 50}],
                         ids=["window type", "overlap"])
@pytest.mark.parametrize("feature", ["connectivity_BSI", "connectivity_coh_mean"])
def test_connectivity_window_and_overlap(feature, setting):
    """With the default Welch PSD, the window type and the overlap each change
    BSI and coherence on their own, as the feature function says. With the
    Bartlett PSD they have no effect: Bartlett means a rectangular window and no
    overlap."""
    new = per_epoch_values(feature, run([feature], change(**setting)))
    np.testing.assert_array_equal(new, direct(feature, change(**setting)))
    assert not np.array_equal(new, per_epoch_values(feature, run([feature])))
    bartlett = {"connectivity.method": "bartlett-PSD"}
    np.testing.assert_array_equal(per_epoch_values(feature, run([feature], change(**dict(setting, **bartlett)))),
                                  per_epoch_values(feature, run([feature], change(**bartlett))))


def test_log_linear_switch_reaches_rEEG(monkeypatch):
    """APPLY_LOG_LINEAR_SCALE reaches gen_rEEG, which every rEEG feature uses."""
    calls = []
    real = rEEG.gen_rEEG
    monkeypatch.setattr(rEEG, "gen_rEEG", lambda *args: calls.append(args[5]) or real(*args))
    run(["rEEG_median"], change(**{"rEEG.APPLY_LOG_LINEAR_SCALE": 1}))
    assert calls and set(calls) == {1}


def test_log_linear_switch_changes_rEEG():
    """The switch scales ranges above 50 to 50 * log(range) / log(50) (as the
    reference package's reeg.range_trace); these signals have such ranges, so
    the values change, as the feature function computes them with it.
    (Before 3c the condition was inverted and nothing changed.)"""
    old = per_epoch_values("rEEG_upper_margin", run(["rEEG_upper_margin"]))
    assert np.nanmax(old) > 50
    params = change(**{"rEEG.APPLY_LOG_LINEAR_SCALE": 1})
    new = per_epoch_values("rEEG_upper_margin", run(["rEEG_upper_margin"], params))
    assert not np.array_equal(new, old, equal_nan=True)
    np.testing.assert_array_equal(new, direct("rEEG_upper_margin", params))


# ---------------------------------------------------------------------------
# Column names: one band, distinct names for distinct bands, the feature set
# ---------------------------------------------------------------------------
FOUR = ["05_4", "4_7", "7_13", "13_30"]


def columns(reeg_bands):
    return [
        "%s__%s" % (feature, band)
        for feature, bands in [
            ("spectral_power", FOUR), ("spectral_relative_power", FOUR), ("spectral_flatness", FOUR),
            ("spectral_diff", FOUR), ("spectral_entropy", FOUR), ("spectral_edge_frequency", ["05_30"]),
            ("FD", ["05_30"]), ("amplitude_skew", FOUR), ("amplitude_kurtosis", FOUR), ("amplitude_env_mean", FOUR),
            ("amplitude_env_SD", FOUR), ("connectivity_BSI", FOUR), ("connectivity_corr", FOUR),
            ("connectivity_coh_mean", FOUR), ("rEEG_median", reeg_bands), ("rEEG_lower_margin", reeg_bands),
            ("rEEG_upper_margin", reeg_bands), ("rEEG_CV", reeg_bands), ("rEEG_asymmetry", reeg_bands),
            ("IBI_length_max", ["05_30"]), ("IBI_length_median", ["05_30"]), ("IBI_burst_prc", ["05_30"]),
            ("IBI_burst_number", ["05_30"])]
        for band in bands]


# The column names of the full feature set, written out: with the original
# NEURAL's settings as it names them (the regression tests check the non-IBI
# ones against the reference files too), and with the defaults (one rEEG
# band, 1-20 Hz, since 3c).
ORIGINAL_COLUMNS = columns(FOUR)
DEFAULT_COLUMNS = columns(["1_20"])


def test_column_names_of_the_full_feature_set():
    assert len(ORIGINAL_COLUMNS) == 74 and len(DEFAULT_COLUMNS) == 59
    params = neural_outputs.original_settings()
    assert generate_all_features.get_feature_names(params, params["FEATURE_SET_ALL"]) == ORIGINAL_COLUMNS
    params = NEURAL_parameters.NEURAL_parameters()
    assert generate_all_features.get_feature_names(params, params["FEATURE_SET_ALL"]) == DEFAULT_COLUMNS


@pytest.mark.parametrize("edge, label", [
    (0.5, "05"), (4, "4"), (4.0, "4"), (30, "30"), (np.int64(7), "7"), (np.float64(13.0), "13"),
    (4.1, "4p1"), (np.float64(4.1), "4p1"), (0.25, "0p25"), (1.5, "1p5"), (0.1, "0p1"), (32.75, "32p75"),
])
def test_band_edge_label(edge, label):
    """Whole numbers and 0.5 as before; any other edge in full, so that
    distinct edges never share a label."""
    assert generate_all_features.band_edge_label(edge) == label


ONE_BAND_FEATURES = [("spectral", "spectral_power"), ("spectral", "spectral_flatness"), ("amplitude", "amplitude_skew"),
                     ("rEEG", "rEEG_median"), ("FD", "FD"), ("connectivity", "connectivity_BSI"),
                     ("connectivity", "connectivity_coh_mean"), ("connectivity", "connectivity_corr")]


@pytest.mark.parametrize("as_array", [False, True], ids=["list", "numpy array"])
@pytest.mark.parametrize("group, feature", ONE_BAND_FEATURES, ids=[f for _, f in ONE_BAND_FEATURES])
def test_one_band(group, feature, as_array):
    """A single band [[0.5, 4]] (a list or a numpy array) gives one column,
    whose values are the feature function's for that band. Before, the one
    row was taken for a flat [low, high] pair and generate_all_features
    failed with IndexError."""
    band = np.array([[0.5, 4]]) if as_array else [[0.5, 4]]
    params = change(**{group + ".freq_bands": band})
    out = run([feature], params)
    assert out[1] == [feature + "__05_4"]
    np.testing.assert_array_equal(per_epoch_values(feature, out), direct(feature, params))
    if group not in ("FD", "rEEG"):  # the first default band is also [0.5, 4]: the same values
        np.testing.assert_array_equal(per_epoch_values(feature, out)[..., 0],
                                      per_epoch_values(feature, run([feature]))[..., 0])


@pytest.mark.parametrize("group, feature, bands, suffixes", [
    ("spectral", "spectral_power", [[0.5, 4.1], [0.5, 4.9]], ["05_4p1", "05_4p9"]),
    ("amplitude", "amplitude_env_mean", [[1.2, 4], [1.7, 4]], ["1p2_4", "1p7_4"]),
    ("rEEG", "rEEG_median", np.array([[0.5, 3.5], [3.5, 8.25]]), ["05_3p5", "3p5_8p25"]),
    ("connectivity", "connectivity_BSI", [[0.5, 4.1], [0.5, 4.9]], ["05_4p1", "05_4p9"]),
], ids=["spectral", "amplitude", "rEEG", "connectivity"])
def test_fractional_bands_get_their_own_columns(group, feature, bands, suffixes):
    """Bands that differ only in a fraction of their edges: each its own
    column, with its own values. Before, both were named after the integer
    parts (e.g. '05_4'), and the summary held the second band's value twice."""
    params = change(**{group + ".freq_bands": bands})
    out = run([feature], params)
    assert out[1] == ["%s__%s" % (feature, s) for s in suffixes]
    values = per_epoch_values(feature, out)
    np.testing.assert_array_equal(values, direct(feature, params))
    assert not np.array_equal(values[..., 0], values[..., 1])
    summary = out[4].to_numpy(dtype=float)[0]
    assert summary[0] != summary[1]


@pytest.mark.parametrize("bands", [[[0.5, 4], [0.5, 4]], [[1, 4], [1.0, 4.0]], [[0.5, 4], [4, 7], [0.5, 4.0]]],
                         ids=["twice", "int and float", "first and third"])
def test_the_same_band_twice_raises_before_any_feature(bands, monkeypatch):
    calls = []
    monkeypatch.setattr(spectral_features, "main_spectral", lambda *args, **kwargs: calls.append(args))
    with pytest.raises(ValueError, match=r"spectral_power: frequency bands \d \[.*\] and \d \[.*\] give the same "
                                         r"column name 'spectral_power__"):
        run(["spectral_power"], change(**{"spectral.freq_bands": bands}))
    assert calls == []


def test_feat_set_decides_the_features_and_columns():
    """A given feat_set decides what is computed and which columns there are,
    also for a feature missing from params['FEATURE_SET_ALL'] (before: it
    was computed, then generate_all_features failed for lack of a column).
    FEATURE_SET_ALL orders the columns, the others follow in feat_set order."""
    params = change(FEATURE_SET_ALL=["FD"])
    out = run(["spectral_power"], params)
    assert out[1] == ["spectral_power__05_4", "spectral_power__4_7", "spectral_power__7_13", "spectral_power__13_30"]
    assert_same_outputs(out, run(["spectral_power"]))
    params = change(FEATURE_SET_ALL=["rEEG_CV"])
    names = run(["spectral_power", "FD", "rEEG_CV"], params)[1]
    assert names == ["rEEG_CV__1_20",
                     "spectral_power__05_4", "spectral_power__4_7", "spectral_power__7_13", "spectral_power__13_30",
                     "FD__05_30"]
    # with the defaults, as before: the order of FEATURE_SET_ALL, whatever the order of feat_set
    assert run(["FD", "spectral_power"])[1] == run(["spectral_power", "FD"])[1] == \
        ["spectral_power__05_4", "spectral_power__4_7", "spectral_power__7_13", "spectral_power__13_30", "FD__05_30"]


def test_supported_features_are_the_default_feature_set():
    assert list(NEURAL_parameters.SUPPORTED_FEATURES) == NEURAL_parameters.NEURAL_parameters()["FEATURE_SET_ALL"] \
        == neural_outputs.original_settings()["FEATURE_SET_ALL"]


@pytest.mark.parametrize("feat_set, channels, unknown", [
    (["IBI_burst_pct"], CHANNELS[:2], ["IBI_burst_pct"]),
    (["connectivity_bsi_typo"], CHANNELS[:1], ["connectivity_bsi_typo"]),
    (["spectral_power", "spectral_pwr", "FD", "IBI_burst_pct"], CHANNELS, ["spectral_pwr", "IBI_burst_pct"]),
], ids=["misspelt IBI name", "misspelt connectivity name, one channel", "valid and invalid names"])
@pytest.mark.parametrize("custom", [False, True], ids=["default params", "custom FEATURE_SET_ALL"])
def test_unknown_feature_names_raise_before_feature_computation(feat_set, channels, unknown, custom, monkeypatch):
    """Every requested name must be a supported feature (SUPPORTED_FEATURES,
    not the possibly shortened FEATURE_SET_ALL): ValueError naming the
    unknown ones, after the input is loaded and its channels screened, before
    any feature is computed. (Without this check, a
    misspelt name got a column of NaN on paths that return before the name
    is used, e.g. IBI without the burst detector or connectivity with one
    channel.)"""
    calls = []
    monkeypatch.setattr(IBI_features, "main_IBI", lambda *args, **kwargs: calls.append(args))
    monkeypatch.setattr(generate_all_features, "overlap_epochs", lambda *args, **kwargs: calls.append(args))
    data = {"eeg_data": DATA["eeg_data"][channels], "Fs": FS, "ch_labels": list(channels)}
    params = change(FEATURE_SET_ALL=["FD"]) if custom else None
    message = "Unknown feature name\\(s\\) %s; the supported features are" % ", ".join(repr(n) for n in unknown)
    with pytest.raises(ValueError, match=message):
        run(feat_set, params, data)
    assert calls == []


def test_unknown_name_in_a_custom_feature_set_all_raises():
    with pytest.raises(ValueError, match=r"Unknown feature name\(s\) 'spectral_pwr'"):
        run(None, change(FEATURE_SET_ALL=["spectral_power", "spectral_pwr"]))


def test_removed_names_keep_their_own_message():
    with pytest.raises(ValueError, match=r"Feature\(s\) 'rEEG_SD' removed to match neural_eeg_features 0.6.1"):
        run(["rEEG_SD", "spectral_pwr"])


def test_supported_names_outside_a_custom_feature_set_all_are_accepted(monkeypatch):
    """A supported feature missing from a custom FEATURE_SET_ALL is computed
    and gets its columns, IBI included (here main_IBI is replaced by a
    stand-in returning NaN, as it does without the burst detector)."""
    monkeypatch.setattr(IBI_features, "main_IBI", lambda *args, **kwargs: np.nan)
    params = change(FEATURE_SET_ALL=["FD"])
    names = run(["IBI_burst_prc", "connectivity_BSI"], params)[1]
    assert names == ["IBI_burst_prc__05_30"] + ["connectivity_BSI__" + band for band in FOUR]


def test_top_level_freq_bands():
    """Assigning a new list to the top-level FREQ_BANDS changes nothing: each
    group has its own 'freq_bands'. In NEURAL_parameters(), the spectral,
    amplitude and connectivity 'freq_bands' are that same list object, so
    editing it in place changes those three groups (not rEEG's band, FD's
    band or the spectral total band, which are separate lists; rEEG's since
    3c). FILTER_REPLACE_ARTEFACTS is text and cannot be edited in place;
    assigning it changes nothing."""
    features = ["spectral_power", "amplitude_env_mean", "connectivity_BSI", "rEEG_median", "FD",
                "spectral_edge_frequency"]
    default = run(features)
    assigned = change(FREQ_BANDS=[[1, 3], [3, 20]], FILTER_REPLACE_ARTEFACTS="zeros")
    assert_same_outputs(run(features, assigned), default)
    edited = NEURAL_parameters.NEURAL_parameters()
    edited["FREQ_BANDS"][0][1] = 3  # [0.5, 4] becomes [0.5, 3] in place
    names = run(features, edited)[1]
    for feature in features[:3]:
        assert feature + "__05_3" in names and feature + "__05_4" not in names
    assert "rEEG_median__1_20" in names and "FD__05_30" in names and "spectral_edge_frequency__05_30" in names


# ---------------------------------------------------------------------------
# params is not changed, and calls do not affect each other
# ---------------------------------------------------------------------------
def different_params():
    return change(EPOCH_LENGTH=32, **{"spectral.L_window": 2, "spectral.window_type": "hann", "spectral.n_fft": 2048,
                                      "amplitude.freq_bands": TWO_BANDS, "rEEG.L_window": 4,
                                      "FD.method": "katz", "connectivity.L_window": 8,
                                      "connectivity.coherence_zero_alpha": 0.5})


def test_params_are_not_changed():
    params = different_params()
    before = copy.deepcopy(params)
    run(neural_outputs.non_ibi_features(), params)
    assert params == before
    assert NEURAL_parameters.NEURAL_parameters() == PRISTINE_DEFAULTS


def test_calls_with_different_params_do_not_affect_each_other():
    features = neural_outputs.non_ibi_features()
    a1 = run(features, NEURAL_parameters.NEURAL_parameters())
    b1 = run(features, different_params())
    a2 = run(features, NEURAL_parameters.NEURAL_parameters())
    b2 = run(features, different_params())
    assert_same_outputs(a1, a2)
    assert_same_outputs(b1, b2)
    assert_same_outputs(run(features), a1)


def test_a_feature_call_does_not_change_the_next_ones_settings():
    """spectral_power sets 'method' to 'periodogram' in the settings it is
    given; spectral_flatness, computed after it in the same call, still uses
    the Welch PSD of params."""
    together = run(["spectral_power", "spectral_flatness"], NEURAL_parameters.NEURAL_parameters())
    alone = run(["spectral_flatness"], NEURAL_parameters.NEURAL_parameters())
    names = [n for n in together[1] if n.startswith("spectral_flatness")]
    assert np.array_equal(together[4][names].to_numpy(dtype=float), alone[4][names].to_numpy(dtype=float))


# ---------------------------------------------------------------------------
# params without the structure of NEURAL_parameters()
# ---------------------------------------------------------------------------
def without(params, *keys):
    node = params
    for key in keys[:-1]:
        node = node[key]
    del node[keys[-1]]
    return params


BAD_PARAMS = [
    ("missing", lambda p: without(p, "EPOCH_LENGTH"), r"params\['EPOCH_LENGTH'\] is missing"),
    ("missing in a group", lambda p: without(p, "spectral", "L_window"),
     r"params\['spectral'\]\['L_window'\] is missing"),
    ("missing group", lambda p: without(p, "connectivity"), r"params\['connectivity'\] is missing"),
    ("missing hop rule", lambda p: without(p, "HOP_RULE"), r"params\['HOP_RULE'\] is missing"),
    ("number for the hop rule", lambda p: dict(p, HOP_RULE=1), r"params\['HOP_RULE'\] must be a string, not a number"),
    ("unknown hop rule", lambda p: dict(p, HOP_RULE="Reference"),
     r"^params\['HOP_RULE'\] must be 'reference' or 'original'; got 'Reference'$"),
    ("missing filter rule", lambda p: without(p, "FILTER_RULE"), r"params\['FILTER_RULE'\] is missing"),
    ("unknown filter rule", lambda p: dict(p, FILTER_RULE="sos"),
     r"^params\['FILTER_RULE'\] must be 'reference' or 'original'; got 'sos'$"),
    ("missing missing-data rule", lambda p: without(p, "MISSING_DATA_RULE"),
     r"params\['MISSING_DATA_RULE'\] is missing"),
    ("number for the missing-data rule", lambda p: dict(p, MISSING_DATA_RULE=0),
     r"params\['MISSING_DATA_RULE'\] must be a string, not a number"),
    ("unknown missing-data rule", lambda p: dict(p, MISSING_DATA_RULE="sos"),
     r"^params\['MISSING_DATA_RULE'\] must be 'reference' or 'original'; got 'sos'$"),
    ("threshold below 0 with the reference missing-data rule",
     lambda p: dict(p, MISSING_DATA_RULE="reference", EPOCH_IGNORE_PRC_NANS=-1),
     r"^params\['EPOCH_IGNORE_PRC_NANS'\] must be from 0 to 100 percent; got -1$"),
    ("threshold above 100 with the reference missing-data rule",
     lambda p: dict(p, MISSING_DATA_RULE="reference", EPOCH_IGNORE_PRC_NANS=100.5),
     r"^params\['EPOCH_IGNORE_PRC_NANS'\] must be from 0 to 100 percent; got 100.5$"),
    ("NaN threshold with the reference missing-data rule",
     lambda p: dict(p, MISSING_DATA_RULE="reference", EPOCH_IGNORE_PRC_NANS=np.nan),
     r"^params\['EPOCH_IGNORE_PRC_NANS'\] must be from 0 to 100 percent; got nan$"),
    ("infinite threshold with the reference missing-data rule",
     lambda p: dict(p, MISSING_DATA_RULE="reference", EPOCH_IGNORE_PRC_NANS=np.inf),
     r"^params\['EPOCH_IGNORE_PRC_NANS'\] must be from 0 to 100 percent; got inf$"),
    ("text threshold with the reference missing-data rule",
     lambda p: dict(p, MISSING_DATA_RULE="reference", EPOCH_IGNORE_PRC_NANS="20"),
     r"params\['EPOCH_IGNORE_PRC_NANS'\] must be a number, not a string"),
    ("missing FFT length", lambda p: without(p, "spectral", "n_fft"), r"params\['spectral'\]\['n_fft'\] is missing"),
    ("missing connectivity FFT length", lambda p: without(p, "connectivity", "n_fft"),
     r"params\['connectivity'\]\['n_fft'\] is missing"),
    ("text for a number or None", lambda p: dict(p, spectral=dict(p["spectral"], n_fft="4096")),
     r"params\['spectral'\]\['n_fft'\] must be a number or None, not a string"),
    ("unknown", lambda p: dict(p, EPOCH_LENGHT=64),
     r"params\['EPOCH_LENGHT'\] is not a setting of NEURAL_parameters\(\)"),
    ("unknown in a group", lambda p: dict(p, spectral=dict(p["spectral"], Lwindow=4)),
     r"params\['spectral'\]\['Lwindow'\] is not a setting"),
    ("text for a number", lambda p: dict(p, EPOCH_LENGTH="64"),
     r"params\['EPOCH_LENGTH'\] must be a number, not a string \('64'\)"),
    ("True for a number", lambda p: dict(p, EPOCH_OVERLAP=True),
     r"params\['EPOCH_OVERLAP'\] must be a number, not True or False"),
    ("text for a list", lambda p: dict(p, spectral=dict(p["spectral"], freq_bands="0.5-4")),
     r"params\['spectral'\]\['freq_bands'\] must be a list, not a string"),
    ("None for a string", lambda p: dict(p, connectivity=dict(p["connectivity"], method=None)),
     r"params\['connectivity'\]\['method'\] must be a string, not None"),
    ("list for a group", lambda p: dict(p, rEEG=[1, 2]),
     r"params\['rEEG'\] must be a dictionary like NEURAL_parameters\(\)\['rEEG'\], not a list"),
    ("not a dictionary", lambda p: [p], r"params must be a dictionary like NEURAL_parameters\(\), not a list"),
    ("0-d array for a list", lambda p: dict(p, FEATURE_SET_ALL=np.array("spectral_power")),
     r"params\['FEATURE_SET_ALL'\] must be a list, not a zero-dimensional array"),
    ("0-d array for bands", lambda p: dict(p, spectral=dict(p["spectral"], freq_bands=np.array(4.0))),
     r"params\['spectral'\]\['freq_bands'\] must be a list, not a zero-dimensional array"),
    ("0-d array for a number", lambda p: dict(p, EPOCH_LENGTH=np.array(32)),
     r"params\['EPOCH_LENGTH'\] must be a number, not a zero-dimensional array"),
    ("a group instead of all settings", lambda p: p["spectral"], r"params\['LP_fc'\] is missing"),
]


@pytest.mark.parametrize("make, message", [(m, msg) for _, m, msg in BAD_PARAMS], ids=[i for i, _, _ in BAD_PARAMS])
def test_bad_params_raise_before_any_feature(make, message, monkeypatch):
    calls = []
    monkeypatch.setattr(spectral_features, "main_spectral", lambda *args, **kwargs: calls.append(args))
    monkeypatch.setattr(generate_all_features, "overlap_epochs", lambda *args, **kwargs: calls.append(args))
    with pytest.raises(ValueError, match=message):
        run(["spectral_power"], make(NEURAL_parameters.NEURAL_parameters()))
    assert calls == []


def test_every_problem_is_named():
    params = without(dict(NEURAL_parameters.NEURAL_parameters(), EPOCH_LENGHT=64), "spectral", "SEF")
    with pytest.raises(ValueError) as error:
        NEURAL_parameters.check_parameters(params)
    assert "params['spectral']['SEF'] is missing" in str(error.value)
    assert "params['EPOCH_LENGHT'] is not a setting" in str(error.value)


@pytest.mark.parametrize("settings", [
    {"FD.method": None},  # main_fd: None means 'higuchi'
    {"spectral.n_fft": None},  # an FFT as long as the window
    {"connectivity.n_fft": None},
    {"REMOVE_ART": False, "rEEG.APPLY_LOG_LINEAR_SCALE": True},  # 0/1 switches
    {"EPOCH_LENGTH": 32.5, "EPOCH_OVERLAP": np.int64(25), "spectral.SEF": np.float32(0.9)},
    {"spectral.freq_bands": ((0.5, 4), (4, 30)), "amplitude.freq_bands": np.array(TWO_BANDS)},
    {"rEEG.freq_bands": []},
], ids=["FD method None", "spectral n_fft None", "connectivity n_fft None", "switches as True/False", "int, float and numpy numbers", "tuples and arrays",
        "empty band list"])
def test_values_of_the_right_kind_are_accepted(settings):
    NEURAL_parameters.check_parameters(change(**settings))
