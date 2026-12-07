"""This repository's NEURAL at its defaults against the reference package
neural_eeg_features 0.6.1 at its defaults, on the same synthetic inputs: the
scoreboard, 170 comparisons, every one of which must pass.

The reference values are in tests/data/reference_neural_eeg_features_0.6.1.json,
made once by tests/make_reference_neural_eeg_features.py with the reference
package (not needed here). The inputs are rebuilt (tests/neural_eeg_features_inputs.py)
and checked against the SHA-256 stored with the values.

Each feature is compared per input and level (summary; per channel; per
epoch, matched by start time), within the regression tolerance of
tests/neural_outputs.py. Each comparison first checks every table
generate_all_features returned (check_tables: exactly the reference's bands as
columns, with labels written out here; the rows and dimensions; the summaries
agreeing with the tables they come from). The comparisons (MANIFEST, 170) are
written out here too, independently of the fixture, so that an entry lost from
or added to the fixture fails a test. (Until step 6b a comparison that could
not pass yet was a strict expected failure naming the change it waited for;
since 6b every comparison passes, and that mechanism was removed.)
"""
import collections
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
from scipy import signal

import make_reference_neural_eeg_features as generator
import neural_eeg_features_inputs as inputs
import neural_outputs
from NEURAL_py_EEG import NEURAL_parameters, connectivity_features, generate_all_features, utils

FIXTURE = Path(__file__).parent / "data" / generator.OUTPUT_NAME
REFERENCE = json.loads(FIXTURE.read_text(encoding="utf-8"))
RTOL, ATOL = neural_outputs.RTOL, neural_outputs.ATOL

# The default missing-data rule (params['MISSING_DATA_RULE']), written out: it
# decides how check_tables checks the medians (test_the_missing_data_rule_is_the_default).
MISSING_DATA_RULE = "reference"

LEVELS = ("summary", "per_channel", "epochs")

# ---------------------------------------------------------------------------
# Written out here, independently of the fixture, of NEURAL_parameters and of
# generate_all_features (whose outputs they check)
# ---------------------------------------------------------------------------
SINGLE_CHANNEL_FEATURES = (
    "spectral_power", "spectral_relative_power", "spectral_flatness", "spectral_diff", "spectral_entropy",
    "spectral_edge_frequency", "FD", "amplitude_skew", "amplitude_kurtosis", "amplitude_env_mean",
    "amplitude_env_SD", "rEEG_median", "rEEG_lower_margin", "rEEG_upper_margin", "rEEG_CV", "rEEG_asymmetry")
CONNECTIVITY_FEATURES = ("connectivity_BSI", "connectivity_corr", "connectivity_coh_mean")
IBI_FEATURES = ("IBI_length_max", "IBI_length_median", "IBI_burst_prc", "IBI_burst_number")
CASE_NAMES = ("64 Hz", "256 Hz", "64 Hz with missing samples")
WITH_NAN = "64 Hz with missing samples"


def manifest():
    """Every (input, feature, level) compared: 16 single-channel features at 3
    levels, 3 connectivity features at 2 (they have no per-channel values), on
    each input, and the 4 IBI features' summaries on the 64 Hz inputs only (the
    reference package computes IBI at 64 Hz only; the per-channel IBI values are
    compared in tests/test_burst_detector.py). 170."""
    comparisons = set()
    for case in CASE_NAMES:
        comparisons |= {(case, f, level) for f in SINGLE_CHANNEL_FEATURES for level in LEVELS}
        comparisons |= {(case, f, level) for f in CONNECTIVITY_FEATURES for level in ("summary", "epochs")}
        if case != "256 Hz":
            comparisons |= {(case, f, "summary") for f in IBI_FEATURES}
    return comparisons


MANIFEST = manifest()

DEFAULT_BANDS = {"delta": [0.5, 4], "theta": [4, 7], "alpha": [7, 13], "beta": [13, 30]}


def reference_bands(feature):
    """The reference package's bands of a feature at its defaults."""
    if feature in IBI_FEATURES:
        return {"none": None}
    if feature in ("spectral_edge_frequency", "FD"):
        return {"wide": [0.5, 30]}
    if feature.startswith("rEEG"):
        return {"narrow_wide": [1, 20]}
    return DEFAULT_BANDS


# NEURAL's column label for each band ([low, high] in Hz): written out, not
# generate_all_features.band_edge_label, whose labels these check.
LABELS = {(0.5, 4.0): "05_4", (4.0, 7.0): "4_7", (7.0, 13.0): "7_13", (13.0, 30.0): "13_30",
          (0.5, 30.0): "05_30", (1.0, 20.0): "1_20"}

# The ordinary 16 s epochs, every 4 s, of each input: 1 + (seconds - 16) / 4
# (300 s, 128 s, 192 s); every per-epoch table has one row per ordinary epoch.
ORDINARY_EPOCHS = {"64 Hz": 72, "256 Hz": 29, "64 Hz with missing samples": 45}


def cases():
    """(case, feature, level) for every comparison: plain tests, none an expected failure."""
    params = []
    for case, results in REFERENCE["results"].items():
        for feature, entry in results.items():
            for level in LEVELS:
                if level not in entry:
                    continue
                if level == "per_channel" and feature.startswith("IBI"):
                    # not among the 170: NEURAL's per-channel IBI values are compared with the
                    # reference package's in tests/test_burst_detector.py (check_tables checks their layout)
                    continue
                params.append(pytest.param(case, feature, level, id="%s-%s-%s" % (case, feature, level)))
    return params


# ---------------------------------------------------------------------------
# The fixture itself
# ---------------------------------------------------------------------------
def test_fixture_provenance():
    made_with = REFERENCE["made_with"]
    assert made_with["package"] == "neural_eeg_features" and made_with["version"] == generator.VERSION == "0.6.1"
    assert made_with["module_sha256"] == generator.PINNED_SHA256
    script = Path(generator.__file__).read_bytes().replace(b"\r\n", b"\n")
    assert made_with["generator"] == "tests/make_reference_neural_eeg_features.py"
    assert made_with["generator_sha256"] == hashlib.sha256(script).hexdigest(), \
        "the generator changed since the fixture was made: remake it (see its header)"
    assert set(made_with) >= {"python", "os", "numpy", "scipy", "pandas", "numba"}


@pytest.mark.parametrize("case", list(inputs.CASES))
def test_inputs_are_the_stored_ones(case):
    """The rebuilt input is bit for bit the one the reference values were made from."""
    stored = REFERENCE["inputs"][case]
    rate, seconds, with_nan = inputs.CASES[case]
    x, rate = inputs.make_input(case)
    assert x.shape == (seconds * rate, len(inputs.CHANNELS))
    assert stored["sha256"] == inputs.sha256(x)
    assert (stored["sampling_rate_hz"], stored["seconds"], stored["channels"]) == (rate, seconds, inputs.CHANNELS)
    assert stored["seed"] == inputs.synthetic_edf.SEED
    assert [tuple(p) for p in stored["channel_pairs"]] == inputs.PAIRS
    assert bool(stored["nan_runs_seconds"]) == with_nan == bool(np.isnan(x).any())


def test_the_pairs_are_neural_s():
    """The reference package was given the left/right pairs NEURAL finds."""
    labels = np.array(inputs.CHANNELS)
    ipairs = connectivity_features.channel_hemisphere_pairs(labels)
    assert [(labels[a], labels[b]) for a, b in ipairs.T] == inputs.PAIRS


def test_fixture_settings_are_the_reference_defaults():
    """The settings the values were made with: the reference package's
    defaults (its docs/definitions.md, "Processing defaults")."""
    config = REFERENCE["config"]
    assert (config["epoch_seconds"], config["overlap_percent"], config["max_nan_percent"]) == (16, 75, 20)
    assert config["bands"] == {"delta": [0.5, 4], "theta": [4, 7], "alpha": [7, 13], "beta": [13, 30]}
    assert config["spectral"] == {"method": "psd", "window_seconds": 4, "overlap_percent": 75,
                                  "window": "blackmanharris", "n_fft": 4096, "edge_fraction": 0.95}
    assert config["connectivity"] == {"method": "psd", "window_seconds": 4, "overlap_percent": 75,
                                      "window": "blackmanharris", "n_fft": 4096, "threshold": "analytic",
                                      "alpha": 0.05, "surrogate_iterations": 500, "seed": 0}
    assert config["reeg_bands"] == {"narrow_wide": [1, 20]} and config["amplitude_bands"] is None
    assert config["reeg"] == {"window_seconds": 2, "overlap_percent": 0, "window": "rect", "log_linear": False,
                              "summary_seconds": 128, "summary_overlap_percent": 50}
    assert config["fractal"] == {"method": "higuchi", "k_max": 6, "bands": {"wide": [0.5, 30]}}
    for case, stored in REFERENCE["inputs"].items():
        expected = [f for f in NEURAL_parameters.SUPPORTED_FEATURES if case != "256 Hz" or not f.startswith("IBI")]
        assert stored["features"] == expected == list(REFERENCE["results"][case])


def test_the_missing_data_rule_is_the_default():
    assert NEURAL_parameters.NEURAL_parameters()["MISSING_DATA_RULE"] == MISSING_DATA_RULE


COMPARISON_TEST = "test_matches_the_reference_package"
NOT_PLAIN = {"skip", "skipif", "xfail"}  # marks that would let a comparison not run, or not count


def comparison_items(items):
    """The items of test_matches_the_reference_package (this file) among items."""
    here = Path(__file__).resolve()
    return [item for item in items
            if getattr(item, "originalname", None) == COMPARISON_TEST and Path(item.path).resolve() == here]


def test_the_scoreboard_is_the_170_comparisons(request, collected_items):
    """What pytest actually collected of test_matches_the_reference_package
    (every item, before -k, -m or --deselect leave any out; in a pytest-xdist
    worker too): exactly the 170 comparisons of MANIFEST, by id and by value,
    each once, none marked skip, skipif or xfail (each must run and pass); and
    all 170 in the final selection of this run (request.session.items, after
    -k, -m and --deselect). A comparison lost from the fixture, from cases() or
    from the parametrize decorator, one too many, one marked, or one
    deselected, fails here. Run alone by node id, it skips."""
    items = comparison_items(collected_items)
    if not items and any("::" in arg for arg in request.config.args):
        pytest.skip("the comparisons were not collected: the node ids given select other tests")
    assert len(MANIFEST) == 170
    expected = {"%s-%s-%s" % comparison: comparison for comparison in MANIFEST}
    ids = [item.callspec.id if hasattr(item, "callspec") else item.name for item in items]
    twice = sorted(i for i, n in collections.Counter(ids).items() if n > 1)
    missing, extra = sorted(set(expected) - set(ids)), sorted(set(ids) - set(expected))
    assert len(items) == 170 and not twice and not missing and not extra,         "%d collected; twice: %s; not collected: %s; not in MANIFEST: %s" % (len(items), twice, missing, extra)
    for item in items:
        values = tuple(item.callspec.params[name] for name in ("case", "feature", "level"))
        assert values == expected[item.callspec.id], (item.callspec.id, values)
    marked = sorted(item.callspec.id for item in items if {m.name for m in item.iter_markers()} & NOT_PLAIN)
    assert not marked, "comparisons marked skip, skipif or xfail: %s" % marked
    selected = {item.nodeid for item in comparison_items(request.session.items)}
    deselected = sorted(item.callspec.id for item in items if item.nodeid not in selected)
    assert not deselected, (
        "%d scoreboard comparisons were deselected (-k/-m/--deselect); run without filters, or deselect "
        "this guard too: %s" % (len(deselected), deselected[:5] + (["..."] if len(deselected) > 5 else [])))


def test_reference_bands_are_the_defaults():
    """Each stored feature has exactly the reference package's default bands
    (no band more or fewer), and NEURAL's label for each is written out."""
    for case, results in REFERENCE["results"].items():
        for feature, entry in results.items():
            assert entry["bands"] == reference_bands(feature), (case, feature, entry["bands"])
            if entry["bands"] != {"none": None}:
                assert all((float(low), float(high)) in LABELS for low, high in entry["bands"].values())


# ---------------------------------------------------------------------------
# This repository's NEURAL at its defaults
# ---------------------------------------------------------------------------
def neural_getter():
    """get(case, feature): generate_all_features at the defaults (params=None),
    one call per feature (feats_per_epochs holds only the last feature of a
    call), each computed once. An error of generate_all_features fails the
    comparison."""
    computed = {}

    def get(case, feature):
        if (case, feature) not in computed:
            x, rate = inputs.make_input(case)
            data = {"eeg_data": pd.DataFrame(x, columns=inputs.CHANNELS), "Fs": rate,
                    "ch_labels": list(inputs.CHANNELS)}
            with warnings.catch_warnings(), contextlib.redirect_stdout(io.StringIO()):
                warnings.simplefilter("ignore")
                computed[case, feature] = generate_all_features.generate_all_features(
                    copy.deepcopy(data), feat_set=[feature])
        return computed[case, feature]

    return get


@pytest.fixture(scope="module")
def neural():
    return neural_getter()


def column_names(feature, entry):
    """NEURAL's column for each of the reference's bands, in its order (the
    labels written out: LABELS; a band without one is an error)."""
    if entry["bands"] == {"none": None}:
        return [feature + "__05_30"]  # IBI: NEURAL names its single value after [0.5, 30]
    return [feature + "__" + LABELS[float(low), float(high)] for low, high in entry["bands"].values()]


def epoch_rows(starts, rate):
    """The rows of NEURAL's per-epoch outputs (one per ordinary epoch) that
    start at the reference's epoch start times."""
    params = NEURAL_parameters.NEURAL_parameters()
    hop = utils.gen_epoch_window(params["EPOCH_OVERLAP"], params["EPOCH_LENGTH"], "rect", rate)[0]
    rows = [int(round(start * rate / hop)) for start in starts]
    assert all(abs(row * hop / rate - start) < 1e-9 for row, start in zip(rows, starts)), \
        "NEURAL has no epoch starting at the reference's start times %s (hop %s samples)" % (starts[:3], hop)
    return rows


def close(new, expected, what):
    """The values within the tolerance, NaN in the same places. Shapes must be
    equal."""
    new, expected = np.asarray(new, dtype=float), neural_outputs.to_array(expected)
    assert new.shape == expected.shape, "%s: shape %s, reference %s" % (what, new.shape, expected.shape)
    np.testing.assert_allclose(new, expected, rtol=RTOL, atol=ATOL, equal_nan=True, err_msg=what)


def same(new, expected, what):
    """Two of NEURAL's outputs that hold the same numbers (a median and a
    nanmedian of the same values can differ in their last bit between NumPy
    builds)."""
    np.testing.assert_allclose(np.asarray(new, dtype=float), np.asarray(expected, dtype=float), rtol=1e-12, atol=0,
                               equal_nan=True, err_msg=what)


def finite_median(values, axis):
    """The median of the finite values of values along axis, NaN where there
    are none: the reference package's median (_numeric.median), written out
    here for the checks of the reference missing-data rule."""
    values = np.moveaxis(np.asarray(values, dtype=float), axis, -1)
    rows = values.reshape(-1, values.shape[-1])
    medians = [np.median(row[np.isfinite(row)]) if np.isfinite(row).any() else np.nan for row in rows]
    return np.array(medians).reshape(values.shape[:-1])


def check_tables(out, feature, columns, n_channels, n_epochs, rule=MISSING_DATA_RULE):
    """Every table that generate_all_features returned for this one feature:
    exactly its columns, rows and dimensions (columns, n_channels and n_epochs
    from the caller, written out), and the summaries agreeing with the tables
    they come from, by the medians of the missing-data rule the call used
    (rule; default: the default's). Raises AssertionError."""
    per_epochs, names, feat_st, median_ch, median_all = out
    # the complete set of bands: exactly the reference's, no more, no fewer
    assert names == columns, "NEURAL's columns %s, the reference's bands %s" % (names, columns)
    assert list(median_all.columns) == columns and median_all.shape == (1, len(columns)), \
        "feats_median_all: %s, columns %s" % (median_all.shape, list(median_all.columns))
    assert list(median_ch.columns) == columns and median_ch.shape == (n_epochs, len(columns)), \
        "feats_median_ch: %s, columns %s; %d epochs" % (median_ch.shape, list(median_ch.columns), n_epochs)
    assert list(feat_st) == [feature], "feat_st holds %s" % list(feat_st)
    summary = np.asarray(feat_st[feature], dtype=float)
    assert summary.shape == (len(columns),), "feat_st[%r]: shape %s" % (feature, summary.shape)
    same(summary, median_all.to_numpy(dtype=float)[0], "feat_st and feats_median_all")
    epoch_table = median_ch.to_numpy(dtype=float)
    group = feature.split("_")[0]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)  # all-NaN slices
        if group == "IBI":
            assert np.isnan(epoch_table).all(), "IBI per epoch: NEURAL has none"
            if rule == "original":
                assert np.size(per_epochs) == 0, "feats_per_epochs for %s: shape %s" % (feature, np.shape(per_epochs))
                return
            # with the reference rule each channel's value for the whole recording (one "epoch"),
            # and the summary the median of the finite ones
            values = np.asarray(per_epochs, dtype=float)
            assert values.shape == (n_channels, 1, len(columns)), "feats_per_epochs for %s: shape %s" % (
                feature, values.shape)
            same(summary, finite_median(values[:, 0, :], 0), "feat_st and the channels of feats_per_epochs")
        elif group == "connectivity":
            assert np.size(per_epochs) == 0, "feats_per_epochs for %s: shape %s" % (feature, np.shape(per_epochs))
            if rule == "reference":  # the summary: the median of the finite per-epoch values
                same(summary, finite_median(epoch_table, 0), "feat_st and the epochs of feats_median_ch")
            else:  # the summary: the median of the per-epoch values, NaN epochs left out
                same(summary, np.nanmedian(epoch_table, axis=0), "feat_st and the epochs of feats_median_ch")
        else:
            cube = np.asarray(per_epochs, dtype=float)
            assert cube.shape == (n_channels, n_epochs, len(columns)), \
                "feats_per_epochs: %s; %d channels, %d epochs, %d bands" % (cube.shape, n_channels, n_epochs,
                                                                          len(columns))
            if rule == "reference":
                # the reference missing-data rule: every median of the finite values only, per epoch
                # over the channels, and over the channels of each channel's median over its epochs
                same(epoch_table, finite_median(cube, 0), "feats_median_ch and feats_per_epochs")
                same(summary, finite_median(finite_median(cube, 1), 0), "feat_st and feats_per_epochs")
                return
            # per epoch: the median over the channels (np.median: NaN when a channel is)
            assert np.array_equal(epoch_table, np.median(cube, axis=0), equal_nan=True), \
                "feats_median_ch is not the median over the channels of feats_per_epochs"
            # summary: the median over the channels of each channel's median over its epochs
            same(summary, np.nanmedian(np.nanmedian(cube, axis=1), axis=0), "feat_st and feats_per_epochs")


@pytest.mark.parametrize("case, feature, level", cases())
def test_matches_the_reference_package(case, feature, level, neural):
    check(case, feature, level, neural(case, feature))


def check(case, feature, level, out, rule=MISSING_DATA_RULE):
    """One comparison of NEURAL's outputs (out, a generate_all_features call
    for this feature alone, with the missing-data rule rule) with the
    reference values."""
    entry = REFERENCE["results"][case][feature]
    per_epochs, names, feat_st, median_ch, median_all = out
    columns = column_names(feature, entry)
    check_tables(out, feature, columns, len(inputs.CHANNELS), ORDINARY_EPOCHS[case], rule)
    bands = list(entry["bands"])
    band_index = [names.index(c) for c in columns]  # one feature per call: its bands in NEURAL's order

    if level == "summary":
        close(median_all[columns].to_numpy(dtype=float)[0], [entry["summary"][b] for b in bands], "summary")
        return

    rate = inputs.CASES[case][0]
    if level == "per_channel":
        values = np.asarray(per_epochs, dtype=float)
        assert values.ndim == 3 and values.shape[0] == len(inputs.CHANNELS), "per-channel values %s" % (values.shape,)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)  # all-NaN channels
            per_channel = np.nanmedian(values, axis=1)  # NEURAL's median over epochs, per channel
        close(per_channel[:, band_index].T, [entry["per_channel"][b] for b in bands], "per channel")
        return

    epochs = entry["epochs"]
    rows = epoch_rows(epochs["start_seconds"], rate)
    if feature.startswith("connectivity"):
        values = median_ch[columns].to_numpy(dtype=float)  # [epoch][band]
        others = np.delete(values, rows, axis=0)
        close(values[rows].T, [epochs["values"][b] for b in bands], "per epoch")
        n_rows = values.shape[0]
    else:
        values = np.asarray(per_epochs, dtype=float)  # [channel][epoch][band]
        others = np.delete(values, rows, axis=1)
        close(np.moveaxis(values[:, rows][:, :, band_index], 2, 0), [epochs["values"][b] for b in bands], "per epoch")
        n_rows = values.shape[1]
    if epochs["duration_seconds"] == NEURAL_parameters.NEURAL_parameters()["EPOCH_LENGTH"]:
        assert n_rows == len(rows), "NEURAL has %d epochs, the reference %d" % (n_rows, len(rows))
    else:  # rEEG's own windows, in the rows of the ordinary epochs that start with them
        assert np.isnan(others).all(), "rows between the reference's windows must be NaN"


# ---------------------------------------------------------------------------
# The reference package's feature filter, written out independently
# ---------------------------------------------------------------------------
def reference_style_bandpass(x, rate, low, high):
    """The reference package's feature filter, written out (its
    _numeric.bandpass): NaN set to 0, a Tukey taper (alpha 0.05) over the
    whole recording, a zero-phase Butterworth band-pass of design order 21 in
    second-order sections, NaN restored."""
    missing = np.isnan(x)
    if missing.all():
        return np.full_like(x, np.nan)
    y = np.where(missing, 0, x) * signal.windows.tukey(len(x), alpha=0.05)
    y = signal.sosfiltfilt(signal.butter(21, (low, high), btype="bandpass", fs=rate, output="sos"), y)
    y[missing] = np.nan
    return y


def assert_same_bits(new, expected):
    """Equal bit for bit: the same dtype, shape and bytes (so also the sign of
    zeros and the payload of NaN, which assert_array_equal does not tell apart)."""
    new, expected = np.asarray(new), np.asarray(expected)
    assert new.dtype == expected.dtype and new.shape == expected.shape
    assert np.ascontiguousarray(new).tobytes() == np.ascontiguousarray(expected).tobytes(),         "%d of %d values differ in their bits" % (int((new.view(np.uint64) != expected.view(np.uint64)).sum()), new.size)


@pytest.mark.parametrize("case", list(inputs.CASES))
def test_the_filter_is_the_written_out_one(case):
    """utils.bandpass_recording, which NEURAL's amplitude, FD, rEEG and
    connectivity_corr use at the defaults (step 4), equals the written-out
    definition bit for bit, on every channel of each input and the six bands of
    the defaults. (Before step 4, this test emulated the filter for rEEG.)"""
    x, rate = inputs.make_input(case)
    for channel in range(x.shape[1]):
        for band in [(0.5, 4), (4, 7), (7, 13), (13, 30), (0.5, 30), (1, 20)]:
            assert_same_bits(utils.bandpass_recording(x[:, channel], rate, *band),
                             reference_style_bandpass(x[:, channel], rate, *band))
