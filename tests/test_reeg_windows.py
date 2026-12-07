"""rEEG on its own summary windows, as neural_eeg_features 0.6.1 (the reference
package; its reeg.range_summary_windows and extraction._validate_recording_settings),
and its log-linear scaling (reeg.range_trace).

The windows, counts, minimum lengths and scaled values below were recorded
from the reference package 0.6.1 on the same lengths and arrays (it is not
needed to run these tests). With the defaults (2 s rectangular range windows,
128 s summary windows with 50 % overlap) a window holds 64 range windows;
window k starts at sample k * step.

Synthetic data only.
"""
import contextlib
import io
import warnings

import numpy as np
import pandas as pd
import pytest

from NEURAL_py_EEG import (IBI_features, NEURAL_parameters, generate_all_features, preprocessing_EEG, rEEG,
                          spectral_features, utils)

# (rate, samples, windows, step in samples, range windows per window): 0
# windows means the reference raises "Recording is shorter than one rEEG
# summary window". Lengths: 127.99 s, 128 s (int(128 * rate) samples) and
# one sample less, + one step - 1 sample, + one step, + two steps + 17
# samples, 300 s, 300.5 s, 1000 s and 3600 s.
REFERENCE_WINDOWS = [
    (64, 8191, 0, None, None),
    (64, 8192, 1, 0, 64),
    (64, 12287, 1, 0, 64),
    (64, 12288, 2, 4096, 64),
    (64, 16401, 3, 4096, 64),
    (64, 19200, 3, 4096, 64),
    (64, 19232, 3, 4096, 64),
    (64, 64000, 14, 4096, 64),
    (64, 230400, 55, 4096, 64),
    (256, 32765, 0, None, None),
    (256, 32767, 0, None, None),
    (256, 32768, 1, 0, 64),
    (256, 49151, 1, 0, 64),
    (256, 49152, 2, 16384, 64),
    (256, 65553, 3, 16384, 64),
    (256, 76800, 3, 16384, 64),
    (256, 76928, 3, 16384, 64),
    (256, 256000, 14, 16384, 64),
    (256, 921600, 55, 16384, 64),
    (63.93, 8182, 0, None, None),
    (63.93, 8183, 1, 0, 64),
    (63.93, 12246, 2, 4064, 64),
    (63.93, 12247, 2, 4064, 64),
    (63.93, 16328, 3, 4064, 64),
    (63.93, 19179, 3, 4064, 64),
    (63.93, 19210, 3, 4064, 64),
    (63.93, 63930, 14, 4064, 64),
    (63.93, 230148, 55, 4064, 64),
]

# At 0 % summary overlap (reference: the last window holds the remaining range
# windows, and a recording shorter than 128 s has one shorter window):
# (rate, samples, window starts, range windows per window).
REFERENCE_WINDOWS_NO_OVERLAP = [
    (64, 19200, [0, 8192, 16384], [64, 64, 22]),
    (64, 12800, [0, 8192], [64, 36]),
    (64, 8192, [0], [64]),
    (64, 6400, [0], [50]),
    (63.93, 19179, [0, 8128, 16256], [64, 64, 23]),
    (63.93, 12786, [0, 8128], [64, 36]),
    (63.93, 8183, [0], [64]),
    (63.93, 6393, [0], [50]),
]


def range_size(rate):
    return int(np.floor(2 * rate))  # 2 s range windows, hop = length (rectangular, no overlap)


@pytest.mark.parametrize("rate, n, count, step, values", REFERENCE_WINDOWS,
                         ids=["%g Hz %d" % case[:2] for case in REFERENCE_WINDOWS])
def test_windows_are_the_reference_package_s(rate, n, count, step, values):
    params = NEURAL_parameters.NEURAL_parameters()
    error = generate_all_features.reeg_length_error(n, rate, params)
    if count == 0:
        assert isinstance(error, ValueError) and "shorter than one rEEG window" in str(error)
        return
    assert error is None
    length = (values - 1) * range_size(rate) + range_size(rate)
    assert generate_all_features.reeg_windows(n, rate, params) == [(k * step, k * step + length)
                                                                    for k in range(count)]


@pytest.mark.parametrize("rate, n, starts, values", REFERENCE_WINDOWS_NO_OVERLAP,
                         ids=["%g Hz %d" % case[:2] for case in REFERENCE_WINDOWS_NO_OVERLAP])
def test_windows_without_overlap_are_the_reference_package_s(rate, n, starts, values):
    params = NEURAL_parameters.NEURAL_parameters()
    params["rEEG"]["EPOCH_OVERLAP"] = 0
    assert generate_all_features.reeg_length_error(n, rate, params) is None
    assert generate_all_features.reeg_windows(n, rate, params) == [
        (start, start + v * range_size(rate)) for start, v in zip(starts, values)]


@contextlib.contextmanager
def recorded_windows(monkeypatch):
    """main_rEEG replaced by a stand-in that records the first sample and
    length of each window it is given, and returns the first sample. (With
    the default filter since step 4 it also gets the window's filtered
    samples, cut from the same place: the same length.)"""
    calls = []

    def stand_in(x, Fs, feat_name, params=None, filtered=None):
        assert filtered is None or all(len(band) == len(x) for band in filtered)
        calls.append((float(x[0]), len(x)))
        return np.array([x[0]])

    monkeypatch.setattr(rEEG, "main_rEEG", stand_in)
    yield calls


def run(n, rate, feat_set, params=None):
    """generate_all_features on one channel holding its sample index."""
    data = {"eeg_data": pd.DataFrame({"C3_O1": np.arange(n, dtype=float)}), "Fs": rate, "ch_labels": ["C3_O1"]}
    with warnings.catch_warnings(), contextlib.redirect_stdout(io.StringIO()):
        warnings.simplefilter("ignore")
        return generate_all_features.generate_all_features(data, feat_set=feat_set, params=params)


@pytest.mark.parametrize("rate, n", [(64, 19200), (256, 49152), (63.93, 19179)])
def test_generate_all_features_uses_these_windows_in_these_rows(rate, n, monkeypatch):
    """The windows given to main_rEEG are reeg_windows', and each value goes
    to the row of the ordinary epoch starting with its window, or else the
    last one starting before it (63.93 Hz); the other rows are NaN."""
    params = NEURAL_parameters.NEURAL_parameters()
    windows = generate_all_features.reeg_windows(n, rate, params)
    with recorded_windows(monkeypatch) as calls:
        per_epochs, names, feat_st, median_ch, median_all = run(n, rate, ["rEEG_median"])
    assert calls == [(float(start), stop - start) for start, stop in windows]
    hop = utils.gen_epoch_window(params["EPOCH_OVERLAP"], params["EPOCH_LENGTH"], "rect", rate)[0]
    n_rows = generate_all_features.epoch_count(n, rate, params["EPOCH_LENGTH"], params["EPOCH_OVERLAP"])
    values = np.asarray(per_epochs, dtype=float)[0, :, 0]
    assert values.shape == (n_rows,) and median_ch.shape == (n_rows, 1)
    rows = np.flatnonzero(~np.isnan(values))
    assert values[rows].tolist() == [float(start) for start, stop in windows]  # in order, each once
    for row, (start, stop) in zip(rows, windows):
        assert row * hop <= start and (start < (row + 1) * hop or row == n_rows - 1)
    exact = [row * hop == start for row, (start, stop) in zip(rows, windows)]
    # the same start at whole-number rates; at 63.93 Hz only the first window's (0)
    assert exact == ([True] * len(windows) if rate != 63.93 else [True] + [False] * (len(windows) - 1))
    np.testing.assert_array_equal(median_ch.to_numpy()[:, 0], values)


def settings(epochs=(64, 50), reeg=(128, 50)):
    params = NEURAL_parameters.NEURAL_parameters()
    params["EPOCH_LENGTH"], params["EPOCH_OVERLAP"] = epochs
    params["rEEG"]["EPOCH_LENGTH"], params["rEEG"]["EPOCH_OVERLAP"] = reeg
    return params


@pytest.mark.parametrize("rate, seconds, epochs, reeg, rows, n_rows", [
    (64, 300, (16, 75), (128, 50), [0, 16, 32], 72),  # the defaults
    (256, 300, (16, 75), (128, 50), [0, 16, 32], 72),
    (63.93, 300, (16, 75), (128, 50), [0, 15, 31], 71),  # starts 0, 4064, 8128; an epoch every 256 samples
    (64, 300, (64, 50), (128, 50), [0, 2, 4], 8),  # the original NEURAL's ordinary epochs
    (63.93, 300, (64, 50), (128, 50), [0, 1, 3], 8),
    # without overlap the rEEG windows start at 0, 128 and 256 s; no ordinary 64 s
    # epoch starts at 256 s or later, so the last one (224 s) holds the third
    (64, 300, (16, 75), (128, 0), [0, 32, 64], 72),
    (64, 300, (64, 50), (128, 0), [0, 4, 7], 8),
    (64, 300, (16, 75), (None, None), list(range(72)), 72),  # rEEG on the ordinary epochs
    (64, 300, (64, 50), (None, None), list(range(8)), 8),
])
def test_rows_of_the_rEEG_values(rate, seconds, epochs, reeg, rows, n_rows, monkeypatch):
    """The row of the ordinary epoch with the same start, else of the last
    one starting before it."""
    with recorded_windows(monkeypatch):
        values = np.asarray(run(int(seconds * rate), rate, ["rEEG_median"], settings(epochs, reeg))[0], dtype=float)
    assert values.shape == (1, n_rows, 1)
    assert np.flatnonzero(~np.isnan(values[0, :, 0])).tolist() == rows


def test_default_rows_without_passing_settings(monkeypatch):
    """The first case above, with the settings not passed."""
    with recorded_windows(monkeypatch):
        values = np.asarray(run(19200, 64, ["rEEG_median"])[0], dtype=float)
    assert values.shape == (1, 72, 1) and np.flatnonzero(~np.isnan(values[0, :, 0])).tolist() == [0, 16, 32]


# (seconds at 64 Hz, ordinary epochs, rEEG windows, the collision, the grid)
SHARED_ROWS = {
    # the rEEG step (64 s) is longer than the hop (48 s), but there is one complete ordinary epoch
    "last complete epoch": (192, (192, 75), (128, 50),
                            "starting at 0 s, 64 s share row 0 of feats_median_ch and feats_per_epochs (the ordinary "
                            "epoch starting at 0 s; 1 of 1 rows are shared)", "1 complete, one every 48 s"),
    # only the last row is shared: the epochs start at 0 and 48 s, the windows at 0, 64 and 128 s
    "last row only": (256, (192, 75), (128, 50),
                      "starting at 64 s, 128 s share row 1 of feats_median_ch and feats_per_epochs (the ordinary "
                      "epoch starting at 48 s; 1 of 2 rows are shared)", "2 complete, one every 48 s"),
    # the ordinary hop (64 s) is longer than the rEEG step (32 s)
    "ordinary hop too long": (300, (64, 0), (64, 50),
                              "starting at 0 s, 32 s share row 0 of feats_median_ch and feats_per_epochs (the "
                              "ordinary epoch starting at 0 s; 4 of 4 rows are shared)", "4 complete, one every 64 s"),
    # many windows in a row: five are listed
    "many windows": (300, (64, 50), (8, 50),
                     "starting at 0 s, 4 s, 8 s, 12 s, 16 s and 3 more share row 0 of", "8 complete, one every 32 s"),
}


@pytest.mark.parametrize("name", list(SHARED_ROWS))
def test_windows_sharing_a_row_raise(name, monkeypatch):
    """A row holds one rEEG value: the error, before any feature is computed,
    says which windows share which row, and names both pairs of settings."""
    seconds, epochs, reeg, collision, grid = SHARED_ROWS[name]
    calls = []
    monkeypatch.setattr(rEEG, "main_rEEG", lambda *args, **kwargs: calls.append(args))
    monkeypatch.setattr(spectral_features, "main_spectral", lambda *args, **kwargs: calls.append(args))
    with pytest.raises(ValueError) as error:
        run(seconds * 64, 64, ["spectral_power", "rEEG_median"], settings(epochs, reeg))
    message = str(error.value)
    assert collision in message and grid in message
    assert "(params['EPOCH_LENGTH'] = %g s, ['EPOCH_OVERLAP'] = %g %%:" % epochs in message
    assert "(params['rEEG']['EPOCH_LENGTH'] = %g s, ['EPOCH_OVERLAP'] = %g %%)" % reeg in message
    assert calls == []


def test_a_shared_row_only_matters_to_rEEG():
    assert run(192 * 64, 64, ["spectral_power"], settings((192, 75)))[3].shape[0] == 1


@pytest.mark.parametrize("key, value", [
    ("EPOCH_LENGTH", value) for value in (0, -1, -128, float("nan"), float("inf"), float("-inf"))
] + [
    ("EPOCH_OVERLAP", value) for value in (100, 150, 99.5, -50, -0.1, float("nan"), float("inf"), float("-inf"))
])
def test_invalid_window_settings_raise_naming_the_key(key, value, monkeypatch):
    """The reference package's limits (config._window): a finite length above
    0 s, an overlap from 0 to 99 %. Checked before the window arithmetic (100 %
    gave ZeroDivisionError, -50 % gave output). As for every group's settings,
    only a request for an rEEG feature is affected."""
    params = NEURAL_parameters.NEURAL_parameters()
    params["rEEG"][key] = value
    message = r"^params\['rEEG'\]\['%s'\] must be" % key
    with pytest.raises(ValueError, match=message):
        run(19200, 64, ["rEEG_median"], params)
    assert run(19200, 64, ["spectral_power"], params)[1][0] == "spectral_power__05_4"
    monkeypatch.setattr(utils, "gen_epoch_window", None)  # the window arithmetic must not be reached
    with pytest.raises(ValueError, match=message):
        generate_all_features.reeg_windows(19200, 64, params)


@pytest.mark.parametrize("length, overlap", [(128, 0), (128, 99), (128, 0.5), (2, 0), (np.int64(128), np.float64(50))])
def test_valid_window_settings_are_accepted(length, overlap):
    assert generate_all_features.reeg_windows(19200, 64, settings(reeg=(length, overlap)))


def test_a_mostly_missing_window():
    """70 of a window's 128 s missing (54.7 %): at the defaults (the reference
    package's missing-data rule, since 5b) rEEG has no threshold and the
    window has a value (the reference package's on this input:
    78.98313015747644); the original rule's 50 % skips it (NaN), as the
    original NEURAL. (Also tests/test_missing_data.py,
    test_a_mostly_missing_rEEG_window.)"""
    x = np.random.default_rng(5).normal(scale=20, size=(192 * 64, 1))[:, 0]
    x[10 * 64:80 * 64] = np.nan
    data = {"eeg_data": pd.DataFrame({"C3_O1": x}), "Fs": 64, "ch_labels": ["C3_O1"]}
    original = settings()
    original["MISSING_DATA_RULE"], original["EPOCH_IGNORE_PRC_NANS"] = "original", 50
    with warnings.catch_warnings(), contextlib.redirect_stdout(io.StringIO()):
        warnings.simplefilter("ignore")
        values = generate_all_features.generate_all_features(data, feat_set=["rEEG_median"], params=settings())[0]
        old = generate_all_features.generate_all_features(data, feat_set=["rEEG_median"], params=original)[0]
    # windows at 0 and 64 s
    np.testing.assert_allclose(values[0, 0, 0], 78.98313015747644, rtol=1e-9)
    assert np.isnan(old[0, 0, 0])
    assert np.isfinite(values[0, 2, 0]) and values[0, 2, 0] == old[0, 2, 0]


@pytest.mark.parametrize("length, overlap", [(128, None), (None, 50)])
def test_both_rEEG_window_settings_or_neither(length, overlap):
    params = NEURAL_parameters.NEURAL_parameters()
    params["rEEG"]["EPOCH_LENGTH"], params["rEEG"]["EPOCH_OVERLAP"] = length, overlap
    with pytest.raises(ValueError, match="must both be numbers .* or both None"):
        run(19200, 64, ["rEEG_median"], params)


@pytest.mark.parametrize("feat_set, seconds, message, rows, columns", [
    (["spectral_power"], 16, "shorter than one analysis epoch", 1, 4),
    (["amplitude_env_mean", "FD", "connectivity_BSI"], 16, "shorter than one analysis epoch", 1, 9),
    (["rEEG_median"], 128, "shorter than one rEEG window", None, 1),
    (["spectral_power", "rEEG_median"], 128, "shorter than one rEEG window", None, 5),
    (None, 128, "shorter than one rEEG window", None, 59),
], ids=["spectral", "amplitude, FD, connectivity", "rEEG", "spectral and rEEG", "all features"])
@pytest.mark.parametrize("rate, rows_of_128_s", [(64, 29), (63.93, 28)])  # (8183 - 1022) // 256 + 1 = 28
def test_minimum_recording_length_at_the_defaults(rate, rows_of_128_s, feat_set, seconds, message, rows, columns):
    """16 s without rEEG features, 128 s with them (and so for a default
    call): floor(seconds * rate) samples work, one sample less raises. A
    default call at 63.93 Hz raises the bundled burst detector's 64 Hz error
    first (its IBI features, step 6b); with the original missing-data rule as
    before."""
    n = int(seconds * rate)
    params = None
    if feat_set is None and rate != 64:
        for samples in (n - 1, n):
            with pytest.raises(ValueError, match="^IBI burst detection requires EEG sampled at exactly 64 Hz"):
                run(samples, rate, feat_set)
        params = NEURAL_parameters.NEURAL_parameters()
        params["MISSING_DATA_RULE"] = "original"
    with pytest.raises(ValueError, match=message):
        run(n - 1, rate, feat_set, params)
    per_epochs, names, feat_st, median_ch, median_all = run(n, rate, feat_set, params)
    assert median_ch.shape == (rows or rows_of_128_s, columns) and len(names) == columns


def test_short_recordings():
    """100 s at 64 Hz: an rEEG feature (and so the default call) raises the
    rEEG error before any feature is computed; other features and IBI-only
    requests are unaffected; with rEEG on the ordinary epochs (both window
    settings None, the original NEURAL) rEEG needs only one ordinary epoch."""
    n = 100 * 64
    for feat_set in (["rEEG_median"], None):
        with pytest.raises(ValueError, match=r"Recording is shorter than one rEEG window: 6400 samples \(100 s at "
                                             r"64 Hz\); the rEEG features need 8192 samples"):
            run(n, 64, feat_set)
    assert run(n, 64, ["spectral_power"])[1][0] == "spectral_power__05_4"
    assert run(n, 64, ["IBI_burst_prc"])[1] == ["IBI_burst_prc__05_30"]
    params = NEURAL_parameters.NEURAL_parameters()
    params["rEEG"]["EPOCH_LENGTH"] = params["rEEG"]["EPOCH_OVERLAP"] = None
    assert run(n, 64, ["rEEG_median"], params)[1] == ["rEEG_median__1_20"]


def test_short_recording_raises_before_any_feature(monkeypatch):
    calls = []
    for module, name in ((IBI_features, "main_IBI"), (rEEG, "main_rEEG"), (spectral_features, "main_spectral"),
                         (generate_all_features, "overlap_epochs")):
        monkeypatch.setattr(module, name, lambda *args, **kwargs: calls.append(args))
    with pytest.raises(ValueError, match="shorter than one rEEG window"):
        run(100 * 64, 64, ["IBI_burst_prc", "spectral_power", "rEEG_median"])
    assert calls == []


# ---------------------------------------------------------------------------
# Log-linear scaling
# ---------------------------------------------------------------------------
def ramps(ranges):
    """64 Hz, one 2 s range window (128 samples) per range: a ramp with that
    range (max - min), or all NaN."""
    windows = []
    for r in ranges:
        w = np.linspace(-0.5, 0.5, 128) * (r if np.isfinite(r) else 1.0) + 7.0
        if not np.isfinite(r):
            w[:] = np.nan
        windows.append(w)
    return np.concatenate(windows)


# (ranges, the reference package's scaled range trace)
LOG_LINEAR = {
    "mixed": ([10.0, 50.0, 75.0, 49.0, 200.0, 50.0, 3000.0, 0.5],
              [10.0, 50.0, 55.18229452569118, 49.0, 67.7183820135558, 50.0, 102.33027204263591, 0.5]),
    "a NaN window": ([10.0, float("nan"), 75.0, 50.0], [10.0, np.nan, 55.18229452569118, 50.0]),
    "just above 50": ([np.nextafter(50.0, 100.0), 50.000001, 50.5, 51.0],
                      [50.0, 50.00000025562222, 50.12717628244213, 50.253099576212904]),
    "far above 50": ([100.0, 400.0, 1234.5, 1e6],
                     [58.8591910067779, 76.57757302033367, 90.98133240663508, 176.5775730203337]),
    "below and at 50": ([3.0, 12.5, 49.99, 0.0, 50.0], [3.0, 12.5, 49.99, 0.0, 50.0]),
}


@pytest.mark.parametrize("name", list(LOG_LINEAR))
def test_log_linear_scaling_is_the_reference_package_s(name):
    """Ranges above 50 become 50 * log(range) / log(50); 50 and below stay;
    NaN stays NaN. Equal to the reference package's values (bit for bit on
    the computer that recorded them; within 1e-14 here for other libraries)."""
    ranges, expected = LOG_LINEAR[name]
    x = ramps(ranges)
    off = np.asarray(rEEG.gen_rEEG(x.copy(), 0, 2, "rect", 64, 0), dtype=float)
    on = np.asarray(rEEG.gen_rEEG(x.copy(), 0, 2, "rect", 64, 1), dtype=float)
    np.testing.assert_allclose(on, expected, rtol=1e-14, atol=0, equal_nan=True)
    formula = off.copy()
    high = off > 50
    formula[high] = 50 * np.log(off[high]) / np.log(50)
    np.testing.assert_array_equal(on, formula)
    changed = ~((on == off) | (np.isnan(on) & np.isnan(off)))
    assert np.array_equal(changed, off > 50)  # exactly the ranges above 50 change


@pytest.mark.parametrize("hop_rule", ["reference", "original"])
def test_hamming_end_weights(hop_rule):
    """The end weights of a 'hamm' range window (0.08, symmetric): halved for
    an odd number of samples with the reference hop rule, as
    neural_eeg_features 0.6.1 (reeg.range_trace; its range traces of these
    four equal NEURAL's since step d); with 'original' for 2 and 3 samples only
    (L // 2 == 1), as before step d, when the reference rule did the same. A
    single sample of 100 at the first, then at the last sample of the first
    window, in 20 s: the first range is 100 times that end's weight."""
    for rate, size in ((1.0, 2), (1.5, 3), (63.5, 127), (64, 128)):
        halved = size % 2 == 1 if hop_rule == "reference" else size // 2 == 1
        assert utils.gen_epoch_window(0, 2, "hamm", rate, hop_rule=hop_rule, hop_of="range")[1] == size
        for end in (0, size - 1):
            x = np.zeros(int(20 * rate))
            x[end] = 100.0
            trace = rEEG.gen_rEEG(x, 0, 2, "hamm", rate, False, hop_rule)
            assert trace[0] == pytest.approx(100 * 0.08 * (0.5 if halved else 1), rel=1e-12), (size, end)


def test_ordinary_hamming_epochs_keep_their_end_weights():
    """The odd-size halving of test_hamming_end_weights is for rEEG range
    windows only, as in neural_eeg_features 0.6.1 (reeg.range_trace): an
    ordinary 'hamm' epoch keeps the weights it had before step d with either
    hop rule, its end weights (0.08) halved only for 2 and 3 samples
    (L // 2 == 1). A review's call: 5 samples, both ends 100, so both ends
    give 100 * 0.08 = 8 (not 4), from overlap_epochs of generate_all_features
    and of preprocessing_EEG; and gen_epoch_window's ordinary windows of 2, 3,
    5, 127 and 128 samples."""
    x = np.array([100., 0., 0., 0., 100.])
    expected = np.array([[8., 0., 0., 0., 8.]])
    np.testing.assert_allclose(preprocessing_EEG.overlap_epochs(x, 64, 5 / 64, 0, "hamm")[0], expected, rtol=1e-12)
    for hop_rule in ("reference", "original"):
        np.testing.assert_allclose(generate_all_features.overlap_epochs(x, 64, 5 / 64, 0, "hamm", hop_rule=hop_rule),
                                   expected, rtol=1e-12, err_msg=hop_rule)
        for size in (2, 3, 5, 127, 128):
            window = utils.gen_epoch_window(0, size, "hamm", 1, hop_rule=hop_rule)[2]
            ends = 0.08 * (0.5 if size // 2 == 1 else 1)
            assert window[0] == pytest.approx(ends, rel=1e-12) and window[-1] == pytest.approx(ends, rel=1e-12), (
                hop_rule, size)
