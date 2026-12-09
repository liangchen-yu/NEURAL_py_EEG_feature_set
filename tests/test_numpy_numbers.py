"""NumPy numbers as settings or sampling frequency give the same results as the
equal Python numbers. A NumPy scalar computes in its own type: np.int8(4) * 64
overflows to 0, np.float16(4097) is 4096. They are converted before any
arithmetic (NEURAL_parameters.plain_number), in generate_all_features and in
each function that computes windows. A NumPy RuntimeWarning (overflow) fails.

Synthetic data only.
"""
import contextlib
import copy
import io
import warnings

import numpy as np
import pandas as pd
import pytest

import neural_outputs
from NEURAL_py_EEG import (NEURAL_parameters, amplitude_features, connectivity_features, fd_features,
                           generate_all_features, rEEG, spectral_features, utils)

P, G, S = NEURAL_parameters, generate_all_features, spectral_features
KINDS = [np.int8, np.uint8, np.int16, np.uint16, np.int64, np.float16, np.float32, np.float64, np.longdouble]
LABELS = ["C3_O1", "C4_O2"]
EEG = np.random.default_rng(6).normal(scale=20, size=(130 * 64, 2))


def kinds_of(*values):
    """The NumPy types that hold all these values exactly."""
    return [k for k in KINDS if all(
        (not issubclass(k, np.integer) or (v == int(v) and np.iinfo(k).min <= v <= np.iinfo(k).max))
        and float(k(v)) == v for v in values)]  # (np.float16(0.95) == 0.95 is True)


def strict(call):
    with warnings.catch_warnings(), contextlib.redirect_stdout(io.StringIO()):
        warnings.simplefilter("ignore")
        warnings.filterwarnings("error", message=".*(overflow|invalid value).*", category=RuntimeWarning)
        return call()


def same(a, b):
    """Equal values, exactly, in nested results."""
    if isinstance(a, (tuple, list)):
        assert len(a) == len(b)
        for x, y in zip(a, b):
            same(x, y)
    elif isinstance(a, dict):
        assert list(a) == list(b)
        for key in a:
            same(a[key], b[key])
    elif isinstance(a, pd.DataFrame):
        assert list(a.columns) == list(b.columns)
        np.testing.assert_array_equal(a.to_numpy(dtype=float), b.to_numpy(dtype=float))
    elif isinstance(a, np.ndarray):
        np.testing.assert_array_equal(a, b)
    else:
        assert a == b or (a != a and b != b)


def settings(**changes):
    params = P.NEURAL_parameters()
    for key, value in changes.items():
        group, _, name = key.rpartition("__")
        (params[group] if group else params)[name] = value
    return params


def run(feat_set, params, Fs=64, eeg=EEG):
    data = {"eeg_data": pd.DataFrame(eeg, columns=LABELS), "Fs": Fs, "ch_labels": list(LABELS)}
    return strict(lambda: G.generate_all_features(data, feat_set=feat_set, params=params))


# ---------------------------------------------------------------------------
# The conversion
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("kind", KINDS)
def test_plain_number(kind):
    for value in (kind(4), np.array(kind(4))):
        plain = P.plain_number(value)
        assert plain == 4 and type(plain) is (int if issubclass(kind, np.integer) else float)


@pytest.mark.parametrize("value", [4, 4.5, float("inf"), True, np.True_, None, "PSD", [1, 2], np.array([1, 2]),
                                   np.timedelta64(4, "s")])
def test_other_values_are_kept(value):
    assert P.plain_number(value) is value


def test_plain_settings():
    """Nothing to convert: the same dictionary (a feature function may change
    it, as before). Otherwise a copy, the given one unchanged."""
    params = neural_outputs.original_settings()
    assert P.plain_settings(params) is params
    given = settings(spectral__L_window=np.int8(4), EPOCH_LENGTH=np.float16(16))
    before = copy.deepcopy(given)
    plain = P.plain_settings(given)
    assert plain == settings() and type(plain["spectral"]["L_window"]) is int and type(plain["EPOCH_LENGTH"]) is float
    assert given == before and type(given["spectral"]["L_window"]) is np.int8
    assert plain["spectral"]["freq_bands"] is given["spectral"]["freq_bands"]


# ---------------------------------------------------------------------------
# The two reported cases
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("Fs", [1024, np.int16(1024), np.float16(1024), np.float32(1024)])
@pytest.mark.parametrize("n_fft", [4096, np.int16(4096), np.uint16(4096)])
@pytest.mark.parametrize("feature", ["spectral_flatness", "spectral_diff"])
def test_float16_window_of_exactly_the_fft_length(feature, n_fft, Fs):
    """4 s at 1024 Hz are 4096 samples: accepted. 4097 rounds to 4096 in float16."""
    x = np.random.default_rng(1).normal(size=(17 * 1024, 2))
    new = run([feature], settings(spectral__L_window=np.float16(4), spectral__n_fft=n_fft), Fs, x)
    same(new, run([feature], settings(), 1024, x))
    with pytest.raises(ValueError, match="has 4100 samples"):
        run([feature], settings(spectral__L_window=np.float16(4), spectral__n_fft=n_fft), 1025, x)


@pytest.mark.parametrize("psd", [None, 1])
@pytest.mark.parametrize("kind", KINDS)
def test_int8_window_is_not_empty(kind, psd):
    for rule in P.HOP_RULES:
        hop, size, window = strict(lambda: utils.gen_epoch_window(kind(75), kind(4), "hamm", 64, psd, rule))
        assert (hop, size, len(window)) == (64, 256, 256) and type(hop) is type(size) is int


# ---------------------------------------------------------------------------
# The window helpers, called directly
# ---------------------------------------------------------------------------
# (Fs, length, overlap): results beyond the range of int8 (127), uint8 (255),
# int16 (32767) and uint16 (65535), and of float16's whole numbers (2048)
GRID = [(64, 2, 50), (64, 4, 75), (64, 16, 75), (64, 127, 99), (64, 0.5, 0), (100, 16, 44), (127, 1, 1),
        (255, 16, 75), (256, 128, 50), (256, 4, 75), (1024, 4, 75), (1024, 16, 75), (1024, 32, 99), (1024, 64, 0),
        (63.9375, 16, 75), (2048, 2, 50)]


@pytest.mark.parametrize("Fs, length, overlap", GRID)
def test_helpers_with_numpy_numbers(Fs, length, overlap):
    n = int(150 * Fs)
    x = np.arange(n, dtype=float)

    def results(Fs, length, overlap, n):
        params = settings(EPOCH_LENGTH=length, EPOCH_OVERLAP=overlap)
        reeg = settings(rEEG__EPOCH_LENGTH=length, rEEG__L_window=1,
                        rEEG__EPOCH_OVERLAP=overlap)
        out = [utils.gen_epoch_window(overlap, length, kind, Fs, psd, rule, hop_of)
               for kind in ("rect", "hamm", "hann", "blackmanharris") for psd in (None, 1) for rule in P.HOP_RULES
               for hop_of in (None, "range")]
        out += [G.epoch_count(n, Fs, length, overlap), G.overlap_epochs(x[:20 * int(Fs)], Fs, length, overlap)
                if length <= 16 else 0, str(G.shorter_than_one_epoch(n, Fs, length, overlap)),
                G.get_max_num_epochs(params, n, Fs)]
        if length >= 1 and length != 64:
            out += [G.reeg_windows(n, Fs, reeg), str(G.reeg_length_error(n, Fs, reeg)),
                    str(G.reeg_length_error(5, Fs, reeg))]
        return out + [S.check_fft_length("spectral_diff", {"n_fft": 200000, "L_window": length, "method": "PSD"}, Fs)]

    expected = results(Fs, length, overlap, n)
    count = 0
    for of_settings in kinds_of(length, overlap):
        for of_rate in kinds_of(Fs) + [lambda v: v]:
            same(strict(lambda: results(of_rate(Fs), of_settings(length), of_settings(overlap), np.int64(n))), expected)
            count += 1
    assert count >= 6


@pytest.mark.parametrize("kind", KINDS)
def test_reeg_rows_with_numpy_numbers(kind):
    expected = G.reeg_window_rows([(0, 8192), (4096, 12288), (8192, 16384)], 19200, 64, settings())
    params = settings(EPOCH_LENGTH=kind(16), EPOCH_OVERLAP=kind(75))
    windows = [(np.int16(0), np.int16(8192)), (np.int16(4096), np.int16(12288)), (np.int16(8192), np.int16(16384))]
    assert strict(lambda: G.reeg_window_rows(windows, np.int16(19200), kind(64), params)) == expected == [0, 16, 32]


@pytest.mark.parametrize("kind", [np.int8, np.uint8, np.int16, np.float16, np.float32])
def test_fft_length_check_rejects_the_same_windows(kind):
    for length, n_fft in ((4, 255), (4, 256), (100, 6399), (100, 6400), (2, 127), (2, 128)):
        results = []
        for L_window, Fs in ((length, 64), (kind(length), kind(64))):
            params = {"n_fft": n_fft, "L_window": L_window, "method": "PSD"}
            try:
                results.append(strict(lambda: S.check_fft_length("spectral_diff", params, Fs)))
            except ValueError as error:
                results.append(str(error))
        assert results[0] == results[1] and (results[0] is None) == (64 * length <= n_fft)


@pytest.mark.parametrize("kind", KINDS)
@pytest.mark.parametrize("length", [2, 4, 16])
def test_spectra_called_directly(kind, length):
    x, y = EEG[:2048, 0], EEG[:2048, 1]
    for n_fft in (None, 4096):
        def results(length, overlap, Fs, n_fft):
            group = {"L_window": length, "window_type": "hamm", "overlap": overlap, "method": "PSD", "n_fft": n_fft,
                     "total_freq_bands": [0.5, 30]}
            return [S.gen_STFT(x, length, "hamm", overlap, Fs, 0, n_fft), S.gen_spectrum(x, Fs, group, 1),
                    connectivity_features.gen_cross_spectrum(x, y, Fs, group),
                    connectivity_features.gen_coherence(x, y, Fs, group)]

        same(strict(lambda: results(kind(length), kind(75), kind(64), n_fft and np.int16(n_fft))),
             strict(lambda: results(length, 75, 64, n_fft)))


# ---------------------------------------------------------------------------
# The features
# ---------------------------------------------------------------------------
FEATURES = neural_outputs.non_ibi_features()


@pytest.mark.parametrize("kind", KINDS)
def test_every_feature_with_numpy_settings(kind):
    """Every number of the settings that the type holds exactly, and Fs.
    Not as floats: n_fft and ART_REF_CHECK (exactly 0 or 1, not 1.0)."""
    for make in (P.NEURAL_parameters, neural_outputs.original_settings):
        def converted(node):
            return {k: converted(v) if isinstance(v, dict) else
                    kind(v) if type(v) in (int, float) and kind in kinds_of(v)
                    and not (k in ("n_fft", "ART_REF_CHECK") and issubclass(kind, np.floating)) else v
                    for k, v in node.items()}

        params = converted(make())
        before = copy.deepcopy(params)
        expected = run(FEATURES, make())
        same(run(FEATURES, params, kind(64)), expected)
        assert params == before and type(params["EPOCH_LENGTH"]) is kind  # not changed


MAIN = {"spectral": S.main_spectral, "amplitude": amplitude_features.main_amplitude, "rEEG": rEEG.main_rEEG,
        "FD": fd_features.main_fd}


@pytest.mark.parametrize("kind", [np.int8, np.uint8, np.float16, np.float32])
@pytest.mark.parametrize("feature", FEATURES)
def test_feature_functions_called_directly(feature, kind):
    group = feature.split("_")[0]
    plain, given = (P.NEURAL_parameters()[group] for _ in range(2))
    for key in ("L_window", "overlap", "qmax"):
        if key in given:
            given[key] = kind(given[key])
    if group == "connectivity":
        def call(params, Fs):
            return connectivity_features.main_connectivity(EEG[:1024].T.copy(), Fs, feature, np.array(LABELS), params)
    else:
        def call(params, Fs):
            return np.atleast_1d(MAIN[group](EEG[:1024, 0].copy(), Fs, feature, params))
    same(strict(lambda: call(given, kind(64))), strict(lambda: call(plain, 64)))


@pytest.mark.parametrize("key, value, features", [
    ("EPOCH_LENGTH", 127, ["spectral_power"]), ("EPOCH_LENGTH", 2, ["amplitude_skew", "spectral_power"]),
    ("EPOCH_OVERLAP", 0, ["spectral_power"]), ("EPOCH_OVERLAP", 99, ["spectral_power"]),
    ("spectral__L_window", 2, ["spectral_flatness", "spectral_diff"]), ("spectral__overlap", 99, ["spectral_entropy"]),
    ("spectral__L_window", 16, ["spectral_edge_frequency"]), ("spectral__overlap", 0, ["spectral_flatness"]),
    ("rEEG__L_window", 127, ["rEEG_median"]), ("rEEG__overlap", 99, ["rEEG_median"]),
    ("rEEG__EPOCH_LENGTH", 64, ["rEEG_CV"]), ("rEEG__EPOCH_OVERLAP", 99, ["spectral_power", "FD"]),
    ("connectivity__L_window", 8, ["connectivity_BSI", "connectivity_coh_mean"]),
    ("connectivity__L_window", 2, ["connectivity_coh_mean"]), ("connectivity__overlap", 99, ["connectivity_coh_mean"]), ("EPOCH_IGNORE_PRC_NANS", 50, ["spectral_power"]),
])
def test_boundary_settings_with_numpy_numbers(key, value, features):
    # An overlap of 99 % outside rEEG needs no rEEG window: two ordinary epochs
    # (20 s) instead of 130 s, the same windows in each (the slowest cases).
    eeg = EEG[:20 * 64] if value == 99 and not key.startswith("rEEG") else EEG
    expected = run(features, settings(**{key: value}), eeg=eeg)
    for kind in kinds_of(value):
        same(run(features, settings(**{key: kind(value)}), eeg=eeg), expected)


def test_the_nan_threshold_is_not_rounded():
    """With the original NEURAL's missing-data rule: 49.99 % of an epoch
    missing is below 50 %; in float16 it would round to 50. At the defaults
    (the reference package's rule, since 5b) amplitude uses an epoch of 1,024
    samples with fewer than int(1024 * 20 // 100) = 204 missing, for 20 as
    every kind of number that holds it; 19.9 gives 203, not 204."""
    x = EEG[:10000 // 64 * 64].copy()
    x[:2047, 0] = np.nan  # of 4096 samples
    params = {"EPOCH_LENGTH": 64, "EPOCH_OVERLAP": 0, "MISSING_DATA_RULE": "original"}
    expected = run(["spectral_power"], settings(EPOCH_IGNORE_PRC_NANS=49.98, **params), eeg=x)
    same(run(["spectral_power"], settings(EPOCH_IGNORE_PRC_NANS=50, **params), eeg=x),
         run(["spectral_power"], settings(EPOCH_IGNORE_PRC_NANS=np.float16(50), **params), eeg=x))
    x[:2048, 0] = np.nan
    assert np.isnan(run(["spectral_power"], settings(EPOCH_IGNORE_PRC_NANS=np.float16(50), **params), eeg=x)[0][0, 0]).all()
    assert np.isfinite(expected[0][0, 0]).all()

    x = EEG.copy()
    x[:203, 0] = np.nan  # of the first epoch's 1,024 samples
    used = run(["amplitude_env_mean"], settings(), eeg=x)
    assert np.isfinite(used[0][0, 0]).all()
    for kind in kinds_of(20):
        same(run(["amplitude_env_mean"], settings(EPOCH_IGNORE_PRC_NANS=kind(20)), eeg=x), used)
    assert np.isnan(run(["amplitude_env_mean"], settings(EPOCH_IGNORE_PRC_NANS=19.9), eeg=x)[0][0, 0]).all()
