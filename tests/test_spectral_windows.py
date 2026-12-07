"""The spectral windows at the reference package's defaults (neural_eeg_features
0.6.1, config.SpectralConfig): 4 s Blackman-Harris windows with 75 % overlap, each
padded with zeros to a 4096-point FFT (params['spectral']['n_fft']).

Which spectrum each feature uses is unchanged, and the same in the reference
package (spectral.py): spectral_power and spectral_relative_power the
periodogram of the whole epoch, neither windowed nor padded (line 130);
spectral_flatness, spectral_entropy and spectral_edge_frequency the spectrum of
'method', by default the Welch PSD (line 144); spectral_diff the spectrogram
(line 174).

The values, hops, window counts and accepted FFT lengths below were recorded
from the reference package (it is not needed to run these tests). With n_fft
None the FFT is as long as the window, as in the original NEURAL.

Synthetic data only.
"""
import contextlib
import copy
import io
import math
import warnings
from fractions import Fraction

import numpy as np
import pandas as pd
import pytest
from scipy import signal

import neural_eeg_features_inputs as inputs
import neural_outputs
from NEURAL_py_EEG import (IBI_features, NEURAL_parameters, connectivity_features, generate_all_features,
                           spectral_features, utils)

PERIODOGRAM = ["spectral_power", "spectral_relative_power"]
METHOD = ["spectral_flatness", "spectral_entropy", "spectral_edge_frequency"]
WINDOWED = METHOD + ["spectral_diff"]
SPECTRAL = PERIODOGRAM + WINDOWED
EPOCH = inputs.make_input("64 Hz")[0][:1024, inputs.CHANNELS.index("C3_O1")]


def spectral(**changes):
    group = NEURAL_parameters.NEURAL_parameters()["spectral"]
    group.update(changes)
    return group


def value(feature, x=EPOCH, Fs=64, **changes):
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        return np.atleast_1d(np.asarray(spectral_features.main_spectral(x.copy(), Fs, feature, spectral(**changes))))


def data(n=2 * 1024, rate=64):
    x = np.random.default_rng(4).normal(scale=20, size=(n, 2))
    return {"eeg_data": pd.DataFrame(x, columns=["C3_O1", "C4_O2"]), "Fs": rate, "ch_labels": ["C3_O1", "C4_O2"]}


def run(feat_set, params=None, **recording):
    with warnings.catch_warnings(), contextlib.redirect_stdout(io.StringIO()):
        warnings.simplefilter("ignore")
        return generate_all_features.generate_all_features(data(**recording), feat_set=feat_set, params=params)


def params_with(**changes):
    params = NEURAL_parameters.NEURAL_parameters()
    params["spectral"].update(changes)
    return params


# ---------------------------------------------------------------------------
# The settings, and which spectrum each feature uses
# ---------------------------------------------------------------------------
def test_default_windows():
    group = NEURAL_parameters.NEURAL_parameters()["spectral"]
    assert [group[k] for k in ("method", "L_window", "window_type", "overlap", "n_fft", "SEF")] == \
        ["PSD", 4, "blackmanharris", 75, 4096, 0.95]


def test_the_original_windows_stay_selectable():
    original = neural_outputs.original_group("spectral")
    assert original["HOP_RULE"] == "original"
    assert [original[k] for k in ("L_window", "window_type", "overlap", "n_fft")] == [2, "hamm", 50, None]
    NEURAL_parameters.check_parameters(neural_outputs.original_settings())


@pytest.mark.parametrize("method, windowed", [("PSD", WINDOWED), ("robust-PSD", WINDOWED), ("bartlett-PSD", WINDOWED),
                                              ("periodogram", ["spectral_diff"])])
@pytest.mark.parametrize("feature", SPECTRAL)
def test_which_features_use_the_windows(feature, method, windowed, monkeypatch):
    """The features of `windowed` make one spectrogram, with these windows and
    FFT length (Bartlett: rectangular windows, no overlap); the others none."""
    calls = []
    real = spectral_features.gen_STFT

    def recording(x, L_window, window_type, overlap, Fs, STFT_OR_SPEC=0, n_fft=None, hop_rule="reference"):
        calls.append((L_window, window_type, overlap, n_fft))
        return real(x, L_window, window_type, overlap, Fs, STFT_OR_SPEC, n_fft, hop_rule)

    monkeypatch.setattr(spectral_features, "gen_STFT", recording)
    value(feature, method=method)
    bartlett = method == "bartlett-PSD" and feature != "spectral_diff"
    expected = (4, "rect", 0, 4096) if bartlett else (4, "blackmanharris", 75, 4096)
    assert calls == ([expected] if feature in windowed else [])


@pytest.mark.parametrize("feature", PERIODOGRAM)
def test_power_does_not_depend_on_the_windows(feature):
    expected = value(feature)
    for changes in ({"L_window": 2, "window_type": "hamm", "overlap": 50, "n_fft": None}, {"n_fft": 8192},
                    {"method": "bartlett-PSD"}):
        np.testing.assert_array_equal(value(feature, **changes), expected)


# ---------------------------------------------------------------------------
# The reference package's values
# ---------------------------------------------------------------------------
REFERENCE_VALUES = {
    ("PSD", 64): {
        "spectral_power": [256.7151196726818, 93.94727526293363, 136.54481527601143, 202.03521557503245],
        "spectral_relative_power": [0.3732218596787365, 0.13658399563722104, 0.19851386218224987, 0.293726208934051],
        "spectral_flatness": [0.7873029780468911, 0.9639345088242252, 0.798709851832598, 0.9547631472453898],
        "spectral_diff": [0.02511663557067456, 0.04253241850225416, 0.01629494239212805, 0.023094433878595035],
        "spectral_entropy": [0.9652460376502815, 0.9934391228878207, 0.9565853475618482, 0.9933925120407008],
        "spectral_edge_frequency": [26.6875],
    },
    ("robust-PSD", 64): {
        "spectral_flatness": [0.8064638066447544, 0.9327278382595449, 0.7359592907043796, 0.9361649817883215],
        "spectral_diff": [0.02511663557067456, 0.04253241850225416, 0.01629494239212805, 0.023094433878595035],
        "spectral_entropy": [0.9678121148276914, 0.9878443539374719, 0.943648206453398, 0.9915982870217026],
        "spectral_edge_frequency": [26.890625],
    },
    ("periodogram", 64): {
        "spectral_flatness": [0.41857977277304986, 0.5783347790573081, 0.45144371036948727, 0.5813894869806571],
        "spectral_diff": [0.02511663557067456, 0.04253241850225416, 0.01629494239212805, 0.023094433878595035],
        "spectral_entropy": [0.8571222898809668, 0.9010149727994117, 0.8255756116068299, 0.9271878727164793],
        "spectral_edge_frequency": [27.25],
    },
    # the first 1022 samples, taken as 63.93 Hz
    ("PSD", 63.93): {
        "spectral_power": [256.4790964886281, 92.82513921074761, 137.1828369467972, 202.2286131956277],
        "spectral_relative_power": [0.3724019965875177, 0.13478005673312013, 0.1991864564244997, 0.2936314902548627],
        "spectral_flatness": [0.7819886271538783, 0.9605339313420511, 0.8011561915905862, 0.9559662169932764],
        "spectral_diff": [0.020159323331847376, 0.03287086944847316, 0.013558798950647434, 0.022394979672343857],
        "spectral_entropy": [0.9643366578282333, 0.9929308998676555, 0.9569097862323046, 0.9935492216062213],
        "spectral_edge_frequency": [26.67391845703125],
    },
}


@pytest.mark.parametrize("method, feature", [(m, f) for (m, rate), v in REFERENCE_VALUES.items() if rate == 64 for f in v])
def test_values_are_the_reference_package_s(method, feature):
    """One 16 s epoch at 64 Hz (the per-epoch values of whole recordings are
    in tests/test_neural_eeg_features_defaults.py)."""
    np.testing.assert_allclose(value(feature, method=method), REFERENCE_VALUES[method, 64][feature],
                               rtol=neural_outputs.RTOL, atol=neural_outputs.ATOL)


# (rate, window samples, the reference's hop, its windows in a 16 s epoch)
REFERENCE_HOPS = [(64, 256, 64, 13), (100, 400, 100, 13), (128, 512, 128, 13), (250, 1000, 250, 13),
                  (256, 1024, 256, 13), (1000, 4000, 1000, 13), (1024, 4096, 1024, 13), (64.1, 256, 64, 13)]
# the same, then the hop and windows of the original rule
DIFFERENT_HOPS = [(63.93, 255, 63, 13, 64, 12), (63.5, 254, 63, 13, 64, 12), (99.9, 399, 99, 13, 100, 12),
                  (127.99, 511, 127, 13, 128, 13)]


def hop_and_windows(rate, rule="reference"):
    hop, size, window = utils.gen_epoch_window(75, 4, "blackmanharris", rate, 1, rule)
    S, n_fft, f_scale, window = spectral_features.gen_STFT(np.ones(int(np.floor(16 * rate))), 4, "blackmanharris", 75,
                                                           rate, n_fft=8192, hop_rule=rule)
    return size, int(hop), S.shape[0]


@pytest.mark.parametrize("rate, size, hop, windows", REFERENCE_HOPS)
def test_hop_is_the_reference_package_s(rate, size, hop, windows):
    """Both hop rules at these rates."""
    assert hop_and_windows(rate) == hop_and_windows(rate, "original") == (size, hop, windows)


def test_hop_at_whole_number_rates_is_the_reference_package_s():
    """max(1, int(size - size * 75 / 100)), its spectral.spectral_hop: one second."""
    for rate in range(1, 1025):
        for rule in ("reference", "original"):
            hop, size, window = utils.gen_epoch_window(75, 4, "blackmanharris", rate, 1, rule)
            assert hop == max(1, int(size - size * 75 / 100)) == rate


@pytest.mark.parametrize("rate, size, reference_hop, reference_windows, hop, windows", DIFFERENT_HOPS)
def test_hop_rules_at_non_integer_rates(rate, size, reference_hop, reference_windows, hop, windows):
    """The default hop is the reference package's, int(size - size * 0.75). The
    original one, ceil((size - 1) * 0.25), is a sample longer when the window
    has 4k + 2 or 4k + 3 samples, which happens only at non-integer rates."""
    assert hop_and_windows(rate) == (size, reference_hop, reference_windows)
    assert hop_and_windows(rate, "original") == (size, hop, windows)
    assert hop == reference_hop + 1 == max(1, int(size - size * 75 / 100)) + 1 and windows <= reference_windows
    assert size % 4 in (2, 3)


@pytest.mark.parametrize("feature", SPECTRAL)
def test_values_at_63_93_hz_are_the_reference_package_s(feature):
    """One epoch at 63.93 Hz. With the original hop rule, the features made
    from windows differ (whole recordings: tests/test_hops.py)."""
    expected = REFERENCE_VALUES["PSD", 63.93][feature]
    x = EPOCH[:1022]
    np.testing.assert_allclose(value(feature, x, 63.93), expected, rtol=neural_outputs.RTOL, atol=neural_outputs.ATOL)
    original = value(feature, x, 63.93, HOP_RULE="original")
    assert np.allclose(original, expected, rtol=1e-6, atol=0) == (feature not in WINDOWED)


# ---------------------------------------------------------------------------
# The FFT length
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("n_fft", [None, 256, 257, 4095, 4096, 5000])
@pytest.mark.parametrize("method", ["PSD", "robust-PSD", "bartlett-PSD"])
@pytest.mark.parametrize("scaled", [0, 1])
def test_spectrum_is_the_padded_welch_psd(method, n_fft, scaled):
    """Written out independently: windows of 256 samples times the window
    (SciPy's symmetric Blackman-Harris, as the reference package's
    get_window(..., fftbins=False)), padded with zeros at their end, the mean
    (or median) of their power divided by sum(window ** 2) * Fs; scaled:
    doubled except at 0 Hz and, for an even FFT length, at the Nyquist
    frequency. The frequencies are the whole rFFT axis, and the total band's
    bins (0.5 to 30 Hz, both included) are computed exactly (fractions)."""
    hop, window = 64, signal.windows.blackmanharris(256)
    if method == "bartlett-PSD":
        hop, window = 256, np.ones(256)  # disjoint windows (the original hop rule: 255)
    frames = np.stack([EPOCH[k:k + 256] for k in range(0, 1024 - 256 + 1, hop)])
    length = 256 if n_fft is None else n_fft
    power = np.abs(np.fft.rfft(np.hstack([frames * window, np.zeros((len(frames), length - 256))]))) ** 2
    expected = (np.median if method == "robust-PSD" else np.mean)(power, axis=0) / (np.sum(window ** 2) * 64)
    if scaled:
        expected[1:-1 if length % 2 == 0 else None] *= 2
    pxx, total, f_scale, Nfreq, fp = spectral_features.gen_spectrum(EPOCH.copy(), 64, spectral(method=method, n_fft=n_fft),
                                                                    scaled)
    assert Nfreq == length and f_scale == length / 64 and len(pxx) == length // 2 + 1
    np.testing.assert_allclose(pxx, expected, rtol=1e-11, atol=1e-13 * expected.max())
    assert len(fp) == length // 2 + 1
    np.testing.assert_allclose(fp, np.fft.rfftfreq(length, 1 / 64), rtol=1e-14, atol=0)
    # bin k is at k * 64 / length Hz: from ceil(0.5 * length / 64) to floor(30 * length / 64)
    first, last = math.ceil(Fraction(length, 128)), math.floor(Fraction(30 * length, 64))
    np.testing.assert_array_equal(total, np.arange(first, last + 1))


def test_the_window_is_scipy_s_blackman_harris():
    """The production window that the Welch oracle above no longer takes."""
    for rate, size in ((64, 256), (63.93, 255), (256, 1024)):
        np.testing.assert_array_equal(utils.gen_epoch_window(75, 4, "blackmanharris", rate, 1)[2],
                                      signal.windows.blackmanharris(size))


def test_periodogram_is_never_padded():
    pxx, total, f_scale, Nfreq, fp = spectral_features.gen_spectrum(EPOCH.copy(), 64, spectral(method="periodogram"))
    assert Nfreq == 1024 and len(pxx) == 513


@pytest.mark.parametrize("stft", [0, 1])
@pytest.mark.parametrize("length, kind, overlap, rate", [(2, "hamm", 50, 64), (4, "blackmanharris", 75, 64),
                                                         (2, "hamm", 50, 63.93), (8, "rect", 0, 64)])
def test_no_fft_length_is_the_window_length(stft, length, kind, overlap, rate):
    """None (also as a missing setting) is exactly the FFT of the window's
    length, with the same bits; a multiple of it contains those bins."""
    size = math.floor(length * rate)
    none = spectral_features.gen_STFT(EPOCH, length, kind, overlap, rate, stft)
    same = spectral_features.gen_STFT(EPOCH, length, kind, overlap, rate, stft, size)
    padded = spectral_features.gen_STFT(EPOCH, length, kind, overlap, rate, stft, 4 * size)
    np.testing.assert_array_equal(none[0], same[0])
    assert none[1] == same[1] == size and padded[1] == 4 * size
    np.testing.assert_allclose(padded[0][:, ::4][:, :none[0].shape[1]], none[0], rtol=0, atol=1e-11 * np.abs(none[0]).max())
    group = spectral(n_fft=None)
    without = {k: v for k, v in group.items() if k != "n_fft"}
    np.testing.assert_array_equal(spectral_features.gen_spectrum(EPOCH.copy(), 64, group)[0],
                                  spectral_features.gen_spectrum(EPOCH.copy(), 64, without)[0])


# n_fft: what the reference package does with a 256-sample window (4 s at 64 Hz)
NOT_A_LENGTH = [0, 1, -4096, 4096.0, 4095.5, float("nan"), float("inf"), np.float64(4096)]
TOO_SHORT = [2, 128, 255, np.int64(255)]
ACCEPTED = [256, 257, 4095, 4096, 8192, np.int64(4096), None]


@pytest.fixture
def no_work(monkeypatch):
    calls = []
    for module, name in ((spectral_features, "gen_spectrum"), (spectral_features, "gen_STFT"),
                         (generate_all_features, "overlap_epochs"), (IBI_features, "main_IBI")):
        monkeypatch.setattr(module, name, lambda *args, **kwargs: calls.append(args))
    return calls


@pytest.mark.parametrize("n_fft", NOT_A_LENGTH)
def test_n_fft_that_is_not_a_length_raises_before_any_feature(n_fft, no_work):
    """For every spectral feature (the reference package's config._fft_size)."""
    message = "params['spectral']['n_fft'] must be None or a whole number of at least 2; got %r" % (n_fft,)
    for feature in SPECTRAL:
        with pytest.raises(ValueError) as error:
            run(["IBI_burst_prc", feature], params_with(n_fft=n_fft))
        assert str(error.value) == message
        with pytest.raises(ValueError) as error:
            spectral_features.main_spectral(EPOCH.copy(), 64, feature, spectral(n_fft=n_fft))
        assert str(error.value) == message
    assert no_work == []


@pytest.mark.parametrize("n_fft", ["4096", True, np.True_, [4096], np.array(4096)])
def test_n_fft_of_the_wrong_kind_raises(n_fft):
    with pytest.raises(ValueError, match=r"params\['spectral'\]\['n_fft'\] must be a number or None, not "):
        run(["spectral_power"], params_with(n_fft=n_fft))
    with pytest.raises(ValueError, match=r"params\['spectral'\]\['n_fft'\] must be None or a whole number"):
        spectral_features.main_spectral(EPOCH.copy(), 64, "spectral_power", spectral(n_fft=n_fft))


@pytest.mark.parametrize("n_fft", TOO_SHORT)
@pytest.mark.parametrize("feature", WINDOWED)
def test_n_fft_shorter_than_the_window_raises_before_any_feature(feature, n_fft, no_work):
    message = ("params['spectral']['n_fft'] must be at least the window length in samples (for %s); got %r, but a "
               "window of params['spectral']['L_window'] = 4 s has 256 samples at 64 Hz" % (feature, n_fft))
    with pytest.raises(ValueError) as error:
        run(["IBI_burst_prc", "spectral_power", feature], params_with(n_fft=n_fft))
    assert str(error.value) == message
    with pytest.raises(ValueError) as error:
        spectral_features.main_spectral(EPOCH.copy(), 64, feature, spectral(n_fft=n_fft))
    assert str(error.value) == message
    assert no_work == []


@pytest.mark.parametrize("n_fft", TOO_SHORT)
def test_features_without_windows_accept_a_short_n_fft(n_fft):
    """As in the reference package: power and relative power, and with the
    periodogram method also flatness, entropy and the edge frequency."""
    for feature in PERIODOGRAM:
        np.testing.assert_array_equal(value(feature, n_fft=n_fft), value(feature))
        assert np.isfinite(run([feature], params_with(n_fft=n_fft))[2][feature]).all()
    for feature in METHOD:
        np.testing.assert_array_equal(value(feature, method="periodogram", n_fft=n_fft),
                                      value(feature, method="periodogram"))
    with pytest.raises(ValueError, match="at least the window length"):
        value("spectral_diff", method="periodogram", n_fft=n_fft)
    assert run(["amplitude_env_mean", "FD", "connectivity_BSI"], params_with(n_fft=n_fft))[1]


@pytest.mark.parametrize("n_fft", ACCEPTED)
def test_accepted_n_fft(n_fft):
    for feature in SPECTRAL:
        assert np.isfinite(value(feature, n_fft=n_fft)).all()
    assert np.isfinite(run(SPECTRAL, params_with(n_fft=n_fft))[4].to_numpy(dtype=float)).all()


@pytest.mark.parametrize("rate, size", [(1024, 4096), (1024.24, 4096)])
def test_the_default_n_fft_covers_rates_up_to_1024_hz(rate, size):
    assert math.floor(4 * rate) == size
    assert np.isfinite(run(WINDOWED, n=int(17 * rate), rate=rate)[4].to_numpy(dtype=float)).all()


@pytest.mark.parametrize("rate, size", [(1024.25, 4097), (2000, 8000)])
def test_higher_rates_raise_at_the_default_n_fft(rate, size):
    """As in the reference package; None or a longer n_fft works. Features
    without windows are unaffected. A default call raises the bundled burst
    detector's 64 Hz error first (its IBI features, step 6b; the reference
    package checks the rate first), and this one with the original
    missing-data rule."""
    n = int(17 * rate)
    for feat_set in ([f] for f in WINDOWED):
        with pytest.raises(ValueError, match="at least the window length in samples .*has %d samples" % size):
            run(feat_set, n=n, rate=rate)
    with pytest.raises(ValueError, match="^IBI burst detection requires EEG sampled at exactly 64 Hz"):
        run(None, n=n, rate=rate)
    original = NEURAL_parameters.NEURAL_parameters()
    original["MISSING_DATA_RULE"] = "original"
    with pytest.raises(ValueError, match="at least the window length in samples"):
        run(None, original, n=n, rate=rate)
    assert np.isfinite(run(PERIODOGRAM, n=n, rate=rate)[4].to_numpy(dtype=float)).all()
    for n_fft in (None, 8192):
        assert np.isfinite(run(WINDOWED, params_with(n_fft=n_fft), n=n, rate=rate)[4].to_numpy(dtype=float)).all()


def test_gen_STFT_rejects_a_short_fft_itself():
    """numpy would cut the windows to the FFT length."""
    with pytest.raises(ValueError, match=r"n_fft \(255\) must be at least the window length in samples \(256\)"):
        spectral_features.gen_STFT(EPOCH, 4, "blackmanharris", 75, 64, n_fft=255)


@pytest.mark.parametrize("stft", [0, 1])
@pytest.mark.parametrize("n_fft", NOT_A_LENGTH + [256.5, 256.0, "4096", True, np.True_, [4096], np.array(4096),
                                                  np.timedelta64(4096, "s")])
def test_gen_STFT_rejects_what_is_not_a_length(n_fft, stft):
    """As the feature entry points: nothing is coerced (before: 256.5 to 256,
    "4096" to 4096)."""
    with pytest.raises(ValueError) as error:
        spectral_features.gen_STFT(EPOCH, 4, "blackmanharris", 75, 64, stft, n_fft)
    assert str(error.value) == "n_fft must be None or a whole number of at least 2; got %r" % (n_fft,)


def test_timedelta_is_not_a_length():
    with pytest.raises(ValueError, match="must be None or a whole number of at least 2"):
        spectral_features.main_spectral(EPOCH.copy(), 64, "spectral_diff", spectral(n_fft=np.timedelta64(4096, "s")))


# The largest value of a NumPy integer type, a window in seconds at 64 Hz that it
# covers, and the shortest whole-second window that it does not.
DTYPE_LIMITS = [(dtype(np.iinfo(dtype).max), covered, longer) for dtype, covered, longer in (
    (np.int8, 1, 2), (np.uint8, 3, 4), (np.int16, 4, 512), (np.uint16, 4, 1024))]
DTYPE_IDS = ["int8", "uint8", "int16", "uint16"]


@pytest.mark.parametrize("n_fft, covered, longer", DTYPE_LIMITS, ids=DTYPE_IDS)
@pytest.mark.parametrize("feature", WINDOWED)
def test_numpy_dtype_limits(feature, n_fft, covered, longer):
    """No overflow in the NumPy type (n_fft + 1): the limit is accepted, with
    the Python integer's values and no warning (an error in value()), and
    rejected only for a window that really is longer."""
    np.testing.assert_array_equal(value(feature, L_window=covered, n_fft=n_fft),
                                  value(feature, L_window=covered, n_fft=int(n_fft)))
    assert run([feature], params_with(L_window=covered, n_fft=n_fft))[1]
    assert 64 * longer == int(n_fft) + 1
    with pytest.raises(ValueError) as error:
        value(feature, L_window=longer, n_fft=n_fft)
    assert "must be at least the window length" in str(error.value) and "got %r, but" % (n_fft,) in str(error.value)
    with pytest.raises(ValueError, match="must be at least the window length in samples"):
        run([feature], params_with(L_window=longer, n_fft=n_fft))


@pytest.mark.parametrize("n_fft, covered, longer", DTYPE_LIMITS, ids=DTYPE_IDS)
def test_gen_STFT_numpy_dtype_limits(n_fft, covered, longer):
    S, Nfreq, f_scale, window = spectral_features.gen_STFT(EPOCH, covered, "hamm", 50, 64, n_fft=n_fft)
    assert type(Nfreq) is int and Nfreq == int(n_fft) and S.shape[1] == Nfreq // 2 + 1
    with pytest.raises(ValueError, match="must be at least the window length in samples"):
        spectral_features.gen_STFT(EPOCH, longer, "hamm", 50, 64, n_fft=n_fft)


@pytest.mark.parametrize("dtype", [np.int8, np.uint8, np.int16, np.uint16])
@pytest.mark.parametrize("bad", [0, 1, "min"])
def test_small_numpy_integers_are_rejected(dtype, bad):
    n_fft = dtype(np.iinfo(dtype).min if bad == "min" else bad)
    for feature in SPECTRAL:
        with pytest.raises(ValueError, match="must be None or a whole number of at least 2"):
            value(feature, n_fft=n_fft)
    with pytest.raises(ValueError, match="must be None or a whole number of at least 2"):
        spectral_features.gen_STFT(EPOCH, 4, "hamm", 50, 64, n_fft=n_fft)


# ---------------------------------------------------------------------------
# Other consumers
# ---------------------------------------------------------------------------
EIGHT_SECONDS = {"L_window": 8, "overlap": 0}  # windows of 512 samples at 64 Hz, 512 apart


@pytest.mark.parametrize("n, single, changes", [
    (1, True, {}), (255, True, {}), (256, True, {}), (319, True, {}), (320, False, {}), (1024, False, {}),
    (1023, True, EIGHT_SECONDS), (1024, False, EIGHT_SECONDS)])
def test_spectral_diff_needs_two_windows(n, single, changes):
    """At the defaults and 64 Hz, 320 samples (5 s): two windows of 256 samples,
    64 apart; with 8 s windows without overlap, 1024 samples. A single window
    (or none) gives NaN: with the reference missing-data rule (the default)
    without a warning, as neural_eeg_features 0.6.1 (NaN for fewer than two
    windows); with the original rule with numpy's warning, as before. Both
    rules give the same values. spectral_diff itself (main_spectral checks
    the bands first) raises for an invalid band ([4, 1] Hz) with any number
    of windows, as before step d: the bands are checked before the shortcut
    (also a review's call: one 16 s window of 16 s)."""
    results = []
    for rule in ("reference", "original"):
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            results.append(spectral_features.main_spectral(EPOCH[:n].copy(), 64, "spectral_diff",
                                                           spectral(MISSING_DATA_RULE=rule, **changes)))
        messages = {str(w.message) for w in caught}
        assert np.isnan(results[-1]).all() == single
        assert messages == ({"Mean of empty slice"} if single and rule == "original" else set()), rule
        for samples, windows in ((n, changes), (1024, {"L_window": 16})):
            with (pytest.raises(ValueError, match="upper edge must be above the lower edge"),
                  warnings.catch_warnings()):
                warnings.simplefilter("ignore")
                spectral_features.spectral_diff(EPOCH[:samples].copy(), 64, "spectral_diff", spectral(
                    MISSING_DATA_RULE=rule, freq_bands=[[4., 1.]], **windows))
    np.testing.assert_array_equal(results[0], results[1])


def test_connectivity_does_not_read_the_spectral_windows():
    """It has its own windows and FFT length (tests/test_connectivity_windows.py),
    whatever the spectral settings are."""
    features = ["connectivity_BSI", "connectivity_coh_mean"]
    default = run(features, n=64 * 64)
    other = run(features, params_with(L_window=2, window_type="hamm", overlap=50, n_fft=None), n=64 * 64)
    np.testing.assert_array_equal(default[3].to_numpy(dtype=float), other[3].to_numpy(dtype=float))
    group = NEURAL_parameters.NEURAL_parameters()["connectivity"]
    assert connectivity_features.gen_cross_spectrum(EPOCH, EPOCH[::-1].copy(), 64, group)[1] == 4096
    assert connectivity_features._coherence(EPOCH, EPOCH[::-1].copy(), 64, group)[5] == 4096


def test_both_coherence_spectra_use_the_same_fft_length():
    """gen_spectrum and gen_cross_spectrum read 'n_fft' alike."""
    group = copy.deepcopy(NEURAL_parameters.NEURAL_parameters()["connectivity"])
    group["n_fft"] = 1024
    c, pxx, pyy, f_scale, fp, Nfreq = connectivity_features._coherence(EPOCH, EPOCH.copy(), 64, group)
    assert Nfreq == 1024 and len(c) == 513
    np.testing.assert_allclose(c[1:], 1, rtol=1e-9)  # a signal with itself
