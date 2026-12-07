"""The connectivity windows at the reference package's defaults (neural_eeg_features
0.6.1, config.ConnectivityConfig): the Welch PSD of 4 s Blackman-Harris windows
with 75 % overlap, each padded with zeros to a 4096-point FFT
(params['connectivity']), for connectivity_BSI and connectivity_coh_mean, and the
analytic coherence threshold with it (until 3f, connectivity_coh switched to the
Bartlett PSD for it). connectivity_corr uses no spectrum.

The values and accepted FFT lengths below were recorded from the reference
package (it is not needed to run these tests). The original NEURAL's windows
(Bartlett PSD of 8 s windows, an FFT as long as the window) stay selectable;
tests/test_hops.py has their values.

Synthetic data only.
"""
import contextlib
import copy
import io
import warnings

import numpy as np
import pandas as pd
import pytest
from scipy import signal

import neural_eeg_features_inputs as inputs
import neural_outputs
from NEURAL_py_EEG import (IBI_features, NEURAL_parameters, connectivity_features, generate_all_features,
                           spectral_features)

BSI, COH = "connectivity_BSI", "connectivity_coh_mean"
WINDOWED = [BSI, COH]
CONNECTIVITY = [BSI, COH, "connectivity_corr"]
PAIR = ["C3_O1", "C4_O2"]
EPOCH = inputs.make_input("64 Hz")[0][:1024].T
BANDS = [[0.5, 4], [4, 7], [7, 13], [13, 30]]
ORIGINAL = dict(method="bartlett-PSD", L_window=8, window_type="hamm", overlap=75, n_fft=None)


def group(**changes):
    return dict(NEURAL_parameters.NEURAL_parameters()["connectivity"], **changes)


def params_with(**changes):
    params = NEURAL_parameters.NEURAL_parameters()
    params["connectivity"].update(changes)
    return params


def value(feature, x=EPOCH, Fs=64, labels=tuple(inputs.CHANNELS), **changes):
    """One epoch, with any warning as an error."""
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        warnings.filterwarnings("ignore", message="left or right channel")
        return connectivity_features.main_connectivity(x.copy(), Fs, feature, np.array(labels), group(**changes))


def run(feat_set, params=None, rate=64, eeg=None):
    x = inputs.make_input("64 Hz")[0] if eeg is None else eeg
    labels = inputs.CHANNELS if x.shape[1] == 8 else PAIR
    data = {"eeg_data": pd.DataFrame(x, columns=labels), "Fs": rate, "ch_labels": list(labels)}
    with warnings.catch_warnings(), contextlib.redirect_stdout(io.StringIO()):
        warnings.simplefilter("ignore")
        return generate_all_features.generate_all_features(data, feat_set=feat_set, params=params)


def noise(rate, seconds=17):
    return np.random.default_rng(4).normal(scale=20, size=(int(seconds * rate), 2))


# ---------------------------------------------------------------------------
# The settings, and which spectrum each feature uses
# ---------------------------------------------------------------------------
def test_default_windows():
    """ConnectivityConfig: method, window_seconds, window, overlap_percent,
    n_fft, threshold and alpha."""
    keys = ("method", "L_window", "window_type", "overlap", "n_fft", "coherence_zero_level", "coherence_zero_alpha")
    assert [group()[k] for k in keys] == ["PSD", 4, "blackmanharris", 75, 4096, "analytic", 0.05]


def test_the_original_windows_stay_selectable():
    """As the README restores them, and as the tests pass them."""
    original = neural_outputs.original_settings()
    NEURAL_parameters.check_parameters(original)
    assert original["connectivity"] == group(**ORIGINAL)
    restored = params_with(**ORIGINAL)
    restored["HOP_RULE"] = "original"
    restored["FILTER_RULE"] = "original"
    restored["MISSING_DATA_RULE"], restored["EPOCH_IGNORE_PRC_NANS"] = "original", 50
    restored["EPOCH_LENGTH"], restored["EPOCH_OVERLAP"] = 64, 50
    for feature in CONNECTIVITY:
        np.testing.assert_array_equal(run([feature], restored)[3], run([feature], original)[3])


@pytest.mark.parametrize("rule", ["reference", "original"])
@pytest.mark.parametrize("feature, spectra", [(BSI, {"reference": 3 * 2, "original": 8}), (COH, 3 * 4),
                                              ("connectivity_corr", 0)])
@pytest.mark.parametrize("changes, expected", [
    ({}, (4, "blackmanharris", 75, 4096)), ({"n_fft": None}, (4, "blackmanharris", 75, None)),
    ({"method": "bartlett-PSD"}, (4, "rect", 0, 4096)), (ORIGINAL, (8, "rect", 0, None)),
    ({"L_window": 2, "window_type": "hann", "overlap": 50, "n_fft": 512}, (2, "hann", 50, 512))])
def test_which_features_use_the_windows(feature, spectra, changes, expected, rule, monkeypatch):
    """BSI: one spectrum per channel of the three pairs with the reference
    missing-data rule (only the pairs' channels are passed on), one per channel
    (8) with the original rule; coherence: one per channel of each of the three
    pairs, and the two of its cross spectrum; all with the same windows and FFT
    length."""
    if isinstance(spectra, dict):
        spectra = spectra[rule]
    changes = dict(changes, MISSING_DATA_RULE=rule)
    calls = []
    real = spectral_features.gen_STFT

    def recording(x, L_window, window_type, overlap, Fs, STFT_OR_SPEC=0, n_fft=None, hop_rule="reference"):
        calls.append((L_window, window_type, overlap, n_fft))
        return real(x, L_window, window_type, overlap, Fs, STFT_OR_SPEC, n_fft, hop_rule)

    monkeypatch.setattr(spectral_features, "gen_STFT", recording)
    value(feature, **changes)
    assert calls == [expected] * spectra


# ---------------------------------------------------------------------------
# The reference package's values
# ---------------------------------------------------------------------------
# (fixture input, rate it is taken as): summaries at the defaults
SUMMARIES = {
    ("64 Hz", 64): {
        BSI: [0.11360511732638254, 0.09920893913845276, 0.1088147134884873, 0.11428453486788931],
        COH: [0.4033622669715069, 0.38131740942770603, 0.41634586314849975, 0.39366141812931377],
    },
    ("64 Hz", 63.93): {
        BSI: [0.11361308863310793, 0.0968767078569351, 0.10780374577332996, 0.1153844550711926],
        COH: [0.4035296841088779, 0.38474343174737136, 0.41720914153209854, 0.3910532357866395],
    },
    ("64 Hz", 127.99): {
        BSI: [0.11377582237783648, 0.10014057867521199, 0.11814546841743914, 0.11368582127723234],
        COH: [0.41318369329863214, 0.396605826878605, 0.38517821630572235, 0.41111285196361885],
    },
    ("256 Hz", 256): {
        BSI: [0.11386668333121724, 0.11701209568132535, 0.1081317548107787, 0.11053845548439624],
        COH: [0.41398878476498335, 0.3582514730892025, 0.4242732519186794, 0.39862863085231975],
    },
}
# with other windows, at 64 and 63.93 Hz: 4 s Bartlett windows, FFT 4096; and 2 s
# Hann windows with 50 % overlap, FFT 8192
OTHER_WINDOWS = {
    ("bartlett", 64): {
        BSI: [0.16354356485319954, 0.15851094573279784, 0.15451321913032517, 0.1655409618299977],
        COH: [0.21570234007119354, 0.21578289987565097, 0.22925588171306516, 0.22976291476559743],
    },
    ("bartlett", 63.93): {
        BSI: [0.16229050041477433, 0.1611888313825578, 0.15732546224409272, 0.16444855398886102],
        COH: [0.2093162627351089, 0.21846491056536427, 0.23144674886270677, 0.23343501662481497],
    },
    ("hann", 64): {
        BSI: [0.09702024667508398, 0.08574591548317421, 0.08997551871902768, 0.09763294196259696],
        COH: [0.40556294148845473, 0.38125401755950916, 0.4008415555489765, 0.39340254151285026],
    },
    ("hann", 63.93): {
        BSI: [0.10051444420186295, 0.08615252613949159, 0.08958015218170541, 0.09829672162795083],
        COH: [0.3931630305069469, 0.3804257611009299, 0.4067001905916627, 0.3901743843098756],
    },
}
WINDOWS = {"bartlett": dict(method="bartlett-PSD"),
           "hann": dict(L_window=2, overlap=50, window_type="hann", n_fft=8192)}
# the first epoch of the 64 Hz fixture input, at the defaults
FIRST_EPOCH = {
    64: {
        BSI: [0.1260866987534513, 0.11699100784674821, 0.10249906392953739, 0.13202268354532268],
        COH: [0.47134236898520687, 0.37506329267607486, 0.3626164333952109, 0.3465955864839147],
    },
    63.93: {
        BSI: [0.12457822386634153, 0.11937772453209854, 0.10354758935366042, 0.13252232247382276],
        COH: [0.462341665854941, 0.37482564164332494, 0.37552825036675647, 0.3459420812589207],
    },
}


def close(new, expected):
    np.testing.assert_allclose(new, expected, rtol=neural_outputs.RTOL, atol=neural_outputs.ATOL)


@pytest.mark.parametrize("case, rate", list(SUMMARIES))
@pytest.mark.parametrize("feature", WINDOWED)
def test_summaries(case, rate, feature):
    close(run([feature], None, rate, inputs.make_input(case)[0])[4].to_numpy(dtype=float)[0],
          SUMMARIES[case, rate][feature])


@pytest.mark.parametrize("windows, rate", list(OTHER_WINDOWS))
@pytest.mark.parametrize("feature", WINDOWED)
def test_summaries_with_other_windows(windows, rate, feature):
    close(run([feature], params_with(**WINDOWS[windows]), rate)[4].to_numpy(dtype=float)[0],
          OTHER_WINDOWS[windows, rate][feature])


@pytest.mark.parametrize("rate", list(FIRST_EPOCH))
@pytest.mark.parametrize("feature", WINDOWED)
def test_one_epoch_called_directly(rate, feature):
    n = {64: 1024, 63.93: 1022}[rate]
    close(value(feature, EPOCH[:, :n], rate), FIRST_EPOCH[rate][feature])


def written_out(x1, x2, rate, size, hop, n_fft, alpha=0.05):
    """The definitions, written out: (band BSI of the pair, band coherence of
    the pair) from 4 s Blackman-Harris windows, zero-padded."""
    count = (len(x1) - size) // hop + 1
    w = signal.windows.blackmanharris(size)
    X, Y = (np.array([np.fft.rfft(x[k * hop:k * hop + size] * w, n_fft) for k in range(count)]) for x in (x1, x2))
    pxx, pyy = (np.abs(X) ** 2).mean(axis=0), (np.abs(Y) ** 2).mean(axis=0)
    coherence = np.abs((X * Y.conj()).mean(axis=0)) ** 2 / (pxx * pyy)
    coherence[coherence < 1 - alpha ** (1 / (count - 1))] = 0
    bsi = np.abs(pxx - pyy) / (pxx + pyy)
    bins = [written_out_bins(low, high, n_fft, rate) for low, high in BANDS]
    return [bsi[b].mean() for b in bins], [coherence[b].mean() for b in bins], count


def written_out_bins(low, high, n_fft, rate):
    """The bins of a band, written out (not spectral_features.band_bins): those
    whose frequency k * rate / n_fft lies in [low, high], both edges included.
    No edge may be within 1e-9 Hz of a bin unless exactly on it, so that
    rounding cannot decide."""
    frequencies = np.arange(n_fft // 2 + 1) * rate / n_fft
    for edge in (low, high):
        gap = np.abs(frequencies - edge).min()
        assert gap == 0 or gap > 1e-9, "edge %g Hz within %g Hz of a bin" % (edge, gap)
    return np.flatnonzero((frequencies >= low) & (frequencies <= high))


def test_the_written_out_bins():
    """At 64 Hz with a 4096-point FFT (1/64 Hz per bin) the default bands are
    bins 32-256, 256-448, 448-832 and 832-1920, both ends included; and the
    production bins (spectral_features.band_bins) are the written-out ones for
    every row of test_against_the_definitions."""
    assert [(b[0], b[-1], len(b)) for b in (written_out_bins(low, high, 4096, 64) for low, high in BANDS)] == [
        (32, 256, 225), (256, 448, 193), (448, 832, 385), (832, 1920, 1089)]
    for rate, n_fft in ((64, 4096), (63.93, 4096), (99.9, 4096), (64, 256), (64, 1001)):
        for low, high in BANDS:
            np.testing.assert_array_equal(spectral_features.band_bins(low, high, n_fft, rate),
                                          written_out_bins(low, high, n_fft, rate))


@pytest.mark.parametrize("rate, size, hop, n_fft", [(64, 256, 64, 4096), (63.93, 255, 63, 4096), (99.9, 399, 99, 4096),
                                                    (64, 256, 64, 256), (64, 256, 64, 1001)])
def test_against_the_definitions(rate, size, hop, n_fft):
    """Also an odd FFT length, and none (n_fft None: the window's length)."""
    n = int(16 * rate)
    shared, a, b = np.random.default_rng(12).normal(size=(3, n))
    x = np.array([shared + a, 1.3 * shared + b])
    bsi, coherence, count = written_out(x[0], x[1], rate, size, hop, n_fft)
    assert count == 13
    given = None if n_fft == size else n_fft
    np.testing.assert_allclose(value(BSI, x, rate, PAIR, n_fft=given), bsi, rtol=1e-12)
    np.testing.assert_allclose(value(COH, x, rate, PAIR, n_fft=given), coherence, rtol=1e-12)
    assert np.all(coherence != written_out(x[0], x[1], rate, size, hop, n_fft, 0.5)[1])  # the threshold matters


# ---------------------------------------------------------------------------
# The analytic threshold with the Welch PSD
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("method", ["PSD", "psd", "bartlett-PSD", "BARTLETT-PSD"])
def test_the_analytic_threshold_works_with_both_methods(method, capsys):
    """No switch to Bartlett, no message and no warning, for any number of
    epochs (value has any warning as an error; the former one had a list as its
    message, which failed from the second epoch on), and the settings given are
    not changed."""
    settings = group(method=method)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        warnings.filterwarnings("ignore", message="left or right channel")
        for start in (0, 256, 512):
            x = inputs.make_input("64 Hz")[0][start:start + 1024].T.copy()
            new = connectivity_features.main_connectivity(x, 64, COH, np.array(inputs.CHANNELS), settings)
            assert np.isfinite(new).all()
    assert settings == group(method=method)
    assert capsys.readouterr().out == ""
    expected = run([COH], params_with(method="PSD" if "psd" == method.lower() else "bartlett-PSD"))
    np.testing.assert_array_equal(run([COH], params_with(method=method))[3], expected[3])
    assert np.isfinite(expected[3].to_numpy(dtype=float)).all()


def test_welch_and_bartlett_differ():
    for feature in WINDOWED:
        assert not np.allclose(value(feature), value(feature, method="bartlett-PSD"), rtol=1e-3, atol=0)


@pytest.mark.parametrize("method", ["periodogram", "robust-PSD", "Periodogram", "robust-psd"])
def test_other_methods_still_become_bartlett_for_coherence(method):
    """With a message and a warning, as before. (The reference package rejects
    them.) BSI uses them."""
    x = EPOCH.copy()
    out = io.StringIO()
    with warnings.catch_warnings(record=True) as caught, contextlib.redirect_stdout(out):
        warnings.simplefilter("always")
        new = connectivity_features.main_connectivity(x, 64, COH, np.array(inputs.CHANNELS), group(method=method))
    assert "Must use averaging PSD estimate" in out.getvalue()
    assert "Forcing PSD method for connectivity analysis to Bartlett PSD" in [str(w.message) for w in caught]
    np.testing.assert_array_equal(new, value(COH, method="bartlett-PSD"))
    assert np.isfinite(value(BSI, method=method)).all()
    assert not np.array_equal(value(BSI, method=method), value(BSI))


def call_coherence(entry_point, settings):
    x = EPOCH.copy()
    labels = np.array(inputs.CHANNELS)
    if entry_point == "main_connectivity":
        return connectivity_features.main_connectivity(x, 64, COH, labels, settings)

    ileft, iright = connectivity_features.channel_hemispheres(labels)
    ipairs = connectivity_features.channel_hemisphere_pairs(labels)
    bands = np.array(settings["freq_bands"])
    return connectivity_features.connectivity_coh(
        x, 64, settings, len(labels), ileft, iright, ipairs, len(bands), bands, COH,
    )


@pytest.mark.parametrize("entry_point", ["main_connectivity", "connectivity_coh"])
@pytest.mark.parametrize("method", ["periodogram", "robust-PSD"])
def test_bartlett_fallback_keeps_the_callers_settings(entry_point, method):
    settings = group(method=method)
    original = copy.deepcopy(settings)
    results = []
    for _ in range(2):
        with pytest.warns(DeprecationWarning, match="Forcing PSD method.*Bartlett PSD"):
            results.append(call_coherence(entry_point, settings))
        assert settings == original
    np.testing.assert_array_equal(results[0], results[1])


@pytest.mark.parametrize("entry_point", ["main_connectivity", "connectivity_coh"])
@pytest.mark.parametrize("method", ["periodogram", "robust-PSD"])
def test_welch_fallback_keeps_the_callers_settings_on_error(entry_point, method):
    settings = group(method=method, coherence_zero_level="nope")  # fails after the switch to the Welch PSD
    original = copy.deepcopy(settings)
    with pytest.warns(DeprecationWarning, match="Forcing PSD method.*Welch PSD"), pytest.raises(ValueError):
        call_coherence(entry_point, settings)
    assert settings == original


@pytest.mark.parametrize("rate", [64, 63.93, 63.5, 64.1, 99.9, 100, 127.99, 128, 250, 255.9, 256, 1000, 1024])
def test_a_16_s_epoch_holds_13_windows(rate):
    """As in the reference package at all these rates: a threshold of 0.2209."""
    n = int(16 * rate)
    assert connectivity_features.coherence_window_count(n, rate, group()) == 13
    assert spectral_features.gen_STFT(np.zeros(n), 4, "blackmanharris", 75, rate, n_fft=4096)[0].shape == (13, 2049)
    assert 1 - 0.05 ** (1 / 12) == pytest.approx(0.22092219194555585, rel=1e-15)


@pytest.mark.parametrize("count_rule, count", [("reference", 13), ("original", 4)])
def test_the_count_of_the_original_rule_with_the_welch_psd(count_rule, count):
    """HOP_RULE 'original' keeps the nominal count, floor(samples / (Fs *
    L_window)), whatever the PSD. (The original used it only with Bartlett, to
    which it switched.) At 64 Hz the hops are equal, so only the threshold
    differs."""
    settings = dict(group(), HOP_RULE=count_rule)
    x = EPOCH[[inputs.CHANNELS.index(c) for c in PAIR]]
    c = connectivity_features.gen_coherence(x[0], x[1], 64, settings)[0].copy()
    c[c < 1 - 0.05 ** (1 / (count - 1))] = 0
    expected = [c[spectral_features.band_bins(low, high, 4096, 64)].mean() for low, high in BANDS]
    new = connectivity_features.main_connectivity(x.copy(), 64, COH, np.array(PAIR), settings)
    np.testing.assert_allclose(new, expected, rtol=1e-12)


# ---------------------------------------------------------------------------
# The FFT length
# ---------------------------------------------------------------------------
# Values of n_fft for a 4 s window at 64 Hz (256 samples), as the reference
# package treats them (Welch and Bartlett alike): not valid for any connectivity
# feature; too short, for BSI and coherence only; accepted. (None and NumPy
# integers: NEURAL only; a float, also a whole one, is rejected by both.)
INVALID = [0, 1, -1, 2.5, 4096.0, np.float64(4096)]
TOO_SHORT = [2, 127, 128, 255, np.int64(255)]
ACCEPTED = [None, 256, 257, 511, 512, 1000, 4096, 8192, np.int16(512), np.uint16(4096)]


@pytest.fixture
def no_work(monkeypatch):
    calls = []
    for module, name in ((spectral_features, "gen_spectrum"), (spectral_features, "gen_STFT"),
                         (connectivity_features, "connectivity_corr"), (IBI_features, "main_IBI"),
                         (generate_all_features, "overlap_epochs")):
        monkeypatch.setattr(module, name, lambda *args, **kwargs: calls.append(args))
    return calls


@pytest.mark.parametrize("n_fft", INVALID)
@pytest.mark.parametrize("feature", CONNECTIVITY)
def test_invalid_n_fft_raises_before_any_feature(feature, n_fft, no_work):
    message = "params['connectivity']['n_fft'] must be None or a whole number of at least 2; got %r" % (n_fft,)
    for call in (lambda: run(["IBI_burst_prc", "spectral_power", feature], params_with(n_fft=n_fft)),
                 lambda: value(feature, n_fft=n_fft)):
        with pytest.raises(ValueError) as error:
            call()
        assert str(error.value) == message
    assert no_work == []


@pytest.mark.parametrize("n_fft", ["4096", True, [4096]])
def test_n_fft_of_the_wrong_kind_raises(n_fft):
    with pytest.raises(ValueError, match=r"params\['connectivity'\]\['n_fft'\] must be a number or None, not "):
        run(["spectral_power"], params_with(n_fft=n_fft))
    with pytest.raises(ValueError, match=r"params\['connectivity'\]\['n_fft'\] must be None or a whole number"):
        value(BSI, n_fft=n_fft)


@pytest.mark.parametrize("method", ["PSD", "bartlett-PSD"])
@pytest.mark.parametrize("n_fft", TOO_SHORT)
@pytest.mark.parametrize("feature", WINDOWED)
def test_n_fft_shorter_than_the_window_raises_before_any_feature(feature, n_fft, method, no_work):
    message = ("params['connectivity']['n_fft'] must be at least the window length in samples (for %s); got %r, but a "
               "window of params['connectivity']['L_window'] = 4 s has 256 samples at 64 Hz" % (feature, n_fft))
    for call in (lambda: run(["IBI_burst_prc", "spectral_power", feature], params_with(n_fft=n_fft, method=method)),
                 lambda: value(feature, n_fft=n_fft, method=method)):
        with pytest.raises(ValueError) as error:
            call()
        assert str(error.value) == message
    assert no_work == []


@pytest.mark.parametrize("n_fft", TOO_SHORT)
def test_features_without_windows_accept_a_short_n_fft(n_fft):
    np.testing.assert_array_equal(value("connectivity_corr", n_fft=n_fft), value("connectivity_corr"))
    np.testing.assert_array_equal(value(BSI, n_fft=n_fft, method="periodogram"), value(BSI, method="periodogram"))
    for features in (["connectivity_corr"], ["spectral_flatness", "FD"]):
        np.testing.assert_array_equal(run(features, params_with(n_fft=n_fft), 64, noise(64))[4],
                                      run(features, None, 64, noise(64))[4])


@pytest.mark.parametrize("n_fft", ACCEPTED)
@pytest.mark.parametrize("feature", WINDOWED)
def test_accepted_n_fft(feature, n_fft):
    assert np.isfinite(value(feature, n_fft=n_fft)).all()
    assert np.isfinite(run([feature], params_with(n_fft=n_fft), 64, noise(64))[4].to_numpy(dtype=float)).all()
    assert (connectivity_features.gen_cross_spectrum(EPOCH[0], EPOCH[1], 64, group(n_fft=n_fft))[1]
            == (256 if n_fft is None else n_fft))


def test_a_missing_n_fft_is_the_window_s_length():
    """A direct call with a group made before this change."""
    for feature in WINDOWED:
        old = {k: v for k, v in group().items() if k != "n_fft"}
        new = connectivity_features.main_connectivity(EPOCH.copy(), 64, feature, np.array(inputs.CHANNELS), old)
        np.testing.assert_array_equal(new, value(feature, n_fft=None))


@pytest.mark.parametrize("rate, accepted", [(1000, True), (1024, True), (1024.2, True), (1024.25, False), (2000, False)])
@pytest.mark.parametrize("feature", WINDOWED)
def test_high_sampling_rates(feature, rate, accepted):
    """A 4 s window has 4097 samples from 1024.25 Hz on, more than the default
    FFT; a longer one, or None, works there. BSI and coherence only."""
    x = noise(rate)
    if accepted:
        assert np.isfinite(run([feature], None, rate, x)[4].to_numpy(dtype=float)).all()
    else:
        with pytest.raises(ValueError, match=r"params\['connectivity'\]\['n_fft'\] must be at least the window length"):
            run([feature], None, rate, x)
        for n_fft in (None, 8192):
            assert np.isfinite(run([feature], params_with(n_fft=n_fft), rate, x)[4].to_numpy(dtype=float)).all()
    assert run(["connectivity_corr"], None, rate, x)[1]


@pytest.mark.parametrize("L_window", [float("inf"), 1e6])
def test_absurd_windows_are_named_whatever_the_hop_rule(L_window):
    """Without the reference package's limits (hop rule 'original'), the FFT
    length check reports them."""
    for feature in WINDOWED:
        params = params_with(L_window=L_window)
        params["HOP_RULE"] = "original"
        with pytest.raises(ValueError, match=r"params\['connectivity'\]\['n_fft'\] must be at least the window length"):
            run([feature], params, 64, noise(64))


@pytest.mark.parametrize("kind", [np.int16, np.uint16, np.int64])
def test_numpy_numbers(kind):
    for feature in WINDOWED:
        given = group(L_window=kind(4), overlap=kind(75), n_fft=kind(4096))
        before = copy.deepcopy(given)
        new = connectivity_features.main_connectivity(EPOCH.copy(), kind(64), feature, np.array(inputs.CHANNELS), given)
        np.testing.assert_array_equal(new, value(feature))
        assert given == before and type(given["n_fft"]) is kind


# ---------------------------------------------------------------------------
# Callers
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("params", [None, {}, "all"])
def test_direct_calls_without_settings_use_the_defaults(params):
    given = NEURAL_parameters.NEURAL_parameters() if params == "all" else params
    for feature in CONNECTIVITY:
        new = connectivity_features.main_connectivity(EPOCH.copy(), 64, feature, np.array(inputs.CHANNELS), given)
        np.testing.assert_array_equal(new, value(feature))


def test_a_spectrum_or_coherence_called_directly():
    """gen_spectrum (connectivity settings), gen_cross_spectrum and
    gen_coherence with the default settings: 64 bins per Hz, the same length."""
    x, y = EPOCH[0], EPOCH[1]
    pxx, dum, f_scale, Nfreq, fp = spectral_features.gen_spectrum(x, 64, group(), 1, total_band=False)
    pxy, n_cross, f_cross, fp_cross = connectivity_features.gen_cross_spectrum(x, y, 64, group())
    c, cxx, cyy, f_coh, fp_coh = connectivity_features.gen_coherence(x, y, 64, group())
    assert Nfreq == n_cross == 4096 and f_scale == f_cross == f_coh == 64
    assert len(pxx) == len(pxy) == len(c) == len(cxx) == len(fp) == len(fp_cross) == len(fp_coh) == 2049
    np.testing.assert_allclose(connectivity_features.gen_coherence(x, x.copy(), 64, group())[0][32:1921], 1, rtol=1e-12)


def test_connectivity_corr_does_not_use_the_windows():
    expected = run(["connectivity_corr"])[3]
    np.testing.assert_array_equal(run(["connectivity_corr"], params_with(**ORIGINAL))[3], expected)
