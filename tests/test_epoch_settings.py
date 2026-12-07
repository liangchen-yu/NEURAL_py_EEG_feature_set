"""Unusable epoch and range-window settings raise ValueError naming the setting,
before any window arithmetic and any feature.

The limits are those of the reference package, neural_eeg_features 0.6.1. Its
config._window checks every window length and overlap:

    _number(seconds, "window_seconds", 0)                          # finite, above 0
    _number(overlap, "overlap_percent", 0, 99, closed=True)        # 0 to 99

and extraction._epochs the ordinary epochs' size ("epoch_seconds must span at
least two samples"). Here: params['EPOCH_LENGTH'] and ['EPOCH_OVERLAP'] (the
ordinary epochs; every request, since the output rows are these epochs) and
params['rEEG']['overlap'] (the 2 s range windows; when an rEEG feature is
requested). rEEG's own windows, params['rEEG']['EPOCH_LENGTH'] and
['EPOCH_OVERLAP'], are tested in tests/test_reeg_windows.py.

Before 3d, an overlap of 100 % failed with ZeroDivisionError, one above 100 %
with a misleading "Recording is shorter than one analysis epoch", and a
negative one was accepted (the epochs then had gaps between them).

Synthetic data only.
"""
import contextlib
import io
import warnings

import numpy as np
import pandas as pd
import pytest

from NEURAL_py_EEG import IBI_features, NEURAL_parameters, generate_all_features, rEEG, spectral_features, utils

NAN, INF = float("nan"), float("inf")
LENGTHS = [0, 0.0, -1, -16, NAN, INF, -INF, np.float64("nan")]
OVERLAPS = [100, 150, 99.5, 99.0001, -50, -0.1, NAN, INF, -INF, np.int64(100), np.float64(-1)]
INVALID = [("EPOCH_LENGTH", value) for value in LENGTHS] + [("EPOCH_OVERLAP", value) for value in OVERLAPS]
REQUESTS = [["spectral_power"], ["amplitude_skew", "FD"], ["connectivity_BSI"], ["rEEG_median"], ["IBI_burst_prc"],
            [], None]


def message(key, group=None):
    name = "params['%s']['%s']" % (group, key) if group else "params['%s']" % key
    wanted = "a finite number of seconds above 0" if key == "EPOCH_LENGTH" else "from 0 to 99 percent"
    return "%s must be %s; got " % (name, wanted)


def data(n=130 * 64, rate=64):
    x = np.random.default_rng(3).normal(scale=20, size=(n, 2))
    return {"eeg_data": pd.DataFrame(x, columns=["C3_O1", "C4_O2"]), "Fs": rate, "ch_labels": ["C3_O1", "C4_O2"]}


def run(feat_set, params=None, **recording):
    with warnings.catch_warnings(), contextlib.redirect_stdout(io.StringIO()):
        warnings.simplefilter("ignore")
        return generate_all_features.generate_all_features(data(**recording), feat_set=feat_set, params=params)


def change(**settings):
    params = NEURAL_parameters.NEURAL_parameters()
    params.update(settings)
    return params


def change_reeg(**settings):
    params = NEURAL_parameters.NEURAL_parameters()
    params["rEEG"].update(settings)
    return params


@pytest.fixture
def no_work(monkeypatch):
    """Any window arithmetic or feature is recorded (and gives nothing)."""
    calls = []
    for module, name in ((utils, "gen_epoch_window"), (IBI_features, "main_IBI"), (rEEG, "main_rEEG"),
                         (spectral_features, "main_spectral")):
        monkeypatch.setattr(module, name, lambda *args, **kwargs: calls.append(args))
    return calls


# ---------------------------------------------------------------------------
# The ordinary epochs
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("key, value", INVALID, ids=["%s=%r" % case for case in INVALID])
def test_invalid_epoch_settings_raise_for_every_request(key, value, no_work):
    for feat_set in REQUESTS:
        with pytest.raises(ValueError) as error:
            run(feat_set, change(**{key: value}))
        assert str(error.value) == message(key) + repr(value), feat_set
    assert no_work == []


@pytest.mark.parametrize("key, value", INVALID + [(key, value) for key in ("EPOCH_LENGTH", "EPOCH_OVERLAP")
                                                  for value in (None, True, "16", [16])])
def test_invalid_epoch_settings_in_the_defaults_raise(key, value, no_work, monkeypatch):
    """With params=None (a NEURAL_parameters() changed by the user, which
    check_parameters does not see), also for values that are not numbers."""
    changed = change(**{key: value})
    monkeypatch.setattr(NEURAL_parameters, "NEURAL_parameters", lambda: changed)
    for feat_set in REQUESTS:
        with pytest.raises(ValueError) as error:
            run(feat_set)
        assert str(error.value) == message(key) + repr(value), feat_set
    assert no_work == []


@pytest.mark.parametrize("key, value", INVALID, ids=["%s=%r" % case for case in INVALID])
def test_the_epoch_functions_check_them_too(key, value, no_work):
    params = change(**{key: value})
    length, overlap = params["EPOCH_LENGTH"], params["EPOCH_OVERLAP"]
    for call in (lambda: generate_all_features.epoch_count(8192, 64, length, overlap),
                 lambda: generate_all_features.overlap_epochs(np.zeros(8192), 64, length, overlap),
                 lambda: generate_all_features.get_max_num_epochs(params, 8192, 64),
                 lambda: generate_all_features.reeg_window_rows([(0, 8192)], 8192, 64, params)):
        with pytest.raises(ValueError) as error:
            call()
        assert str(error.value) == message(key) + repr(value)
    assert no_work == []


@pytest.mark.parametrize("length, rate", [(0.031, 64), (1e-9, 64), (1e-9, 256), (0.0312, 63.93), (0.007, 256)])
def test_an_epoch_must_span_two_samples(length, rate, no_work):
    """At a rate other than 64 Hz a request with an IBI feature (a default
    call too) raises the bundled burst detector's 64 Hz error first (step 6b,
    as the reference package checks the rate first); with the original
    missing-data rule this error, as for the other requests."""
    for feat_set in REQUESTS:
        ibi = feat_set is None or any(f.startswith("IBI") for f in feat_set)
        if ibi and rate != 64:
            with pytest.raises(ValueError, match="^IBI burst detection requires EEG sampled at exactly 64 Hz"):
                run(feat_set, change(EPOCH_LENGTH=length), rate=rate)
        with pytest.raises(ValueError, match=r"^params\['EPOCH_LENGTH'\] must span at least two samples; got %r, %g "
                                             r"samples at %g Hz$" % (length, length * rate, rate)):
            run(feat_set, change(EPOCH_LENGTH=length, **({"MISSING_DATA_RULE": "original"} if ibi and rate != 64
                                                         else {})), rate=rate)
    assert no_work == []


# Epochs of 2048 samples at 64 Hz, recorded from the reference package's
# extraction._epochs with these settings (not needed here).
REFERENCE_COUNTS = [(16, 75, 5), (16, 0, 2), (16, 99, 94), (16, 0.5, 2), (16, 1e-9, 2), (16, 16, 2), (0.5, 75, 253),
                    (0.03125, 75, 2047)]  # the last: epochs of two samples


@pytest.mark.parametrize("length, overlap, count", REFERENCE_COUNTS)
@pytest.mark.parametrize("kind", [lambda value: value, np.float64], ids=["python", "numpy"])
def test_usable_epoch_settings_are_accepted(length, overlap, count, kind):
    """The limits themselves are accepted, with the reference package's count."""
    length, overlap = kind(length), kind(overlap)
    assert generate_all_features.epoch_count(2048, 64, length, overlap) == count
    assert generate_all_features.overlap_epochs(np.zeros(2048), 64, length, overlap).shape[0] == count
    params = change(EPOCH_LENGTH=length, EPOCH_OVERLAP=overlap)
    assert run(["IBI_burst_prc"], params, n=2048)[3].shape == (count, 1)


# ---------------------------------------------------------------------------
# The overlap of rEEG's range windows
# ---------------------------------------------------------------------------
WINDOW_MODES = {"own windows": {}, "ordinary epochs": {"EPOCH_LENGTH": None, "EPOCH_OVERLAP": None}}


@pytest.mark.parametrize("mode", list(WINDOW_MODES))
@pytest.mark.parametrize("value", OVERLAPS)
def test_invalid_rEEG_overlap_raises_when_an_rEEG_feature_is_requested(value, mode, no_work):
    params = change_reeg(overlap=value, **WINDOW_MODES[mode])
    for feat_set in (["rEEG_median"], ["spectral_power", "rEEG_CV"], None):
        with pytest.raises(ValueError) as error:
            run(feat_set, params)
        assert str(error.value) == message("overlap", "rEEG") + repr(value)
    for call in (generate_all_features.reeg_windows, generate_all_features.reeg_length_error):
        with pytest.raises(ValueError) as error:
            call(8192, 64, params)
        assert str(error.value) == message("overlap", "rEEG") + repr(value)
    assert no_work == []


@pytest.mark.parametrize("value", [100, -50, NAN])
def test_invalid_rEEG_overlap_does_not_affect_other_requests(value):
    """As for every group's settings."""
    params = change_reeg(overlap=value)
    np.testing.assert_array_equal(run(["spectral_power"], params)[4].to_numpy(dtype=float),
                                  run(["spectral_power"])[4].to_numpy(dtype=float))
    assert run(["IBI_burst_prc"], params)[1] == ["IBI_burst_prc__05_30"]


@pytest.mark.parametrize("value", OVERLAPS + [None, True, "50"])
def test_main_rEEG_checks_its_overlap(value, monkeypatch):
    """Also when it is called directly, and before filtering."""
    group = NEURAL_parameters.NEURAL_parameters()["rEEG"]
    group["overlap"] = value
    monkeypatch.setattr(utils, "gen_epoch_window", None)
    monkeypatch.setattr(utils, "filter_butterworth_withnans", None)
    monkeypatch.setattr(utils, "bandpass_recording", None)  # the default filter since step 4
    with pytest.raises(ValueError) as error:
        rEEG.main_rEEG(np.zeros(8192), 64, "rEEG_median", group)
    assert str(error.value) == message("overlap", "rEEG") + repr(value)


@pytest.mark.parametrize("value", [0, 0.5, 50, 99, np.int64(99), np.float64(75)])
@pytest.mark.parametrize("mode", list(WINDOW_MODES))
def test_usable_rEEG_overlaps_are_accepted(value, mode):
    summary = run(["rEEG_median"], change_reeg(overlap=value, **WINDOW_MODES[mode]))[4].to_numpy(dtype=float)
    assert summary.shape == (1, 1) and np.isfinite(summary).all()
