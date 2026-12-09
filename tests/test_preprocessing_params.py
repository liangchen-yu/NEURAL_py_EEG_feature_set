"""preprocessing_EEG.main_preprocessing(..., params): settings passed per call.

- params=None uses NEURAL_parameters(), as before; passing NEURAL_parameters()
  itself gives exactly the same output.
- The preprocessing settings (REMOVE_ART, the ART_* thresholds, LP_fc) come
  from params: a setting given per call gives exactly what the same setting
  in NEURAL_parameters.py gives, and has the effect it should.
- The remove_art argument overrides params['REMOVE_ART'].
- params is not changed by a call (NumPy numbers stay NumPy numbers).
- params without the structure of NEURAL_parameters() raises ValueError
  naming the setting, before the file is read.
- remove_artefacts, art_per_channel and LPF_zero_phase, called directly,
  take the same params.

Input: the first 120 s of the synthetic "artefacts" recording
(tests/synthetic_edf.py, 256 Hz, 9 electrodes); it has a 2000 uV burst on T4
at 100 s, which the high-amplitude check removes at the default threshold
(1500 uV). ART_REF_CHECK has its own tests (tests/test_remove_art_switch.py).
"""
import contextlib
import copy
import io

import mne
import numpy as np
import pandas as pd
import pytest
from scipy import signal

import synthetic_edf
from NEURAL_py_EEG import NEURAL_parameters, preprocessing_EEG, utils

pytestmark = pytest.mark.filterwarnings("ignore::RuntimeWarning")

FS = synthetic_edf.FS
SECONDS = 120
HIGH_AMPLITUDE = 1  # position of the high-amplitude check in amount_removed


@pytest.fixture(scope="module")
def edf(tmp_path_factory):
    path = tmp_path_factory.mktemp("preprocessing_params") / "artefacts_120s.edf"
    path.write_bytes(synthetic_edf.edf_bytes(synthetic_edf.make_signals("artefacts")[:, :SECONDS * FS]))
    return path


def run(path, **kwargs):
    with contextlib.redirect_stdout(io.StringIO()), mne.utils.use_log_level("WARNING"):
        return preprocessing_EEG.main_preprocessing(str(path), **kwargs)


def changed(**settings):
    params = NEURAL_parameters.NEURAL_parameters()
    params.update(settings)
    return params


def assert_same(first, second):
    """Two main_preprocessing results, exactly equal."""
    (data1, removed1), (data2, removed2) = first, second
    pd.testing.assert_frame_equal(data1["eeg_data"], data2["eeg_data"], check_exact=True)
    assert (data1["Fs"], data1["ch_labels"]) == (data2["Fs"], data2["ch_labels"])
    if removed1 is None or removed2 is None:
        assert removed1 is None and removed2 is None
    else:
        np.testing.assert_array_equal(removed1[:4], removed2[:4])
        np.testing.assert_array_equal(removed1[4], removed2[4])


def in_the_file(monkeypatch, **settings):
    """As if NEURAL_parameters.py were edited."""
    edited = changed(**settings)
    monkeypatch.setattr(NEURAL_parameters, "NEURAL_parameters", lambda: copy.deepcopy(edited))


def test_params_none_and_the_defaults_give_the_same(edf):
    assert_same(run(edf), run(edf, params=NEURAL_parameters.NEURAL_parameters()))


@pytest.mark.parametrize("settings", [{"ART_HIGH_VOLT": 3000}, {"LP_fc": 10}, {"REMOVE_ART": 0}],
                         ids=["ART_HIGH_VOLT", "LP_fc", "REMOVE_ART"])
def test_a_setting_per_call_is_the_same_as_in_the_file(edf, monkeypatch, settings):
    per_call = run(edf, params=changed(**settings))
    default = run(edf)
    with pytest.raises(AssertionError):
        assert_same(per_call, default)  # the setting has an effect
    in_the_file(monkeypatch, **settings)
    assert_same(per_call, run(edf))


def test_art_high_volt_per_call(edf):
    """Above the burst's amplitude nothing is removed as high-amplitude. The
    burst then reaches the sudden-jump check (art_per_channel runs the checks
    in turn, each on what the earlier ones left): its 32 Hz steps exceed
    ART_DIFF_VOLT (200 uV between samples), so that check removes it with its
    0.5 s collars, 2 s of the 120 s (1.67 %), instead of nothing. The
    flat-zero and constant-value checks remove what they removed before."""
    default = run(edf)[1]
    higher = run(edf, params=changed(ART_HIGH_VOLT=3000))[1]
    zeros, high, constant, jumps = range(4)
    assert default[high] > 0 and default[jumps] == 0
    assert higher[high] == 0
    assert higher[jumps] == pytest.approx(100 * 2 / SECONDS, abs=0.01)
    assert (higher[zeros], higher[constant]) == (default[zeros], default[constant])


def test_lp_fc_per_call(edf):
    """A 10 Hz low-pass instead of 30 Hz: the 15-30 Hz power almost
    disappears (below 1 %), the 1-8 Hz power stays (within 1 %)."""
    at_30 = run(edf, remove_art=False)[0]["eeg_data"]
    at_10 = run(edf, remove_art=False, params=changed(LP_fc=10))[0]["eeg_data"]
    for name in at_30.columns:
        freqs, power_30 = signal.periodogram(at_30[name].to_numpy(), 64)
        power_10 = signal.periodogram(at_10[name].to_numpy(), 64)[1]
        high, low = (freqs >= 15) & (freqs <= 30), (freqs >= 1) & (freqs <= 8)
        assert power_10[high].sum() < 0.01 * power_30[high].sum(), name
        assert power_10[low].sum() == pytest.approx(power_30[low].sum(), rel=0.01), name


@pytest.mark.parametrize("remove_art, settings", [(True, {"REMOVE_ART": 0}), (False, {"REMOVE_ART": 1})],
                         ids=["True over REMOVE_ART 0", "False over REMOVE_ART 1"])
def test_the_remove_art_argument_overrides_params(edf, remove_art, settings):
    assert_same(run(edf, remove_art=remove_art, params=changed(**settings)), run(edf, remove_art=remove_art))


def test_the_callers_params_are_not_changed(edf):
    """NumPy numbers are used as plain numbers in the call, and stay NumPy
    numbers in the caller's dictionary."""
    params = changed(ART_HIGH_VOLT=np.float32(3000), LP_fc=np.int64(25))
    before = copy.deepcopy(params)
    result = run(edf, params=params)
    assert params == before
    assert type(params["ART_HIGH_VOLT"]) is np.float32 and type(params["LP_fc"]) is np.int64
    assert_same(result, run(edf, params=changed(ART_HIGH_VOLT=3000, LP_fc=25)))


def test_the_functions_below_get_a_copy_with_plain_numbers(edf, monkeypatch):
    """main_preprocessing passes remove_artefacts and LPF_zero_phase a copy of
    the caller's params, groups and lists included (so nothing below can
    change the caller's dictionary), with NumPy numbers as Python numbers.
    Nothing below writes to params today, so outputs alone cannot show this."""
    params = changed(ART_HIGH_VOLT=np.float32(3000), LP_fc=np.int64(25))
    received = {}
    for name in ("remove_artefacts", "LPF_zero_phase"):
        def spy(*args, real=getattr(preprocessing_EEG, name), name=name, **kwargs):
            received[name] = kwargs["params"]
            return real(*args, **kwargs)
        monkeypatch.setattr(preprocessing_EEG, name, spy)
    run(edf, params=params)
    assert sorted(received) == ["LPF_zero_phase", "remove_artefacts"]
    for name, given in received.items():
        assert given == params, name
        assert given is not params and given["spectral"] is not params["spectral"], name
        assert given["BI_MONT"] is not params["BI_MONT"], name
        assert (type(given["ART_HIGH_VOLT"]), type(given["LP_fc"])) == (float, int), name


def without(params, key):
    del params[key]
    return params


@pytest.mark.parametrize("make, message", [
    (lambda: without(NEURAL_parameters.NEURAL_parameters(), "ART_HIGH_VOLT"), "params['ART_HIGH_VOLT'] is missing"),
    (lambda: changed(LP_fc="30"), "params['LP_fc'] must be a number, not a string ('30')"),
    (lambda: changed(ART_HIGH_VOLTS=3000), "params['ART_HIGH_VOLTS'] is not a setting of NEURAL_parameters()"),
    (lambda: changed(REMOVE_ART="yes"), "params['REMOVE_ART'] must be a number, not a string ('yes')"),
], ids=["missing", "text for a number", "unknown", "text for a switch"])
def test_invalid_params_are_rejected_before_the_file_is_read(tmp_path, make, message):
    with pytest.raises(ValueError) as error:
        run(tmp_path / "does_not_exist.edf", params=make())
    assert message in str(error.value)
    assert str(error.value).startswith("params does not match the structure of NEURAL_parameters()")


def test_direct_calls_take_params():
    """remove_artefacts passes params on to art_per_channel; LPF_zero_phase
    reads LP_fc from params."""
    signals = synthetic_edf.make_signals("artefacts")[:, :SECONDS * FS]
    ref = pd.DataFrame({e: signals[synthetic_edf.ELECTRODES.index(e)] / 10.0 for e in synthetic_edf.ELECTRODES})
    bip = utils.set_bi_montage(ref, FS)[0]

    def remove(params):
        with contextlib.redirect_stdout(io.StringIO()):
            return preprocessing_EEG.remove_artefacts(bip.copy(), np.array(list(bip.columns)), FS, ref.copy(),
                                                      np.array(list(ref.columns)), params=params)[1]

    assert remove(None)[HIGH_AMPLITUDE] > 0
    assert remove(changed(ART_HIGH_VOLT=3000))[HIGH_AMPLITUDE] == 0
    np.testing.assert_array_equal(remove(None)[:4], remove(NEURAL_parameters.NEURAL_parameters())[:4])

    channel = bip[["C3_O1"]]
    default = preprocessing_EEG.LPF_zero_phase(channel.copy(), FS)
    pd.testing.assert_frame_equal(
        preprocessing_EEG.LPF_zero_phase(channel.copy(), FS, params=NEURAL_parameters.NEURAL_parameters()),
        default, check_exact=True)
    assert not preprocessing_EEG.LPF_zero_phase(channel.copy(), FS, params=changed(LP_fc=10)).equals(default)
