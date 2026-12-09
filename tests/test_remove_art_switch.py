"""The REMOVE_ART and ART_REF_CHECK switches in preprocessing_EEG.main_preprocessing.

MATLAB NEURAL removes artefacts only if REMOVE_ART is on
(preprocessing/resample_savemat.m: if(REMOVE_ART) ... end). The Python
version now does the same. remove_art=None (the default) reads REMOVE_ART
from NEURAL_parameters.py, which is 1; True and False override it.

ART_REF_CHECK (default 1) skips, when 0, only the first artefact check (low
correlation between referential channels): main_preprocessing then passes no
referential data, as MATLAB remove_artefacts.m skips that check without them;
the other checks still run. REMOVE_ART = 0 (or remove_art=False) takes
precedence. It is read from params or, without params, from
NEURAL_parameters.py.

Each test writes synthetic EEG from utils.gen_test_EEGdata (fixed seed) to an
EDF file in pytest's temporary folder. No real recordings are used.
"""
import contextlib
import copy
import io

import mne
import numpy as np
import pandas as pd
import pytest

import synthetic_edf
from NEURAL_py_EEG import NEURAL_parameters, generate_all_features, preprocessing_EEG, utils

SEED = 2026
DURATION = 120  # seconds

# NEURAL's default EDF header uses physical minimum -5482.288 (9 characters);
# an EDF header field holds 8, so pyedflib warns and stores -5482.28.
# Expected, so not shown.
pytestmark = pytest.mark.filterwarnings("ignore:Physical minimum:UserWarning")


def write_edf(path, Fs, spikes=False, c3_c4_reference=False):
    """Write synthetic EEG (9 electrodes) to an EDF file and return its path.

    spikes: add three 300 uV one-sample spikes to F4. Each is a sudden jump
        (over 200 uV between samples), so remove_artefacts removes 0.5 s on
        each side of it, in every channel.
    c3_c4_reference: re-reference every electrode to the average of C3 and C4.
    """
    state = np.random.get_state()  # do not change numpy's random state for other tests
    np.random.seed(SEED)
    try:
        eeg = utils.gen_test_EEGdata(DURATION, Fs)["eeg_data_ref"]
    finally:
        np.random.set_state(state)
    if spikes:
        for second in (30, 60, 90):
            eeg.loc[second * Fs, "F4"] += 300
    if c3_c4_reference:
        eeg = eeg.sub((eeg["C3"] + eeg["C4"]) / 2, axis=0)
    utils.save_pd_as_edf(eeg, str(path), Fs=Fs)
    return path


def run(path, **kwargs):
    with mne.utils.use_log_level("WARNING"):  # only hides mne's progress messages
        return preprocessing_EEG.main_preprocessing(str(path), **kwargs)


def must_not_be_called(*args, **kwargs):
    raise AssertionError("remove_artefacts was called")


def all_nan_channels(eeg):
    return [name for name in eeg.columns if eeg[name].isna().all()]


def test_default_is_the_same_as_remove_art_true(tmp_path):
    path = write_edf(tmp_path / "spikes.edf", 256, spikes=True)

    default_data, default_removed = run(path)
    true_data, true_removed = run(path, remove_art=True)

    pd.testing.assert_frame_equal(default_data["eeg_data"], true_data["eeg_data"], check_exact=True)
    assert default_data["Fs"] == true_data["Fs"]
    assert default_data["ch_labels"] == true_data["ch_labels"]
    np.testing.assert_array_equal(default_removed[:4], true_removed[:4])
    np.testing.assert_array_equal(default_removed[4], true_removed[4])
    # artefacts were removed, so the comparison checks the removal path
    assert default_removed[3] > 0
    assert default_data["eeg_data"].isna().any().all()


def test_remove_art_false_skips_remove_artefacts(tmp_path, monkeypatch):
    path = write_edf(tmp_path / "spikes.edf", 256, spikes=True)
    monkeypatch.setattr(preprocessing_EEG, "remove_artefacts", must_not_be_called)

    data, amount_removed = run(path, remove_art=False)

    assert amount_removed is None
    assert not data["eeg_data"].isna().any().any()


def test_remove_art_0_in_parameters_skips_remove_artefacts(tmp_path, monkeypatch):
    path = write_edf(tmp_path / "spikes.edf", 256, spikes=True)
    neural_parameters = NEURAL_parameters.NEURAL_parameters

    def parameters_with_remove_art_off():
        params = neural_parameters()
        params["REMOVE_ART"] = 0
        return params

    monkeypatch.setattr(NEURAL_parameters, "NEURAL_parameters", parameters_with_remove_art_off)
    monkeypatch.setattr(preprocessing_EEG, "remove_artefacts", must_not_be_called)

    data, amount_removed = run(path)  # remove_art=None: use REMOVE_ART

    assert amount_removed is None
    assert not data["eeg_data"].isna().any().any()


def test_c3_c4_reference_at_200_hz(tmp_path):
    """With the C3/C4-average reference, C3 and C4 have a low mean correlation
    with the other electrodes, and every bipolar channel contains C3 or C4.
    So the referential check removes all 8 bipolar channels. Turning artefact
    removal off keeps them."""
    path = write_edf(tmp_path / "c3_c4_reference.edf", 200, c3_c4_reference=True)

    on_data, on_removed = run(path, remove_art=True)
    off_data, off_removed = run(path, remove_art=False)

    assert len(on_data["eeg_data"].columns) == 8
    assert all_nan_channels(on_data["eeg_data"]) == list(on_data["eeg_data"].columns)
    assert len(off_data["eeg_data"].columns) == 8
    assert all_nan_channels(off_data["eeg_data"]) == []
    assert off_removed is None


# ---------------------------------------------------------------------------
# ART_REF_CHECK
# ---------------------------------------------------------------------------
READER_ORDER = ["F3", "F4", "C3", "C4", "O1", "O2", "T3", "T4", "Cz"]  # load_edf_EEG_file's order


def with_settings(**settings):
    params = NEURAL_parameters.NEURAL_parameters()
    params.update(settings)
    return params


def assert_same(first, second):
    """Two main_preprocessing results with artefact removal, exactly equal."""
    (data1, removed1), (data2, removed2) = first, second
    pd.testing.assert_frame_equal(data1["eeg_data"], data2["eeg_data"], check_exact=True)
    assert (data1["Fs"], data1["ch_labels"]) == (data2["Fs"], data2["ch_labels"])
    np.testing.assert_array_equal(removed1[:4], removed2[:4])
    np.testing.assert_array_equal(removed1[4], removed2[4])


class Stop(Exception):
    pass


def referential_data_passed(path, monkeypatch, **kwargs):
    """The referential channels main_preprocessing passes to remove_artefacts
    (stopped there, before any check runs)."""
    passed = []

    def spy(data, ch_labels, Fs, data_ref, ch_labels_ref, params=None):
        passed.append((list(data_ref.columns), list(ch_labels_ref)))
        raise Stop

    monkeypatch.setattr(preprocessing_EEG, "remove_artefacts", spy)
    with pytest.raises(Stop):
        run(path, **kwargs)
    return passed[0]


def test_art_ref_check_is_on_by_default(tmp_path, monkeypatch):
    path = write_edf(tmp_path / "ordinary_reference.edf", 256)
    assert NEURAL_parameters.NEURAL_parameters()["ART_REF_CHECK"] == 1
    assert referential_data_passed(path, monkeypatch) == (READER_ORDER, READER_ORDER)


@pytest.mark.parametrize("value, runs", [(1, True), (True, True), (np.True_, True),
                                         (0, False), (False, False), (np.int64(0), False)],
                         ids=["1", "True", "numpy True", "0", "False", "numpy 0"])
def test_art_ref_check_values(tmp_path, monkeypatch, value, runs):
    """On: the referential data are passed; off: none (an empty DataFrame)."""
    path = write_edf(tmp_path / "ordinary_reference.edf", 256)
    passed = referential_data_passed(path, monkeypatch, params=with_settings(ART_REF_CHECK=value))
    assert passed == ((READER_ORDER, READER_ORDER) if runs else ([], []))


def test_art_ref_check_off_with_the_c3_c4_reference(tmp_path):
    """The recording of test_c3_c4_reference_at_200_hz, with spikes in F4.
    The referential check removes all 8 channels; skipped alone, the channels
    are kept and the sudden-jump check still removes the spikes. Re-referencing
    does not change the bipolar channels, so the result is that of the same EEG
    with its ordinary reference, where the referential check removes nothing:
    the same NaN and amounts, values within 1 uV (each file is stored with
    16-bit resolution, 0.17 uV per step)."""
    c3_c4 = write_edf(tmp_path / "c3_c4_reference.edf", 200, spikes=True, c3_c4_reference=True)
    ordinary = write_edf(tmp_path / "ordinary_reference.edf", 200, spikes=True)

    on_data, on_removed = run(c3_c4)
    off_data, off_removed = run(c3_c4, params=with_settings(ART_REF_CHECK=0))
    expected_data, expected_removed = run(ordinary)

    assert all_nan_channels(on_data["eeg_data"]) == list(on_data["eeg_data"].columns)
    assert len(on_removed[4]) == 8
    off, expected = off_data["eeg_data"], expected_data["eeg_data"]
    assert list(off.columns) == list(expected.columns) and len(off.columns) == 8
    assert all_nan_channels(off) == []
    assert off_removed[3] > 0  # the spikes
    assert off.isna().any().all()  # their samples are removed from every channel
    assert expected_removed[4] == "None removed" == off_removed[4]
    np.testing.assert_array_equal(off_removed[:4], expected_removed[:4])
    np.testing.assert_array_equal(off.isna().to_numpy(), expected.isna().to_numpy())
    np.testing.assert_allclose(off.to_numpy(), expected.to_numpy(), rtol=0, atol=1.0)


@pytest.mark.parametrize("spikes", [False, True], ids=["clean", "spikes"])
def test_art_ref_check_off_changes_nothing_where_the_check_removes_nothing(tmp_path, spikes):
    path = write_edf(tmp_path / "ordinary_reference.edf", 256, spikes=spikes)
    on = run(path)
    assert on[1][4] == "None removed"
    assert (on[1][3] > 0) == spikes
    assert_same(run(path, params=with_settings(ART_REF_CHECK=0)), on)


@pytest.mark.parametrize("kwargs", [{"params": with_settings(REMOVE_ART=0, ART_REF_CHECK=0)},
                                    {"remove_art": False, "params": with_settings(ART_REF_CHECK=0)}],
                         ids=["REMOVE_ART 0", "remove_art False"])
def test_artefact_removal_off_takes_precedence(tmp_path, monkeypatch, kwargs):
    path = write_edf(tmp_path / "c3_c4_reference.edf", 200, spikes=True, c3_c4_reference=True)
    expected, _ = run(path, remove_art=False)
    monkeypatch.setattr(preprocessing_EEG, "remove_artefacts", must_not_be_called)
    data, amount_removed = run(path, **kwargs)
    assert amount_removed is None
    pd.testing.assert_frame_equal(data["eeg_data"], expected["eeg_data"], check_exact=True)


def test_art_ref_check_in_params_or_in_the_file(tmp_path, monkeypatch):
    path = write_edf(tmp_path / "c3_c4_reference.edf", 200, spikes=True, c3_c4_reference=True)
    per_call = run(path, params=with_settings(ART_REF_CHECK=0))
    edited = with_settings(ART_REF_CHECK=0)
    monkeypatch.setattr(NEURAL_parameters, "NEURAL_parameters", lambda: copy.deepcopy(edited))
    in_the_file = run(path)
    assert_same(per_call, in_the_file)
    assert all_nan_channels(in_the_file[0]["eeg_data"]) == []




def direct_inputs():
    """Referential and bipolar EEG (uV) of the first 120 s of the synthetic
    "artefacts" recording: F4 is loose (the referential check removes F4_C4)
    and Cz shorted to C4 (the coupling check removes C4_Cz)."""
    signals = synthetic_edf.make_signals("artefacts")[:, :120 * synthetic_edf.FS]
    ref = pd.DataFrame({e: signals[synthetic_edf.ELECTRODES.index(e)] / 10.0 for e in READER_ORDER})
    return ref, utils.set_bi_montage(ref, synthetic_edf.FS)[0]


def remove_directly(ref, bip, params=None):
    with contextlib.redirect_stdout(io.StringIO()):
        return preprocessing_EEG.remove_artefacts(bip.copy(), np.array(list(bip.columns)), synthetic_edf.FS,
                                                  ref, np.array(list(ref.columns)), params=params)


def assert_same_removal(first, second):
    pd.testing.assert_frame_equal(first[0], second[0], check_exact=True)
    np.testing.assert_array_equal(first[1][:4], second[1][:4])
    np.testing.assert_array_equal(first[1][4], second[1][4])


def test_a_direct_call_honours_art_ref_check():
    """remove_artefacts called directly: ART_REF_CHECK 0 skips the referential
    check although referential data are given (the same as giving none, and
    those data are not changed); 1 is as before (params None)."""
    ref, bip = direct_inputs()
    untouched = ref.copy()
    off = remove_directly(ref, bip, with_settings(ART_REF_CHECK=0))
    pd.testing.assert_frame_equal(ref, untouched, check_exact=True)
    assert_same_removal(off, remove_directly(pd.DataFrame(), bip))
    assert sorted(off[1][4]) == ["C4_Cz"]  # the coupling check still runs

    on = remove_directly(ref.copy(), bip, with_settings(ART_REF_CHECK=1))
    assert_same_removal(on, remove_directly(ref.copy(), bip))
    assert sorted(on[1][4]) == ["C4_Cz", "F4_C4"]


# ART_REF_CHECK must be exactly 0 or 1 (NEURAL_parameters.switch_problem), and
# every entry point (check_parameters, generate_all_features,
# main_preprocessing and remove_artefacts called directly) agrees: the same
# values accepted, the same rejected, with the same message.
VALID = [(0, False), (1, True), (True, True), (False, False), (np.int64(0), False), (np.bool_(True), True)]
VALID_IDS = ["0", "1", "True", "False", "numpy int 0", "numpy True"]
INVALID = [2, -1, 0.5, np.nan, 1.0, np.timedelta64(0, "s"), "1", None,
           0.0, np.float64(1.0), np.datetime64(0, "s"), np.array(1), [1]]
INVALID_IDS = ["2", "-1", "0.5", "NaN", "1.0", "timedelta 0 s", "text", "None",
               "0.0", "numpy float 1.0", "datetime", "zero-dimensional array", "list"]


def rejected(value):
    return ("params does not match the structure of NEURAL_parameters(): "
            "params['ART_REF_CHECK'] must be 0, 1, True or False; got %r" % (value,))


def features(params=None):
    """A few features of 3 minutes of synthetic EEG (quick; the same EEG each time)."""
    np.random.seed(SEED)
    data_st = utils.gen_test_EEGdata(3 * 60, 64, 1)
    with contextlib.redirect_stdout(io.StringIO()):
        return generate_all_features.generate_all_features(data_st, feat_set=["spectral_relative_power"],
                                                           params=params)


def assert_same_features(first, second):
    for a, b in zip(first, second):
        if isinstance(a, pd.DataFrame):
            pd.testing.assert_frame_equal(a, b, check_exact=True)
        else:
            np.testing.assert_equal(a, b)  # nested lists and arrays; NaN in the same places


@pytest.mark.parametrize("value", INVALID, ids=INVALID_IDS)
def test_every_entry_point_rejects_another_art_ref_check_value(tmp_path, value):
    params = with_settings(ART_REF_CHECK=value)
    ref, bip = direct_inputs()
    calls = {
        "check_parameters": lambda: NEURAL_parameters.check_parameters(params),
        "generate_all_features": lambda: features(params),
        "main_preprocessing": lambda: run(tmp_path / "does_not_exist.edf", params=params),  # before the file is read
        "remove_artefacts": lambda: remove_directly(ref, bip, params),
    }
    for name, call in calls.items():
        with pytest.raises(ValueError) as error:
            call()
        assert str(error.value) == rejected(value), name


@pytest.mark.parametrize("value", [np.array(0), np.array(1), 2, np.float64(0.0), np.timedelta64(0, "s")],
                         ids=["zero-dimensional array 0", "zero-dimensional array 1", "2", "numpy float 0.0",
                              "timedelta 0 s"])
def test_every_entry_point_rejects_another_art_ref_check_value_in_the_file(tmp_path, monkeypatch, value):
    """The same without params: the value in NEURAL_parameters.py is checked as
    it is, before anything converts it (np.array(0) would become 0 and skip
    the check)."""
    edited = with_settings(ART_REF_CHECK=value)
    monkeypatch.setattr(NEURAL_parameters, "NEURAL_parameters", lambda: copy.deepcopy(edited))
    ref, bip = direct_inputs()
    calls = {
        "check_parameters": lambda: NEURAL_parameters.check_parameters(NEURAL_parameters.NEURAL_parameters()),
        "generate_all_features": lambda: features(),
        "main_preprocessing": lambda: run(tmp_path / "does_not_exist.edf"),  # before the file is read
        "remove_artefacts": lambda: remove_directly(ref, bip),
    }
    for name, call in calls.items():
        with pytest.raises(ValueError) as error:
            call()
        assert str(error.value) == rejected(value), name


@pytest.mark.parametrize("value, runs", VALID, ids=VALID_IDS)
def test_every_entry_point_accepts_0_and_1(value, runs):
    """check_parameters and generate_all_features accept the value (the
    features do not depend on it); remove_artefacts called directly runs the
    referential check or not. main_preprocessing: test_art_ref_check_values."""
    params = with_settings(ART_REF_CHECK=value)
    NEURAL_parameters.check_parameters(params)
    assert_same_features(features(params), features())

    ref, bip = direct_inputs()
    expected = remove_directly(ref.copy(), bip) if runs else remove_directly(pd.DataFrame(), bip)
    assert_same_removal(remove_directly(ref.copy(), bip, params), expected)


def without_art_ref_check():
    params = NEURAL_parameters.NEURAL_parameters()
    del params["ART_REF_CHECK"]
    return params


def test_params_without_art_ref_check_count_as_1(tmp_path):
    """A full params written for a version without ART_REF_CHECK is accepted
    by check_parameters, main_preprocessing, remove_artefacts and
    generate_all_features, and gives the same as the defaults."""
    NEURAL_parameters.check_parameters(without_art_ref_check())
    path = write_edf(tmp_path / "c3_c4_reference.edf", 200, spikes=True, c3_c4_reference=True)
    params = without_art_ref_check()
    data, removed = run(path, params=params)
    assert "ART_REF_CHECK" not in params  # not added to the caller's dictionary
    assert_same((data, removed), run(path))
    assert len(removed[4]) == 8  # the check ran

    ref, bip = direct_inputs()
    assert_same_removal(remove_directly(ref.copy(), bip, without_art_ref_check()), remove_directly(ref.copy(), bip))

    data_st = utils.gen_test_EEGdata(5 * 60, 64, 1)
    feat_set = ["spectral_relative_power", "rEEG_CV"]
    with_key = generate_all_features.generate_all_features(copy.deepcopy(data_st), feat_set=feat_set)
    missing = generate_all_features.generate_all_features(copy.deepcopy(data_st), feat_set=feat_set,
                                                          params=without_art_ref_check())
    assert_same_features(with_key, missing)
