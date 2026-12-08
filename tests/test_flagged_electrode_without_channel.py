"""remove_artefacts when the referential check flags an electrode that is in
no bipolar channel.

The referential check (low mean correlation between referential channels)
sets to NaN every bipolar channel that contains a flagged electrode. An
electrode can be in none: in a recording without C3, the channels C3_O1,
C3_T3 and F3_C3 cannot be formed, so O1, T3 and F3 are in no bipolar channel.
Appending that empty list of channels turned the channel indices into floats,
and np.delete then raised IndexError ("arrays used as indices must be of
integer (or boolean) type"), whether or not another flagged electrode had
channels. MATLAB remove_artefacts.m (line 84) appends the empty index and
goes on, so such an electrode removes nothing.

The expected values do not come from the code under test: this clean
recording has no artefact the other checks find, so each kept channel must
come out exactly as it went in, and each removed one all NaN.

Synthetic inputs only (tests/synthetic_edf.py), 120 s at 256 Hz. A flagged
electrode is replaced by independent noise (fixed seed), which has a mean
correlation near 0 with the others.
"""
import contextlib
import io

import numpy as np
import pandas as pd
import pytest

import synthetic_edf
from NEURAL_py_EEG import preprocessing_EEG, utils

pytestmark = pytest.mark.filterwarnings("ignore::RuntimeWarning")

FS = synthetic_edf.FS
SECONDS = 120
READER_ORDER = ["F3", "F4", "C3", "C4", "O1", "O2", "T3", "T4", "Cz"]  # as NEURAL's EDF reader
# Without C3: these four bipolar channels remain; F3, O1 and T3 are in none.
CHANNELS_WITHOUT_C3 = ["C4_O2", "C4_Cz", "C4_T4", "F4_C4"]
FLAG_MESSAGE = ":: remove channel (low ref. correlation):"


def referential_without_c3(noisy=(), order=None):
    """Referential EEG (uV) of the clean recording without C3; the electrodes
    in noisy are replaced by independent noise. order: column order (the
    order in which the check visits the electrodes)."""
    signals = synthetic_edf.make_signals("clean")[:, :SECONDS * FS]
    ref = pd.DataFrame({e: signals[synthetic_edf.ELECTRODES.index(e)] / 10.0
                        for e in READER_ORDER if e != "C3"})
    rng = np.random.default_rng(2026)
    for electrode in noisy:
        ref[electrode] = rng.standard_normal(len(ref)) * 10
    return ref[order] if order else ref


def remove(ref):
    """remove_artefacts on the bipolar montage of ref: the input bipolar
    data, the cleaned data, the amounts removed and what was printed."""
    bipolar = utils.set_bi_montage(ref, FS)[0]
    printed = io.StringIO()
    with contextlib.redirect_stdout(printed):
        cleaned, removed = preprocessing_EEG.remove_artefacts(
            bipolar.copy(), np.array(list(bipolar.columns)), FS,
            ref.copy(), np.array(list(ref.columns)))
    return bipolar, cleaned, removed, printed.getvalue()


def flag_lines(printed):
    return [line for line in printed.splitlines() if line.startswith(FLAG_MESSAGE)]


def check_result(bipolar, cleaned, removed, removed_channels):
    """Removed channels all NaN and reported; the others exactly as input;
    the other checks removed nothing."""
    assert list(bipolar.columns) == CHANNELS_WITHOUT_C3
    assert list(cleaned.columns) == CHANNELS_WITHOUT_C3
    for name in CHANNELS_WITHOUT_C3:
        if name in removed_channels:
            assert cleaned[name].isna().all(), name
        else:
            np.testing.assert_array_equal(cleaned[name].to_numpy(), bipolar[name].to_numpy(), err_msg=name)
    assert removed[:4] == [0, 0, 0, 0]
    if removed_channels:
        assert sorted(str(name) for name in removed[4]) == removed_channels
    else:
        assert removed[4] == "None removed"


def test_nothing_flagged():
    """Control: nothing flagged, nothing removed (this worked before the fix)."""
    bipolar, cleaned, removed, printed = remove(referential_without_c3())
    assert flag_lines(printed) == []
    check_result(bipolar, cleaned, removed, [])


def test_flagged_electrode_in_no_channel():
    """T3 is flagged, but C3_T3 does not exist: nothing is removed. Failed
    with IndexError before the fix."""
    bipolar, cleaned, removed, printed = remove(referential_without_c3(noisy=["T3"]))
    assert flag_lines(printed) == [FLAG_MESSAGE + " []"]  # T3 was flagged
    check_result(bipolar, cleaned, removed, [])


def test_two_flagged_electrodes_in_no_channel():
    """O1 and T3 flagged, neither in a channel: nothing is removed. Failed
    with IndexError before the fix."""
    bipolar, cleaned, removed, printed = remove(referential_without_c3(noisy=["O1", "T3"]))
    assert flag_lines(printed) == [FLAG_MESSAGE + " []"]
    check_result(bipolar, cleaned, removed, [])


@pytest.mark.parametrize("t3_first", [False, True], ids=["F4 checked first", "T3 checked first"])
def test_flagged_electrode_in_no_channel_with_one_in_a_channel(t3_first):
    """T3 and F4 flagged: F4_C4 (F4's only channel) is removed, T3 removes
    nothing. Failed with IndexError before the fix, in either order."""
    order = None
    if t3_first:
        order = ["T3"] + [e for e in READER_ORDER if e not in ("C3", "T3")]
    bipolar, cleaned, removed, printed = remove(referential_without_c3(noisy=["T3", "F4"], order=order))
    assert flag_lines(printed) == [FLAG_MESSAGE + " ['F4_C4']"]
    check_result(bipolar, cleaned, removed, ["F4_C4"])
