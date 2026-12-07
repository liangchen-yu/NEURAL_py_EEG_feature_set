"""Channel selection (channel_names, step c2) and hemisphere pairs (step c3).

c2: generate_all_features(..., channel_names=...) selects the named channels;
the outputs keep the recording's channel order, whatever the order of the
names (generate_all_features.select_channels), and connectivity uses the
pairs among the selected channels. Before, any
channel_names failed (a pandas KeyError; an array: a NumPy error). The names
are checked as neural_eeg_features 0.6.1 checks its channel names
(extraction._prepare_input): a list of nonempty strings, unique without case;
and each must be the label of exactly one channel. None and [] still mean all
channels. The same with either missing-data rule (a crash fix).

c3: with the reference missing-data rule (the default) the pairs are those of
neural_eeg_features 0.6.1's connectivity.infer_channel_pairs, also with this
NEURAL's '_' labels (connectivity_features.infer_channel_pairs); with the
original rule (the original settings) channel_hemisphere_pairs, as before.
PAIR_CASES holds, for each set of labels, the pairs expected here and those
the reference package's infer_channel_pairs gave (recorded once, in its own
environment, numba's cache outside both repositories). They differ only for
the '_' labels (DELIBERATE: the reference package pairs only '-').

Synthetic data only.
"""
import contextlib
import copy
import io
import warnings

import numpy as np
import pandas as pd
import pytest

import neural_eeg_features_inputs as inputs
import neural_outputs
from NEURAL_py_EEG import NEURAL_parameters, connectivity_features, generate_all_features

FS = 64
CHANNELS = list(inputs.CHANNELS)
FEATURES = ["spectral_power", "connectivity_BSI"]
PER_CHANNEL = ["spectral_flatness", "amplitude_env_mean", "FD", "rEEG_median"]  # one per group


def clean(seconds, channels=8):
    return inputs.make_input("64 Hz")[0][:seconds * FS, :channels].copy()


def run(x, labels, features, channel_names=None, params=None):
    data = {"eeg_data": pd.DataFrame(x, columns=list(labels)), "Fs": FS, "ch_labels": list(labels)}
    with warnings.catch_warnings(), contextlib.redirect_stdout(io.StringIO()):
        warnings.simplefilter("ignore")
        return generate_all_features.generate_all_features(data, channel_names=channel_names, feat_set=features,
                                                           params=copy.deepcopy(params))


def assert_same(a, b):
    """The five outputs of two generate_all_features calls are identical."""
    np.testing.assert_array_equal(np.asarray(a[0], dtype=float), np.asarray(b[0], dtype=float))
    assert a[1] == b[1]
    assert list(a[2]) == list(b[2])
    for name in a[2]:
        np.testing.assert_array_equal(a[2][name], b[2][name])
    pd.testing.assert_frame_equal(a[3], b[3])
    pd.testing.assert_frame_equal(a[4], b[4])


# ---------------------------------------------------------------------------
# c2. channel_names
# ---------------------------------------------------------------------------
def test_channel_names_select_the_channels_in_the_recordings_order():
    """With the defaults and with the original settings: None and [] give all
    channels; a list of names, in any order, gives exactly the five outputs of
    a recording of those channels in the recording's order (connectivity: the
    pairs among them), all names in reverse those of all channels; and each
    selected channel's per-epoch values of a feature of each group are its
    rows of the call with all channels, in the recording's order."""
    x = clean(128)  # one rEEG window
    for params in (None, neural_outputs.original_settings()):
        everything = run(x, CHANNELS, FEATURES, None, params)
        assert_same(run(x, CHANNELS, FEATURES, [], params), everything)
        assert_same(run(x, CHANNELS, FEATURES, CHANNELS[::-1], params), everything)
        for names in (["C3_T3"], ["C4_O2", "C3_O1"], np.array(["F4_C4", "C3_O1", "C4_O2"])):
            rows = sorted(CHANNELS.index(n) for n in names)
            assert_same(run(x, CHANNELS, FEATURES, names, params),
                        run(x[:, rows], [CHANNELS[i] for i in rows], FEATURES, None, params))
        names = ["F4_C4", "C3_O1", "C4_O2"]
        for feature in PER_CHANNEL:
            np.testing.assert_array_equal(run(x, CHANNELS, [feature], names, params)[0],
                                          run(x, CHANNELS, [feature], None, params)[0][[0, 1, 7]])


def test_unusable_channel_names_raise():
    """ValueError naming the problem, before any feature is computed, with
    either rule: one string, not a list; a name that is not a nonempty string;
    a name twice (without case and surrounding spaces); a name that is no
    channel's label, or the label of more than one channel."""
    x = clean(20)
    cases = [
        ("C3_O1", "a list of channel labels, not one string"),
        (5, "a list of channel labels"),
        (["C3_O1", ""], "nonempty strings; got '' at position 1"),
        (["C3_O1", "  "], "nonempty strings"),
        (["C3_O1", 3], "nonempty strings; got 3 at position 1"),
        ([None], "nonempty strings"),
        (["C3_O1", "c3_o1"], r"unique \(case-insensitive\); got 'C3_O1' and 'c3_o1'"),
        (["C3_O1", " C3_O1 "], r"unique \(case-insensitive\)"),
        (["C3_O1", "XX", "c4_o2"], "'XX', 'c4_o2': not a channel of the recording; its channels are 'C3_O1', "),
    ]
    for params in (None, neural_outputs.original_settings()):
        for names, message in cases:
            with pytest.raises(ValueError, match=message):
                run(x, CHANNELS, ["spectral_power"], names, params)
        labels = ["C3_O1", "C3_O1"] + CHANNELS[2:]  # two channels with one label
        with pytest.raises(ValueError, match="'C3_O1': more than one channel of the recording has this label"):
            run(x, labels, ["spectral_power"], ["C3_O1"], params)


# ---------------------------------------------------------------------------
# c3. Hemisphere pairs
# ---------------------------------------------------------------------------
# name: (labels, the pairs here (reference rule), the reference package's infer_channel_pairs)
PAIR_CASES = {
    "fork montage (_)": (["C3_O1", "C4_O2", "Cz_C3", "C4_Cz", "C3_T3", "C4_T4", "F3_C3", "F4_C4"],
                         [("C3_O1", "C4_O2"), ("C3_T3", "C4_T4"), ("F3_C3", "F4_C4")],
                         []),
    "reference style (-)": (["C3-O1", "C4-O2", "Cz-C3", "C4-Cz", "C3-T3", "C4-T4", "F3-C3", "F4-C4"],
                            [("C3-O1", "C4-O2"), ("C3-T3", "C4-T4"), ("F3-C3", "F4-C4")],
                            [("C3-O1", "C4-O2"), ("C3-T3", "C4-T4"), ("F3-C3", "F4-C4")]),
    "reversed (-)": (["C3-O1", "O2-C4", "F3-C3", "C4-F4"],
                     [("C3-O1", "O2-C4"), ("F3-C3", "C4-F4")],
                     [("C3-O1", "O2-C4"), ("F3-C3", "C4-F4")]),
    "reversed (_)": (["C3_O1", "O2_C4", "F3_C3", "C4_F4"],
                     [("C3_O1", "O2_C4"), ("F3_C3", "C4_F4")],
                     []),
    "lower case (-)": (["c3-o1", "c4-o2"], [("c3-o1", "c4-o2")], [("c3-o1", "c4-o2")]),
    "mixed case (-)": (["Fp1-T3", "Fp2-T4", "fp1-f3", "FP2-F4"],
                       [("Fp1-T3", "Fp2-T4"), ("fp1-f3", "FP2-F4")],
                       [("Fp1-T3", "Fp2-T4"), ("fp1-f3", "FP2-F4")]),
    "lower case (_)": (["c3_o1", "c4_o2"], [("c3_o1", "c4_o2")], []),
    "lower left (_)": (["c3_o1", "C4_O2"], [("c3_o1", "C4_O2")], []),
    "lower right (_)": (["C3_O1", "c4_o2"], [("C3_O1", "c4_o2")], []),
    "midline only": (["Fz-Cz", "Cz-Pz", "Fz_Cz", "Cz_Pz"], [], []),
    "shared electrode (-)": (["C3-Cz", "Cz-C4", "Cz-C3", "C4-Cz"], [], []),
    "shared electrode (_)": (["C3_Cz", "Cz_C4"], [], []),
    "referential": (["C3", "C4", "O1", "O2", "Fp1", "Fp2"], [], []),
    "unpaired": (["C3-O1", "F4-C4", "T3-O1"], [], []),
    "even number first (-)": (["C4-P4", "C5-P5"], [], []),  # C4-P4 is no left channel; C6-P6 is absent
    "10-10 numbers 9/10 (-)": (["F9-T9", "F10-T10"], [("F9-T9", "F10-T10")], [("F9-T9", "F10-T10")]),
    "10-10 numbers 9/10 (_)": (["T9_P9", "T10_P10"], [("T9_P9", "T10_P10")], []),
    "transverse (C3-C4)": (["C3-C4", "F3-F4"], [], []),
    "both orders present": (["C3-O1", "O2-C4", "C4-O2"], [("C3-O1", "C4-O2")], [("C3-O1", "C4-O2")]),
    "case-insensitive duplicate": (["C3-O1", "c3-o1", "C4-O2"], [("C3-O1", "C4-O2")], [("C3-O1", "C4-O2")]),
    "mixed separators": (["C3-O1", "C4_O2", "F3_C3", "F4-C4"], [], []),
    "padded and prefixed": ([" C3-O1 ", "C4-O2", "EEG F3-C3", "EEG F4-C4"],
                            [(" C3-O1 ", "C4-O2"), ("EEG F3-C3", "EEG F4-C4")],
                            [(" C3-O1 ", "C4-O2"), ("EEG F3-C3", "EEG F4-C4")]),
    "other separators": (["C3/O1", "C4/O2", "C3O1", "C4O2"], [], []),
    "two-digit numbers (-)": (["X11-Y13", "X12-Y14"], [("X11-Y13", "X12-Y14")], [("X11-Y13", "X12-Y14")]),
    "two digits read one by one (-)": (["X11-Y13", "X22-Y24"], [], []),
    "two-digit numbers (_)": (["X11_Y13", "X12_Y14"], [("X11_Y13", "X12_Y14")], []),
}
# where the pairs here deliberately differ from the reference package's: '_' labels
DELIBERATE = {"fork montage (_)", "reversed (_)", "lower case (_)", "lower left (_)", "lower right (_)",
              "10-10 numbers 9/10 (_)", "two-digit numbers (_)"}


def pairs_of(function, labels):
    ipairs = function(np.array(labels))
    assert ipairs.shape[0] == 2 and ipairs.dtype.kind == "i"
    return [(labels[a], labels[b]) for a, b in ipairs.T]


def test_inferred_pairs():
    """infer_channel_pairs on every set of labels: the expected pairs; the
    reference package's, except for the '_' labels (DELIBERATE), where they
    are its rules applied to '_'. Nothing raises or warns."""
    for name, (labels, expected, reference) in PAIR_CASES.items():
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            assert pairs_of(connectivity_features.infer_channel_pairs, labels) == expected, name
        assert (expected != reference) == (name in DELIBERATE), name
    # the '_' labels pair as their '-' versions do in the reference package
    for name in DELIBERATE:
        labels, expected, _ = PAIR_CASES[name]
        dashed = [label.replace("_", "-") for label in labels]
        assert pairs_of(connectivity_features.infer_channel_pairs, dashed) == [
            (a.replace("_", "-"), b.replace("_", "-")) for a, b in expected], name


def test_the_original_pairs_are_unchanged():
    """channel_hemisphere_pairs (the original rule's) as before: the montage's
    pairs, none for lower case on the right side, the digits one by one (11 ->
    22), a name with another separator or none paired, and ValueError for a
    label with both odd and even digits."""
    old = connectivity_features.channel_hemisphere_pairs
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        assert pairs_of(old, PAIR_CASES["fork montage (_)"][0]) == PAIR_CASES["fork montage (_)"][1]
        assert pairs_of(old, ["c3-o1", "c4-o2"]) == []
        assert pairs_of(old, ["X11-Y13", "X22-Y24"]) == [("X11-Y13", "X22-Y24")]
        assert pairs_of(old, ["C3/O1", "C4/O2", "C3O1", "C4O2"]) == [("C3/O1", "C4/O2"), ("C3O1", "C4O2")]
        with pytest.raises(ValueError, match="both odd and even in channel: F10-T10"):
            old(np.array(["F9-T9", "F10-T10"]))


def test_connectivity_pairs_by_rule():
    """main_connectivity on one 16 s pair: with the reference rule, labels in
    lower case, reversed with '_', or 9/10 give exactly the values of the
    montage's labels; with the original rule NaN (no pair), and the 9/10
    labels raise as before. generate_all_features at the defaults with the
    montage's labels in lower case: the same outputs as with the montage's."""
    x = clean(16, 2).T.copy()

    def bsi(rule, labels):
        params = NEURAL_parameters.NEURAL_parameters()
        params["MISSING_DATA_RULE"] = rule
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            return connectivity_features.main_connectivity(
                x.copy(), FS, "connectivity_BSI", np.array(labels),
                NEURAL_parameters.group_settings(params, "connectivity"))

    montage = bsi("reference", ["C3_O1", "C4_O2"])
    assert np.isfinite(montage).all()
    np.testing.assert_array_equal(bsi("original", ["C3_O1", "C4_O2"]), montage)
    for labels in (["c3-o1", "c4-o2"], ["C3_O1", "O2_C4"], ["F9-T9", "F10-T10"]):
        np.testing.assert_array_equal(bsi("reference", labels), montage)
        if labels[0] == "F9-T9":
            with pytest.raises(ValueError, match="both odd and even"):
                bsi("original", labels)
        else:
            assert np.isnan(bsi("original", labels)).all()
    y = clean(20)
    assert_same(run(y, [c.lower() for c in CHANNELS], ["connectivity_BSI"]),
                run(y, CHANNELS, ["connectivity_BSI"]))
