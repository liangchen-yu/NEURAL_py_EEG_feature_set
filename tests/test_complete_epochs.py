"""generate_all_features: complete epochs only, as in neural_eeg_features 0.6.1
(the reference package; its docs/definitions.md, "Missing data and recording
boundaries": "Ordinary epochs are complete windows only: trailing incomplete
data do not create an additional epoch. A recording shorter than one ordinary
epoch raises ValueError when ordinary features are requested.").

With an epoch of L samples (floor(EPOCH_LENGTH * Fs)) and a hop of H samples,
N samples give (N - L) // H + 1 epochs, epoch k holding samples k * H to
k * H + L - 1. Before, NEURAL also made a final epoch padded with NaN
(ceil((N - (L - H)) / H) epochs; the unused copy
preprocessing_EEG.overlap_epochs keeps that rule). A recording shorter than
one epoch raises ValueError when an epoch-based feature is requested; IBI
features (whole recording) and an empty request still work. Since step 6b the
IBI features need 64 Hz with the default missing-data rule (the bundled burst
detector): at other rates they raise that first (RATE_ERROR), and with the
original rule they work as before.

Checked at the defaults (16 s with 75 % overlap, those of the reference
package since 3d; the settings are not passed) and at the original NEURAL's
64 s with 50 % (passed as params).

Synthetic data only.
"""
import contextlib
import io
import warnings

import numpy as np
import pandas as pd
import pytest

from NEURAL_py_EEG import IBI_features, NEURAL_parameters, generate_all_features, preprocessing_EEG, utils

LABELS = ["C3_O1", "C4_O2"]
# (EPOCH_LENGTH in seconds, EPOCH_OVERLAP in percent)
DEFAULT, ORIGINAL = (16, 75), (64, 50)
# The IBI features at a rate other than 64 Hz with the default missing-data rule (step 6b)
RATE_ERROR = r"^IBI burst detection requires EEG sampled at exactly 64 Hz"


@pytest.fixture(params=[DEFAULT, ORIGINAL], ids=["16 s 75 %", "64 s 50 %"])
def epochs(request):
    return request.param


def epoch_layout(Fs, epochs):
    hop, L, dum = utils.gen_epoch_window(epochs[1], epochs[0], "rect", Fs)
    return int(hop), int(L)


def edge_lengths(Fs, epochs):
    """(N, expected number of epochs or None for ValueError)."""
    hop, L = epoch_layout(Fs, epochs)
    return [(L - 1, None), (L, 1), (L + hop - 1, 1), (L + hop, 2), (L + 3 * hop, 4),
            (L + 3 * hop + hop // 2, 4)]


def data(N, Fs, seed=1):
    rng = np.random.default_rng(seed)
    return {"eeg_data": pd.DataFrame(rng.normal(size=(N, 2)), columns=LABELS), "Fs": Fs, "ch_labels": LABELS}


def settings(epochs):
    """None (the settings are not passed) for the defaults."""
    if epochs == DEFAULT:
        return None
    params = NEURAL_parameters.NEURAL_parameters()
    params["EPOCH_LENGTH"], params["EPOCH_OVERLAP"] = epochs
    return params


def run(N, Fs, feat_set, epochs=DEFAULT, **changes):
    """generate_all_features with the epochs and other changed settings
    (changes, e.g. MISSING_DATA_RULE='original')."""
    params = settings(epochs)
    if changes:
        params = params or NEURAL_parameters.NEURAL_parameters()
        params.update(changes)
    with warnings.catch_warnings(), contextlib.redirect_stdout(io.StringIO()):
        warnings.simplefilter("ignore")
        return generate_all_features.generate_all_features(data(N, Fs), feat_set=feat_set, params=params)


def test_default_epochs():
    params = NEURAL_parameters.NEURAL_parameters()
    assert (params["EPOCH_LENGTH"], params["EPOCH_OVERLAP"]) == DEFAULT


# The reference package's epochs (its extraction._epochs, version 0.6.1) at
# its defaults, recorded on these lengths (it is not needed to run this test):
# (rate, samples, epoch length, start of each epoch or their number, None if it
# raises "Recording is shorter than one analysis epoch"). Lengths: L - 1, L,
# L + H - 1, L + H, L + 3H, L + 3H + H // 2 samples, 300 s, 1000 s and 3600 s.
# At 64.1 Hz the epoch has 1025 samples, 4 * 256 + 1: the 'rect' and 'hamm'
# hops differ at 75 % only for such lengths (tests/test_epoch_count.py).
REFERENCE_EPOCHS = [
    (64, 1023, 1024, None), (64, 1024, 1024, [0]), (64, 1279, 1024, [0]), (64, 1280, 1024, [0, 256]),
    (64, 1792, 1024, [0, 256, 512, 768]), (64, 1920, 1024, [0, 256, 512, 768]),
    (64, 19200, 1024, 72), (64, 64000, 1024, 247), (64, 230400, 1024, 897),
    (256, 4095, 4096, None), (256, 4096, 4096, [0]), (256, 5119, 4096, [0]), (256, 5120, 4096, [0, 1024]),
    (256, 7168, 4096, [0, 1024, 2048, 3072]), (256, 7680, 4096, [0, 1024, 2048, 3072]),
    (256, 76800, 4096, 72), (256, 256000, 4096, 247), (256, 921600, 4096, 897),
    (63.93, 1021, 1022, None), (63.93, 1022, 1022, [0]), (63.93, 1277, 1022, [0]), (63.93, 1278, 1022, [0, 256]),
    (63.93, 1790, 1022, [0, 256, 512, 768]), (63.93, 1918, 1022, [0, 256, 512, 768]),
    (63.93, 19179, 1022, 71), (63.93, 63930, 1022, 246), (63.93, 230148, 1022, 896),
    (64.1, 1024, 1025, None), (64.1, 1025, 1025, [0]), (64.1, 1281, 1025, [0]), (64.1, 1282, 1025, [0, 257]),
    (64.1, 1796, 1025, [0, 257, 514, 771]), (64.1, 1924, 1025, [0, 257, 514, 771]),
    (64.1, 19230, 1025, 71), (64.1, 64099, 1025, 246), (64.1, 230759, 1025, 894),
]


@pytest.mark.parametrize("Fs, N, L, starts", REFERENCE_EPOCHS, ids=["%g Hz %d" % case[:2] for case in REFERENCE_EPOCHS])
def test_default_epochs_are_the_reference_package_s(Fs, N, L, starts):
    """At the defaults: the same epochs, and as many rows in every output."""
    params = NEURAL_parameters.NEURAL_parameters()
    length, overlap = params["EPOCH_LENGTH"], params["EPOCH_OVERLAP"]
    x = np.arange(N, dtype=float)
    if starts is None:
        assert generate_all_features.get_max_num_epochs(params, N, Fs) == 0
        for call in (lambda: generate_all_features.overlap_epochs(x, Fs, length, overlap),
                     lambda: run(N, Fs, ["spectral_power"])):
            with pytest.raises(ValueError, match="shorter than one analysis epoch"):
                call()
        if Fs == 64:
            assert run(N, Fs, ["IBI_burst_number"])[3].shape == (0, 1)
        else:  # the bundled burst detector needs 64 Hz (step 6b); the original rule's IBI as before
            with pytest.raises(ValueError, match=RATE_ERROR):
                run(N, Fs, ["IBI_burst_number"])
            assert run(N, Fs, ["IBI_burst_number"], MISSING_DATA_RULE="original")[3].shape == (0, 1)
        return
    found = generate_all_features.overlap_epochs(x, Fs, length, overlap)
    count = starts if isinstance(starts, int) else len(starts)
    assert found.shape == (count, L)
    if not isinstance(starts, int):
        assert found[:, 0].tolist() == starts and found[:, -1].tolist() == [start + L - 1 for start in starts]
    assert generate_all_features.epoch_count(N, Fs, length, overlap) == count
    assert generate_all_features.get_max_num_epochs(params, N, Fs) == count
    if count <= 4:
        per_epochs, names, feat_st, median_ch, median_all = run(N, Fs, ["spectral_power"])
        assert median_ch.shape == (count, 4) and np.shape(per_epochs) == (2, count, 4)
        assert np.isfinite(median_ch.to_numpy(dtype=float)).all()
        assert run(N, Fs, ["connectivity_BSI"])[3].shape == (count, 4)


@pytest.mark.parametrize("Fs", [64, 256, 63.93])
def test_epoch_counts_and_starts(Fs, epochs):
    """At even epoch lengths and an odd one (64 s at 63.93 Hz: 4091 samples):
    L - 1 samples raise; L and L + H - 1 give one epoch; L + H two;
    L + 3H (divides evenly) and L + 3.5H four. Epoch k is exactly samples
    k * H to k * H + L - 1 (rectangular window), without NaN."""
    hop, L = epoch_layout(Fs, epochs)
    for N, expected in edge_lengths(Fs, epochs):
        x = np.arange(N, dtype=float)
        if expected is None:
            with pytest.raises(ValueError, match="shorter than one analysis epoch"):
                generate_all_features.overlap_epochs(x, Fs, *epochs)
            assert generate_all_features.epoch_count(N, Fs, *epochs) == 0
            continue
        found = generate_all_features.overlap_epochs(x, Fs, *epochs)
        assert found.shape == (expected, L), (Fs, N)
        assert generate_all_features.epoch_count(N, Fs, *epochs) == expected
        assert not np.isnan(found).any()
        for k in range(expected):
            np.testing.assert_array_equal(found[k], x[k * hop:k * hop + L])


@pytest.mark.parametrize("Fs", [64, 256, 63.93])
def test_same_as_the_old_rule_without_the_padded_epoch(Fs, epochs):
    """The old rule (kept by preprocessing_EEG.overlap_epochs) gave the same
    complete epochs, plus a NaN-padded final epoch when the samples after the
    last complete epoch did not fill another hop; nothing else differs."""
    hop, L = epoch_layout(Fs, epochs)
    for N, expected in edge_lengths(Fs, epochs):
        if expected is None:
            continue
        x = np.random.default_rng(N).normal(size=N)
        new = generate_all_features.overlap_epochs(x, Fs, *epochs)
        with contextlib.redirect_stdout(io.StringIO()):
            old = preprocessing_EEG.overlap_epochs(x, Fs, *epochs)[0]
        np.testing.assert_array_equal(new, old[:expected])
        padded = (N - L) % hop != 0
        assert old.shape[0] == expected + padded, (Fs, N)
        if padded:
            assert np.isnan(old[-1]).any() and not np.isnan(old[-1]).all()


@pytest.mark.parametrize("Fs", [64, 100, 250, 256, 63.93, 64.1, 127.99])
@pytest.mark.parametrize("length", [16, 64])
@pytest.mark.parametrize("overlap", [50, 75])
def test_hop_matches_the_reference_package(Fs, length, overlap):
    """At these overlaps both hop rules give the reference package's
    size - int(size * overlap // 100) (extraction._epochs); other overlaps
    are in tests/test_hops.py."""
    for rule in ("reference", "original"):
        hop, L, dum = utils.gen_epoch_window(overlap, length, "rect", Fs, hop_rule=rule)
        assert hop == L - int(L * overlap // 100)


@pytest.mark.parametrize("epochs, seconds, message", [
    (DEFAULT, 15, r"960 samples \(15 s at 64 Hz\); an epoch is 1024 samples \(EPOCH_LENGTH = 16 s\)"),
    (ORIGINAL, 63, r"4032 samples \(63 s at 64 Hz\); an epoch is 4096 samples \(EPOCH_LENGTH = 64 s\)"),
], ids=["16 s 75 %", "64 s 50 %"])
def test_short_recording_raises_before_any_work(epochs, seconds, message, monkeypatch):
    """The error names both lengths and comes before any feature is computed
    (here an IBI feature, requested first, is not computed)."""
    calls = []
    monkeypatch.setattr(IBI_features, "main_IBI", lambda *args, **kwargs: calls.append("IBI"))
    monkeypatch.setattr(generate_all_features, "overlap_epochs", lambda *args, **kwargs: calls.append("epochs"))
    with pytest.raises(ValueError, match="Recording is shorter than one analysis epoch: " + message):
        generate_all_features.generate_all_features(data(seconds * 64, 64), params=settings(epochs),
                                                    feat_set=["IBI_burst_number", "spectral_power"])
    assert calls == []


@pytest.mark.parametrize("feature", ["spectral_power", "spectral_edge_frequency", "FD", "amplitude_env_mean",
                                     "rEEG_median", "connectivity_BSI", "connectivity_corr"])
def test_every_epoch_based_feature_needs_one_epoch(feature, epochs):
    """rEEG needs one of its own (128 s) windows first, and says so
    (tests/test_reeg_windows.py)."""
    message = "shorter than one rEEG window" if feature.startswith("rEEG") else "shorter than one analysis epoch"
    with pytest.raises(ValueError, match=message):
        run(epochs[0] * 64 - 1, 64, [feature], epochs)


@pytest.mark.parametrize("Fs", [64, 256, 63.93])
@pytest.mark.parametrize("feat_set", [["IBI_burst_number"], []], ids=["IBI only", "empty"])
def test_requests_without_epoch_features_still_work(Fs, feat_set, epochs):
    """At every edge length, including one sample short of an epoch: no
    epoch rows, no error. IBI at a rate other than 64 Hz: the rate error with
    the default rule (step 6b), and as before with the original rule."""
    for N, expected in edge_lengths(Fs, epochs):
        if feat_set and Fs != 64:
            with pytest.raises(ValueError, match=RATE_ERROR):
                run(N, Fs, feat_set, epochs)
            out = run(N, Fs, feat_set, epochs, MISSING_DATA_RULE="original", EPOCH_IGNORE_PRC_NANS=50)
        else:
            out = run(N, Fs, feat_set, epochs)
        per_epochs, names, feat_st, median_ch, median_all = out
        assert median_ch.shape[0] == (expected or 0), (Fs, N)
        assert median_all.shape == (1, len(names))


@pytest.mark.parametrize("Fs", [64, 256, 63.93])
def test_output_shapes_follow_the_epochs(Fs, epochs):
    """feats_median_ch has one row and feats_per_epochs one entry per epoch,
    for per-channel and connectivity features."""
    for N, expected in edge_lengths(Fs, epochs):
        if expected is None:
            continue
        per_epochs, names, feat_st, median_ch, median_all = run(N, Fs, ["spectral_power", "connectivity_BSI"], epochs)
        assert median_ch.shape == (expected, 8), (Fs, N)
        assert np.shape(per_epochs) == (2, expected, 4), (Fs, N)
