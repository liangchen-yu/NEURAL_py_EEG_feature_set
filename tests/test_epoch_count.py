"""generate_all_features: the number of rows preallocated for feats_median_ch
(get_max_num_epochs) equals the number of epochs (overlap_epochs). Both use
generate_all_features.epoch_count: complete epochs only (since the change to
match neural_eeg_features 0.6.1; tests/test_complete_epochs.py checks the
rule), and none for a recording shorter than one epoch.

Before, get_max_num_epochs used the hop of a 'hamm' window, overlap_epochs
that of a 'rect' window. At the original 50 % overlap they differ by one sample
when the epoch length in samples, floor(EPOCH_LENGTH * Fs), is odd (e.g. 64 s at
63.93 Hz: 4091 samples, hops 2045 and 2046; whether it is odd depends on that
product, not on Fs being an integer); the counts then differed for some
recording lengths and generate_all_features failed. At even epoch lengths
(64 s at 64, 100, 250, 256 Hz) nothing changes. At the default 75 % overlap
(since 3d) they differ when that length is a multiple of 4 plus 1 (e.g. 16 s at
64.1 Hz: 1025 samples, hops 256 and 257). This is the original hop rule
(params['HOP_RULE'] = 'original'); with the default 'reference' the hop of an
epoch does not depend on the type of window (tests/test_hops.py).

Checked at the default epochs (16 s, 75 %) and the original NEURAL's (64 s, 50 %).

Synthetic data only.
"""
import contextlib
import io
import warnings

import numpy as np
import pandas as pd
import pytest

from NEURAL_py_EEG import NEURAL_parameters, generate_all_features, utils

RATES = [64, 100, 250, 256, 63.93, 64.1, 127.99]
DEFAULT, ORIGINAL = (16, 75), (64, 50)


def settings(epochs):
    params = NEURAL_parameters.NEURAL_parameters()
    params["EPOCH_LENGTH"], params["EPOCH_OVERLAP"] = epochs
    return params


def lengths(Fs, params):
    """Recording lengths (samples) around every epoch boundary for 1 to 12
    epochs, very short ones, and seeded random ones up to 30 minutes."""
    hop, L_epoch, dum = utils.gen_epoch_window(params["EPOCH_OVERLAP"], params["EPOCH_LENGTH"], "rect", Fs)
    result = {1, 2, 100, L_epoch - hop - 1, L_epoch - hop, L_epoch - hop + 1}
    for k in range(13):
        for delta in (-2, -1, 0, 1, 2):
            result.add(L_epoch + k * hop + delta)
            result.add(L_epoch - hop + k * hop + delta)
    rng = np.random.default_rng(2026)
    result.update(int(n) for n in rng.integers(L_epoch, int(1800 * Fs), size=40))
    return sorted(n for n in result if n > 0)


def epochs(N, Fs, params):
    return generate_all_features.overlap_epochs(np.zeros(N), Fs, params["EPOCH_LENGTH"],
                                                params["EPOCH_OVERLAP"]).shape[0]


def test_the_default_epochs():
    assert NEURAL_parameters.NEURAL_parameters() == settings(DEFAULT)


@pytest.mark.parametrize("Fs", RATES)
@pytest.mark.parametrize("settings_of", [DEFAULT, ORIGINAL], ids=["16 s 75 %", "64 s 50 %"])
def test_preallocated_rows_equal_epochs(Fs, settings_of):
    """Equal for every length with at least one epoch, at even and odd epoch
    lengths. Shorter than one epoch: 0 rows, and overlap_epochs raises."""
    params = settings(settings_of)
    hop, L_epoch, dum = utils.gen_epoch_window(params["EPOCH_OVERLAP"], params["EPOCH_LENGTH"], "rect", Fs)
    for N in lengths(Fs, params):
        rows = generate_all_features.get_max_num_epochs(params, N, Fs)
        if N < L_epoch:
            assert rows == 0, (Fs, N)
            with pytest.raises(ValueError, match="shorter than one analysis epoch"):
                epochs(N, Fs, params)
        else:
            assert rows == epochs(N, Fs, params) >= 1, (Fs, N)


# feats_median_ch shapes for 2 synthetic channels, (rows, columns) per
# feature set, for recordings shorter than one epoch: 100 samples, 20 s, 32 s
# and 32 s + 1 sample with the original 64 s epochs; 100 samples, 5 s, 12 s and
# 12 s + 1 sample with the default 16 s ones. Without epoch features (IBI only,
# or no feature) the table has no row; epoch features raise ValueError. IBI at
# 256 Hz raises the bundled burst detector's 64 Hz error with the default
# missing-data rule (step 6b), and gives these shapes with the original. (Before
# the complete-epochs change, the last length, one sample more than an epoch
# minus a hop, gave one padded epoch: with 64 s epochs, shapes (1, 1) and
# (1, 0), and spectral_power (1, 4) at every length.)
SHORT_SECONDS = {DEFAULT: (5, 12), ORIGINAL: (20, 32)}
SHORT_SHAPES = {
    "IBI only": [(0, 1), (0, 1), (0, 1), (0, 1)],
    "empty": [(0, 0), (0, 0), (0, 0), (0, 0)],
    "spectral_power": [ValueError] * 4,
}
FEATURE_SETS = {"IBI only": ["IBI_burst_number"], "empty": [], "spectral_power": ["spectral_power"]}


@pytest.mark.parametrize("settings_of", [DEFAULT, ORIGINAL], ids=["16 s 75 %", "64 s 50 %"])
@pytest.mark.parametrize("Fs", [64, 256])
@pytest.mark.parametrize("name", sorted(SHORT_SHAPES))
def test_short_recording_shapes(Fs, name, settings_of):
    params = settings(settings_of)
    short, longer = SHORT_SECONDS[settings_of]
    sizes = [100, short * Fs, longer * Fs, longer * Fs + 1]
    for N, expected in zip(sizes, SHORT_SHAPES[name]):
        rng = np.random.default_rng(1)
        labels = ["C3_O1", "C4_O2"]
        data = {"eeg_data": pd.DataFrame(rng.normal(size=(N, 2)), columns=labels), "Fs": Fs, "ch_labels": labels}
        with warnings.catch_warnings(), contextlib.redirect_stdout(io.StringIO()):
            warnings.simplefilter("ignore")
            if expected is ValueError:
                with pytest.raises(ValueError, match="shorter than one analysis epoch"):
                    generate_all_features.generate_all_features(data, feat_set=FEATURE_SETS[name], params=params)
                continue
            used = params
            if name == "IBI only" and Fs != 64:
                with pytest.raises(ValueError, match="^IBI burst detection requires EEG sampled at exactly 64 Hz"):
                    generate_all_features.generate_all_features(data, feat_set=FEATURE_SETS[name], params=params)
                used = dict(params, MISSING_DATA_RULE="original")
            median_ch = generate_all_features.generate_all_features(data, feat_set=FEATURE_SETS[name],
                                                                    params=used)[3]
        assert median_ch.shape == expected, (Fs, N, name)


@pytest.mark.parametrize("Fs, odd", [(64, False), (100, False), (250, False), (256, False),
                                     (63.93, True), (127.99, True)])
def test_hamm_and_rect_hops_differ_only_for_odd_epoch_lengths(Fs, odd):
    """Why the shared count matters: at the original 50 % overlap the two
    window types' hops differ by one sample exactly when the epoch length in
    samples is odd."""
    hop_rect, L_epoch, dum = utils.gen_epoch_window(50, 64, "rect", Fs, hop_rule="original")
    hop_hamm = utils.gen_epoch_window(50, 64, "hamm", Fs, hop_rule="original")[0]
    assert (L_epoch % 2 == 1) is odd
    assert (hop_rect != hop_hamm) is odd


@pytest.mark.parametrize("Fs, differ", [(64, False), (100, False), (250, False), (256, False),
                                        (63.93, False), (64.1, True), (127.99, False)])
def test_hamm_and_rect_hops_at_the_default_epochs(Fs, differ):
    """The same at the default 16 s and 75 %: they differ exactly when the
    epoch length in samples is a multiple of 4 plus 1."""
    hop_rect, L_epoch, dum = utils.gen_epoch_window(75, 16, "rect", Fs, hop_rule="original")
    hop_hamm = utils.gen_epoch_window(75, 16, "hamm", Fs, hop_rule="original")[0]
    assert (L_epoch % 4 == 1) is differ
    assert hop_rect - hop_hamm == (1 if differ else 0)


def test_odd_epoch_length_no_longer_fails():
    """64 s epochs with 50 % overlap at 63.93 Hz, 6137 samples (96 s): 2
    epochs; the old 'hamm' count gave 3 rows and generate_all_features failed."""
    Fs, N = 63.93, 6137
    params = settings(ORIGINAL)
    hop_hamm, L_epoch, dum = utils.gen_epoch_window(50, 64, "hamm", Fs, hop_rule="original")
    assert int(np.ceil((N - (L_epoch - hop_hamm)) / hop_hamm)) == 3  # the old count
    assert epochs(N, Fs, params) == 2
    rng = np.random.default_rng(7)
    labels = ["C3_O1", "C4_O2"]
    data = {"eeg_data": pd.DataFrame(rng.normal(size=(N, 2)), columns=labels), "Fs": Fs, "ch_labels": labels}
    with warnings.catch_warnings(), contextlib.redirect_stdout(io.StringIO()):
        warnings.simplefilter("ignore", RuntimeWarning)
        per_epochs, names, feat_st, median_ch, median_all = generate_all_features.generate_all_features(
            data, feat_set=["spectral_power", "connectivity_BSI"], params=params)
    assert median_ch.shape[0] == 2
    assert np.shape(per_epochs)[1] == 2
    assert np.isfinite(median_all.to_numpy(dtype=float)).all()
