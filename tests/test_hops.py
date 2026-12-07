"""The hop between windows, by the formulas of the reference package
(neural_eeg_features 0.6.1), for every kind of window; the number of windows in
the analytic coherence threshold; and the original NEURAL's rule, which stays
selectable (params['HOP_RULE'] = 'original').

    ordinary epochs       size - int(size * overlap // 100)               extraction.py, line 210
    spectral windows,     max(1, int(size - size * overlap / 100))        spectral.py, lines 37-39
    connectivity windows  the same (Bartlett: overlap 0, a hop of size)   connectivity.py, line 105
    rEEG's range windows  max(1, int(np.ceil(base * (1 - overlap / 100))))  _numeric.py, lines 77-83
                          base: size; size - 1 for 'hamm', size + 1 for 'hann'
    coherence threshold   count = (n - size) // hop + 1; NaN below 2      connectivity.py, lines 103-108

The hops and values below were recorded from the reference package (it is not
needed to run these tests); those of the original rule from this repository
before the change (commit 49b6374), where they are the original NEURAL's.

Synthetic data only.
"""
import contextlib
import copy
import io
import math
import re
import traceback
import warnings

import numpy as np
import pandas as pd
import pytest

import neural_eeg_features_inputs as inputs
import neural_outputs
from NEURAL_py_EEG import (IBI_features, NEURAL_parameters, connectivity_features, generate_all_features,
                           preprocessing_EEG, rEEG, spectral_features, utils)

P, G = NEURAL_parameters, generate_all_features
RATES = [64, 100, 128, 200, 250, 256, 500, 1000, 63.93, 63.5, 64.1, 99.9, 127.99, 255.9]
# (kind, window length in seconds, window type, overlap in %): the reference
# package's hop at each of RATES. 'spectral' is also its connectivity hop.
REFERENCE_HOPS = {
    ("epoch", 16, "rect", 0): [1024, 1600, 2048, 3200, 4000, 4096, 8000, 16000, 1022, 1016, 1025, 1598, 2047, 4094],
    ("epoch", 16, "rect", 1): [1014, 1584, 2028, 3168, 3960, 4056, 7920, 15840, 1012, 1006, 1015, 1583, 2027, 4054],
    ("epoch", 16, "rect", 25): [768, 1200, 1536, 2400, 3000, 3072, 6000, 12000, 767, 762, 769, 1199, 1536, 3071],
    ("epoch", 16, "rect", 33.3): [684, 1068, 1367, 2135, 2668, 2733, 5336, 10672, 682, 678, 684, 1066, 1366, 2731],
    ("epoch", 16, "rect", 44): [574, 896, 1147, 1792, 2240, 2294, 4480, 8960, 573, 569, 574, 895, 1147, 2293],
    ("epoch", 16, "rect", 50): [512, 800, 1024, 1600, 2000, 2048, 4000, 8000, 511, 508, 513, 799, 1024, 2047],
    ("epoch", 16, "rect", 75): [256, 400, 512, 800, 1000, 1024, 2000, 4000, 256, 254, 257, 400, 512, 1024],
    ("epoch", 16, "rect", 90): [103, 160, 205, 320, 400, 410, 800, 1600, 103, 102, 103, 160, 205, 410],
    ("epoch", 16, "rect", 99): [11, 16, 21, 32, 40, 41, 80, 160, 11, 11, 11, 16, 21, 41],
    ("epoch", 64, "rect", 0): [4096, 6400, 8192, 12800, 16000, 16384, 32000, 64000, 4091, 4064, 4102, 6393, 8191, 16377],
    ("epoch", 64, "rect", 1): [4056, 6336, 8111, 12672, 15840, 16221, 31680, 63360, 4051, 4024, 4061, 6330, 8110, 16214],
    ("epoch", 64, "rect", 25): [3072, 4800, 6144, 9600, 12000, 12288, 24000, 48000, 3069, 3048, 3077, 4795, 6144, 12283],
    ("epoch", 64, "rect", 33.3): [2733, 4269, 5465, 8538, 10672, 10929, 21344, 42688, 2729, 2711, 2737, 4265, 5464, 10924],
    ("epoch", 64, "rect", 44): [2294, 3584, 4588, 7168, 8960, 9176, 17920, 35840, 2291, 2276, 2298, 3581, 4587, 9172],
    ("epoch", 64, "rect", 50): [2048, 3200, 4096, 6400, 8000, 8192, 16000, 32000, 2046, 2032, 2051, 3197, 4096, 8189],
    ("epoch", 64, "rect", 75): [1024, 1600, 2048, 3200, 4000, 4096, 8000, 16000, 1023, 1016, 1026, 1599, 2048, 4095],
    ("epoch", 64, "rect", 90): [410, 640, 820, 1280, 1600, 1639, 3200, 6400, 410, 407, 411, 640, 820, 1638],
    ("epoch", 64, "rect", 99): [41, 64, 82, 128, 160, 164, 320, 640, 41, 41, 42, 64, 82, 164],
    ("spectral", 2, "rect", 0): [128, 200, 256, 400, 500, 512, 1000, 2000, 127, 127, 128, 199, 255, 511],
    ("spectral", 2, "rect", 1): [126, 198, 253, 396, 495, 506, 990, 1980, 125, 125, 126, 197, 252, 505],
    ("spectral", 2, "rect", 25): [96, 150, 192, 300, 375, 384, 750, 1500, 95, 95, 96, 149, 191, 383],
    ("spectral", 2, "rect", 33.3): [85, 133, 170, 266, 333, 341, 667, 1334, 84, 84, 85, 132, 170, 340],
    ("spectral", 2, "rect", 44): [71, 112, 143, 224, 280, 286, 560, 1120, 71, 71, 71, 111, 142, 286],
    ("spectral", 2, "rect", 50): [64, 100, 128, 200, 250, 256, 500, 1000, 63, 63, 64, 99, 127, 255],
    ("spectral", 2, "rect", 75): [32, 50, 64, 100, 125, 128, 250, 500, 31, 31, 32, 49, 63, 127],
    ("spectral", 2, "rect", 90): [12, 20, 25, 40, 50, 51, 100, 200, 12, 12, 12, 19, 25, 51],
    ("spectral", 2, "rect", 99): [1, 2, 2, 4, 5, 5, 10, 20, 1, 1, 1, 1, 2, 5],
    ("spectral", 4, "rect", 0): [256, 400, 512, 800, 1000, 1024, 2000, 4000, 255, 254, 256, 399, 511, 1023],
    ("spectral", 4, "rect", 1): [253, 396, 506, 792, 990, 1013, 1980, 3960, 252, 251, 253, 395, 505, 1012],
    ("spectral", 4, "rect", 25): [192, 300, 384, 600, 750, 768, 1500, 3000, 191, 190, 192, 299, 383, 767],
    ("spectral", 4, "rect", 33.3): [170, 266, 341, 533, 667, 683, 1334, 2668, 170, 169, 170, 266, 340, 682],
    ("spectral", 4, "rect", 44): [143, 224, 286, 448, 560, 573, 1120, 2240, 142, 142, 143, 223, 286, 572],
    ("spectral", 4, "rect", 50): [128, 200, 256, 400, 500, 512, 1000, 2000, 127, 127, 128, 199, 255, 511],
    ("spectral", 4, "rect", 75): [64, 100, 128, 200, 250, 256, 500, 1000, 63, 63, 64, 99, 127, 255],
    ("spectral", 4, "rect", 90): [25, 40, 51, 80, 100, 102, 200, 400, 25, 25, 25, 39, 51, 102],
    ("spectral", 4, "rect", 99): [2, 4, 5, 8, 10, 10, 20, 40, 2, 2, 2, 3, 5, 10],
    ("spectral", 8, "rect", 0): [512, 800, 1024, 1600, 2000, 2048, 4000, 8000, 511, 508, 512, 799, 1023, 2047],
    ("spectral", 8, "rect", 1): [506, 792, 1013, 1584, 1980, 2027, 3960, 7920, 505, 502, 506, 791, 1012, 2026],
    ("spectral", 8, "rect", 25): [384, 600, 768, 1200, 1500, 1536, 3000, 6000, 383, 381, 384, 599, 767, 1535],
    ("spectral", 8, "rect", 33.3): [341, 533, 683, 1067, 1334, 1366, 2668, 5336, 340, 338, 341, 532, 682, 1365],
    ("spectral", 8, "rect", 44): [286, 448, 573, 896, 1120, 1146, 2240, 4480, 286, 284, 286, 447, 572, 1146],
    ("spectral", 8, "rect", 50): [256, 400, 512, 800, 1000, 1024, 2000, 4000, 255, 254, 256, 399, 511, 1023],
    ("spectral", 8, "rect", 75): [128, 200, 256, 400, 500, 512, 1000, 2000, 127, 127, 128, 199, 255, 511],
    ("spectral", 8, "rect", 90): [51, 80, 102, 160, 200, 204, 400, 800, 51, 50, 51, 79, 102, 204],
    ("spectral", 8, "rect", 99): [5, 8, 10, 16, 20, 20, 40, 80, 5, 5, 5, 7, 10, 20],
    ("range", 2, "rect", 0): [128, 200, 256, 400, 500, 512, 1000, 2000, 127, 127, 128, 199, 255, 511],
    ("range", 2, "rect", 1): [127, 198, 254, 396, 495, 507, 990, 1980, 126, 126, 127, 198, 253, 506],
    ("range", 2, "rect", 25): [96, 150, 192, 300, 375, 384, 750, 1500, 96, 96, 96, 150, 192, 384],
    ("range", 2, "rect", 33.3): [86, 134, 171, 267, 334, 342, 667, 1334, 85, 85, 86, 133, 171, 341],
    ("range", 2, "rect", 44): [72, 113, 144, 225, 280, 287, 560, 1120, 72, 72, 72, 112, 143, 287],
    ("range", 2, "rect", 50): [64, 100, 128, 200, 250, 256, 500, 1000, 64, 64, 64, 100, 128, 256],
    ("range", 2, "rect", 75): [32, 50, 64, 100, 125, 128, 250, 500, 32, 32, 32, 50, 64, 128],
    ("range", 2, "rect", 90): [13, 20, 26, 40, 50, 52, 100, 200, 13, 13, 13, 20, 26, 52],
    ("range", 2, "rect", 99): [2, 3, 3, 5, 6, 6, 11, 21, 2, 2, 2, 2, 3, 6],
    ("range", 2, "hamm", 0): [127, 199, 255, 399, 499, 511, 999, 1999, 126, 126, 127, 198, 254, 510],
    ("range", 2, "hamm", 1): [126, 198, 253, 396, 495, 506, 990, 1980, 125, 125, 126, 197, 252, 505],
    ("range", 2, "hamm", 25): [96, 150, 192, 300, 375, 384, 750, 1500, 95, 95, 96, 149, 191, 383],
    ("range", 2, "hamm", 33.3): [85, 133, 171, 267, 333, 341, 667, 1334, 85, 85, 85, 133, 170, 341],
    ("range", 2, "hamm", 44): [72, 112, 143, 224, 280, 287, 560, 1120, 71, 71, 72, 111, 143, 286],
    ("range", 2, "hamm", 50): [64, 100, 128, 200, 250, 256, 500, 1000, 63, 63, 64, 99, 127, 255],
    ("range", 2, "hamm", 75): [32, 50, 64, 100, 125, 128, 250, 500, 32, 32, 32, 50, 64, 128],
    ("range", 2, "hamm", 90): [13, 20, 26, 40, 50, 52, 100, 200, 13, 13, 13, 20, 26, 51],
    ("range", 2, "hamm", 99): [2, 2, 3, 4, 5, 6, 10, 20, 2, 2, 2, 2, 3, 6],
    ("range", 2, "hann", 0): [129, 201, 257, 401, 501, 513, 1001, 2001, 128, 128, 129, 200, 256, 512],
    ("range", 2, "hann", 1): [128, 199, 255, 397, 496, 508, 991, 1981, 127, 127, 128, 198, 254, 507],
    ("range", 2, "hann", 25): [97, 151, 193, 301, 376, 385, 751, 1501, 96, 96, 97, 150, 192, 384],
    ("range", 2, "hann", 33.3): [87, 135, 172, 268, 335, 343, 668, 1335, 86, 86, 87, 134, 171, 342],
    ("range", 2, "hann", 44): [73, 113, 144, 225, 281, 288, 561, 1121, 72, 72, 73, 113, 144, 287],
    ("range", 2, "hann", 50): [65, 101, 129, 201, 251, 257, 501, 1001, 64, 64, 65, 100, 128, 256],
    ("range", 2, "hann", 75): [33, 51, 65, 101, 126, 129, 251, 501, 32, 32, 33, 50, 64, 128],
    ("range", 2, "hann", 90): [13, 21, 26, 41, 51, 52, 101, 201, 13, 13, 13, 20, 26, 52],
    ("range", 2, "hann", 99): [2, 3, 3, 5, 6, 6, 11, 21, 2, 2, 2, 3, 3, 6],
}


def original_hop(size, overlap, psd, window="rect"):
    """The original NEURAL's hops, written out (utils.gen_epoch_window, 78c9425)."""
    if psd:
        return int(np.ceil((size - 1) * ((100 - overlap) / 100)))
    base = size - 1 if window == "hamm" else size + 1 if window == "hann" else size
    return math.ceil(base * ((100 - overlap) / 100))


def settings(**changes):
    """NEURAL_parameters() with changes: group__name=value or name=value."""
    return changed(P.NEURAL_parameters(), changes)


def changed(params, changes):
    for key, value in changes.items():
        group, _, name = key.rpartition("__")
        (params[group] if group else params)[name] = value
    return params


def run(feat_set, params=None, rate=64, eeg=None):
    x = inputs.make_input("64 Hz")[0] if eeg is None else eeg
    data = {"eeg_data": pd.DataFrame(x, columns=inputs.CHANNELS[:x.shape[1]]), "Fs": rate,
            "ch_labels": list(inputs.CHANNELS[:x.shape[1]])}
    with warnings.catch_warnings(), contextlib.redirect_stdout(io.StringIO()):
        warnings.simplefilter("ignore")
        return G.generate_all_features(data, feat_set=feat_set, params=params)


# ---------------------------------------------------------------------------
# The hops
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("kind, length, window, overlap", list(REFERENCE_HOPS))
def test_hops_are_the_reference_package_s(kind, length, window, overlap):
    for rate, hop in zip(RATES, REFERENCE_HOPS[kind, length, window, overlap]):
        size = math.floor(length * rate)
        assert utils.hop_length(size, overlap, kind, window) == hop, rate
        found = utils.gen_epoch_window(overlap, length, window, rate, 1 if kind == "spectral" else None, hop_of=kind)
        assert found[:2] == (hop, size) and type(found[0]) is type(found[1]) is int and len(found[2]) == size


# (samples, overlap in %): the reference package's hops of the ordinary epochs,
# the spectral windows and the 'rect', 'hamm' and 'hann' range windows. Only in
# such short windows does the minimum of one sample matter.
REFERENCE_SMALL = {
    (2, 0): (2, 2, 2, 1, 3), (2, 50): (1, 1, 1, 1, 2), (2, 75): (1, 1, 1, 1, 1), (2, 99): (1, 1, 1, 1, 1),
    (3, 0): (3, 3, 3, 2, 4), (3, 50): (2, 1, 2, 1, 2), (3, 75): (1, 1, 1, 1, 1), (3, 99): (1, 1, 1, 1, 1),
    (10, 0): (10, 10, 10, 9, 11), (10, 50): (5, 5, 5, 5, 6), (10, 75): (3, 2, 3, 3, 3), (10, 99): (1, 1, 1, 1, 1),
    (50, 50): (25, 25, 25, 25, 26), (50, 75): (13, 12, 13, 13, 13), (50, 99): (1, 1, 1, 1, 1),
    (99, 50): (50, 49, 50, 49, 50), (99, 75): (25, 24, 25, 25, 25), (99, 99): (1, 1, 1, 1, 2),
    (100, 50): (50, 50, 50, 50, 51), (100, 75): (25, 25, 25, 25, 26), (100, 99): (1, 1, 2, 1, 2),
}


@pytest.mark.parametrize("size, overlap", list(REFERENCE_SMALL))
def test_hops_of_short_windows(size, overlap):
    found = [utils.hop_length(size, overlap, "epoch"), utils.hop_length(size, overlap, "spectral")] + \
        [utils.hop_length(size, overlap, "range", window) for window in ("rect", "hamm", "hann")]
    assert tuple(found) == REFERENCE_SMALL[size, overlap]
    assert utils.gen_epoch_window(overlap, size / 64, "rect", 64, 1)[:2] == (found[1], size)


@pytest.mark.parametrize("length", [16, 64])
@pytest.mark.parametrize("overlap", [0, 1, 25, 33.3, 44, 50, 75, 90, 99])
def test_ordinary_epochs_use_them(length, overlap):
    """overlap_epochs, epoch_count, get_max_num_epochs and the rows of
    rEEG's windows."""
    for rate, hop in zip(RATES[:1] + RATES[8:12], [REFERENCE_HOPS["epoch", length, "rect", overlap][i]
                                                   for i in (0, 8, 9, 10, 11)]):
        size = math.floor(length * rate)
        for n, count in ((size, 1), (size + hop - 1, 1), (size + hop, 2), (size + 2 * hop + 1, 3)):
            epochs = G.overlap_epochs(np.arange(n, dtype=float), rate, length, overlap)
            assert epochs[:, 0].tolist() == [k * hop for k in range(count)] and epochs.shape[1] == size
            params = settings(EPOCH_LENGTH=length, EPOCH_OVERLAP=overlap)
            assert G.epoch_count(n, rate, length, overlap) == G.get_max_num_epochs(params, n, rate) == count
        assert G.reeg_window_rows([(0, 1), (5 * hop, 5 * hop + 1)], size + 20 * hop, rate, params) == [0, 5]
        assert G.reeg_window_rows([(0, 1), (6 * hop - 1, 6 * hop)], size + 20 * hop, rate, params) == [0, 5]


@pytest.mark.parametrize("length, overlap", [(le, o) for kind, le, w, o in REFERENCE_HOPS if kind == "spectral"])
def test_spectrograms_use_them(length, overlap):
    for rate, hop in zip(RATES, REFERENCE_HOPS["spectral", length, "rect", overlap]):
        size = math.floor(length * rate)
        if size > 1100:
            continue
        n = 2 * size + hop + 1
        S = spectral_features.gen_STFT(np.zeros(n), length, "hann", overlap, rate)[0]
        assert S.shape[0] == (n - size) // hop + 1


@pytest.mark.parametrize("window", ["rect", "hamm", "hann"])
@pytest.mark.parametrize("overlap", [0, 25, 44, 50, 75, 99])
def test_range_windows_use_them(window, overlap):
    for rate, hop in zip(RATES, REFERENCE_HOPS["range", 2, window, overlap]):
        size = math.floor(2 * rate)
        if size > 600:
            continue
        n = 3 * size + 1
        trace = rEEG.gen_rEEG(np.arange(n, dtype=float), overlap, 2, window, rate, 0)
        assert len(trace) == (n - size) // hop + 1
        params = settings(rEEG__overlap=overlap, rEEG__window_type=window, rEEG__EPOCH_LENGTH=6)
        assert G.range_windows(params, rate) == (hop, size)
        start, stop = G.reeg_windows(20 * size, rate, params)[0]
        assert (start, (stop - size) % hop) == (0, 0)


@pytest.mark.parametrize("rule, starts", [("reference", [0, 896]), ("original", [0])])
def test_the_44_percent_example(rule, starts):
    """16 s epochs with 44 % overlap at 100 Hz, 2,496 samples: the reference
    package's epochs start at 0 and 896; the original hop rounds up to 897."""
    x = np.arange(2496, dtype=float)
    assert G.overlap_epochs(x, 100, 16, 44, hop_rule=rule)[:, 0].tolist() == starts
    assert G.epoch_count(2496, 100, 16, 44, hop_rule=rule) == len(starts)
    params = settings(EPOCH_OVERLAP=44, HOP_RULE=rule)
    out = run(["spectral_power"], params, 100, np.random.default_rng(0).normal(size=(2496, 2)))
    assert out[3].shape == (len(starts), 4)


@pytest.mark.parametrize("rule, rows", [("reference", [0, 1, 20]), ("original", [0, 0, 19])])
def test_rows_of_rEEG_windows_follow_the_rule(rule, rows):
    """The same epochs: one every 896 samples, or every 897 by the original
    rule; windows that start at 0, 896 and 20 * 896 samples."""
    params = settings(EPOCH_OVERLAP=44, HOP_RULE=rule)
    for start, row in zip((0, 896, 20 * 896), rows):
        assert G.reeg_window_rows([(start, start + 1)], 60000, 100, params) == [row]


def test_the_unused_copy_keeps_the_original_hop():
    """preprocessing_EEG.overlap_epochs, with its NaN-padded final epoch."""
    epochs = preprocessing_EEG.overlap_epochs(np.arange(2496, dtype=float), 100, 16, 44)[0]
    assert epochs[:, 0].tolist() == [0, 897] and np.isnan(epochs[1]).sum() == 1


def test_default_hops_at_whole_number_rates_are_the_original_ones():
    """The ordinary epochs, the spectral windows and the range windows: the
    default lengths and overlaps have the same hop by both rules, and so have
    the connectivity windows. Not the original's 8 s Bartlett windows, which
    overlap by one sample."""
    params = P.NEURAL_parameters()
    reeg, spectral, connectivity = params["rEEG"], params["spectral"], params["connectivity"]
    for rate in range(64, 1025):
        for overlap, length, window, psd, of in (
                (params["EPOCH_OVERLAP"], params["EPOCH_LENGTH"], "rect", None, "epoch"),
                (spectral["overlap"], spectral["L_window"], spectral["window_type"], 1, "spectral"),
                (connectivity["overlap"], connectivity["L_window"], connectivity["window_type"], 1, "spectral"),
                (reeg["overlap"], reeg["L_window"], reeg["window_type"], None, "range")):
            size = int(length * rate)
            assert utils.hop_length(size, overlap, of, window) == original_hop(size, overlap, psd, window)
        size = int(8 * rate)
        assert utils.hop_length(size, 0, "spectral") == size == original_hop(size, 0, 1) + 1


@pytest.mark.parametrize("rate", RATES)
@pytest.mark.parametrize("window", ["rect", "hamm", "hann", "blackmanharris"])
def test_the_original_rule(rate, window):
    """Exactly the original's hops, for every kind of window."""
    for length in (2, 4, 8, 16, 64):
        size = math.floor(length * rate)
        for overlap in (0, 1, 25, 33.3, 44, 50, 75, 90, 99):
            for psd in (None, 1):
                for of in (None, "epoch", "range", "spectral"):
                    hop, n, w = utils.gen_epoch_window(overlap, length, window, rate, psd, "original", of)
                    assert (hop, n) == (original_hop(size, overlap, psd, window), size)


# ---------------------------------------------------------------------------
# Values: the reference package's
# ---------------------------------------------------------------------------
# The 64 Hz fixture input taken as 63.93 Hz: summaries of the reference package
# at its defaults (windows of 255 samples, hop 63).
SPECTRAL_AT_63_93_HZ = {
    "spectral_power": [139.96663221732484, 66.90556766509476, 58.00015571340846, 134.11196734861147],
    "spectral_relative_power": [0.36764282572927975, 0.15705156959870337, 0.14063114597067258, 0.32613794263282314],
    "spectral_flatness": [0.7976058374821526, 0.9582572581415105, 0.9122430701052742, 0.9364894564103899],
    "spectral_diff": [0.021140226686106385, 0.03987104487232661, 0.02790817076656043, 0.027012622218139007],
    "spectral_entropy": [0.961581936471911, 0.9919098145542569, 0.9856706241662978, 0.990841616844499],
    "spectral_edge_frequency": [27.021194458007812],
}
# The original NEURAL's connectivity windows (tests/test_connectivity_windows.py
# has the values at the defaults).
BARTLETT = dict(connectivity__method="bartlett-PSD", connectivity__L_window=8, connectivity__n_fft=None)
BARTLETT_GROUP = dict(method="bartlett-PSD", L_window=8, n_fft=None)
# Its connectivity features with these windows (Bartlett PSD, 8 s, FFT as long as
# the window, analytic threshold): summaries of the same input.
CONNECTIVITY = {
    64: {
        "connectivity_BSI": [0.22782657879903667, 0.22586628801520592, 0.21125990517583085, 0.22377506140824568],
        "connectivity_coh_mean": [0.10069281698328338, 0.07894046610517694, 0.10951035059734618, 0.09959277600850923],
    },
    63.93: {
        "connectivity_BSI": [0.22535409353660518, 0.22906204649163003, 0.214314417382925, 0.22152815316039087],
        "connectivity_coh_mean": [0.10383079568859008, 0.0819716014114091, 0.10185076376446622, 0.09679778273471684],
    },
}


@pytest.mark.parametrize("feature", list(SPECTRAL_AT_63_93_HZ))
def test_spectral_features_at_63_93_hz(feature):
    """With the original hop rule the four windowed features differ (by up to
    10 % here)."""
    expected = SPECTRAL_AT_63_93_HZ[feature]
    new = run([feature], None, 63.93)[4].to_numpy(dtype=float)[0]
    np.testing.assert_allclose(new, expected, rtol=neural_outputs.RTOL, atol=neural_outputs.ATOL)
    old = run([feature], settings(HOP_RULE="original"), 63.93)[4].to_numpy(dtype=float)[0]
    assert np.allclose(old, expected, rtol=1e-5, atol=0) == feature.endswith("_power")


@pytest.mark.parametrize("rate", list(CONNECTIVITY))
@pytest.mark.parametrize("feature", ["connectivity_BSI", "connectivity_coh_mean"])
def test_connectivity_features(rate, feature):
    expected = CONNECTIVITY[rate][feature]
    new = run([feature], settings(**BARTLETT), rate)[4].to_numpy(dtype=float)[0]
    np.testing.assert_allclose(new, expected, rtol=neural_outputs.RTOL, atol=neural_outputs.ATOL)
    old = run([feature], settings(HOP_RULE="original", **BARTLETT), rate)[4].to_numpy(dtype=float)[0]
    assert not np.allclose(old, expected, rtol=1e-3, atol=0)


# ---------------------------------------------------------------------------
# The number of windows in the coherence threshold
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("method", ["bartlett-PSD", "PSD"])
@pytest.mark.parametrize("length, overlap", [(8, 75), (4, 75), (2, 44), (4, 0), (2, 99)])
@pytest.mark.parametrize("rate", [64, 256, 63.93, 127.99, 99.9])
def test_the_count_is_the_number_of_windows(rate, length, overlap, method):
    group = dict(P.NEURAL_parameters()["connectivity"], L_window=length, overlap=overlap, method=method)
    used = 0 if method == "bartlett-PSD" else overlap
    size = math.floor(length * rate)
    hop = utils.hop_length(size, used, "spectral")
    for n in (size, size + hop - 1, size + hop, math.floor(16 * rate), math.floor(16 * rate) - 1):
        count = connectivity_features.coherence_window_count(n, rate, group)
        assert count == spectral_features.gen_STFT(np.zeros(n), length, "rect", used, rate)[0].shape[0]
    assert connectivity_features.coherence_window_count(size - 1, rate, group) < 1


def coherence(x1, x2, rate, **changes):
    """connectivity_coh_mean of the pair (x1, x2), with the default connectivity
    settings changed as given, called directly with that group dictionary: it
    has no MISSING_DATA_RULE, which then means 'reference' (as HOP_RULE and
    FILTER_RULE); the tests of the original rule pass it."""
    group = dict(P.NEURAL_parameters()["connectivity"], **changes)
    with warnings.catch_warnings():
        warnings.simplefilter("error", RuntimeWarning)
        warnings.simplefilter("ignore", DeprecationWarning)
        return connectivity_features.main_connectivity(np.array([x1, x2]), rate, "connectivity_coh_mean",
                                                       np.array(["C3_O1", "C4_O2"]), group)


@pytest.mark.parametrize("rate, seconds, count", [(64, 16, 2), (63.93, 16, 2), (64, 64, 8), (63.93, 64, 8),
                                                  (64, 24, 3), (127.99, 40, 5)])
def test_the_threshold_follows_the_count(rate, seconds, count):
    """1 - alpha ** (1 / (count - 1)): the mean of the coherence with the bins
    below it set to 0, written out, for the original's 8 s Bartlett windows. At
    63.93 Hz the nominal count (the original's) is one less."""
    n = math.floor(seconds * rate)
    rng = np.random.default_rng(8)
    shared = rng.normal(size=n)
    x1, x2 = shared + rng.normal(size=n), shared + rng.normal(size=n)
    group = dict(P.NEURAL_parameters()["connectivity"], **BARTLETT_GROUP)
    assert connectivity_features.coherence_window_count(n, rate, group) == count
    assert math.floor(n / (8 * rate)) == count - (rate != 64)
    c = connectivity_features.gen_coherence(x1, x2, rate, group)[0].copy()
    c[c < 1 - 0.05 ** (1 / (count - 1))] = 0
    size = math.floor(8 * rate)
    expected = [c[spectral_features.band_bins(low, high, size, rate)].mean() for low, high in group["freq_bands"]]
    np.testing.assert_allclose(coherence(x1, x2, rate, **BARTLETT_GROUP), expected, rtol=1e-12, atol=0)


@pytest.mark.parametrize("group", [{}, BARTLETT_GROUP], ids=["default", "Bartlett 8 s"])
@pytest.mark.parametrize("rate", [64, 63.93, 256])
def test_fewer_than_two_windows_give_nan_without_warnings(rate, group):
    """As in the reference package (connectivity.py, lines 106-107)."""
    size = math.floor(8 * rate) if group else math.floor(4 * rate)
    hop = size if group else {256: 64, 255: 63, 1024: 256}[size]
    x1, x2 = np.random.default_rng(9).normal(size=(2, size + hop))
    assert np.isfinite(coherence(x1, x2, rate, **group)).all()
    for n in (size + hop - 1, size, size - 1):
        assert np.isnan(coherence(x1[:n], x2[:n], rate, **group)).all()


ORIGINAL_RULE = {"MISSING_DATA_RULE": "original"}


@pytest.mark.parametrize("missing", [1, 100, 600])
def test_the_shorter_channel_counts(missing):
    """With the original missing-data rule NaN samples are removed from each
    channel: the order of the two channels does not matter. (Bartlett windows:
    two in one channel and one in the other.)"""
    x1, x2 = np.random.default_rng(10).normal(size=(2, 1024))
    x2[300:300 + missing] = np.nan
    assert np.isnan(coherence(x1, x2, 64, **BARTLETT_GROUP, **ORIGINAL_RULE)).all()
    assert np.isnan(coherence(x2, x1, 64, **BARTLETT_GROUP, **ORIGINAL_RULE)).all()


@pytest.mark.parametrize("missing, windows", [(1, 12), (64, 12), (65, 11), (600, 3), (650, 2)])
def test_unequal_default_windows_fail_with_the_original_rule(missing, windows):
    """With the original missing-data rule and the default windows (13 in
    16 s), numpy cannot multiply the two channels' spectra; with one window left
    in a channel it broadcasts them, and the pair is NaN. Kept as the original
    rule's behaviour (a known failure, not fixed there)."""
    x1, x2 = np.random.default_rng(10).normal(size=(2, 1024))
    x2[300:300 + missing] = np.nan
    for a, b in ((x1, x2), (x2, x1)):
        with pytest.raises(ValueError, match="Feature connectivity_coh_mean failed: ") as raised:
            coherence(a, b, 64, **ORIGINAL_RULE)
        assert "(%d,2049)" % windows in str(raised.value.__context__)
    x2[300:1005] = np.nan  # 319 samples left: one window
    assert np.isnan(coherence(x1, x2, 64, **ORIGINAL_RULE)).all()
    assert np.isnan(coherence(x2, x1, 64, **ORIGINAL_RULE)).all()


@pytest.mark.parametrize("missing", [1, 64, 65, 600, 650, 1024])
@pytest.mark.parametrize("rate", [64, 63.93, 127.99])
def test_a_pair_with_missing_samples_is_left_out(missing, rate):
    """The reference missing-data rule (here because the group has no rule):
    the pair is left out of the epoch, as neural_eeg_features 0.6.1, so its
    only pair gives NaN in every band, without an error or a warning, in
    either order; whole, it has values."""
    x1, x2 = np.random.default_rng(10).normal(size=(2, math.floor(16 * rate)))
    assert np.isfinite(coherence(x1, x2, rate)).all()
    x2[300:300 + missing] = np.nan
    for a, b in ((x1, x2), (x2, x1)):
        assert np.isnan(coherence(a, b, rate)).all() and np.shape(coherence(a, b, rate)) == (4,)


@pytest.mark.parametrize("rate, spare", [(64, 0), (64.1, 1), (63.5, 6), (63.93, 11), (99.9, 11), (127.99, 12)])
def test_equal_counts_of_shifted_windows_with_the_original_rule(rate, spare):
    """With the original missing-data rule: where a 16 s epoch has samples to
    spare, losing that many in one channel leaves both with 13 windows, which no
    longer line up after the gap: coherence has a value (the reference rule
    leaves the pair out: test_a_pair_with_missing_samples_is_left_out). So do
    gaps of the same length at different places. One sample more, and it
    fails."""
    x1, x2 = np.random.default_rng(11).normal(size=(2, math.floor(16 * rate)))
    clean, short = coherence(x1, x2, rate, **ORIGINAL_RULE), x2.copy()
    if spare:
        short[300:300 + spare] = np.nan
        assert np.isfinite(coherence(x1, short, rate, **ORIGINAL_RULE)).all()
        assert (coherence(x1, short, rate, **ORIGINAL_RULE) != clean).any()
    short[300:301 + spare] = np.nan
    with pytest.raises(ValueError, match="Feature connectivity_coh_mean failed: ") as raised:
        coherence(x1, short, rate, **ORIGINAL_RULE)
    # exactly the unequal window counts (13 and 12), not any error wrapped in the same message
    cause = raised.value.__context__
    assert type(cause) is ValueError, repr(cause)
    assert "operands could not be broadcast together with shapes (13,2049) (12,2049)" in str(cause), repr(cause)
    assert "gen_cross_spectrum" in [frame.name for frame in traceback.extract_tb(cause.__traceback__)]
    x1[600:601 + spare] = np.nan
    assert np.isfinite(coherence(x1, short, rate, **ORIGINAL_RULE)).all()


@pytest.mark.parametrize("kind", [np.int16, np.uint16, np.int32, np.uint32, np.int64, np.uint64, np.float64])
def test_the_count_of_numpy_numbers(kind):
    """n - size wraps in an unsigned NumPy type (np.uint16(511) - 512 is 65535,
    a count of 128): converted to Python ints first."""
    group = dict(P.NEURAL_parameters()["connectivity"], **BARTLETT_GROUP)
    default = P.NEURAL_parameters()["connectivity"]
    for n in (0, 1, 255, 256, 319, 320, 511, 512, 1023, 1024, 32767):
        for settings_ in (group, default):
            expected = connectivity_features.coherence_window_count(n, 64, settings_)
            found = connectivity_features.coherence_window_count(kind(n), 64, settings_)
            assert found == expected and type(found) is type(expected) is int
            as_array = connectivity_features.coherence_window_count(np.array(kind(n)), kind(64), settings_)
            assert as_array == expected and type(as_array) is int
    assert connectivity_features.coherence_window_count(kind(511), 64, group) == 0


def test_a_pair_without_enough_windows_does_not_hide_the_others():
    """The median over the pairs leaves a NaN pair out."""
    x = inputs.make_input("64 Hz")[0][:1024].T.copy()
    labels = np.array(inputs.CHANNELS)
    group = P.NEURAL_parameters()["connectivity"]
    others = [c for c in inputs.CHANNELS if c not in ("C3_O1", "C4_O2")]
    keep = [inputs.CHANNELS.index(c) for c in others]
    x[[inputs.CHANNELS.index(c) for c in ("C3_O1", "C4_O2")], 319:] = np.nan  # one window of 256 samples left
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", DeprecationWarning)
        new = connectivity_features.main_connectivity(x, 64, "connectivity_coh_mean", labels, copy.deepcopy(group))
        rest = connectivity_features.main_connectivity(x[keep], 64, "connectivity_coh_mean", np.array(others), group)
    np.testing.assert_array_equal(new, rest)
    assert np.isfinite(new).all()


# ---------------------------------------------------------------------------
# The original rule
# ---------------------------------------------------------------------------
# Summaries before the change (commit 49b6374), of the 64 Hz fixture input taken
# as this rate, with the original settings and these changes.
ORIGINAL_SETTINGS = {
    "original": {},
    "original, overlaps 44": dict(EPOCH_OVERLAP=44, spectral__overlap=44, connectivity__overlap=44, rEEG__overlap=44),
    "original, rEEG 41": dict(rEEG__overlap=41),
    "original, Welch BSI": dict(connectivity__method="PSD", connectivity__L_window=4),
    "original, 2 s 75": dict(spectral__overlap=75, EPOCH_OVERLAP=75),
}
BEFORE = {
    (63.93, "original", "connectivity_BSI"):
        [0.11854122058335786, 0.1259907113488412, 0.11652871777234097, 0.13006868488357032],
    (63.93, "original", "connectivity_coh_mean"):
        [0.34198129960459245, 0.3080252709368555, 0.32165249431791443, 0.32756499722192445],
    (63.93, "original, 2 s 75", "spectral_diff"):
        [0.004895863037932939, 0.008565805554439896, 0.0072024996728097205, 0.007564596100095574],
    (64, "original, overlaps 44", "spectral_flatness"):
        [0.8091867222068876, 0.9810430854345424, 0.9362993663917016, 0.9762908630173814],
    (63.93, "original, Welch BSI", "connectivity_BSI"):
        [0.08758688796004717, 0.07820637806416593, 0.07779375928906421, 0.08179500696402393],
    (100, "original, overlaps 44", "connectivity_corr"):
        [0.46023492813204164, 0.4491782021344435, 0.4280878516877892, 0.46736382838965496],
    (100, "original, overlaps 44", "spectral_power"):
        [146.03016862556842, 34.79143556976018, 76.47370233639083, 83.95814200436845],
    (99.9, "original", "connectivity_coh_mean"):
        [0.356663137557106, 0.31947755576052767, 0.32656758742174863, 0.3291808220384484],
    (100, "original, rEEG 41", "rEEG_CV"):
        [0.29058490308458096, 0.2892445144967014, 0.25894307045723547, 0.24733535378016033],
}


@pytest.mark.parametrize("rate, name, feature", list(BEFORE))
def test_original_settings_reproduce_the_old_values(rate, name, feature):
    """Values that depend on the hops (or the nominal count), where the two
    rules differ."""
    def result(rule):
        params = changed(neural_outputs.original_settings(), dict(ORIGINAL_SETTINGS[name], HOP_RULE=rule))
        return run([feature], params, rate)[4].to_numpy(dtype=float)[0]

    expected = BEFORE[rate, name, feature]
    np.testing.assert_allclose(result("original"), expected, rtol=neural_outputs.RTOL, atol=neural_outputs.ATOL)
    assert not np.allclose(result("reference"), expected, rtol=1e-6, atol=0)


def test_original_settings_select_the_original_rule():
    assert neural_outputs.original_settings()["HOP_RULE"] == "original"
    assert P.NEURAL_parameters()["HOP_RULE"] == "reference"
    for group in ("spectral", "rEEG", "connectivity"):
        assert neural_outputs.original_group(group) == P.group_settings(neural_outputs.original_settings(), group)


# ---------------------------------------------------------------------------
# The setting
# ---------------------------------------------------------------------------
def test_group_settings():
    """The groups that compute windows get the rule; a copy, the given one is
    not changed. A group's own dictionary has none. (The groups that filter
    also get the filter rule, tests/test_feature_filter.py, and all five the
    missing-data rule, tests/test_missing_data.py.)"""
    for rule in P.HOP_RULES:
        params = settings(HOP_RULE=rule)
        before = copy.deepcopy(params)
        filter_rule = {"FILTER_RULE": params["FILTER_RULE"]}
        missing_rule = {"MISSING_DATA_RULE": params["MISSING_DATA_RULE"]}
        for group in ("spectral", "connectivity", "rEEG"):
            given = P.group_settings(params, group)
            expected = dict(params[group], HOP_RULE=rule, **(filter_rule if group in P.FILTER_GROUPS else {}),
                            **missing_rule)
            assert given == expected and given is not params[group]
            given["freq_bands"].append("changed")
        for group in ("amplitude", "FD"):
            assert P.group_settings(params, group) == dict(params[group], **filter_rule, **missing_rule)
        assert params == before and not any("HOP_RULE" in v for v in params.values() if isinstance(v, dict))
    assert P.hop_rule({}) == P.hop_rule(P.NEURAL_parameters()["spectral"]) == "reference"


@pytest.mark.parametrize("feature", ["spectral_diff", "spectral_flatness", "connectivity_BSI", "connectivity_coh_mean",
                                     "rEEG_CV"])
@pytest.mark.parametrize("rule", P.HOP_RULES)
def test_direct_calls_follow_the_rule(feature, rule):
    """A feature function called directly: the rule in its settings, else
    'reference'; without settings (None or {}), that of NEURAL_parameters()."""
    group = feature.split("_")[0]
    x = inputs.make_input("64 Hz")[0][:1022]
    rate = 100 if group == "rEEG" else 63.93  # rates at which the two rules differ for these windows
    group_params = P.group_settings(settings(HOP_RULE=rule, spectral__overlap=44, rEEG__overlap=41), group)

    def call(params):
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            if group == "connectivity":
                return connectivity_features.main_connectivity(x.T.copy(), rate, feature, np.array(inputs.CHANNELS),
                                                               params)
            main = spectral_features.main_spectral if group == "spectral" else rEEG.main_rEEG
            return main(x[:, 0].copy(), rate, feature, params)

    without = {k: v for k, v in group_params.items() if k != "HOP_RULE"}
    result = call(dict(group_params))
    assert np.array_equal(result, call(without), equal_nan=True) == (rule == "reference")
    for nothing in (None, {}):
        assert np.array_equal(call(nothing), call(P.group_settings(P.NEURAL_parameters(), group)), equal_nan=True)


def test_an_edited_default_reaches_direct_calls(monkeypatch):
    x = inputs.make_input("64 Hz")[0][:1022, 0]
    reference = spectral_features.main_spectral(x.copy(), 63.93, "spectral_flatness")
    edited = settings(HOP_RULE="original")
    monkeypatch.setattr(P, "NEURAL_parameters", lambda: copy.deepcopy(edited))
    original = spectral_features.main_spectral(x.copy(), 63.93, "spectral_flatness")
    assert not np.array_equal(reference, original)


@pytest.fixture
def no_work(monkeypatch):
    calls = []
    for module, name in ((utils, "gen_epoch_window"), (spectral_features, "gen_spectrum"),
                         (spectral_features, "gen_STFT"), (rEEG, "gen_rEEG"), (IBI_features, "main_IBI"),
                         (G, "overlap_epochs")):
        monkeypatch.setattr(module, name, lambda *args, **kwargs: calls.append(args))
    return calls


@pytest.mark.parametrize("rule", ["Reference", "", "orig", None, 1, True, ["reference"]])
def test_an_unknown_rule_raises(rule, no_work, monkeypatch):
    """For every request (the rows are the ordinary epochs), before anything is
    computed."""
    message = "params['HOP_RULE'] must be 'reference' or 'original'; got %r" % (rule,)
    edited = settings(HOP_RULE=rule)
    monkeypatch.setattr(P, "NEURAL_parameters", lambda: copy.deepcopy(edited))
    for feat_set in (["spectral_power"], ["IBI_burst_prc"], [], None):
        with pytest.raises(ValueError) as error:
            run(feat_set)
        assert str(error.value) == message
    for call in (lambda: G.get_max_num_epochs(edited, 8192, 64), lambda: G.reeg_window_rows([], 8192, 64, edited),
                 lambda: G.reeg_windows(19200, 64, edited)):
        with pytest.raises(ValueError) as error:
            call()
        assert str(error.value) == message
    assert no_work == []


# ---------------------------------------------------------------------------
# The limits of the reference package's formulas
# ---------------------------------------------------------------------------
NAN, INF = float("nan"), float("inf")
BAD = [("overlap", v, "must be from 0 to 99 percent; got %r" % (v,))
       for v in (100, 150, 99.5, -50, -0.1, NAN, INF)]
BAD += [("L_window", v, "must be a finite number of seconds above 0; got %r" % (v,)) for v in (0, -1, NAN, INF, -INF)]
BAD += [("L_window", v, "must span at least two samples; got %r, %g samples at 64 Hz" % (v, v * 64))
        for v in (0.01, 0.03)]
USERS = {"spectral": ["spectral_flatness", "spectral_entropy", "spectral_edge_frequency", "spectral_diff"],
         "connectivity": ["connectivity_BSI", "connectivity_coh_mean"], "rEEG": ["rEEG_median"]}


@pytest.mark.parametrize("group", list(USERS))
@pytest.mark.parametrize("key, value, text", BAD)
def test_unusable_windows_raise_before_any_feature(group, key, value, text, no_work):
    """Outside them the formulas give a hop (max(1, ...)) for settings that
    have none. Before, most of these failed as "Feature function not found"."""
    params = settings(**{"%s__%s" % (group, key): value})
    message = "params['%s']['%s'] %s" % (group, key, text)
    for feature in USERS[group]:
        with pytest.raises(ValueError) as error:
            run(["IBI_burst_prc", feature], params)
        assert str(error.value) == message
        with pytest.raises(ValueError) as error:
            if group == "connectivity":
                connectivity_features.main_connectivity(np.ones((2, 1024)), 64, feature, np.array(["C3_O1", "C4_O2"]),
                                                        copy.deepcopy(params[group]))
            else:
                (spectral_features.main_spectral if group == "spectral" else rEEG.main_rEEG)(
                    np.ones(1024), 64, feature, copy.deepcopy(params[group]))
        assert str(error.value) == message
    assert no_work == []


@pytest.mark.parametrize("group, features", [
    ("spectral", ["spectral_power", "spectral_relative_power", "FD", "connectivity_corr", "rEEG_median"]),
    ("connectivity", ["spectral_flatness", "connectivity_corr", "FD"]),
    ("rEEG", ["spectral_flatness", "connectivity_BSI"])])
@pytest.mark.parametrize("key, value", [("overlap", 100), ("L_window", 0)])
def test_they_do_not_affect_other_features(group, features, key, value):
    x = inputs.make_input("64 Hz")[0][:130 * 64, :4]
    default = run(features, None, 64, x)
    new = run(features, settings(**{"%s__%s" % (group, key): value}), 64, x)
    np.testing.assert_array_equal(new[4].to_numpy(dtype=float), default[4].to_numpy(dtype=float))


@pytest.mark.parametrize("overlap", [0, 0.5, 1, 99])
@pytest.mark.parametrize("group", list(USERS))
def test_the_limits_themselves_are_accepted(group, overlap):
    x = inputs.make_input("64 Hz")[0][:(130 if group == "rEEG" else 17) * 64, :2]
    for feature in USERS[group]:
        assert run([feature], settings(**{group + "__overlap": overlap}), 64, x)[1]


@pytest.mark.parametrize("key, value, feature, outcome", [
    ("spectral__overlap", -50, "spectral_diff", "accepted"),
    ("spectral__overlap", 100, "spectral_diff", "rejected"),
    ("spectral__L_window", 0, "spectral_flatness", "rejected"),
    ("connectivity__overlap", 100, "connectivity_coh_mean", "accepted, Bartlett"),
    ("connectivity__overlap", 100, "connectivity_coh_mean", "rejected"),
    ("connectivity__L_window", 0, "connectivity_BSI", "rejected"),
    ("rEEG__L_window", 0, "rEEG_median", "rejected")])
def test_the_original_rule_rejects_only_what_fails(key, value, feature, outcome):
    """With the original hop rule the windows accepted before are accepted
    (Bartlett does not read the connectivity overlap); those that failed in
    the calculation ("Feature function not found") are rejected before any
    epoch since step d, with a ValueError naming them
    (utils.check_calculation_settings; the parity matrix of
    tests/test_missing_data.py); rEEG's range window of 0 s before step d
    raised ZeroDivisionError in generate_all_features' arithmetic of its
    own windows."""
    params = settings(**{key: value, "HOP_RULE": "original"})
    if outcome == "accepted, Bartlett":
        changed(params, BARTLETT)
        outcome = "accepted"
    x = inputs.make_input("64 Hz")[0][:130 * 64, :2]
    if outcome == "accepted":
        assert np.isfinite(run([feature], params, 64, x)[4].to_numpy(dtype=float)).all()
    elif outcome == "rejected":
        group = key.split("__")[0]
        with pytest.raises(ValueError, match="^%s.* with %s; " % (re.escape("params['%s']['L_window'] = " % group),
                                                                  re.escape("params['HOP_RULE'] = 'original'"))):
            run([feature], params, 64, x)


@pytest.mark.parametrize("args, message", [
    ((256, 100, "spectral"), "The overlap must be from 0 to 99 percent; got 100"),
    ((256, -1, "epoch"), "The overlap must be from 0 to 99 percent; got -1"),
    ((1, 50, "range"), "A window must span at least two samples; got 1"),
    ((0, 50, "spectral"), "A window must span at least two samples; got 0"),
    ((256, 50, "epochs"), "hop_of must be 'epoch', 'spectral' or 'range'; got 'epochs'"),
])
def test_hop_length_limits(args, message):
    with pytest.raises(ValueError) as error:
        utils.hop_length(*args)
    assert str(error.value) == message
