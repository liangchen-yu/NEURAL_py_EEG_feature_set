"""This repository's NEURAL at its defaults against the reference package
neural_eeg_features 0.6.1 at its defaults, on the same synthetic inputs.

The reference values are in tests/data/reference_neural_eeg_features_0.6.1.json,
made once by tests/make_reference_neural_eeg_features.py with the reference
package (not needed here). The inputs are rebuilt (tests/neural_eeg_features_inputs.py)
and checked against the SHA-256 stored with the values.

Each feature is compared per input and level (summary; per channel; per
epoch, matched by start time), within the regression tolerance of
tests/neural_outputs.py. A comparison that cannot pass before a later change is
a strict expected failure naming that change (needs, DONE): when a change
lands, it is added to DONE, and its comparisons must then pass (a strict
expected failure that passes fails the run).

Each comparison first checks every table generate_all_features returned
(check_tables: exactly the reference's bands as columns, with labels written out
here; the rows and dimensions; the summaries agreeing with the tables they come
from). A wrong layout is a plain AssertionError, never an expected failure.
An expected failure accepts only:
- ReferenceMismatch: the values differ, exactly as frozen in
  EXPECTED_MISMATCHES (how many values, NaN on which side, how many outside the
  tolerance), and NEURAL's values are the frozen ones (MISMATCH_VALUES, in
  tests/neural_eeg_features_mismatch_values.json), within the tolerance. Any
  other mismatch of an expected failure is ChangedMismatch.
- KnownExtractorFailure: the one known error of NEURAL on these inputs
  (KNOWN_FAILURES), matched exactly, for its own comparisons only.
Any other error of generate_all_features, an AssertionError raised inside it
included, is ExtractorError. The comparisons (MANIFEST, 170) and which of them
are expected failures (45) are written out here too, independently of the
fixture, so that an entry lost from or added to the fixture fails a test.
"""
import collections
import contextlib
import copy
import hashlib
import io
import json
import traceback
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from scipy import signal

import make_reference_neural_eeg_features as generator
import neural_eeg_features_inputs as inputs
import neural_outputs
from NEURAL_py_EEG import NEURAL_parameters, connectivity_features, generate_all_features, utils

FIXTURE = Path(__file__).parent / "data" / generator.OUTPUT_NAME
REFERENCE = json.loads(FIXTURE.read_text(encoding="utf-8"))
RTOL, ATOL = neural_outputs.RTOL, neural_outputs.ATOL

# The changes, in order, after which this repository's defaults and
# conventions match the reference package's (docs/CHANGES_vs_neural_eeg_features_0.6.1.md).
CHANGES = {
    "3c": "3c (rEEG: its own 128 s / 50 % windows and the single 1-20 Hz band)",
    "3d": "3d (ordinary epochs of 16 s with 75 % overlap)",
    "3e": "3e (spectral windows: 4 s Blackman-Harris, 75 %, FFT length 4096)",
    "3f": "3f (connectivity: Welch PSD, 4 s Blackman-Harris windows, 75 %, FFT length 4096, analytic "
          "threshold from the actual window count)",
    "4": "step 4 (feature filters: whole-recording SOS band-pass)",
    "5": "step 5 (missing data: 20 % rule, NaN epochs and pairs)",
    "6": "step 6 (burst detector and IBI features)",
}
ORDER = list(CHANGES)
DONE = {"3c", "3d", "3e", "3f", "4"}  # the changes made so far; each commit of step 3 and later adds its own
# The default missing-data rule (params['MISSING_DATA_RULE']), written out: it
# decides how check_tables checks the medians (test_the_missing_data_rule_is_the_default).
MISSING_DATA_RULE = "original"


# Comparisons that already pass although NEURAL and the reference package still
# treat the input's NaN differently (step 5), because a median hides it. The per-channel
# and per-epoch comparisons of these features differ and stay expected failures.
# - spectral_edge_frequency: 11 channel-epochs have an edge frequency here and NaN in
#   the reference package, which changes the per-channel median of one channel only,
#   F4_C4 (26.977 Hz here, 26.984 there), and neither value is one of the two middle
#   ones of the 8 channels, whose mean is the summary (27.0547 Hz).
# - amplitude_kurtosis (step 4): every value that both have is equal; two epochs of
#   F4_C4 (starting at 108 and 124 s) have a value here and NaN in the reference
#   package (its 20 % rule), which changes F4_C4's per-channel median in the delta band
#   only (2.882629 here, 2.826561 there); F4_C4 ranks 2nd of 8 in both, so it is not
#   one of the two middle channels, whose mean is the summary (2.923501).
STEP_5_HIDDEN = {("64 Hz with missing samples", "spectral_edge_frequency", "summary"),
                 ("64 Hz with missing samples", "amplitude_kurtosis", "summary")}


def needs(feature, case):
    """The changes this feature's comparison on this input needs."""
    group = feature.split("_")[0]
    if group == "IBI":
        return {"6"}
    if feature in ("spectral_power", "spectral_relative_power"):
        result = {"3d"}  # periodogram of the epoch: only the epochs
    elif group == "spectral":
        result = {"3d", "3e"}
    elif feature in ("connectivity_BSI", "connectivity_coh_mean"):
        result = {"3d", "3f"}
    elif group == "rEEG":
        # Its own windows; filtered signals. Not step 5, even with NaN: the
        # reference's rEEG bypasses the epoch NaN threshold, and these inputs'
        # NaN leave every 128 s window below NEURAL's 50 % (all 15 rEEG
        # comparisons of each input pass).
        return {"3c", "4"}
    else:  # amplitude, FD, connectivity_corr: filtered signals within the epochs
        result = {"3d", "4"}
    if np.isnan(inputs.make_input(case)[0]).any():
        result.add("5")
    return result


class KnownExtractorFailure(Exception):
    """generate_all_features fails, in exactly the way listed in KNOWN_FAILURES."""


class ExtractorError(RuntimeError):
    """generate_all_features failed other than as listed in KNOWN_FAILURES (an
    AssertionError raised inside it included): never an expected failure."""


Mismatch = collections.namedtuple("Mismatch", "values finite_here_nan_there nan_here_finite_there outside_tolerance")


class ReferenceMismatch(AssertionError):
    """The values differ from the reference package's (after check_tables
    passed): the only AssertionError an expected failure accepts, and only with
    its frozen signature (EXPECTED_MISMATCHES) and NEURAL's frozen values
    (MISMATCH_VALUES). new and expected: the arrays compared."""

    def __init__(self, what, signature, detail, new, expected):
        super().__init__("%s: %s\n%s" % (what, signature, detail))
        self.signature, self.new, self.expected = signature, new, expected


class ChangedMismatch(RuntimeError):
    """An expected failure whose values differ other than as frozen in
    EXPECTED_MISMATCHES and MISMATCH_VALUES: a failure."""


# (input, feature): (exception type, message, function and exception that
# cause it, the change that removes it). Only these errors become
# KnownExtractorFailure (an expected failure); any other error is an error.
KNOWN_FAILURES = {
    ("64 Hz with missing samples", "connectivity_coh_mean"): (
        ValueError, "Feature function not found: connectivity_coh_mean", "gen_cross_spectrum", ValueError,
        "operands could not be broadcast together with shapes (11,2049) (13,2049)", "5"),
}


def known_failure(case, feature, error):
    """KnownExtractorFailure if error is exactly the known failure of
    (case, feature): NaN samples removed separately from the two channels of a
    pair leave them different numbers of windows, which gen_cross_spectrum
    cannot multiply (7 and 8 with 64 s epochs); reported by main_connectivity
    as "Feature function not found". Between 3d and 3f (16 s epochs, 8 s
    windows) the numbers were 1 and 2, which numpy broadcasts, and since the hop
    change such a pair was NaN: values that differed from the reference
    package's. With 3f's 4 s windows (11 and 13 in these inputs' first such
    epoch, matched exactly) the error is back. The reference package excludes a
    pair with NaN from that epoch (step 5)."""
    known = KNOWN_FAILURES.get((case, feature))
    if known is None:
        return None
    kind, message, function, cause_kind, cause_message, change = known
    cause = error.__context__
    if (type(error) is kind and str(error) == message and type(cause) is cause_kind
            and cause_message in str(cause) and function in [f.name for f in traceback.extract_tb(cause.__traceback__)]):
        return KnownExtractorFailure("%s on %s, until %s: %s (%s in %s: %s)"
                                     % (feature, case, CHANGES[change], error, cause_kind.__name__, function, cause))
    return None


LEVELS = ("summary", "per_channel", "epochs")

# ---------------------------------------------------------------------------
# Written out here, independently of the fixture, of NEURAL_parameters and of
# generate_all_features (whose outputs they check)
# ---------------------------------------------------------------------------
SINGLE_CHANNEL_FEATURES = (
    "spectral_power", "spectral_relative_power", "spectral_flatness", "spectral_diff", "spectral_entropy",
    "spectral_edge_frequency", "FD", "amplitude_skew", "amplitude_kurtosis", "amplitude_env_mean",
    "amplitude_env_SD", "rEEG_median", "rEEG_lower_margin", "rEEG_upper_margin", "rEEG_CV", "rEEG_asymmetry")
CONNECTIVITY_FEATURES = ("connectivity_BSI", "connectivity_corr", "connectivity_coh_mean")
IBI_FEATURES = ("IBI_length_max", "IBI_length_median", "IBI_burst_prc", "IBI_burst_number")
CASE_NAMES = ("64 Hz", "256 Hz", "64 Hz with missing samples")
WITH_NAN = "64 Hz with missing samples"


def manifest():
    """Every (input, feature, level) compared: 16 single-channel features at 3
    levels, 3 connectivity features at 2 (they have no per-channel values), on
    each input, and the 4 IBI features' summaries (NEURAL has no other IBI
    values) on the 64 Hz inputs only (the reference package computes IBI at
    64 Hz only). 170."""
    comparisons = set()
    for case in CASE_NAMES:
        comparisons |= {(case, f, level) for f in SINGLE_CHANNEL_FEATURES for level in LEVELS}
        comparisons |= {(case, f, level) for f in CONNECTIVITY_FEATURES for level in ("summary", "epochs")}
        if case != "256 Hz":
            comparisons |= {(case, f, "summary") for f in IBI_FEATURES}
    return comparisons


MANIFEST = manifest()

DEFAULT_BANDS = {"delta": [0.5, 4], "theta": [4, 7], "alpha": [7, 13], "beta": [13, 30]}


def reference_bands(feature):
    """The reference package's bands of a feature at its defaults."""
    if feature in IBI_FEATURES:
        return {"none": None}
    if feature in ("spectral_edge_frequency", "FD"):
        return {"wide": [0.5, 30]}
    if feature.startswith("rEEG"):
        return {"narrow_wide": [1, 20]}
    return DEFAULT_BANDS


# NEURAL's column label for each band ([low, high] in Hz): written out, not
# generate_all_features.band_edge_label, whose labels these check.
LABELS = {(0.5, 4.0): "05_4", (4.0, 7.0): "4_7", (7.0, 13.0): "7_13", (13.0, 30.0): "13_30",
          (0.5, 30.0): "05_30", (1.0, 20.0): "1_20"}

# The ordinary 16 s epochs, every 4 s, of each input: 1 + (seconds - 16) / 4
# (300 s, 128 s, 192 s); every per-epoch table has one row per ordinary epoch.
ORDINARY_EPOCHS = {"64 Hz": 72, "256 Hz": 29, "64 Hz with missing samples": 45}

# Each expected mismatch exactly as it is (Mismatch: values compared, finite here
# and NaN in the reference package, NaN here and finite there, both finite and
# outside the tolerance). Measured at step 4 (f261855); the smallest difference
# counted is over 30,000 times the tolerance (36,192, spectral_entropy per
# channel, where it was measured; environment-dependent) and the largest not
# counted under 1e-5 of it (3.7e-6), so the counts do not depend on the
# platform. NEURAL's values themselves
# are frozen too (MISMATCH_VALUES), and compared within the tolerance. A change
# that alters a count or a value fails (ChangedMismatch) until both are updated
# with it. The two connectivity_coh_mean comparisons on the input with NaN are
# KNOWN_FAILURES.
EXPECTED_MISMATCHES = {
    # step 6: NEURAL has no burst detector yet (NaN), the reference package a value
    ("64 Hz", "IBI_length_max", "summary"): (1, 0, 1, 0),
    ("64 Hz", "IBI_length_median", "summary"): (1, 0, 1, 0),
    ("64 Hz", "IBI_burst_prc", "summary"): (1, 0, 1, 0),
    ("64 Hz", "IBI_burst_number", "summary"): (1, 0, 1, 0),
    (WITH_NAN, "IBI_length_max", "summary"): (1, 0, 1, 0),
    (WITH_NAN, "IBI_length_median", "summary"): (1, 0, 1, 0),
    (WITH_NAN, "IBI_burst_prc", "summary"): (1, 0, 1, 0),
    (WITH_NAN, "IBI_burst_number", "summary"): (1, 0, 1, 0),
    # step 5: per epoch, values here where the reference package's rules give NaN
    # (11 channel-epochs for the spectral features and FD, 2 for the amplitude
    # features), and so other medians; connectivity: pairs with NaN kept here
    (WITH_NAN, "spectral_power", "summary"): (4, 0, 0, 4),
    (WITH_NAN, "spectral_power", "per_channel"): (32, 0, 0, 12),
    (WITH_NAN, "spectral_power", "epochs"): (1440, 44, 0, 0),
    (WITH_NAN, "spectral_relative_power", "summary"): (4, 0, 0, 3),
    (WITH_NAN, "spectral_relative_power", "per_channel"): (32, 0, 0, 10),
    (WITH_NAN, "spectral_relative_power", "epochs"): (1440, 44, 0, 0),
    (WITH_NAN, "spectral_flatness", "summary"): (4, 0, 0, 3),
    (WITH_NAN, "spectral_flatness", "per_channel"): (32, 0, 0, 10),
    (WITH_NAN, "spectral_flatness", "epochs"): (1440, 44, 0, 0),
    (WITH_NAN, "spectral_diff", "summary"): (4, 0, 0, 2),
    (WITH_NAN, "spectral_diff", "per_channel"): (32, 0, 0, 9),
    (WITH_NAN, "spectral_diff", "epochs"): (1440, 44, 0, 0),
    (WITH_NAN, "spectral_entropy", "summary"): (4, 0, 0, 2),
    (WITH_NAN, "spectral_entropy", "per_channel"): (32, 0, 0, 9),
    (WITH_NAN, "spectral_entropy", "epochs"): (1440, 44, 0, 0),
    (WITH_NAN, "spectral_edge_frequency", "per_channel"): (8, 0, 0, 1),
    (WITH_NAN, "spectral_edge_frequency", "epochs"): (360, 11, 0, 0),
    (WITH_NAN, "FD", "summary"): (1, 0, 0, 1),
    (WITH_NAN, "FD", "per_channel"): (8, 0, 0, 3),
    (WITH_NAN, "FD", "epochs"): (360, 11, 0, 0),
    (WITH_NAN, "amplitude_skew", "summary"): (4, 0, 0, 3),
    (WITH_NAN, "amplitude_skew", "per_channel"): (32, 0, 0, 4),
    (WITH_NAN, "amplitude_skew", "epochs"): (1440, 8, 0, 0),
    (WITH_NAN, "amplitude_kurtosis", "per_channel"): (32, 0, 0, 1),
    (WITH_NAN, "amplitude_kurtosis", "epochs"): (1440, 8, 0, 0),
    (WITH_NAN, "amplitude_env_mean", "summary"): (4, 0, 0, 2),
    (WITH_NAN, "amplitude_env_mean", "per_channel"): (32, 0, 0, 4),
    (WITH_NAN, "amplitude_env_mean", "epochs"): (1440, 8, 0, 0),
    (WITH_NAN, "amplitude_env_SD", "summary"): (4, 0, 0, 2),
    (WITH_NAN, "amplitude_env_SD", "per_channel"): (32, 0, 0, 4),
    (WITH_NAN, "amplitude_env_SD", "epochs"): (1440, 8, 0, 0),
    (WITH_NAN, "connectivity_BSI", "summary"): (4, 0, 0, 4),
    (WITH_NAN, "connectivity_BSI", "epochs"): (180, 0, 0, 56),
    (WITH_NAN, "connectivity_corr", "summary"): (4, 0, 0, 4),
    (WITH_NAN, "connectivity_corr", "epochs"): (180, 0, 0, 56),
}
# How many expected failures wait for each change (37 for step 5, 8 for step 6)
EXPECTED_FAILURES_PER_CHANGE = {"5": 37, "6": 8}


def mismatch_signature(new, expected):
    """Mismatch of two arrays of the same shape: the regression tolerance's
    test (|new - expected| <= ATOL + RTOL * |expected|), NaN compared by place."""
    new_nan, expected_nan = np.isnan(new), np.isnan(expected)
    both = ~new_nan & ~expected_nan
    outside = np.abs(new[both] - expected[both]) > ATOL + RTOL * np.abs(expected[both])
    return Mismatch(int(new.size), int((expected_nan & ~new_nan).sum()), int((new_nan & ~expected_nan).sum()),
                    int(outside.sum()))


def differing(new, expected):
    """The flat (C-order) indices where new and expected differ, as counted by
    mismatch_signature: NaN on one side only, or both finite and outside the
    tolerance."""
    new, expected = np.ravel(new), np.ravel(expected)
    new_nan, expected_nan = np.isnan(new), np.isnan(expected)
    with np.errstate(invalid="ignore"):
        outside = ~new_nan & ~expected_nan & (np.abs(new - expected) > ATOL + RTOL * np.abs(expected))
    return np.flatnonzero((new_nan != expected_nan) | outside)


# NEURAL's values for each expected mismatch, frozen with its signature: per
# comparison, the shape of the array compared and, at each place where NEURAL's
# value differs from the reference package's (differing), NEURAL's value (null:
# NaN). Every other value equals the reference package's within the tolerance,
# so these and the fixture hold all NEURAL's values. Measured at step 4
# (f261855); remade by running this module with --write-mismatch-values.
MISMATCH_VALUES_FILE = Path(__file__).parent / "neural_eeg_features_mismatch_values.json"
MISMATCH_VALUES = {(c["input"], c["feature"], c["level"]): c
                   for c in json.loads(MISMATCH_VALUES_FILE.read_text(encoding="utf-8"))["comparisons"]}


def frozen_values(comparison, expected):
    """The values NEURAL gave in this expected mismatch when it was frozen:
    the reference package's (expected), with NEURAL's own where they differed
    (MISMATCH_VALUES)."""
    stored = MISMATCH_VALUES[comparison]
    assert list(expected.shape) == stored["shape"], "%s: shape %s, frozen %s" % (comparison, expected.shape,
                                                                                 stored["shape"])
    values = np.array(expected, dtype=float).ravel()
    values[np.asarray(stored["positions"], dtype=int)] = [np.nan if v is None else v for v in stored["values"]]
    return values.reshape(expected.shape)


def remaining_changes(case, feature, level):
    """The changes not yet made that this comparison needs, in order ([]: it must pass)."""
    hidden = {"5"} if (case, feature, level) in STEP_5_HIDDEN else set()
    return sorted(needs(feature, case) - DONE - hidden, key=ORDER.index)


def cases():
    """(case, feature, level) for every comparison, with its expected-failure mark."""
    params = []
    for case, results in REFERENCE["results"].items():
        for feature, entry in results.items():
            for level in LEVELS:
                if level not in entry:
                    continue
                if level == "per_channel" and feature.startswith("IBI"):
                    continue  # NEURAL returns the IBI features' summary only (no per-channel values)
                remaining = remaining_changes(case, feature, level)
                # A comparison with a known extractor failure expects only that failure
                # (KnownExtractorFailure, matched exactly); any other one only a
                # mismatch of its values (ReferenceMismatch, as frozen in
                # EXPECTED_MISMATCHES), until its remaining changes are DONE. Any other
                # exception, an AssertionError from NEURAL or from check_tables
                # included, is a failure.
                known = (case, feature) in KNOWN_FAILURES
                raises = KnownExtractorFailure if known else ReferenceMismatch
                marks = [pytest.mark.xfail(strict=True, raises=raises,
                                           reason="until " + CHANGES[remaining[-1]] + "; needs "
                                                  + ", ".join(remaining)
                                                  + ("; generate_all_features fails (KNOWN_FAILURES)"
                                                     if known else ""))] if remaining else []
                params.append(pytest.param(case, feature, level, marks=marks, id="%s-%s-%s" % (case, feature, level)))
    return params


# ---------------------------------------------------------------------------
# The fixture itself
# ---------------------------------------------------------------------------
def test_fixture_provenance():
    made_with = REFERENCE["made_with"]
    assert made_with["package"] == "neural_eeg_features" and made_with["version"] == generator.VERSION == "0.6.1"
    assert made_with["module_sha256"] == generator.PINNED_SHA256
    script = Path(generator.__file__).read_bytes().replace(b"\r\n", b"\n")
    assert made_with["generator"] == "tests/make_reference_neural_eeg_features.py"
    assert made_with["generator_sha256"] == hashlib.sha256(script).hexdigest(), \
        "the generator changed since the fixture was made: remake it (see its header)"
    assert set(made_with) >= {"python", "os", "numpy", "scipy", "pandas", "numba"}


@pytest.mark.parametrize("case", list(inputs.CASES))
def test_inputs_are_the_stored_ones(case):
    """The rebuilt input is bit for bit the one the reference values were made from."""
    stored = REFERENCE["inputs"][case]
    rate, seconds, with_nan = inputs.CASES[case]
    x, rate = inputs.make_input(case)
    assert x.shape == (seconds * rate, len(inputs.CHANNELS))
    assert stored["sha256"] == inputs.sha256(x)
    assert (stored["sampling_rate_hz"], stored["seconds"], stored["channels"]) == (rate, seconds, inputs.CHANNELS)
    assert stored["seed"] == inputs.synthetic_edf.SEED
    assert [tuple(p) for p in stored["channel_pairs"]] == inputs.PAIRS
    assert bool(stored["nan_runs_seconds"]) == with_nan == bool(np.isnan(x).any())


def test_the_pairs_are_neural_s():
    """The reference package was given the left/right pairs NEURAL finds."""
    labels = np.array(inputs.CHANNELS)
    ipairs = connectivity_features.channel_hemisphere_pairs(labels)
    assert [(labels[a], labels[b]) for a, b in ipairs.T] == inputs.PAIRS


def test_fixture_settings_are_the_reference_defaults():
    """The settings the values were made with: the reference package's
    defaults (its docs/definitions.md, "Processing defaults")."""
    config = REFERENCE["config"]
    assert (config["epoch_seconds"], config["overlap_percent"], config["max_nan_percent"]) == (16, 75, 20)
    assert config["bands"] == {"delta": [0.5, 4], "theta": [4, 7], "alpha": [7, 13], "beta": [13, 30]}
    assert config["spectral"] == {"method": "psd", "window_seconds": 4, "overlap_percent": 75,
                                  "window": "blackmanharris", "n_fft": 4096, "edge_fraction": 0.95}
    assert config["connectivity"] == {"method": "psd", "window_seconds": 4, "overlap_percent": 75,
                                      "window": "blackmanharris", "n_fft": 4096, "threshold": "analytic",
                                      "alpha": 0.05, "surrogate_iterations": 500, "seed": 0}
    assert config["reeg_bands"] == {"narrow_wide": [1, 20]} and config["amplitude_bands"] is None
    assert config["reeg"] == {"window_seconds": 2, "overlap_percent": 0, "window": "rect", "log_linear": False,
                              "summary_seconds": 128, "summary_overlap_percent": 50}
    assert config["fractal"] == {"method": "higuchi", "k_max": 6, "bands": {"wide": [0.5, 30]}}
    for case, stored in REFERENCE["inputs"].items():
        expected = [f for f in NEURAL_parameters.SUPPORTED_FEATURES if case != "256 Hz" or not f.startswith("IBI")]
        assert stored["features"] == expected == list(REFERENCE["results"][case])


def test_the_missing_data_rule_is_the_default():
    assert NEURAL_parameters.NEURAL_parameters()["MISSING_DATA_RULE"] == MISSING_DATA_RULE


def test_done_lists_known_changes():
    assert DONE <= set(CHANGES)
    for (case, feature), known in KNOWN_FAILURES.items():
        assert feature in REFERENCE["results"][case] and known[-1] in CHANGES


def test_the_comparisons_are_the_frozen_170():
    """The comparisons collected from the fixture are exactly MANIFEST: an
    entry lost from the fixture (or one too many) fails here, instead of
    leaving one comparison fewer."""
    collected = [tuple(p.values) for p in cases()]
    assert len(collected) == len(set(collected)), "a comparison collected twice"
    assert len(MANIFEST) == 170
    missing, extra = sorted(MANIFEST - set(collected)), sorted(set(collected) - MANIFEST)
    assert not missing and not extra, "not in the fixture: %s; not in MANIFEST: %s" % (missing, extra)


def test_expected_failures_are_the_frozen_ones():
    """Which comparisons are expected failures, and why, is frozen: the 43 of
    EXPECTED_MISMATCHES and the 2 of KNOWN_FAILURES, 37 for step 5 and 8 for
    step 6. (A change to needs, DONE or STEP_5_HIDDEN must change these too.)"""
    marked = {tuple(p.values) for p in cases() if p.marks}
    known = {(case, feature, level) for case, feature in KNOWN_FAILURES for level in ("summary", "epochs")}
    assert not known & set(EXPECTED_MISMATCHES)
    frozen = set(EXPECTED_MISMATCHES) | known
    assert marked == frozen, "expected failures not frozen: %s; frozen but expected to pass: %s" % (
        sorted(marked - frozen), sorted(frozen - marked))
    per_change = collections.Counter(remaining_changes(*comparison)[-1] for comparison in marked)
    assert dict(per_change) == EXPECTED_FAILURES_PER_CHANGE
    assert all(feature in IBI_FEATURES for case, feature, level in marked if remaining_changes(case, feature, level)[-1] == "6")


def test_reference_bands_are_the_defaults():
    """Each stored feature has exactly the reference package's default bands
    (no band more or fewer), and NEURAL's label for each is written out."""
    for case, results in REFERENCE["results"].items():
        for feature, entry in results.items():
            assert entry["bands"] == reference_bands(feature), (case, feature, entry["bands"])
            if entry["bands"] != {"none": None}:
                assert all((float(low), float(high)) in LABELS for low, high in entry["bands"].values())


def test_mismatch_signature():
    assert mismatch_signature(np.array([1, np.nan, 3, 4.0]), np.array([np.nan, 2, 3, 4.1])) == (4, 1, 1, 1)
    within = np.array([1.0, 2.0 * (1 + 0.9 * RTOL)])
    assert mismatch_signature(within, np.array([1.0, 2.0])) == (2, 0, 0, 0)


def test_an_error_in_neural_is_never_an_expected_failure(monkeypatch):
    """Not even an AssertionError raised inside NEURAL: an expected failure
    accepts only ReferenceMismatch and KnownExtractorFailure."""
    def failing(data, feat_set=None, **kwargs):
        raise AssertionError("an assertion inside NEURAL")

    monkeypatch.setattr(generate_all_features, "generate_all_features", failing)
    with pytest.raises(ExtractorError) as raised:
        neural_getter()("64 Hz", "spectral_power")
    assert not isinstance(raised.value, AssertionError)
    assert type(raised.value.__cause__) is AssertionError


def test_a_changed_mismatch_is_a_failure(monkeypatch, neural):
    """An expected failure whose mismatch is not the frozen one fails
    (ChangedMismatch, not an AssertionError)."""
    comparison = (WITH_NAN, "FD", "summary")
    with pytest.raises(ReferenceMismatch):  # the frozen mismatch: what its expected failure accepts
        compare(*comparison, neural)
    monkeypatch.setitem(EXPECTED_MISMATCHES, comparison, (1, 0, 0, 0))
    with pytest.raises(ChangedMismatch, match=r"outside_tolerance=1\)"):
        compare(*comparison, neural)


def test_changed_values_with_the_same_signature_are_a_failure(monkeypatch, neural):
    """An expected failure whose values changed while its signature did not
    (a differing value replaced by another differing one) fails: NEURAL's
    values are frozen, not only their counts."""
    comparison = (WITH_NAN, "connectivity_BSI", "epochs")
    stored = copy.deepcopy(MISMATCH_VALUES[comparison])
    monkeypatch.setitem(MISMATCH_VALUES, comparison, stored)
    stored["values"][0] *= 1 + 10 * RTOL  # just outside the tolerance
    with pytest.raises(ChangedMismatch, match="not the frozen ones"):
        compare(*comparison, neural)
    stored["values"][0] /= 1 + 10 * RTOL
    stored["values"][0] *= 1 + 0.5 * RTOL  # within it
    with pytest.raises(ReferenceMismatch):
        compare(*comparison, neural)


def test_mismatch_values_are_the_frozen_ones():
    """MISMATCH_VALUES holds one entry per expected mismatch, and each
    entry's places are as many as its signature counts (NaN where NEURAL's
    value is NaN and the reference package's is not)."""
    assert set(MISMATCH_VALUES) == set(EXPECTED_MISMATCHES)
    for comparison, stored in MISMATCH_VALUES.items():
        signature = Mismatch(*EXPECTED_MISMATCHES[comparison])
        positions = stored["positions"]
        assert int(np.prod(stored["shape"])) == signature.values, comparison
        assert positions == sorted(set(positions)) and 0 <= positions[0] and positions[-1] < signature.values
        assert len(positions) == len(stored["values"]) == sum(signature[1:]), comparison
        assert sum(v is None for v in stored["values"]) == signature.nan_here_finite_there, comparison
        assert all(v is None or np.isfinite(v) for v in stored["values"]), comparison


def measure_mismatch_values(get):
    """MISMATCH_VALUES as NEURAL gives them now (get: neural_getter())."""
    comparisons = []
    for case, feature, level in EXPECTED_MISMATCHES:
        try:
            check(case, feature, level, get(case, feature))
        except ReferenceMismatch as mismatch:
            positions = differing(mismatch.new, mismatch.expected)
            values = mismatch.new.ravel()[positions]
            comparisons.append({"input": case, "feature": feature, "level": level,
                                "shape": list(mismatch.new.shape), "positions": positions.tolist(),
                                "values": [None if np.isnan(v) else float(v) for v in values]})
        else:
            raise AssertionError("%s, %s, %s matches the reference package" % (case, feature, level))
    return comparisons


def write_mismatch_values():
    """Rewrite MISMATCH_VALUES_FILE from NEURAL as it is now, one comparison
    per line."""
    lines = [json.dumps(c, allow_nan=False) for c in measure_mismatch_values(neural_getter())]
    head = json.dumps({"about": "This repository's NEURAL at its defaults, where its values differ from "
                                "the reference package's (tests/test_neural_eeg_features_defaults.py, "
                                "MISMATCH_VALUES)",
                       "tolerance": {"rtol": RTOL, "atol": ATOL}})
    MISMATCH_VALUES_FILE.write_text(head[:-1] + ', "comparisons": [\n' + ",\n".join(lines) + "\n]}\n",
                                    encoding="utf-8", newline="\n")


# ---------------------------------------------------------------------------
# This repository's NEURAL at its defaults
# ---------------------------------------------------------------------------
def neural_getter():
    """get(case, feature): generate_all_features at the defaults (params=None),
    one call per feature (feats_per_epochs holds only the last feature of a
    call), each computed once. A failure listed in KNOWN_FAILURES is raised as
    KnownExtractorFailure (each time it is asked for); any other error, an
    AssertionError included, as ExtractorError, which no expected failure
    accepts."""
    computed = {}

    def get(case, feature):
        if (case, feature) not in computed:
            x, rate = inputs.make_input(case)
            data = {"eeg_data": pd.DataFrame(x, columns=inputs.CHANNELS), "Fs": rate,
                    "ch_labels": list(inputs.CHANNELS)}
            try:
                with warnings.catch_warnings(), contextlib.redirect_stdout(io.StringIO()):
                    warnings.simplefilter("ignore")
                    computed[case, feature] = generate_all_features.generate_all_features(
                        copy.deepcopy(data), feat_set=[feature])
            except Exception as error:  # noqa: BLE001 - every error: known, or ExtractorError
                known = known_failure(case, feature, error)
                if known is None:
                    raise ExtractorError("generate_all_features failed on %s, %s: %s: %s"
                                         % (case, feature, type(error).__name__, error)) from error
                computed[case, feature] = known
        if isinstance(computed[case, feature], KnownExtractorFailure):
            raise computed[case, feature]
        return computed[case, feature]

    return get


@pytest.fixture(scope="module")
def neural():
    return neural_getter()


def column_names(feature, entry):
    """NEURAL's column for each of the reference's bands, in its order (the
    labels written out: LABELS; a band without one is an error)."""
    if entry["bands"] == {"none": None}:
        return [feature + "__05_30"]  # IBI: NEURAL names its single value after [0.5, 30]
    return [feature + "__" + LABELS[float(low), float(high)] for low, high in entry["bands"].values()]


def epoch_rows(starts, rate):
    """The rows of NEURAL's per-epoch outputs (one per ordinary epoch) that
    start at the reference's epoch start times."""
    params = NEURAL_parameters.NEURAL_parameters()
    hop = utils.gen_epoch_window(params["EPOCH_OVERLAP"], params["EPOCH_LENGTH"], "rect", rate)[0]
    rows = [int(round(start * rate / hop)) for start in starts]
    assert all(abs(row * hop / rate - start) < 1e-9 for row, start in zip(rows, starts)), \
        "NEURAL has no epoch starting at the reference's start times %s (hop %s samples)" % (starts[:3], hop)
    return rows


def close(new, expected, what):
    """The values within the tolerance, else ReferenceMismatch with its
    signature. Shapes must be equal: a different shape is a plain
    AssertionError (a layout error, never an expected failure)."""
    new, expected = np.asarray(new, dtype=float), neural_outputs.to_array(expected)
    assert new.shape == expected.shape, "%s: shape %s, reference %s" % (what, new.shape, expected.shape)
    try:
        np.testing.assert_allclose(new, expected, rtol=RTOL, atol=ATOL, equal_nan=True, err_msg=what)
    except AssertionError as error:
        raise ReferenceMismatch(what, mismatch_signature(new, expected), str(error), new, expected) from None


def same(new, expected, what):
    """Two of NEURAL's outputs that hold the same numbers (a median and a
    nanmedian of the same values can differ in their last bit between NumPy
    builds)."""
    np.testing.assert_allclose(np.asarray(new, dtype=float), np.asarray(expected, dtype=float), rtol=1e-12, atol=0,
                               equal_nan=True, err_msg=what)


def finite_median(values, axis):
    """The median of the finite values of values along axis, NaN where there
    are none: the reference package's median (_numeric.median), written out
    here for the checks of the reference missing-data rule."""
    values = np.moveaxis(np.asarray(values, dtype=float), axis, -1)
    rows = values.reshape(-1, values.shape[-1])
    medians = [np.median(row[np.isfinite(row)]) if np.isfinite(row).any() else np.nan for row in rows]
    return np.array(medians).reshape(values.shape[:-1])


def check_tables(out, feature, columns, n_channels, n_epochs, rule=MISSING_DATA_RULE):
    """Every table that generate_all_features returned for this one feature:
    exactly its columns, rows and dimensions (columns, n_channels and n_epochs
    from the caller, written out), and the summaries agreeing with the tables
    they come from, by the medians of the missing-data rule the call used
    (rule; default: the default's). A plain AssertionError: never an expected
    failure (only the values may differ from the reference package's)."""
    per_epochs, names, feat_st, median_ch, median_all = out
    # the complete set of bands: exactly the reference's, no more, no fewer
    assert names == columns, "NEURAL's columns %s, the reference's bands %s" % (names, columns)
    assert list(median_all.columns) == columns and median_all.shape == (1, len(columns)), \
        "feats_median_all: %s, columns %s" % (median_all.shape, list(median_all.columns))
    assert list(median_ch.columns) == columns and median_ch.shape == (n_epochs, len(columns)), \
        "feats_median_ch: %s, columns %s; %d epochs" % (median_ch.shape, list(median_ch.columns), n_epochs)
    assert list(feat_st) == [feature], "feat_st holds %s" % list(feat_st)
    summary = np.asarray(feat_st[feature], dtype=float)
    assert summary.shape == (len(columns),), "feat_st[%r]: shape %s" % (feature, summary.shape)
    same(summary, median_all.to_numpy(dtype=float)[0], "feat_st and feats_median_all")
    epoch_table = median_ch.to_numpy(dtype=float)
    group = feature.split("_")[0]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)  # all-NaN slices
        if group in ("connectivity", "IBI"):
            assert np.size(per_epochs) == 0, "feats_per_epochs for %s: shape %s" % (feature, np.shape(per_epochs))
            if group == "IBI":
                assert np.isnan(epoch_table).all(), "IBI per epoch: NEURAL has none"
            elif rule == "reference":  # the summary: the median of the finite per-epoch values
                same(summary, finite_median(epoch_table, 0), "feat_st and the epochs of feats_median_ch")
            else:  # the summary: the median of the per-epoch values, NaN epochs left out
                same(summary, np.nanmedian(epoch_table, axis=0), "feat_st and the epochs of feats_median_ch")
        else:
            cube = np.asarray(per_epochs, dtype=float)
            assert cube.shape == (n_channels, n_epochs, len(columns)), \
                "feats_per_epochs: %s; %d channels, %d epochs, %d bands" % (cube.shape, n_channels, n_epochs,
                                                                          len(columns))
            if rule == "reference":
                # the reference missing-data rule: every median of the finite values only, per epoch
                # over the channels, and over the channels of each channel's median over its epochs
                same(epoch_table, finite_median(cube, 0), "feats_median_ch and feats_per_epochs")
                same(summary, finite_median(finite_median(cube, 1), 0), "feat_st and feats_per_epochs")
                return
            # per epoch: the median over the channels (np.median: NaN when a channel is)
            assert np.array_equal(epoch_table, np.median(cube, axis=0), equal_nan=True), \
                "feats_median_ch is not the median over the channels of feats_per_epochs"
            # summary: the median over the channels of each channel's median over its epochs
            same(summary, np.nanmedian(np.nanmedian(cube, axis=1), axis=0), "feat_st and feats_per_epochs")


def compare(case, feature, level, get):
    """check one comparison; a mismatch of an expected failure must be its
    frozen one, else ChangedMismatch: the same signature (EXPECTED_MISMATCHES)
    and NEURAL's values the frozen ones (MISMATCH_VALUES) within the
    tolerance, NaN in the same places."""
    try:
        check(case, feature, level, get(case, feature))
    except ReferenceMismatch as mismatch:
        comparison = (case, feature, level)
        frozen = EXPECTED_MISMATCHES.get(comparison)
        if frozen is None:
            raise
        if tuple(mismatch.signature) != tuple(frozen):
            raise ChangedMismatch("%s, %s, %s: the values differ other than frozen in EXPECTED_MISMATCHES: "
                                  "now %s, frozen %s (update it and MISMATCH_VALUES if the change is intended)"
                                  % (case, feature, level, mismatch.signature, Mismatch(*frozen))) from mismatch
        try:
            np.testing.assert_allclose(mismatch.new, frozen_values(comparison, mismatch.expected), rtol=RTOL,
                                       atol=ATOL, equal_nan=True)
        except AssertionError as error:
            raise ChangedMismatch("%s, %s, %s: NEURAL's values are not the frozen ones (MISMATCH_VALUES), "
                                  "although the signature is (update both if the change is intended)\n%s"
                                  % (case, feature, level, error)) from mismatch
        raise


@pytest.mark.parametrize("case, feature, level", cases())
def test_matches_the_reference_package(case, feature, level, neural):
    compare(case, feature, level, neural)


def check(case, feature, level, out, rule=MISSING_DATA_RULE):
    """One comparison of NEURAL's outputs (out, a generate_all_features call
    for this feature alone, with the missing-data rule rule) with the
    reference values."""
    entry = REFERENCE["results"][case][feature]
    per_epochs, names, feat_st, median_ch, median_all = out
    columns = column_names(feature, entry)
    check_tables(out, feature, columns, len(inputs.CHANNELS), ORDINARY_EPOCHS[case], rule)
    bands = list(entry["bands"])
    band_index = [names.index(c) for c in columns]  # one feature per call: its bands in NEURAL's order

    if level == "summary":
        close(median_all[columns].to_numpy(dtype=float)[0], [entry["summary"][b] for b in bands], "summary")
        return

    rate = inputs.CASES[case][0]
    if level == "per_channel":
        values = np.asarray(per_epochs, dtype=float)
        assert values.ndim == 3 and values.shape[0] == len(inputs.CHANNELS), "per-channel values %s" % (values.shape,)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)  # all-NaN channels
            per_channel = np.nanmedian(values, axis=1)  # NEURAL's median over epochs, per channel
        close(per_channel[:, band_index].T, [entry["per_channel"][b] for b in bands], "per channel")
        return

    epochs = entry["epochs"]
    rows = epoch_rows(epochs["start_seconds"], rate)
    if feature.startswith("connectivity"):
        values = median_ch[columns].to_numpy(dtype=float)  # [epoch][band]
        others = np.delete(values, rows, axis=0)
        close(values[rows].T, [epochs["values"][b] for b in bands], "per epoch")
        n_rows = values.shape[0]
    else:
        values = np.asarray(per_epochs, dtype=float)  # [channel][epoch][band]
        others = np.delete(values, rows, axis=1)
        close(np.moveaxis(values[:, rows][:, :, band_index], 2, 0), [epochs["values"][b] for b in bands], "per epoch")
        n_rows = values.shape[1]
    if epochs["duration_seconds"] == NEURAL_parameters.NEURAL_parameters()["EPOCH_LENGTH"]:
        assert n_rows == len(rows), "NEURAL has %d epochs, the reference %d" % (n_rows, len(rows))
    else:  # rEEG's own windows, in the rows of the ordinary epochs that start with them
        assert np.isnan(others).all(), "rows between the reference's windows must be NaN"


# ---------------------------------------------------------------------------
# The reference package's feature filter, written out independently
# ---------------------------------------------------------------------------
def reference_style_bandpass(x, rate, low, high):
    """The reference package's feature filter, written out (its
    _numeric.bandpass): NaN set to 0, a Tukey taper (alpha 0.05) over the
    whole recording, a zero-phase Butterworth band-pass of design order 21 in
    second-order sections, NaN restored."""
    missing = np.isnan(x)
    if missing.all():
        return np.full_like(x, np.nan)
    y = np.where(missing, 0, x) * signal.windows.tukey(len(x), alpha=0.05)
    y = signal.sosfiltfilt(signal.butter(21, (low, high), btype="bandpass", fs=rate, output="sos"), y)
    y[missing] = np.nan
    return y


def assert_same_bits(new, expected):
    """Equal bit for bit: the same dtype, shape and bytes (so also the sign of
    zeros and the payload of NaN, which assert_array_equal does not tell apart)."""
    new, expected = np.asarray(new), np.asarray(expected)
    assert new.dtype == expected.dtype and new.shape == expected.shape
    assert np.ascontiguousarray(new).tobytes() == np.ascontiguousarray(expected).tobytes(),         "%d of %d values differ in their bits" % (int((new.view(np.uint64) != expected.view(np.uint64)).sum()), new.size)


@pytest.mark.parametrize("case", list(inputs.CASES))
def test_the_filter_is_the_written_out_one(case):
    """utils.bandpass_recording, which NEURAL's amplitude, FD, rEEG and
    connectivity_corr use at the defaults (step 4), equals the written-out
    definition bit for bit, on every channel of each input and the six bands of
    the defaults. (Before step 4, this test emulated the filter for rEEG.)"""
    x, rate = inputs.make_input(case)
    for channel in range(x.shape[1]):
        for band in [(0.5, 4), (4, 7), (7, 13), (13, 30), (0.5, 30), (1, 20)]:
            assert_same_bits(utils.bandpass_recording(x[:, channel], rate, *band),
                             reference_style_bandpass(x[:, channel], rate, *band))


if __name__ == "__main__":
    import sys

    if sys.argv[1:] != ["--write-mismatch-values"]:
        sys.exit("usage: python tests/test_neural_eeg_features_defaults.py --write-mismatch-values")
    write_mismatch_values()
