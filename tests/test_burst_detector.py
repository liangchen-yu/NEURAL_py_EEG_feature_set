"""The burst detector and IBI summaries bundled from neural_eeg_features 0.6.1
(src/NEURAL_py_EEG/_burst_detector/, step 6a). generate_all_features does not
use them yet (step 6b); these tests call them directly.

- The bundled files are the reference package's: the six modules (SHA-256 of
  each: the 0.6.1 file with the changes its header lists); both resources
  (SHA-256, the same as pinned in tests/make_reference_neural_eeg_features.py);
  the stored filters (every filter of each stored rate, the 256 Hz energy
  filters of the 64 Hz detector included; read-only float64; the unit-step
  state equation); the elliptic coefficients of the NPZ; the licence notice in
  every module and the packaging metadata.
- The detector uses the stored filters (no filter designed or initialized at
  64 Hz), with MATLAB's odd padding and each pass's state scaled by its first
  sample.
- Frozen values of the reference package, made once with neural_eeg_features
  0.6.1 and Numba 0.65.1 in its own environment (NumPy 2.4.6, SciPy 1.18.1;
  docs/CHANGES_vs_neural_eeg_features_0.6.1.md, section 16): the annotations of
  two synthetic recordings run by run, their summaries and sampled scores
  (within the tolerance of tests/neural_outputs.py); the summaries of
  hand-made annotations (run lengths, NaN left out, the quarter-second bound,
  Hazen percentiles); and the per-channel IBI values of the two 64 Hz inputs
  of tests/data/reference_neural_eeg_features_0.6.1.json.
- The rules after the classifier, on scores chosen through the feature traces:
  the trimmed edges, the sign, the duration minimums at one sample below and
  at them, short IBIs flipped before short bursts, NaN splitting runs.
- The 64 Hz requirement and the other input checks raise the reference
  package's errors, word for word.
- With the reference package present (in the folder given by the environment
  variable NEURAL_EEG_FEATURES_REFERENCE, else in neural_eeg_features-0.6.1
  next to this repository's top folder), the bundled and the reference
  detector agree bit for bit on synthetic 64 Hz recordings (bursts, a gap,
  gaps and noise, flat, all NaN, shorter than 2 s, integers), with the same
  summaries and errors; else that test is skipped. Its modules are imported
  from that folder without writing bytecode there, with Numba replaced by a
  stand-in that leaves the curve-length loop as plain Python (the reference's
  results with Numba are the frozen values above).
- Numba is optional: the bundled loop gives the same results without it.

Synthetic data only.
"""
import hashlib
import importlib
import importlib.util
import json
import os
import sys
import tomllib
import types
from importlib.resources import files
from pathlib import Path

import numpy as np
import pytest
from numpy.testing import assert_allclose
from scipy import linalg, signal

import make_reference_neural_eeg_features as generator
import neural_eeg_features_inputs as inputs
import neural_outputs
from NEURAL_py_EEG import NEURAL_parameters
from NEURAL_py_EEG import _burst_detector as detector
from NEURAL_py_EEG._burst_detector import _detector, _detector_filters, _higuchi, _numeric, ibi

REPOSITORY = Path(__file__).resolve().parents[1]
PACKAGE = REPOSITORY / "src" / "NEURAL_py_EEG" / "_burst_detector"
FIXTURE = Path(__file__).parent / "data" / generator.OUTPUT_NAME
RATE = 64
NAN = np.nan

RESOURCES_SHA256 = {
    "detector_filters.json": "0c9a4537d8a925fac699af1c7abd1a4926117433acb1b4a30e5ad27be34c9ab2",
    "ellip_filters.npz": "72a697355c0db789e0229bfd57a3daa7434f7552401ec3c1cc0ab51c82acdc3c",
}
# Each bundled module and the reference package's file it is copied from.
SOURCES = {"ibi.py": "ibi.py", "_detector.py": "_detector.py", "_detector_filters.py": "_detector_filters.py",
           "_detector_parameters.py": "_detector_parameters.py", "_numeric.py": "_numeric.py",
           "_higuchi.py": "fractal.py"}
# SHA-256 of each bundled module's text ("\n" line endings): the 0.6.1 file
# with the changes its header lists, and the header. Any other change, of a
# parameter included, fails here, also where the reference package is absent.
BUNDLED_SHA256 = {
    "ibi.py": "616fa9114ed222344dca9e926049e35a3f090e61d2c75a698c605c4f3ab91328",
    "_detector.py": "4937e75a8de35eb515acd80d30771b59a2e1d44003be7ca613a48bb0269a1e46",
    "_detector_filters.py": "2978bff6f8dd1295571a807b1af42118b6bd6c931049ff06a76a9adad5f7aa7a",
    "_detector_parameters.py": "e7e17379411e9482d9c780a5c8e8c962670b94a605338a9dcf65823d6597ece5",
    "_numeric.py": "6fc5b40cc1755c8d4ed49a8481c81687765cc882ef303bdfd304d55cc1291470",
    "_higuchi.py": "997936704cca5c3e0ea6142356b77aa575d5b4db8e542f78fb1892ed6101a012",
}
# The 64 Hz detector's filters: low- and high-pass of its four bands, and the
# Palmu filters at 64 Hz (FD) and at 256 Hz (the energy operator resamples).
FILTERS_64_HZ = ["butter:64:lowpass:3:5", "butter:64:highpass:0.5:5", "butter:64:lowpass:8:5",
                 "butter:64:highpass:3:5", "butter:64:lowpass:15:5", "butter:64:highpass:8:5",
                 "butter:64:lowpass:30:5", "butter:64:highpass:15:5", "butter:64:highpass:0.5:1",
                 "ellip:64:lowpass:30:6", "butter:256:highpass:0.5:1", "ellip:256:lowpass:10:6"]
METADATA_64_HZ = {"initialization": "stored", "sampling_rate": 64, "stored_sampling_rates": [64, 100, 128, 256],
                  "stored_filters_sha256": RESOURCES_SHA256["detector_filters.json"],
                  "boundary_scaling": "unit-step state multiplied by the first sample of each padded pass"}
REQUESTS = (None, {"IBI_length_max"}, {"IBI_length_median", "IBI_burst_number"}, {"IBI_burst_prc"}, set(),
            set(ibi.IBI_FEATURES))


# ---------------------------------------------------------------------------
# Synthetic recordings (64 Hz, microvolts)
# ---------------------------------------------------------------------------
def bursts():
    """24 s: 3 s bursts and 3 s of low amplitude, alternating (the step-6 plan's waveform)."""
    t = np.arange(RATE * 24) / RATE
    carrier = np.sin(2 * np.pi * 2 * t) + 0.25 * np.sin(2 * np.pi * 11 * t)
    return np.where(t % 6 < 3, 25.0, 0.02) * carrier


def recordings():
    gap = bursts()
    gap[640:656] = NAN
    rng = np.random.default_rng(2026)
    n = RATE * 120
    state = np.zeros(n)
    position, on = 0, True
    for seconds in rng.uniform(0.6, 9.0, size=60):  # bursts and intervals of 0.6 to 9 s
        size = int(seconds * RATE)
        state[position:position + size] = on
        position += size
        on = not on
        if position >= n:
            break
    noise = (1.0 + 30.0 * state) * signal.lfilter([1.0], [1.0, -0.9], rng.standard_normal(n))
    for first, last in ((0, 20), (30 * RATE, 31 * RATE), (70 * RATE, 75 * RATE), (90 * RATE, 90 * RATE + 1),
                        (n - 10, n)):
        noise[first:last] = NAN
    return {"bursts": bursts(), "bursts with a gap": gap, "noise bursts with gaps": noise,
            "flat zero": np.zeros(RATE * 20), "flat constant": np.full(RATE * 20, 7.0),
            "all NaN": np.full(RATE * 20, NAN), "127 samples": bursts()[:127], "exactly 2 s": bursts()[:128],
            "one sample": bursts()[:1], "integers": np.round(10 * bursts()).astype(np.int16)}


# Hand-made annotations and the reference package's summaries of them at 64 Hz:
# (IBI_length_max, IBI_length_median, IBI_burst_prc, IBI_burst_number).
HAZEN = sum(([1] + [0] * size for size in range(17, 37)), []) + [1]
MASKS = {
    "full run length": ([1] + [0] * 17 + [1], (17 / 64, 17 / 64, 100 * 2 / 19, 2)),
    "NaN inside an IBI, left out": ([1] + [0] * 8 + [NAN] + [0] * 8 + [1], (0.25, 0.25, 100 * 2 / 18, 2)),
    "NaN inside a burst, left out": ([1, NAN, 1, 0], (0, 0, 100 * 2 / 3, 1)),
    "a quarter second qualifies": ([1] + [0] * 16 + [1], (0.25, 0.25, 100 * 2 / 18, 2)),
    "one sample short of it": ([1] + [0] * 15 + [1], (0, 0, 100 * 2 / 17, 2)),
    "Hazen percentiles of 17 to 36 samples": (HAZEN, (35.5 / 64, 26.5 / 64, 100 * 21 / 551, 21)),
    "all burst": ([1] * 64, (0, 0, 100, 1)),
    "all IBI": ([0] * 64, (1, 1, 0, 0)),
    "all NaN": ([NAN, NAN], (NAN, NAN, NAN, NAN)),
}

# The reference package's detector (0.6.1 with Numba) on two recordings: the
# annotations run by run ((value, samples), NaN undefined), the summary, and
# scores at some samples.
FROZEN = {
    "bursts with a gap": {
        "runs": [(NAN, 64), (1, 128), (0, 201), (1, 247), (NAN, 16), (0, 121), (1, 183), (0, 201), (1, 183),
                 (0, 128), (NAN, 64)],
        "summary": (3.140625, 2.5703125, 53.23275862068966, 4.0),
        "scores": {64: 4.463986090406173, 160: 1.8416179082828095, 256: -18.972505618757555,
                   352: -7.290209193391589, 448: 3.681262502911446, 544: 2.015270410981726, 640: NAN,
                   736: -7.216764733979967, 832: 3.6824719464826448, 928: 1.8561051891512304,
                   1024: -19.73499419546699, 1120: -7.174175005211928, 1216: 3.6825071175063986,
                   1312: 1.858207037518951, 1408: -18.085187223600553},
    },
    "noise bursts with gaps": {
        "runs": [(NAN, 64), (1, 141), (0, 275), (1, 368), (0, 176), (1, 305), (0, 351), (1, 240), (NAN, 64),
                 (1, 304), (0, 80), (1, 480), (0, 96), (1, 640), (0, 448), (1, 448), (NAN, 320), (1, 448),
                 (0, 400), (1, 112), (NAN, 1), (1, 255), (0, 112), (1, 288), (0, 80), (1, 400), (0, 192),
                 (1, 528), (NAN, 64)],
        "summary": (7.0, 2.875, 69.16422491977117, 11.0),
        "scores": {},
    },
}

RATE_ERROR = "IBI burst detection requires EEG sampled at exactly 64 Hz (got %s Hz)"
NUMBER_ERROR = "sampling_rate must be a positive finite number"
# Calls that fail, each with the reference package's error; `package` is the
# bundled package or the reference package's ibi module.
ERRORS = [(lambda package, rate=rate, x=x: package.detect_bursts(x, rate), RATE_ERROR % shown)
          for rate, shown in ((32, "32"), (np.nextafter(64.0, 0), "63.99999999999999"),
                              (np.nextafter(64.0, np.inf), "64.00000000000001"), (64.5, "64.5"), (80, "80"),
                              (100, "100"), (128, "128"), (256, "256"), (2048, "2048"))
          for x in (bursts(), np.ones(32))]  # also for an input too short to classify
ERRORS += [(lambda package, rate=rate: package.detect_bursts(bursts(), rate), NUMBER_ERROR)
           for rate in (0, -64, np.inf, NAN, True, "64", None)]
ERRORS += [(lambda package, x=x: package.detect_bursts(x, RATE), message) for x, message in (
    (np.ones((2, 200)), "Expected a nonempty one-dimensional signal"),
    ([], "Expected a nonempty one-dimensional signal"),
    (np.ones(200) * 1j, "EEG and annotations must contain real numeric values"),
    (["a"] * 200, "EEG and annotations must contain real numeric values"),
    ([True] * 200, "EEG and annotations must contain real numeric values"),
    (np.r_[np.ones(200), np.inf], "Infinity is not a valid sample; use NaN for missing samples"))]
ERRORS += [(lambda package, mask=mask, rate=rate, requested=requested:
            package.compute_ibi_features(mask, rate, requested=requested), message)
           for mask, rate, requested, message in (
               ([0, 2], RATE, None, "Burst annotations must be 0, 1 or NaN"),
               ([0, np.inf], RATE, None, "Infinity is not a valid sample; use NaN for missing samples"),
               ([], RATE, None, "Expected a nonempty one-dimensional signal"),
               ([[0, 1]], RATE, None, "Expected a nonempty one-dimensional signal"),
               (["0"], RATE, None, "EEG and annotations must contain real numeric values"),
               ([0, 1], RATE, {"IBI_nope"}, "Unknown IBI features: ['IBI_nope']"),
               ([0, 1], 0, None, NUMBER_ERROR), ([0, 1], True, None, NUMBER_ERROR))]


def run_lengths(annotations):
    runs = []
    for value in annotations:
        if runs and (runs[-1][0] == value or (np.isnan(value) and np.isnan(runs[-1][0]))):
            runs[-1][1] += 1
        else:
            runs.append([value, 1])
    return [(value, size) for value, size in runs]


def same_runs(actual, expected):
    return len(actual) == len(expected) and all(
        size == expected_size and (value == expected_value or (np.isnan(value) and np.isnan(expected_value)))
        for (value, size), (expected_value, expected_size) in zip(actual, expected))


def summary_tuple(summary):
    assert list(summary) == list(ibi.IBI_FEATURES)
    return tuple(summary.values())


def assert_same_summary(actual, expected, label):
    """Same names in the same order; floats bit for bit, NaN in the same places."""
    assert list(actual) == list(expected), label
    for name in expected:
        assert type(actual[name]) is type(expected[name]), (label, name)
        assert np.array([actual[name]]).tobytes() == np.array([expected[name]]).tobytes(), (label, name)


def error_of(call):
    try:
        call()
    except Exception as error:  # the type and message are compared
        return type(error), str(error)
    return None


# ---------------------------------------------------------------------------
# The bundled files
# ---------------------------------------------------------------------------
def test_bundled_files_are_the_reference_package_files():
    assert sorted(BUNDLED_SHA256) == sorted(SOURCES)
    for name, expected in BUNDLED_SHA256.items():
        text = (PACKAGE / name).read_text(encoding="utf-8")
        assert hashlib.sha256(text.encode("utf-8")).hexdigest() == expected, name
    resources = files(detector).joinpath("_resources")
    for name, expected in RESOURCES_SHA256.items():
        assert generator.PINNED_SHA256["_resources/" + name] == expected
        assert hashlib.sha256(resources.joinpath(name).read_bytes()).hexdigest() == expected, name

    stored, digest = _detector_filters._stored_filters()
    assert digest == RESOURCES_SHA256["detector_filters.json"]
    assert stored["sampling_rates"] == [64, 100, 128, 256]
    assert _detector_filters.filter_metadata(RATE) == METADATA_64_HZ
    assert [_detector_filters.filter_key(*spec) for spec in _detector_filters.filter_specs(RATE)] == FILTERS_64_HZ
    for rate in stored["sampling_rates"]:
        for spec in _detector_filters.filter_specs(rate):
            key = _detector_filters.filter_key(*spec)
            assert key in stored["filters"], key
            b, a, zi = _detector_filters.filter_parameters(*spec)
            assert all(value.dtype == np.float64 and not value.flags.writeable for value in (b, a, zi)), key
            for name, value in zip("b a zi".split(), (b, a, zi)):
                assert value.tolist() == stored["filters"][key][name], (key, name)
            # The state of a constant unit input, from the state-space equation.
            transition = linalg.companion(a).T
            assert_allclose((np.eye(len(zi)) - transition) @ zi, b[1:] - a[1:] * b[0], rtol=1e-13, atol=1e-14)

    # The original elliptic coefficients: 7 sampling rates x 2 cut-offs; the
    # fallback for a rate without stored filters reads them.
    with resources.joinpath("ellip_filters.npz").open("rb") as stream, \
            np.load(stream, allow_pickle=False) as archive:
        elliptic = {key: archive[key] for key in archive.files}
    assert sorted(elliptic) == sorted("%s_Fs%dHz_fc%dHz" % (part, rate, cutoff) for part in "ab"
                                      for rate in (64, 100, 128, 200, 256, 500, 512) for cutoff in (10, 30))
    assert all(value.dtype == np.float64 and value.shape == (7,) for value in elliptic.values())
    b, a, zi = _detector_filters.filter_parameters(200, 30, "lowpass", 6, "ellip")
    assert b.tobytes() == elliptic["b_Fs200Hz_fc30Hz"].tobytes()
    assert a.tobytes() == elliptic["a_Fs200Hz_fc30Hz"].tobytes()
    assert_allclose(zi, signal.lfilter_zi(b, a), rtol=0, atol=0)
    assert _detector_filters.filter_metadata(200)["initialization"] == "runtime"

    # The notice: in every bundled module, in licenses/ and NOTICE; both in the
    # distribution's licence files; the resources as package data.
    notice = (REPOSITORY / "licenses" / "burst-detector.txt").read_text(encoding="utf-8")
    assert notice.startswith("BSD 3-Clause License\n\nCopyright (c) 2019, John M. O'Toole, University College Cork\n")
    commented = "".join(("# " + line).rstrip() + "\n" for line in notice.splitlines())
    for name in list(SOURCES) + ["__init__.py"]:
        text = (PACKAGE / name).read_text(encoding="utf-8")
        assert "SPDX-License-Identifier: BSD-3-Clause" in text, name
        assert name == "__init__.py" or commented in text, name
    assert "Copyright (c) 2019, John M. O'Toole, University College Cork" in (REPOSITORY / "NOTICE").read_text(
        encoding="utf-8")
    project = tomllib.loads((REPOSITORY / "pyproject.toml").read_text(encoding="utf-8"))
    assert project["project"]["license-files"] == ["LICENSE.md", "NOTICE", "licenses/burst-detector.txt"]
    assert project["tool"]["setuptools"]["package-data"] == {
        "NEURAL_py_EEG._burst_detector": ["_resources/" + name for name in RESOURCES_SHA256]}
    assert ibi.IBI_FEATURES == tuple(NEURAL_parameters.NEURAL_parameters()["FEATURE_SET_ALL"][-4:])


def test_detector_uses_the_stored_filters_with_matlab_padding(monkeypatch):
    # Odd padding of 3 * (order) samples; each pass's unit-step state scaled by
    # its first sample: unequal nonzero ends exercise both scalings.
    time = np.arange(512) / RATE
    x = 7 + time + np.sin(2 * np.pi * 2 * time)
    for kind in ("lowpass", "highpass"):
        b, a = signal.butter(5, 3, btype=kind, fs=RATE)
        zi = signal.lfilter_zi(b, a)
        expected = signal.filtfilt(b, a, x, padtype="odd", padlen=15)
        assert_allclose(_numeric.filtfilt_matlab(b, a, x, zi=zi), expected, rtol=1e-13, atol=1e-13)
        assert np.isnan(_numeric.filtfilt_matlab(b, a, x[:15], zi=zi)).all()

    def recalculated(*args, **kwargs):
        raise AssertionError("A stored detector filter was recalculated")

    _detector_filters.filter_parameters.cache_clear()
    for name in ("butter", "ellip", "lfilter_zi", "filtfilt"):
        monkeypatch.setattr(signal, name, recalculated)
    recording = recordings()["noise bursts with gaps"]
    first = detector.detect_bursts(recording, RATE)
    second = detector.detect_bursts(recording, RATE)
    assert first.filter_metadata == METADATA_64_HZ
    assert first.scores.tobytes() == second.scores.tobytes()
    assert first.annotations.tobytes() == second.annotations.tobytes()
    assert np.isfinite(first.annotations).sum() > len(recording) // 2


# ---------------------------------------------------------------------------
# Frozen values of the reference package, and its errors (always run)
# ---------------------------------------------------------------------------
def test_bundled_detector_gives_the_frozen_reference_values():
    available = recordings()
    for name, frozen in FROZEN.items():
        x = available[name]
        before = x.copy()
        result = detector.detect_bursts(x, RATE)
        assert np.array_equal(x, before, equal_nan=True), name  # the input is not changed
        assert result.annotations.shape == result.scores.shape == x.shape, name
        assert result.filter_metadata == METADATA_64_HZ, name
        assert same_runs(run_lengths(result.annotations), frozen["runs"]), (name, run_lengths(result.annotations))
        assert np.array_equal(np.isnan(result.scores), np.isnan(result.annotations)), name
        summary = summary_tuple(detector.compute_ibi_features(result.annotations, RATE))
        assert_allclose(summary, frozen["summary"], rtol=1e-15, atol=0, err_msg=name)
        indices = list(frozen["scores"])
        assert_allclose(result.scores[indices], list(frozen["scores"].values()), rtol=neural_outputs.RTOL,
                        atol=neural_outputs.ATOL, equal_nan=True, err_msg=name)

    for name in ("flat zero", "flat constant", "all NaN", "127 samples", "exactly 2 s", "one sample"):
        result = detector.detect_bursts(available[name], RATE)
        assert np.isnan(result.annotations).all() and np.isnan(result.scores).all(), name
        assert np.isnan(summary_tuple(detector.compute_ibi_features(result.annotations, RATE))).all(), name

    for name, (mask, expected) in MASKS.items():
        summary = summary_tuple(detector.compute_ibi_features(mask, RATE))
        assert_allclose(summary, expected, rtol=1e-14, atol=0, err_msg=name)
        for requested in REQUESTS:
            partial = detector.compute_ibi_features(mask, RATE, requested=requested)
            chosen = ibi.IBI_FEATURES if requested is None else requested
            assert list(partial) == [feature for feature in ibi.IBI_FEATURES if feature in chosen], name
            assert_allclose([partial[feature] for feature in partial],
                            [expected[ibi.IBI_FEATURES.index(feature)] for feature in partial], rtol=1e-14, atol=0)

    # The per-channel IBI values of the 64 Hz inputs of the reference package's fixture.
    reference = json.loads(FIXTURE.read_text(encoding="utf-8"))
    for case in ("64 Hz", "64 Hz with missing samples"):
        x, rate = inputs.make_input(case)
        assert inputs.sha256(x) == reference["inputs"][case]["sha256"]
        per_channel = [detector.compute_ibi_features(detector.detect_bursts(x[:, channel], rate).annotations, rate)
                       for channel in range(x.shape[1])]
        for feature in ibi.IBI_FEATURES:
            assert [values[feature] for values in per_channel] == \
                reference["results"][case][feature]["per_channel"]["none"], (case, feature)


def test_detector_post_processing_on_chosen_scores(monkeypatch):
    """The reference package's rules after the classifier, on scores chosen
    through the feature traces: the first and last second trimmed, a burst
    where the score is positive, then IBIs shorter than 71 samples (1100 ms)
    made bursts, then bursts shorter than 58 samples (900 ms) made IBIs, NaN
    splitting runs."""
    # The duration minimums: one sample fewer than the minimum is flipped.
    assert (_detector.PARAMETERS.min_ibi_duration_ms, _detector.PARAMETERS.min_burst_duration_ms) == (1100, 900)
    for state, minimum_ms, first_kept in ((0, 1100, 71), (1, 900, 58)):
        short, kept = np.full(first_kept - 1, state), np.full(first_kept, state)
        mask = np.r_[1 - state, short, 1 - state, NAN, kept].astype(float)
        starts, stops = _numeric.runs(mask, state)
        assert (stops - starts).tolist() == [first_kept - 1, first_kept]
        ibi._enforce_duration(mask, state, minimum_ms, RATE)
        assert same_runs(run_lengths(mask), [(1 - state, first_kept + 1), (NAN, 1), (state, first_kept)])

    parameters = _detector.PARAMETERS
    shift, scale = np.array(parameters.zscore_shift), np.array(parameters.zscore_scale)
    # Scores of +5 and -5: a 30-sample IBI, then a 30-sample burst; a gap of
    # missing samples (NaN in every trace) inside the following IBI.
    targets = np.r_[np.full(200, 5.0), np.full(30, -5.0), np.full(30, 5.0), np.full(200, -5.0), np.full(308, 5.0)]
    for gap, expected in (
            (None, [(NAN, 64), (1, 196), (0, 200), (1, 244), (NAN, 64)]),
            # The gap splits the IBI: the 50 samples after it are too short.
            ((400, 410), [(NAN, 64), (1, 196), (0, 140), (NAN, 10), (1, 294), (NAN, 64)])):
        traces = np.tile(shift[:, None], len(targets))
        traces[0] = shift[0] + scale[0] * (targets - parameters.lin_svm_bias) / parameters.lin_svm_coeff[0]
        if gap:
            traces[:, gap[0]:gap[1]] = NAN
        monkeypatch.setattr(ibi, "detector_features", lambda x, rate, traces=traces: traces.copy())
        result = detector.detect_bursts(np.zeros(len(targets)), RATE)
        assert_allclose(result.scores[64:-64], np.where(np.isnan(traces[0]), NAN, targets)[64:-64], rtol=1e-12,
                        equal_nan=True)
        assert same_runs(run_lengths(result.annotations), expected), (gap, run_lengths(result.annotations))


def test_the_64_hz_requirement_and_input_checks_raise_the_reference_errors():
    for call, message in ERRORS:
        assert error_of(lambda: call(detector)) == (ValueError, message)
    for rate in (np.nextafter(64.0, 0), 80, 256):
        with pytest.raises(ValueError, match="^IBI burst detection requires EEG sampled at exactly 64 Hz"):
            detector.validate_detector_rate(rate)
    x = bursts()
    expected = detector.detect_bursts(x, 64)
    for rate in (64.0, np.float32(64), np.float64(64), np.int64(64), np.uint8(64)):
        assert detector.validate_detector_rate(rate) == 64.0
        result = detector.detect_bursts(x, rate)
        assert result.annotations.tobytes() == expected.annotations.tobytes(), repr(rate)
        assert result.scores.tobytes() == expected.scores.tobytes(), repr(rate)


# ---------------------------------------------------------------------------
# Bit for bit with the reference package (skipped without it)
# ---------------------------------------------------------------------------
@pytest.fixture(scope="module")
def reference():
    folder = os.environ.get("NEURAL_EEG_FEATURES_REFERENCE")
    path = Path(folder) if folder else REPOSITORY.parent / "neural_eeg_features-0.6.1"
    package_dir = path / "neural_eeg_features"
    if not (package_dir / "ibi.py").is_file():
        pytest.skip("neural_eeg_features 0.6.1 not found at %s (set NEURAL_EEG_FEATURES_REFERENCE)" % path)
    hashes = generator.module_hashes(package_dir)
    assert [name for name, value in generator.PINNED_SHA256.items() if hashes[name] != value] == [], \
        "not the pinned neural_eeg_features 0.6.1"
    loaded = [name for name in sys.modules if name.split(".")[0] == "neural_eeg_features"]
    assert loaded == [], "neural_eeg_features is imported already"

    # The package's own __init__ is not run (it imports the whole package);
    # its modules are imported from its folder, without writing bytecode there.
    spec = importlib.util.spec_from_file_location("neural_eeg_features", package_dir / "__init__.py",
                                                  submodule_search_locations=[str(package_dir)])
    stand_in = types.ModuleType("numba")
    stand_in.njit = lambda *args, **kwargs: (lambda function: function)
    numba, write_bytecode = sys.modules.get("numba"), sys.dont_write_bytecode
    sys.modules["numba"], sys.dont_write_bytecode = stand_in, True
    sys.modules["neural_eeg_features"] = importlib.util.module_from_spec(spec)
    def forget():
        for name in [name for name in sys.modules if name.split(".")[0] == "neural_eeg_features"]:
            del sys.modules[name]

    try:
        modules = types.SimpleNamespace(ibi=importlib.import_module("neural_eeg_features.ibi"),
                                        filters=importlib.import_module("neural_eeg_features._detector_filters"),
                                        folder=path)
    except BaseException:
        forget()
        raise
    finally:
        sys.dont_write_bytecode = write_bytecode
        if numba is None:
            del sys.modules["numba"]
        else:
            sys.modules["numba"] = numba
    yield modules
    forget()


def test_bundled_detector_matches_the_reference_package(reference):
    masks = [mask for mask, _ in MASKS.values()]
    for name, x in recordings().items():
        ours, theirs = detector.detect_bursts(x, RATE), reference.ibi.detect_bursts(x, RATE)
        assert ours.annotations.tobytes() == theirs.annotations.tobytes(), name
        assert ours.scores.tobytes() == theirs.scores.tobytes(), name
        assert ours.filter_metadata == theirs.filter_metadata, name
        masks.append(ours.annotations)
    for index, mask in enumerate(masks):
        for rate in (RATE, 128):
            for requested in REQUESTS:
                assert_same_summary(detector.compute_ibi_features(mask, rate, requested=requested),
                                    reference.ibi.compute_ibi_features(mask, rate, requested=requested),
                                    (index, rate, requested))
    for call, message in ERRORS:
        assert error_of(lambda: call(detector)) == error_of(lambda: call(reference.ibi)) == (ValueError, message)

    specs = _detector_filters.filter_specs(RATE)
    assert specs == reference.filters.filter_specs(RATE)
    for spec in specs:
        ours, theirs = _detector_filters.filter_parameters(*spec), reference.filters.filter_parameters(*spec)
        assert all(a.tobytes() == b.tobytes() for a, b in zip(ours, theirs)), spec
    assert _detector_filters.filter_metadata(RATE) == reference.filters.filter_metadata(RATE)
    notice = (REPOSITORY / "licenses" / "burst-detector.txt").read_text(encoding="utf-8")
    assert notice == (reference.folder / "licenses" / "burst-detector.txt").read_text(encoding="utf-8")


def test_numba_is_optional(monkeypatch):
    """Without Numba the curve-length loop runs as plain Python, with the same results."""
    try:  # installed is not enough: Numba 0.65 with NumPy 2.5 raises ImportError on import
        import numba  # noqa: F401
    except ImportError:
        with_numba = False
    else:
        with_numba = True
    assert hasattr(_higuchi._curve_lengths, "py_func") == with_numba  # compiled exactly when it imports
    monkeypatch.setitem(sys.modules, "numba", None)  # import numba -> ImportError
    spec = importlib.util.spec_from_file_location("NEURAL_py_EEG._burst_detector._higuchi_without_numba",
                                                  PACKAGE / "_higuchi.py")
    plain = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(plain)
    assert not hasattr(plain._curve_lengths, "py_func")
    rng = np.random.default_rng(6)
    for x in (rng.standard_normal(64), np.cumsum(rng.standard_normal(128)), bursts()[:64], np.zeros(64),
              np.r_[rng.standard_normal(30), NAN, rng.standard_normal(33)]):
        for k_max in (2, 6, 10):
            scales = np.arange(1, k_max + 1)
            assert plain._curve_lengths(x, scales).tobytes() == _higuchi._curve_lengths(x, scales).tobytes()
            assert np.array([plain.higuchi_fd(x, k_max)]).tobytes() == \
                np.array([_higuchi.higuchi_fd(x, k_max)]).tobytes()
