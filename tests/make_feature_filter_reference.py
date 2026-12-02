"""Make tests/feature_filter_reference_0.6.1.json with the reference package
neural_eeg_features 0.6.1: its feature filter and the features that use it,
for tests/test_feature_filter.py (params['FILTER_RULE'] = 'reference').

Recorded, each from the reference package's own functions:
  sos        its _numeric._bandpass_sos for the six default bands at 64, 63.93
             and 256 Hz (the design), so that a design difference shows as such;
  bandpass   its _numeric.bandpass on synthetic arrays: channels of the
             fixture inputs (every STEP-th sample), and short arrays with NaN
             at the start, in the middle and at the end, at 64, 63.93 and
             256 Hz (every SHORT_STEP-th sample);
  features   its extract_features at its defaults for the 11 features that
             filter (amplitude, FD, connectivity_corr, rEEG) on synthetic
             recordings at 63.93, 127.99 and 100 Hz (the fixtures of
             tests/make_reference_neural_eeg_features.py have only 64 and
             256 Hz): the summary and per-channel values, and the per-epoch
             values of five epochs (the first two, the middle one, the last
             two) and of every rEEG window.

Run once, in the reference package's own environment, from this repository's
top folder, as tests/make_reference_neural_eeg_features.py (whose checks it
uses: NUMBA_CACHE_DIR outside both repositories, the pinned 0.6.1 files):

    set NUMBA_CACHE_DIR=<a folder outside both repositories>
    <reference package environment>\\Scripts\\python -B tests\\make_feature_filter_reference.py

Add --output <folder> to write elsewhere. Synthetic inputs only (INPUTS,
built with numpy from synthetic_edf.py as neural_eeg_features_inputs.py does).
"""
import hashlib
import json
import platform
import sys
from importlib import metadata
from pathlib import Path

import numpy as np

import make_reference_neural_eeg_features as generator
import neural_eeg_features_inputs as inputs
import neural_outputs
import synthetic_edf

OUTPUT_NAME = "feature_filter_reference_0.6.1.json"
GENERATOR = "tests/make_feature_filter_reference.py"

# The six distinct bands the features filter with at the defaults: the four
# common bands (amplitude, connectivity_corr), FD's 0.5-30 Hz, rEEG's 1-20 Hz.
BANDS = [(0.5, 4), (4, 7), (7, 13), (13, 30), (0.5, 30), (1, 20)]
SOS_RATES = (64, 63.93, 256)
STEP = 97  # every STEP-th filtered sample is recorded

# The 11 features that filter, in the reference package's order.
FEATURES = ("FD", "amplitude_skew", "amplitude_kurtosis", "amplitude_env_mean", "amplitude_env_SD",
            "connectivity_corr", "rEEG_median", "rEEG_lower_margin", "rEEG_upper_margin", "rEEG_CV",
            "rEEG_asymmetry")

# The recordings of the feature values: name -> (sampling rate in Hz, seconds,
# step through the 256 Hz synthetic recording). The samples are the clean
# synthetic recording's (as neural_eeg_features_inputs.make_input), declared
# to be at that rate: 63.93 Hz from every 4th sample, 127.99 Hz from every
# 2nd, 100 Hz from every sample.
INPUTS = {
    "63.93 Hz": (63.93, 200, 4),
    "127.99 Hz": (127.99, 200, 2),
    "100 Hz": (100, 200, 1),
}

# The filtered channels recorded: name -> (fixture input, channel, rate, bands).
BANDPASS_CHANNELS = {
    "64 Hz": ("64 Hz", "C3_O1", 64, BANDS),
    "63.93 Hz": ("64 Hz", "C3_O1", 63.93, [(0.5, 4), (13, 30)]),
    "256 Hz": ("256 Hz", "C4_T4", 256, [(0.5, 4), (13, 30)]),
    "64 Hz with missing samples": ("64 Hz with missing samples", "F4_C4", 64, [(0.5, 4), (13, 30)]),
}
# The short arrays: 1000 samples of channel Cz_C3 of the 64 Hz input, with NaN
# in [0, 20), [400, 450) and [980, 1000), filtered in 1-20 Hz at each rate.
SHORT_NAN_RUNS = [(0, 20), (400, 450), (980, 1000)]
SHORT_RATES = (64, 63.93, 256)
SHORT_STEP = 9  # every SHORT_STEP-th sample of them is recorded


def make_input(name):
    """(samples x channels float64 array, sampling rate) of one of INPUTS,
    the 8 bipolar channels of neural_eeg_features_inputs.CHANNELS."""
    rate, seconds, step = INPUTS[name]
    microvolts = synthetic_edf.make_signals("clean") / 10.0
    index = {electrode: i for i, electrode in enumerate(synthetic_edf.ELECTRODES)}
    bipolar = np.stack([microvolts[index[a]] - microvolts[index[b]] for a, b in inputs.BIPOLAR], axis=1)
    n = int(round(seconds * rate))
    return np.ascontiguousarray(bipolar[::step][:n], dtype=np.float64), rate


def short_array():
    """The short array with NaN runs (SHORT_NAN_RUNS)."""
    x = inputs.make_input("64 Hz")[0][:1000, inputs.CHANNELS.index("Cz_C3")].copy()
    for start, stop in SHORT_NAN_RUNS:
        x[start:stop] = np.nan
    return x


def channel(name):
    """The array of one of BANDPASS_CHANNELS, and its rate and bands."""
    case, label, rate, bands = BANDPASS_CHANNELS[name]
    return inputs.make_input(case)[0][:, inputs.CHANNELS.index(label)].copy(), rate, bands


def recorded_epochs(name, n):
    """The epochs recorded of the n of a feature: every rEEG window; else the
    first two, the middle one and the last two epochs (the taper scales the
    first and last)."""
    if name.startswith("rEEG"):
        return list(range(n))
    return sorted(set(i for i in (0, 1, n // 2, n - 2, n - 1) if 0 <= i < n))


def reduced(entry, name):
    """A results_of entry with only the recorded epochs (recorded_epochs)."""
    epochs = entry["epochs"]
    n = len(epochs["start_seconds"])
    keep = recorded_epochs(name, n)
    values = {}
    for band, table in epochs["values"].items():
        if name.startswith("connectivity"):
            values[band] = [table[i] for i in keep]
        else:
            values[band] = [[row[i] for i in keep] for row in table]
    entry = dict(entry)
    entry["epochs"] = {"start_seconds": [epochs["start_seconds"][i] for i in keep],
                       "duration_seconds": epochs["duration_seconds"], "epoch_count": n, "values": values}
    return entry


def main(argv):
    output = Path(__file__).parent
    if "--output" in argv:
        output = Path(argv[argv.index("--output") + 1])
    generator.check_numba_cache_dir()
    version, hashes = generator.verify_reference()
    from neural_eeg_features import FeatureConfig, extract_features
    from neural_eeg_features import _numeric

    script = Path(__file__).read_bytes().replace(b"\r\n", b"\n")
    recorded = {"about": __doc__.split("\n\n")[1].strip()}
    recorded["made_with"] = {
        "package": "neural_eeg_features", "version": version, "module_sha256": hashes,
        "python": platform.python_version(), "os": "%s %s" % (platform.system(), platform.release()),
        **{name: metadata.version(name) for name in generator.LIBRARIES},
        "generator": GENERATOR, "generator_sha256": hashlib.sha256(script).hexdigest(),
    }
    recorded["sos"] = {"%g" % rate: {"%g-%g" % band: _numeric._bandpass_sos(float(rate), *map(float, band)).tolist()
                                     for band in BANDS} for rate in SOS_RATES}
    recorded["bandpass"] = {"step": STEP, "short_step": SHORT_STEP, "channels": {}, "short": {}}
    for name in BANDPASS_CHANNELS:
        x, rate, bands = channel(name)
        recorded["bandpass"]["channels"][name] = {
            "%g-%g" % band: _numeric.bandpass(x.copy(), float(rate), *map(float, band))[::STEP]
            for band in bands}
    for rate in SHORT_RATES:
        recorded["bandpass"]["short"]["%g" % rate] = _numeric.bandpass(short_array(), float(rate), 1.0,
                                                                       20.0)[::SHORT_STEP]
    recorded["features"] = {}
    config = FeatureConfig(features=FEATURES)
    for name in INPUTS:
        x, rate = make_input(name)
        result = extract_features(x, rate, channel_names=inputs.CHANNELS, config=config,
                                  channel_pairs=inputs.PAIRS)
        results = generator.results_of(result, config, FEATURES, inputs.CHANNELS)
        recorded["features"][name] = {
            "sha256": inputs.sha256(x), "samples": len(x),
            "values": {feature: reduced(entry, feature) for feature, entry in results.items()}}
        print("%s: %d samples, %d epoch rows" % (name, len(x), len(result.epochs)))
    output.mkdir(parents=True, exist_ok=True)
    path = output / OUTPUT_NAME
    with open(path, "w", encoding="utf-8", newline="\n") as f:
        f.write(neural_outputs.dumps(neural_outputs.to_json(recorded)) + "\n")
    print("saved %s (%s bytes)" % (path.name, format(path.stat().st_size, ",")))


if __name__ == "__main__":
    main(sys.argv[1:])
