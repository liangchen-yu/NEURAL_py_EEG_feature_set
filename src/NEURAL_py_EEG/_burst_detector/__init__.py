# The modules of this package are under the burst detector's BSD 3-Clause
# notice, in each module's header and in licenses/burst-detector.txt:
# Copyright (c) 2019, John M. O'Toole, University College Cork. See NOTICE.
# SPDX-License-Identifier: BSD-3-Clause

"""The burst detector and IBI summaries of neural_eeg_features 0.6.1, bundled.

Private: not part of NEURAL_py_EEG's public interface. Step 6a bundled it;
since step 6b generate_all_features computes the IBI features with it when
params['MISSING_DATA_RULE'] is 'reference' (the default), through
IBI_features.bundled_IBI. With 'original', IBI_features.main_IBI still looks
for the separate py_burst_detector package, as before.

- detect_bursts(eeg, sampling_rate): one bipolar channel in microvolts, at
  exactly 64 Hz (the detector's training rate); returns BurstResult
  (annotations: 1 burst, 0 inter-burst interval, NaN undefined; scores;
  filter_metadata).
- compute_ibi_features(annotations, sampling_rate, requested=None): the four
  IBI statistics of IBI_FEATURES, NaN left out.

Provenance (each file from neural_eeg_features 0.6.1; the SHA-256 of the 0.6.1
files, with "\\n" line endings, are pinned in
tests/make_reference_neural_eeg_features.py). The numerical code is unchanged;
each module's header lists its changes:

- ibi.py from ibi.py: IBI_FEATURES written out (from config.py).
- _detector.py from _detector.py: higuchi_fd imported from _higuchi.
- _detector_filters.py from _detector_filters.py: the resources read from this
  package.
- _detector_parameters.py from _detector_parameters.py: unchanged.
- _numeric.py from _numeric.py: only the functions used here.
- _higuchi.py from fractal.py: _curve_lengths and higuchi_fd only. Numba is
  optional: with it, _curve_lengths is compiled as in 0.6.1
  (numba.njit(cache=True)); without it, the same loop runs as plain Python.
- _resources/detector_filters.json and _resources/ellip_filters.npz: byte for
  byte (SHA-256 0c9a4537d8a925fac699af1c7abd1a4926117433acb1b4a30e5ad27be34c9ab2
  and 72a697355c0db789e0229bfd57a3daa7434f7552401ec3c1cc0ab51c82acdc3c), read
  with importlib.resources; package data in pyproject.toml.

tests/test_burst_detector.py compares it with the reference package.
"""

from .ibi import (
    IBI_FEATURES,
    BurstResult,
    compute_ibi_features,
    detect_bursts,
    validate_detector_rate,
)

__all__ = [
    "IBI_FEATURES",
    "BurstResult",
    "compute_ibi_features",
    "detect_bursts",
    "validate_detector_rate",
]
