# NEURAL_py_EEG's bundled burst detector. Copied from neural_eeg_features 0.6.1,
# neural_eeg_features/ibi.py; the numerical code is unchanged.
# Changes: the four IBI feature names (IBI_FEATURES) are written out here,
#   as in neural_eeg_features/config.py, instead of imported from it.
#
# BSD 3-Clause License
#
# Copyright (c) 2019, John M. O'Toole, University College Cork
# All rights reserved.
#
# Redistribution and use in source and binary forms, with or without
# modification, are permitted provided that the following conditions are met:
#
# * Redistributions of source code must retain the above copyright notice, this
#   list of conditions and the following disclaimer.
#
# * Redistributions in binary form must reproduce the above copyright notice,
#   this list of conditions and the following disclaimer in the documentation
#   and/or other materials provided with the distribution.
#
# * Neither the name of the copyright holder nor the names of its
#   contributors may be used to endorse or promote products derived from
#   this software without specific prior written permission.
#
# THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS "AS IS"
# AND ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED TO, THE
# IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR PURPOSE ARE
# DISCLAIMED. IN NO EVENT SHALL THE COPYRIGHT HOLDER OR CONTRIBUTORS BE LIABLE
# FOR ANY DIRECT, INDIRECT, INCIDENTAL, SPECIAL, EXEMPLARY, OR CONSEQUENTIAL
# DAMAGES (INCLUDING, BUT NOT LIMITED TO, PROCUREMENT OF SUBSTITUTE GOODS OR
# SERVICES; LOSS OF USE, DATA, OR PROFITS; OR BUSINESS INTERRUPTION) HOWEVER
# CAUSED AND ON ANY THEORY OF LIABILITY, WHETHER IN CONTRACT, STRICT LIABILITY,
# OR TORT (INCLUDING NEGLIGENCE OR OTHERWISE) ARISING IN ANY WAY OUT OF THE USE
# OF THIS SOFTWARE, EVEN IF ADVISED OF THE POSSIBILITY OF SUCH DAMAGE.
#
# SPDX-License-Identifier: BSD-3-Clause
# This notice is also in licenses/burst-detector.txt; see NOTICE.

"""Burst classification and whole-recording inter-burst interval statistics."""

from dataclasses import dataclass, field

import numpy as np
from numpy.typing import ArrayLike

from ._detector import PARAMETERS, detector_features
from ._detector_filters import filter_metadata
from ._numeric import FloatArray, percentile, runs, validate_rate, vector

# As neural_eeg_features/config.py (0.6.1).
IBI_FEATURES = (
    "IBI_length_max",
    "IBI_length_median",
    "IBI_burst_prc",
    "IBI_burst_number",
)


@dataclass(frozen=True)
class BurstResult:
    annotations: FloatArray
    scores: FloatArray
    filter_metadata: dict = field(default_factory=dict)


def validate_detector_rate(sampling_rate: float) -> float:
    """Require the sampling rate used to train the burst detector."""
    rate = validate_rate(sampling_rate)
    if sampling_rate != 64:
        raise ValueError(
            f"IBI burst detection requires EEG sampled at exactly 64 Hz (got {sampling_rate} Hz)"
        )
    return rate


def _enforce_duration(
    annotations: FloatArray, value: int, minimum_ms: int, rate: int
) -> None:
    # Round up to the first whole sample count that meets the duration minimum.
    minimum_samples = np.ceil(minimum_ms * rate / 1000).astype(int)
    starts, stops = runs(annotations, value)
    for start, stop in zip(starts, stops, strict=True):
        if stop - start < minimum_samples:
            annotations[start:stop] = 1 - value


def detect_bursts(eeg: ArrayLike, sampling_rate: float) -> BurstResult:
    """Run the fixed preterm detector on one bipolar channel in microvolts.

    Undefined edge samples, missing input samples and insufficient data yield NaNs.
    Input EEG must be sampled at 64 Hz, the detector's training rate.
    """
    rate = int(validate_detector_rate(sampling_rate))
    x = vector(eeg)
    metadata = filter_metadata(rate)
    if len(x) < 2 * rate or np.isnan(x).all():
        return BurstResult(np.full_like(x, np.nan), np.full_like(x, np.nan), metadata)

    features = detector_features(x, rate)
    normalized = (features.T - PARAMETERS.zscore_shift) / PARAMETERS.zscore_scale
    scores = normalized @ PARAMETERS.lin_svm_coeff + PARAMETERS.lin_svm_bias

    trim = int(np.ceil(PARAMETERS.win_trim * rate))
    scores[:trim] = np.nan
    scores[-trim:] = np.nan

    annotations = np.where(np.isfinite(scores), (scores >= 0).astype(float), np.nan)
    _enforce_duration(annotations, 0, PARAMETERS.min_ibi_duration_ms, rate)
    _enforce_duration(annotations, 1, PARAMETERS.min_burst_duration_ms, rate)

    return BurstResult(annotations, scores, metadata)


def compute_ibi_features(
    annotations: ArrayLike,
    sampling_rate: float,
    *,
    requested: set[str] | None = None,
) -> dict[str, float]:
    """Summarize binary annotations (1=burst), omitting NaNs as in MATLAB.

    Run durations count all samples, correcting the legacy off-by-one error.
    Omission can join equal states across a missing-data gap.
    Use the sampling rate of the supplied annotations to convert durations to seconds.
    ``requested`` selects IBI statistics; omitting it computes all four.
    """
    requested = set(IBI_FEATURES) if requested is None else set(requested)
    if unknown := requested - set(IBI_FEATURES):
        raise ValueError(f"Unknown IBI features: {sorted(unknown)}")
    result = {name: np.nan for name in IBI_FEATURES if name in requested}

    rate = validate_rate(sampling_rate)
    mask = vector(annotations)
    mask = mask[np.isfinite(mask)]
    if not np.isin(mask, (0, 1)).all():
        raise ValueError("Burst annotations must be 0, 1 or NaN")
    if not len(mask) or not result:
        return result

    if requested & {"IBI_length_max", "IBI_length_median"}:
        starts, stops = runs(mask, 0)
        lengths = stops - starts
        durations = lengths[lengths >= rate / 4] / rate
        if "IBI_length_max" in requested:
            result["IBI_length_max"] = (
                percentile(durations, 95) if durations.size else 0.0
            )
        if "IBI_length_median" in requested:
            result["IBI_length_median"] = (
                percentile(durations, 50) if durations.size else 0.0
            )

    if "IBI_burst_prc" in requested:
        result["IBI_burst_prc"] = float(100 * np.mean(mask))

    if "IBI_burst_number" in requested:
        bursts, _ = runs(mask, 1)
        result["IBI_burst_number"] = float(len(bursts))

    return result
