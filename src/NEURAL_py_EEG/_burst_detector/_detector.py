# NEURAL_py_EEG's bundled burst detector. Copied from neural_eeg_features 0.6.1,
# neural_eeg_features/_detector.py; the numerical code is unchanged.
# Changes: higuchi_fd is imported from _higuchi (neural_eeg_features/fractal.py
#   in 0.6.1).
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

"""Numerical kernels of the supplied, fixed preterm burst classifier.

Adapted from py_burst_detector, copyright John M. O'Toole (2019), BSD-3-Clause.
The trained frequency grids, feature order and overlap-add coverage are intentional.
These are separate from the public NEURAL spectral definitions.
"""

import numpy as np
from scipy import signal

from ._detector_filters import filter_parameters
from ._detector_parameters import bdParams
from ._numeric import FloatArray, filtfilt_matlab, hop_size, window_values
from ._higuchi import higuchi_fd

PARAMETERS = bdParams()


def _filter(
    x: FloatArray,
    rate: int,
    cutoff: float,
    kind: str,
    order: int = 5,
    family: str = "butter",
) -> FloatArray:
    b, a, zi = filter_parameters(rate, cutoff, kind, order, family)
    return filtfilt_matlab(b, a, x, zi=zi)


def _palmu_filter(x: FloatArray, rate: int, high: int) -> FloatArray:
    y = _filter(x, rate, 0.5, "highpass", 1)
    return _filter(y, rate, high, "lowpass", 6, "ellip")


def _butter_band(x: FloatArray, rate: int, band: tuple[float, float]) -> FloatArray:
    y = _filter(x, rate, band[1], "lowpass")
    return _filter(y, rate, band[0], "highpass")


def _energy_operator(x: FloatArray, rate: int) -> FloatArray:
    original_size = len(x)
    target_rate = PARAMETERS.Fs_edo
    y = signal.resample_poly(x, target_rate, rate) if rate != target_rate else x.copy()
    y = _palmu_filter(y, target_rate, 10)

    size = len(y)
    if size % 2:
        y = np.r_[y, 0.0]

    # Equivalent to the historical FFT Hilbert operator for an even-length real signal.
    quadrature = signal.hilbert(y).imag
    energy = np.zeros(len(y))
    energy[1:-1] = (
        y[2:] ** 2 + y[:-2] ** 2 + quadrature[2:] ** 2 + quadrature[:-2] ** 2
    ) / 4 - (y[2:] * y[:-2] + quadrature[2:] * quadrature[:-2]) / 2
    energy[:2] = 0
    energy[-2:] = 0
    energy = energy[:size]

    smoothed = signal.lfilter(np.ones(target_rate), [target_rate], energy)
    half = target_rate // 2
    energy = np.zeros_like(energy)
    energy[half : len(energy) - half] = smoothed[half : len(energy) - half]

    if rate != target_rate:
        energy = signal.resample_poly(energy, rate, target_rate)
        energy = np.maximum(energy, 0)

    return energy[:original_size]


def _instantaneous_frequency(x: FloatArray, rate: int, band: tuple) -> FloatArray:
    phase = np.angle(signal.hilbert(x))
    frequency = np.zeros(len(x))
    frequency[1:-1] = (
        np.mod(2 * np.pi + phase[2:] - phase[:-2], 2 * np.pi) * rate / (4 * np.pi)
    )
    frequency = np.clip(frequency, band[0], band[1])

    return 1 - (frequency - band[0]) / (band[1] - band[0])


def _short_time_feature(
    x: FloatArray,
    rate: int,
    feature: str,
    band: tuple | None,
) -> FloatArray:
    index = PARAMETERS.feature_set_final.index(feature)
    size = int(PARAMETERS.epoch_length[index] * rate)
    window = PARAMETERS.epoch_win_type[index]
    hop = hop_size(size, PARAMETERS.overlap, window)
    weights = window_values(size, window).copy()
    if window == "hamm" and size % 2:
        weights[[0, -1]] /= 2

    # The model was trained with this coverage (without a final +1 window).
    count = max(1, (len(x) - size) // hop)
    if feature == "envelope":
        x = np.abs(signal.hilbert(x))
    elif feature == "if":
        x = _instantaneous_frequency(x, rate, band)
    elif feature == "fd_higuchi":
        x = _palmu_filter(x, rate, 30)

    fft_size = PARAMETERS.N_freq
    if feature == "psd_r2":
        frequencies = np.linspace(0, rate / 2, fft_size)
        selected = (frequencies > band[0]) & (frequencies < band[1])
        log_frequencies = 10 * np.log10(frequencies[selected])
        design = np.column_stack((np.ones(len(log_frequencies)), log_frequencies))
    elif feature == "rel_spectral_power":
        # Preserve the detector's trained one-bin offset; do not share NEURAL band indexing.
        scale = fft_size / rate
        selected = (
            np.arange(int(np.ceil(band[0] * scale)), int(np.floor(band[1] * scale)) + 1)
            - 1
        )
        total = np.arange(int(np.ceil(0.5 * scale)), int(np.floor(30 * scale)) + 1) - 1

    sums, counts = np.zeros(len(x)), np.zeros(len(x))
    for index in range(count):
        start = index * hop
        frame = x[start : start + size] * weights

        if feature in ("envelope", "if"):
            value = float(np.median(frame))
        elif feature == "fd_higuchi":
            value = -higuchi_fd(frame, PARAMETERS.k_max)
        elif feature == "psd_r2":
            magnitude = np.abs(np.fft.fft(frame, fft_size))[selected]
            if np.any(magnitude <= 0):
                value = np.nan
            else:
                observed = 20 * np.log10(magnitude)
                fit = design @ np.linalg.lstsq(design, observed, rcond=None)[0]
                variance = np.sum((observed - observed.mean()) ** 2)
                value = (
                    1 - np.sum((observed - fit) ** 2) / variance
                    if variance > 0
                    else np.nan
                )
        else:
            power = np.abs(np.fft.fft(frame, fft_size)) ** 2
            denominator = power[total].sum()
            value = power[selected].sum() / denominator if denominator > 0 else np.nan

        sums[start : start + size] += value
        counts[start : start + size] += 1

    return np.divide(sums, counts, out=np.full(len(x), np.nan), where=counts > 0)


def detector_features(x: FloatArray, rate: int) -> FloatArray:
    """Return the eight trained feature traces without mutating the input."""
    missing = np.isnan(x)
    x = np.where(missing, 0, x)
    filtered = {}
    features = []

    for name, selection in zip(
        PARAMETERS.feature_set_final, PARAMETERS.feature_set_freqbands, strict=True
    ):
        band = PARAMETERS.freq_bands[selection.index(1)] if selection else None
        if band is not None and name != "rel_spectral_power":
            if band not in filtered:
                filtered[band] = _butter_band(x, rate, band)
            y = filtered[band]
        else:
            y = x

        trace = (
            _energy_operator(y, rate)
            if name == "edo"
            else _short_time_feature(y, rate, name, band)
        )
        if name in PARAMETERS.log_feats:
            trace = np.log(np.maximum(trace, 0) + np.finfo(float).eps)
        trace[missing] = np.nan
        features.append(trace)

    return np.asarray(features)
