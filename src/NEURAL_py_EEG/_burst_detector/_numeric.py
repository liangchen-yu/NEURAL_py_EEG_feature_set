# NEURAL_py_EEG's bundled burst detector. Copied from neural_eeg_features 0.6.1,
# neural_eeg_features/_numeric.py; the numerical code is unchanged.
# Changes: only the functions the detector and the IBI summaries use;
#   median, sample_sd, divide, _bandpass_sos and bandpass are left out.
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

"""Numerical conventions shared by the NEURAL feature families."""

from functools import lru_cache

import numpy as np
from numpy.typing import ArrayLike, NDArray
from scipy import signal

FloatArray = NDArray[np.float64]


def vector(data: ArrayLike) -> FloatArray:
    """Convert real data without changing its shape or the caller's storage."""
    raw = np.asarray(data)
    if raw.dtype.kind not in "fiu" or np.iscomplexobj(raw):
        raise ValueError("EEG and annotations must contain real numeric values")

    result = np.array(raw, dtype=np.float64, copy=True)
    if result.ndim != 1 or result.size == 0:
        raise ValueError("Expected a nonempty one-dimensional signal")
    if np.isinf(result).any():
        raise ValueError("Infinity is not a valid sample; use NaN for missing samples")

    return result


def validate_rate(rate: float) -> float:
    if isinstance(rate, bool) or not isinstance(
        rate, (int, float, np.integer, np.floating)
    ):
        raise ValueError("sampling_rate must be a positive finite number")
    if not np.isfinite(rate) or rate <= 0:
        raise ValueError("sampling_rate must be a positive finite number")
    return float(rate)


def finite_values(x: ArrayLike) -> FloatArray:
    values = np.asarray(x, dtype=float)
    return values[np.isfinite(values)]


def percentile(x: ArrayLike, q: float) -> float:
    """MATLAB's legacy midpoint plotting positions (Hazen quantiles)."""
    values = finite_values(x)
    return float(np.percentile(values, q, method="hazen")) if values.size else np.nan


@lru_cache(maxsize=128)
def window_values(size: int, name: str) -> FloatArray:
    aliases = {"rect": "boxcar", "hamm": "hamming", "hann": "hann", "bart": "bartlett"}
    window = ("kaiser", 5) if name == "kaiser" else aliases.get(name, name)
    values = signal.get_window(window, size, fftbins=False)
    values.setflags(write=False)
    return values


def hop_size(
    size: int, overlap: float, window: str = "rect", *, psd: bool = False
) -> int:
    base = (
        size - 1 if psd or window == "hamm" else size + 1 if window == "hann" else size
    )
    return max(1, int(np.ceil(base * (1 - overlap / 100))))


def filtfilt_matlab(
    b: FloatArray,
    a: FloatArray,
    x: FloatArray,
    *,
    zi: FloatArray | None = None,
) -> FloatArray:
    """Odd extension with MATLAB padding and optional explicit unit-step state.

    Each pass scales ``zi`` by its first input sample, as in SciPy's padded
    filtfilt. Supplying it avoids recalculating the steady-state vector.
    """
    padding = 3 * (max(len(b), len(a)) - 1)
    if x.size <= padding:
        return np.full(x.shape, np.nan)
    if zi is None:
        return signal.filtfilt(b, a, x, padtype="odd", padlen=padding)

    extended = (
        np.concatenate(
            (2 * x[0] - x[padding:0:-1], x, 2 * x[-1] - x[-2 : -padding - 2 : -1])
        )
        if padding
        else x
    )

    forward, _ = signal.lfilter(b, a, extended, zi=zi * extended[0])
    backward, _ = signal.lfilter(b, a, forward[::-1], zi=zi * forward[-1])

    result = backward[::-1]
    return result[padding:-padding] if padding else result


@lru_cache(maxsize=128)
def butter_coefficients(rate: float, cutoff: float, kind: str, order: int = 5) -> tuple:
    return signal.butter(order, cutoff, btype=kind, fs=rate)


def runs(mask: FloatArray, value: int) -> tuple[NDArray, NDArray]:
    """Return starts and exclusive stops; NaNs break runs."""
    edges = np.diff(np.r_[False, mask == value, False].astype(np.int8))
    return np.flatnonzero(edges == 1), np.flatnonzero(edges == -1)
