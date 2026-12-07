# NEURAL_py_EEG's bundled burst detector. Copied from neural_eeg_features 0.6.1,
# neural_eeg_features/fractal.py; the numerical code is unchanged.
# Changes: only _curve_lengths and higuchi_fd (katz_fd is left out); Numba is
#   optional: _curve_lengths is compiled with numba.njit(cache=True), as in
#   0.6.1, when Numba can be imported, else the same loop runs as plain Python.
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

"""Higuchi fractal dimension using the NEURAL definitions (the detector's)."""

import numpy as np

from ._numeric import FloatArray


def _curve_lengths(x, scales):
    size = len(x)
    result = np.zeros(len(scales))

    for index, scale in enumerate(scales):
        total = 0.0
        for offset in range(scale):
            steps = (size - offset - 1) // scale
            if steps == 0:
                return np.full(len(scales), np.nan)

            length = 0.0
            for step in range(1, steps + 1):
                delta = abs(x[offset + step * scale] - x[offset + (step - 1) * scale])
                if not np.isnan(delta):
                    length += delta
            total += length * (size - 1) / (steps * scale * scale)
        result[index] = total / scale

    return result


try:
    from numba import njit
except ImportError:
    # Numba is optional: without it the same loop runs as plain Python.
    pass
else:
    _curve_lengths = njit(cache=True)(_curve_lengths)


def higuchi_fd(x: FloatArray, k_max: int = 6) -> float:
    """Higuchi dimension, undefined for an epoch containing missing samples."""
    if len(x) <= k_max or not np.isfinite(x).all():
        return np.nan

    scales = []
    index, scale = 1, 0
    while scale < k_max:
        scale = index if index <= 4 else int(np.floor(2 ** ((index + 5) / 4)))
        if scale <= k_max:
            scales.append(scale)
        index += 1

    lengths = _curve_lengths(np.asarray(x, dtype=float), np.asarray(scales))
    if not np.isfinite(lengths).all() or (lengths <= 0).any():
        return np.nan

    return float(-np.polyfit(np.log2(scales), np.log2(lengths), 1)[0])
