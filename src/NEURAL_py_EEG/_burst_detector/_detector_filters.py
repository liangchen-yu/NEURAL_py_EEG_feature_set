# NEURAL_py_EEG's bundled burst detector. Copied from neural_eeg_features 0.6.1,
# neural_eeg_features/_detector_filters.py; the numerical code is unchanged.
# Changes: the two resources are read from this package (files(__package__))
#   instead of files("neural_eeg_features").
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

"""Stored filter coefficients and unit-step states for the fixed burst detector."""

import hashlib
import json
from functools import lru_cache
from importlib.resources import files

import numpy as np
from scipy import signal

from ._detector_parameters import bdParams
from ._numeric import FloatArray, butter_coefficients

RESOURCE = "_resources/detector_filters.json"
FilterParameters = tuple[FloatArray, FloatArray, FloatArray]


def filter_key(rate: int, cutoff: float, kind: str, order: int, family: str) -> str:
    return f"{family}:{rate}:{kind}:{cutoff:g}:{order}"


@lru_cache(maxsize=1)
def _stored_filters() -> tuple[dict, str]:
    payload = files(__package__).joinpath(RESOURCE).read_bytes()
    return json.loads(payload), hashlib.sha256(payload).hexdigest()


@lru_cache(maxsize=1)
def _elliptic_coefficients() -> dict:
    resource = files(__package__).joinpath("_resources/ellip_filters.npz")
    with resource.open("rb") as stream, np.load(stream, allow_pickle=False) as archive:
        return {key: archive[key] for key in archive.files}


def design_coefficients(
    rate: int,
    cutoff: float,
    kind: str,
    order: int,
    family: str,
) -> tuple[FloatArray, FloatArray]:
    """Get filter coefficients for a sampling rate without stored filter parameters."""
    if family == "butter":
        return butter_coefficients(rate, cutoff, kind, order)
    if family != "ellip" or kind != "lowpass" or order != 6:
        raise ValueError("Unknown burst-detector filter design")

    coefficients = _elliptic_coefficients()
    key = f"Fs{rate}Hz_fc{cutoff:g}Hz"
    if f"b_{key}" in coefficients:
        return coefficients[f"b_{key}"], coefficients[f"a_{key}"]

    return signal.ellip(order, rp=3, rs=50, Wn=cutoff, btype=kind, fs=rate)


def filter_specs(rate: int) -> list[tuple[int, float, str, int, str]]:
    """All band filters, Palmu filters and the internal 256 Hz energy filter."""
    params = bdParams()
    specs = [
        (rate, cutoff, kind, params.L_filt, "butter")
        for band in params.freq_bands
        for cutoff, kind in ((band[1], "lowpass"), (band[0], "highpass"))
    ]

    for fs, high in (
        (rate, params.band_pass_fd[1]),
        (params.Fs_edo, params.band_pass_edo[1]),
    ):
        specs.extend(
            ((fs, 0.5, "highpass", 1, "butter"), (fs, high, "lowpass", 6, "ellip"))
        )

    return specs


@lru_cache(maxsize=128)
def filter_parameters(
    rate: int,
    cutoff: float,
    kind: str,
    order: int = 5,
    family: str = "butter",
) -> FilterParameters:
    """Load exact stored float64 values, or retain the original runtime fallback."""
    stored, _ = _stored_filters()
    key = filter_key(rate, cutoff, kind, order, family)
    if key in stored["filters"]:
        entry = stored["filters"][key]
        values = tuple(
            np.array(entry[name], dtype=np.float64) for name in ("b", "a", "zi")
        )
    else:
        if rate in stored["sampling_rates"]:
            raise ValueError(f"Missing stored burst-detector filter: {key}")
        b, a = design_coefficients(rate, cutoff, kind, order, family)
        values = (b.copy(), a.copy(), signal.lfilter_zi(b, a))

    for value in values:
        value.setflags(write=False)
    return values


def filter_metadata(rate: int) -> dict:
    """Identify the actual initialization policy without computing any states."""
    stored, digest = _stored_filters()
    frozen = rate in stored["sampling_rates"]

    return {
        "initialization": "stored" if frozen else "runtime",
        "sampling_rate": rate,
        "stored_sampling_rates": stored["sampling_rates"].copy(),
        "stored_filters_sha256": digest,
        "boundary_scaling": "unit-step state multiplied by the first sample of each padded pass",
    }
