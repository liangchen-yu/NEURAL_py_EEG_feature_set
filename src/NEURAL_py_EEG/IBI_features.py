# Author:       Brian Murphy
# Date started: 30/01/2020
# Last updated: <25/07/2022 16:40:13 (BrianM)>

"""The IBI (burst) features. Two paths, chosen in generate_all_features by
params['MISSING_DATA_RULE'] (no setting of their own):

- 'reference' (default): the burst detector and IBI summaries of
  neural_eeg_features 0.6.1, bundled in NEURAL_py_EEG._burst_detector (step 6a):
  check_detector_rate and check_detector_samples before anything is computed,
  then bundled_IBI once per channel for all the requested IBI features. The
  detector needs EEG sampled at exactly 64 Hz, its training rate.
- 'original': main_IBI, as before, once per channel and feature; it needs the
  separate py_burst_detector package at a placeholder path, and without it
  prints that the detector is missing and returns NaN.
"""

from NEURAL_py_EEG import utils
import os
import numpy as np
import matplotlib.pyplot as plt
import sys
from pathlib import Path


def check_detector_rate(Fs, feat_names):
    """Raise ValueError unless Fs is exactly 64 Hz, the training rate of the
    bundled burst detector (neural_eeg_features 0.6.1's validate_detector_rate,
    on Fs as given: an extended-precision rate near 64 is not rounded to it
    first). feat_names: the requested IBI features, named in the message.
    generate_all_features calls it with params['MISSING_DATA_RULE'] =
    'reference' when an IBI feature is requested, before anything is computed,
    as neural_eeg_features checks the rate first. The message begins with the
    reference package's ("IBI burst detection requires EEG sampled at exactly
    64 Hz (got 256 Hz)", or "sampling_rate must be a positive finite number").
    A zero-dimensional array is read as its number, as everywhere else."""
    from NEURAL_py_EEG._burst_detector import validate_detector_rate

    rate = Fs[()] if isinstance(Fs, np.ndarray) and Fs.ndim == 0 else Fs
    try:
        validate_detector_rate(rate)
    except ValueError as error:
        raise ValueError(
            "%s: the IBI features (%s) use the bundled burst detector of neural_eeg_features 0.6.1 "
            "(params['MISSING_DATA_RULE'] = 'reference'), which was trained at 64 Hz. Resample the recording "
            "to 64 Hz first (preprocessing_EEG.main_preprocessing, Fs_new=64), or leave the IBI features out"
            % (error, ", ".join(feat_names))
        ) from None


def check_detector_samples(eeg_data, ch_labels):
    """Raise ValueError naming the channel if a channel of eeg_data (its
    columns ch_labels) has +inf or -inf, which the bundled burst detector
    rejects (as neural_eeg_features 0.6.1 rejects infinity in every input);
    NaN marks missing samples. generate_all_features calls it with
    check_detector_rate, before anything is computed."""
    for label in ch_labels:
        if np.isinf(np.asarray(eeg_data[label], dtype=float)).any():
            label = str(label) if isinstance(label, str) else label  # e.g. numpy's str_
            raise ValueError("Channel %r: infinity is not a valid EEG sample; use NaN for missing values "
                             "(the burst detector of the IBI features)" % (label,))


def bundled_IBI(x, Fs, feat_names):
    """The IBI features feat_names of one channel x (its whole recording, in
    microvolts, at 64 Hz), with the bundled burst detector and IBI summaries
    of neural_eeg_features 0.6.1 (its extraction.extract_features): the channel
    classified once (detect_bursts), then every requested feature summarised
    from those annotations (compute_ibi_features). Returns {name: value} in
    the order of FEATURE_SET_ALL.

    As neural_eeg_features 0.6.1: runs counted in full (N samples are N / Fs
    seconds); NaN annotations (missing samples, the trimmed first and last
    second) left out before runs are counted, so a gap joins the runs on either
    side; inter-burst intervals of at least a quarter second; Hazen
    percentiles (95th and 50th); a channel with no annotation (all missing,
    or shorter than 2 s) NaN; a channel with annotations but no such interval
    0 for both lengths. The values are floats (the burst count too)."""
    from NEURAL_py_EEG._burst_detector import compute_ibi_features, detect_bursts

    bursts = detect_bursts(x, Fs)
    return compute_ibi_features(bursts.annotations, Fs, requested=set(feat_names))


def mat_percentile(x, q):
    """Pass in an array or list and return its q-th percentile, q in percent
    (MATLAB-style percentile, to mimic MATLAB's prctile). q can be a number
    or a list. Ignores NaN; all-NaN or empty input gives NaN.
    Units: same as input.

    >mat_percentile([1,2,3,4], 50)
    2.5
    """
    q = np.array(q) / 100
    x = np.delete(x, np.where(np.isnan(x))[0])
    n = len(x)
    if n == 0:
        return np.nan
    y = np.sort(x)
    return np.interp(q, np.linspace(1 / (2 * n), (2 * n - 1) / (2 * n), n), y)


def estimate_IBI_lengths(anno, percentiles_all, Fs):
    """Pass in a burst annotation (1 = burst, 0 = inter-burst) and return the
    given percentile(s) of the inter-burst interval lengths (IBI length).
    Gaps shorter than Fs/4 samples (0.25 s) are dropped; if none remain,
    returns array([0.]). A NaN sample ends a gap. Lengths come from
    utils.len_cont_zeros, which counts one sample fewer than each gap.
    Units: seconds.
    """
    min_ibi_interval = Fs / 4
    lens_anno = utils.len_cont_zeros(anno)[0]

    ishort = np.where(lens_anno < min_ibi_interval)[0]

    if ishort.size > 0:
        lens_anno = np.delete(lens_anno, ishort)

    # len() of this comparison is just the number of gaps, so this asks
    # whether any gaps are left.
    if len(lens_anno != 0):
        pc_anno = mat_percentile(lens_anno, percentiles_all)
    else:
        pc_anno = np.zeros(1)
    return pc_anno / Fs


def main_IBI(x, Fs, feat_name):
    """Return a burst / inter-burst interval (IBI) feature for one channel
    (assuming preterm EEG, <32 weeks GA).

    Syntax: featx = main_IBI(x, Fs, feat_name)

    Inputs:
        x          - EEG data for one channel (1-D array of N samples)
        Fs         - sampling frequency (in Hz)
        feat_name  - IBI feature to calculate, e.g. 'IBI_length_max';
                     see the 'IBI_' features in FEATURE_SET_ALL
                     (NEURAL_parameters.py)

    Outputs:
        featx  - feature value:
                 'IBI_length_max'     - 95th percentile IBI length (seconds)
                 'IBI_length_median'  - median IBI length (seconds)
                 'IBI_burst_prc'      - % of samples marked as burst
                                        (NaN samples count as not burst)
                 'IBI_burst_number'   - number of bursts
                 NaN if the burst detector is not found

    Note: needs the external burst detector [1] (eeg_burst_detector.py).
    Its folder is set in bdetect_path_string below; until that placeholder
    is edited, a message is printed and NaN is returned for every feat_name.
    An unknown feat_name raises ValueError only once the detector is found.
    generate_all_features calls it only with params['MISSING_DATA_RULE'] =
    'original' (as before); with 'reference', the default, it uses the
    bundled detector instead (bundled_IBI).

    Example:
        import sys
        sys.path.append('path to ->\\py_burst_detector-master\\')
        from burst_detector import utils as bdutils
        from NEURAL_py_EEG import IBI_features

        N = 5000
        Fs = 64
        x = bdutils.gen_impulsive_noise(N)

        featx = IBI_features.main_IBI(x,Fs,'IBI_burst_number');

    [1] JM O'Toole, GB Boylan, RO Lloyd, RM Goulding, S Vanhatalo,
    NJ Stevenson (2017). Detecting Bursts in the EEG of Very and Extremely
    Premature Infants using a Multi-Feature Approach. under review, 2017.
    """

    DBplot = 0

    # Placeholder: edit to the folder of the downloaded burst detector. Until
    # then the check below fails and every IBI feature returns NaN.
    bdetect_path_string = (
        "Enter path to ->" + "py_burst_detector-master/py_burst_detector-master/"
    )
    bdetect_path = Path(bdetect_path_string)

    bdetect_path_exist = os.path.isfile(
        Path(bdetect_path_string + "burst_detector/" + "eeg_burst_detector.py")
    )
    if not bdetect_path_exist:
        print("\n** ------------ **\n")
        print("Burst detector not included in path (eeg_burst_detector.py)\n\n")
        print("If installed, ensure eeg_burst_detector.py and associated files \n")
        print("are included in the python path.\n")
        print(
            "To do this, update the bdetect_path with the location of the burst detector.\n"
        )
        print("(for more on search paths see: ")
        print(
            [
                "<a href=https://docs.python.org/3/library/os.path.html>python os path</a>)\n\n"
            ]
        )
        print("If the burst detector is not installed, download from:\n")
        print(
            [
                "<a href=http://otoolej.github.io/code/py_burst_detector/> py burst detector source code </a>\n"
            ]
        )
        print("** ------------ **\n")

        return np.nan

    sys.path.append(str(bdetect_path))
    from burst_detector import eeg_burst_detector

    burst_anno, svm_out = eeg_burst_detector.eeg_bursts(x.copy(), Fs)

    if DBplot:
        plt.figure()
        ax1 = plt.subplot(2, 1, 1)
        plt.plot(x)
        plt.subplot(2, 1, 2, sharex=ax1)
        plt.plot(burst_anno)
        plt.ylim((-0.2, 1.2))

    if feat_name == "IBI_length_max":
        """
        ---------------------------------------------------------------------
        max. (95th percentile) inter-burst interval
        ---------------------------------------------------------------------
        """
        return estimate_IBI_lengths(burst_anno, 95, Fs)

    elif feat_name == "IBI_length_median":
        """
        ---------------------------------------------------------------------
        median inter-burst interval
        ---------------------------------------------------------------------
        """
        return estimate_IBI_lengths(burst_anno, 50, Fs)

    elif feat_name == "IBI_burst_prc":
        """
        ---------------------------------------------------------------------
        percentage of bursts
        ---------------------------------------------------------------------
        """
        return (np.nansum(burst_anno) / burst_anno.size) * 100

    elif feat_name == "IBI_burst_number":
        """
        ---------------------------------------------------------------------
        number of bursts
        ---------------------------------------------------------------------
        """
        return utils.len_cont_zeros(burst_anno, 1)[0].size

    else:
        raise ValueError('\n Unknown feature "%s"; check spelling\n' % feat_name)
