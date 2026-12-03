# Author:       Brian Murphy
# Date started: 30/01/2020
# Last updated: <25/07/2022 16:40:13 (BrianM)>

from NEURAL_py_EEG import utils
import math
import numpy as np
from NEURAL_py_EEG import NEURAL_parameters


def mat_percentile(x, q):
    """
    Percentile function to mimic MATLAB
    :param x:
    :param q:
    :return:
    """
    q = np.array(q) / 100
    x = np.delete(x, np.where(np.isnan(x))[0])
    n = len(x)
    y = np.sort(x)
    return np.interp(q, np.linspace(1 / (2 * n), (2 * n - 1) / (2 * n), n), y)


def gen_rEEG(data, win_overlap, win_length, win_type, fs, APPLY_LOG_LINEAR_SCALE, hop_rule="reference"):
    """
    (list) -> list

    generate the rEEG from EEG data that has been passed in

    >gen_rEEG()

    Note important to load and use parameters correctly: win_length and win_overlap are those of the range windows
    (params['rEEG']['L_window'] and ['overlap'], 2 s and 0 % by default), not of the epoch or rEEG window that data
    holds (params['EPOCH_LENGTH'], 16 s by default, or params['rEEG']['EPOCH_LENGTH'], 128 s). hop_rule is
    params['HOP_RULE'] (utils.gen_epoch_window).

    """
    L_hop, L_epoch, win_epoch = utils.gen_epoch_window(
        win_overlap, win_length, win_type, fs, hop_rule=hop_rule, hop_of="range"
    )
    N = len(data)
    N_epochs = math.floor((N - (L_epoch - L_hop)) / L_hop)
    if N_epochs < 1:
        N_epochs = 1

    nw = np.array(list(range(0, L_epoch)))
    reeg = np.empty([N_epochs])
    for k in range(N_epochs):
        nf = (nw + k * L_hop) % N
        x_epoch = np.multiply(data[nf], win_epoch)

        if all(np.isnan(x_epoch)):
            reeg[k] = np.nan
        else:
            reeg[k] = np.nanmax(x_epoch) - np.nanmin(x_epoch)
    # no need to resample (as per [1])

    if APPLY_LOG_LINEAR_SCALE:
        # Ranges above 50 become 50 * log(range) / log(50), as in
        # neural_eeg_features 0.6.1 (reeg.range_trace). Before, the condition
        # was inverted ('if not ihigh:', also in the original NEURAL), so
        # the scaling ran only when no range exceeded 50 and changed nothing.
        high = reeg > 50
        reeg[high] = 50 * np.log(reeg[high]) / np.log(50)

    return reeg


def rEEG_median(reeg):
    """
    (list) -> float

    pass in the reeg and return the median value

    >rEEG_median([2,3,4,5,6,9,9])
    5

    """
    return np.nanmedian(reeg)


def rEEG_lower_margin(reeg):
    """
    (list) -> float

    pass in the reeg and return the 5th percentile value

    >rEEG_lower_margin([2,3,4,5,6,9,9])
    2

    """

    return mat_percentile(reeg, 5)


def rEEG_upper_margin(reeg):
    """
    (list) -> float

    pass in the reeg and return the 95th percentile value

    >rEEG_upper_margin([2,3,4,5,6,9,9])
    9

    """
    return mat_percentile(reeg, 95)


def rEEG_CV(reeg):
    """
    (list) -> float

    pass in the reeg and return the coefficient of variation: sample SD / mean,
    both calculated here (rEEG_SD and rEEG_mean are no longer features)

    >rEEG_CV([2,3,4,5,6,9,9])
    0.5085

    """
    return np.nanstd(reeg, ddof=1) / np.nanmean(reeg)


def rEEG_asymmetry(reeg):
    """
    (list) -> float

    pass in the reeg and return the asymmetry

    >rEEG_asymmetry([2,3,4,5,6,9,9])
    0.1429

    """
    A = np.nanmedian(reeg) - rEEG_lower_margin(reeg)
    B = rEEG_upper_margin(reeg) - np.nanmedian(reeg)
    return (B - A) / (A + B)


def main_rEEG(x, Fs, feat_name, params=None, filtered=None):
    """
    Syntax: featx = rEEG(x, Fs, feat_name, params, filtered)

    Inputs:
        x          - epoch of EEG data (size 1 x N)
        Fs         - sampling frequency (in Hz)
        feat_name  - feature type, e.g. 'rEEG_median';
                     see full list of 'rEEG_' features in params['FEATURE_SET_ALL'].
                     'rEEG_mean', 'rEEG_width' and 'rEEG_SD' were removed
                     (ValueError)
        params  - parameters (as dictionary);
                     see NEURAL_parameters() for examples. 'FILTER_RULE'
                     (NEURAL_parameters.filter_rule; none: 'reference'):
                     'reference', the filter of neural_eeg_features 0.6.1
                     (utils.bandpass_recording); 'original', each rEEG window
                     filtered on its own (utils.filter_butterworth_withnans,
                     with 'FILTER_REPLACE_ARTEFACTS')
        filtered   - with params['FILTER_RULE'] = 'reference' only: the band
                     filtered samples of this rEEG window, one array per band
                     of 'freq_bands', cut from the filtered whole recording
                     (generate_all_features does this). None: x is taken for
                     the whole recording and filtered here
                     (utils.bandpass_bands). Ignored with the original rule.

    Outputs:
        featx  - feature at each frequency band
    
    Example:
        import utils
        import rEEG
        Fs = 64
        data_st = utils.gen_test_EEGdata(32, Fs, 1)
        x = data_st['eeg_data'][data_st['ch_labels'][0]].values
    
        featx = rEEG.main_rEEG(x, Fs, 'rEEG_CV')


    [1] D Oâ€™Reilly, MA Navakatikyan, M Filip, D Greene, & LJ Van Marter (2012). Peak-to-peak
    amplitude in neonatal brain monitoring of premature infants. Clinical Neurophysiology,
    123(11), 2139â€“53.
    """
    NEURAL_parameters.check_feature_names(feat_name)

    if params is None:
        params = NEURAL_parameters.NEURAL_parameters()
        if "rEEG" in params:
            params = NEURAL_parameters.group_settings(params, "rEEG")
        else:
            raise ValueError("No default parameters found")
    elif len(params) == 0:
        params = NEURAL_parameters.NEURAL_parameters()
        if "rEEG" in params:
            params = NEURAL_parameters.group_settings(params, "rEEG")
        else:
            raise ValueError("No default parameters found")

    # Before any window arithmetic (gen_rEEG's).
    NEURAL_parameters.check_window_overlap(params["overlap"], "params['rEEG']['overlap']")
    NEURAL_parameters.check_windows(params, "rEEG", Fs)

    params, Fs = NEURAL_parameters.plain_settings(params), NEURAL_parameters.plain_number(Fs)
    freq_bands = params["freq_bands"]
    # A flat [low, high] pair (the default [1, 20]) is one band; only its first
    # two values are used, as main_fd and generate_all_features' column names.
    if len(freq_bands) > 0 and np.ndim(freq_bands) == 1:
        freq_bands = [freq_bands]

    N_freq_bands = len(freq_bands)
    if N_freq_bands == 0:
        N_freq_bands = 1

    if NEURAL_parameters.filter_rule(params) == "reference" and not len(freq_bands) == 0:
        bands = utils.filter_bands(params["freq_bands"])
        if filtered is None:
            filtered = utils.bandpass_bands(x, Fs, bands, "rEEG freq_bands", "x")
        featx = np.empty(len(bands))
        for n in range(len(bands)):
            reeg = gen_rEEG(
                np.array(filtered[n], dtype=float),
                params["overlap"],
                params["L_window"],
                params["window_type"],
                Fs,
                params["APPLY_LOG_LINEAR_SCALE"],
                NEURAL_parameters.hop_rule(params),
            )
            try:
                featx[n] = eval(feat_name)(reeg)
            except:
                raise ValueError("Feature function not found: %s" % feat_name)
        return featx

    x_orig = x.copy()

    featx = np.empty(N_freq_bands)
    for n in range(N_freq_bands):
        if not len(freq_bands) == 0:
            x_filt, dum = utils.filter_butterworth_withnans(
                x_orig,
                Fs,
                freq_bands[n][1],
                freq_bands[n][0],
                5,
                params["FILTER_REPLACE_ARTEFACTS"],
            )
            x_orig = x.copy()
        else:
            x_filt = x.copy()

        reeg = gen_rEEG(
            x_filt,
            params["overlap"],
            params["L_window"],
            params["window_type"],
            Fs,
            params["APPLY_LOG_LINEAR_SCALE"],
            NEURAL_parameters.hop_rule(params),
        )

        try:
            featx[n] = eval(feat_name)(reeg)
        except:
            raise ValueError("Feature function not found: %s" % feat_name)

    return featx
