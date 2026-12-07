# Author:       Brian Murphy
# Date started: 30/01/2020
# Last updated: <25/07/2022 16:40:13 (BrianM)>

import numpy as np
from scipy import signal
from scipy import stats
from NEURAL_py_EEG import utils
from NEURAL_py_EEG import NEURAL_parameters


def amplitude_env_mean(data):
    """Pass in an array or list and return the average power of the signal's
    envelope, its smooth outline (squared Hilbert envelope). Any NaN gives NaN.
    Units: input units squared.

    >amplitude_env_mean([3,7,8,9,1])
    50.24
    """
    squared_envelope = np.abs(signal.hilbert(data)) ** 2
    return np.nanmean(squared_envelope)


def amplitude_env_SD(data):
    """Pass in an array or list and return how much the envelope power varies
    (sample SD of the squared envelope). Any NaN gives NaN.
    Units: input units squared.

    >amplitude_env_SD([3,7,8,9,1])
    32.8035
    """
    squared_envelope = np.abs(signal.hilbert(data)) ** 2
    return np.nanstd(squared_envelope, ddof=1)


def _finite_varying(data):
    """The finite values of data (NaN and +/-inf dropped), or None if they are
    empty or constant: their range is not above eps * max(1, max |value|).
    The rule of neural_eeg_features 0.6.1 (amplitude.py)."""
    values = np.asarray(data, dtype=float)
    values = values[np.isfinite(values)]
    if values.size == 0:
        return None
    if not np.ptp(values) > np.finfo(float).eps * max(1, np.max(np.abs(values))):
        return None
    return values


def amplitude_skew(data):
    """Pass in an array or list and return how lopsided the values are;
    0 = symmetric (absolute value of the bias-corrected sample skewness,
    scipy.stats.skew with bias=False, as in neural_eeg_features 0.6.1).
    Ignores NaN and +/-inf. NaN for fewer than 3 values or constant values.
    No units.

    >amplitude_skew([3,7,8,9,1])
    0.6069
    """
    values = _finite_varying(data)
    if values is None or values.size < 3:
        return np.nan
    return float(abs(stats.skew(values, bias=False)))


def amplitude_kurtosis(data):
    """Pass in an array or list and return how spiky / heavy-tailed the signal
    is; 3 = normal (bias-corrected Pearson kurtosis, scipy.stats.kurtosis with
    fisher=False and bias=False, as in neural_eeg_features 0.6.1). Ignores NaN
    and +/-inf. NaN for fewer than 4 values or constant values. No units.

    >amplitude_kurtosis([3,7,8,9,1])
    0.9618
    """
    values = _finite_varying(data)
    if values is None or values.size < 4:
        return np.nan
    return float(stats.kurtosis(values, fisher=False, bias=False))


def _band_value(feat_name, band_samples, rule):
    """feat_name's value for the band filtered samples of one band, under the
    missing-data rule (params['MISSING_DATA_RULE']). 'original': the NaN
    samples left out, as before. 'reference': the finite samples, as
    neural_eeg_features 0.6.1 (amplitude.py): none gives NaN, and the envelope
    SD of a single sample is 0 (its sample_sd); otherwise the same values."""
    if rule == "reference":
        band_samples = band_samples[np.isfinite(band_samples)]
        if band_samples.size == 0:
            return np.nan
        if feat_name == "amplitude_env_SD" and band_samples.size == 1:
            return 0.0
    else:
        band_samples = np.delete(band_samples, np.where(np.isnan(band_samples))[0])
    return eval(feat_name)(band_samples)


def main_amplitude(x, Fs, feat_name, params=None, filtered=None):
    """Return an amplitude feature for each configured frequency band.

    Syntax: band_features = main_amplitude(x, Fs, feat_name, params, filtered)

    Inputs:
        x          - epoch of EEG data (1-D array of N samples)
        Fs         - sampling frequency (in Hz)
        feat_name  - amplitude feature to calculate, e.g. 'amplitude_env_mean';
                     see the 'amplitude_' features in FEATURE_SET_ALL
                     (NEURAL_parameters.py). 'amplitude_total_power' and
                     'amplitude_SD' were removed (ValueError)
        params     - amplitude settings (dictionary); None or empty uses the
                     NEURAL defaults (NEURAL_parameters.group_settings). Reads
                     'freq_bands', 'FILTER_RULE' (NEURAL_parameters.filter_rule;
                     none: 'reference') and, with the original rule,
                     'FILTER_REPLACE_ARTEFACTS'
        filtered   - with params['FILTER_RULE'] = 'reference' only: the band
                     filtered samples of this epoch, one array per band of
                     'freq_bands' (in its order), cut from the filtered whole
                     recording (generate_all_features does this). None: x is
                     taken for the whole recording and filtered here
                     (utils.bandpass_bands). Ignored with the original rule.

    Outputs:
        band_features  - feature value for each frequency band
                         (one unfiltered value if 'freq_bands' is empty)

    Note: NaN samples are removed after band filtering (if any), before the
    feature is calculated. With params['MISSING_DATA_RULE'] = 'reference'
    (NEURAL_parameters.missing_data_rule; none: 'reference') all non-finite
    samples are, a band without any sample gives NaN and the envelope SD of
    one sample is 0, as neural_eeg_features 0.6.1. The filter: 'reference', that of
    neural_eeg_features 0.6.1 (utils.bandpass_recording); 'original', each
    epoch on its own (utils.filter_butterworth_withnans, order 5).

    Example:
        from NEURAL_py_EEG import utils
        from NEURAL_py_EEG import amplitude_features

        Fs = 64
        data_st = utils.gen_test_EEGdata(32, Fs, 1)
        x = data_st['eeg_data'][data_st['ch_labels'][0]].values

        featx = amplitude_features.main_amplitude(x, Fs, 'amplitude_env_mean')
    """
    NEURAL_parameters.check_feature_names(feat_name)

    if params is None:
        params = NEURAL_parameters.NEURAL_parameters()
        if "amplitude" in params:
            params = NEURAL_parameters.group_settings(params, "amplitude")
        else:
            raise ValueError("No default parameters found")
    elif len(params) == 0:
        params = NEURAL_parameters.NEURAL_parameters()
        if "amplitude" in params:
            params = NEURAL_parameters.group_settings(params, "amplitude")
        else:
            raise ValueError("No default parameters found")

    params, Fs = NEURAL_parameters.plain_settings(params), NEURAL_parameters.plain_number(Fs)
    frequency_bands = params["freq_bands"]
    rule = NEURAL_parameters.missing_data_rule(params)

    # The reference missing-data rule: an epoch without a finite sample gives
    # NaN for every band before anything is filtered (the original filter
    # fails on it, or fills it with zeros), as neural_eeg_features 0.6.1. With
    # the reference filter and no filtered samples the bands and infinity are
    # checked first, as utils.bandpass_bands does, then the bands as
    # on complete samples (utils.check_feature_settings).
    if rule == "reference" and utils.no_finite_sample(x):
        if NEURAL_parameters.filter_rule(params) == "reference" and utils.filter_bands(frequency_bands) and filtered is None:
            utils.check_bandpass(utils.filter_bands(frequency_bands), Fs, len(x), "amplitude freq_bands")
            utils.check_finite_samples(x, "x")
        utils.check_feature_settings(feat_name, params, Fs, len(x))
        reference_bands = NEURAL_parameters.filter_rule(params) == "reference" and utils.filter_bands(frequency_bands)
        return np.full(len(utils.filter_bands(frequency_bands)) if reference_bands else len(frequency_bands) or 1,
                       np.nan)

    if NEURAL_parameters.filter_rule(params) == "reference" and utils.filter_bands(frequency_bands):
        bands = utils.filter_bands(frequency_bands)
        if filtered is None:
            filtered = utils.bandpass_bands(x, Fs, bands, "amplitude freq_bands", "x")
        band_features = np.empty(len(bands))
        for band_index in range(len(bands)):
            band_samples = np.array(filtered[band_index], dtype=float)
            try:
                band_features[band_index] = _band_value(feat_name, band_samples, rule)
            except Exception as error:
                raise utils.feature_error(feat_name, error) from error
        return band_features

    band_count = len(frequency_bands)
    if band_count == 0:
        band_count = 1

    # Filters can fill gaps in place; each band needs the original samples.
    filter_input = x.copy()

    band_features = np.empty(band_count)
    for band_index in range(band_count):
        if not len(frequency_bands) == 0:
            # The filter API expects the upper cutoff before the lower cutoff.
            band_samples, ignored_nan_indices = utils.filter_butterworth_withnans(
                filter_input,
                Fs,
                frequency_bands[band_index][1],
                frequency_bands[band_index][0],
                5,
                params["FILTER_REPLACE_ARTEFACTS"],
            )
            filter_input = x.copy()
        else:
            band_samples = x.copy()

        try:
            band_features[band_index] = _band_value(feat_name, band_samples, rule)
        except Exception as error:
            raise utils.feature_error(feat_name, error) from error

    return band_features
