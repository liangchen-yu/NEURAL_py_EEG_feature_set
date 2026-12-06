# Author:       Brian Murphy
# Date started: 30/01/2020
# Last updated: <25/07/2022 16:40:13 (BrianM)>

import numpy as np
from NEURAL_py_EEG import utils
from NEURAL_py_EEG import NEURAL_parameters


def fd_higuchi(x, kmax="Nope"):
    """Pass in a NumPy array and return how rough or complex the signal is
    (Higuchi fractal dimension, [1] in main_fd): about 1 for a smooth line,
    about 2 for white noise. kmax is the largest scale k, in samples; if not
    given, it is len(x) / 10 rounded down. Differences that involve NaN are
    left out of the curve lengths. No units. A flat x (every curve length 0)
    gives NaN from log2(0), with numpy's warnings; main_fd with the reference
    missing-data rule returns NaN first (_higuchi_curve_lengths).

    >fd_higuchi(np.sin(np.arange(1000) / 20), 6)
    1.0033
    """
    k_all, mean_curve_lengths = _higuchi_curve_lengths(x, kmax)
    return _higuchi_slope(k_all, mean_curve_lengths)


def higuchi_scales(kmax):
    """The scales k of fd_higuchi for its kmax, as floats: 1, 2, 3, 4, then
    floor(2 ** ((step + 5) / 4)) (5, 6, 8, 9, 11, ...), each at most kmax.
    utils.check_calculation_settings uses it to check params['FD']['qmax']."""
    # what value of k to compute
    # Past k = 4 the scales grow roughly geometrically (5, 6, 8, 9, 11, ...),
    # so they spread evenly on the log-log plot below.
    k_step = 1
    k_all = np.empty(0)
    candidate_k = 0

    while candidate_k < kmax:
        if k_step <= 4:
            candidate_k = k_step
        else:
            candidate_k = np.floor(2 ** ((k_step + 5) / 4))

        if candidate_k <= kmax:
            k_all = np.append(k_all, candidate_k)
        k_step = k_step + 1
    return k_all


def _higuchi_curve_lengths(x, kmax="Nope"):
    """The scales k and the mean curve length at each, of fd_higuchi."""
    sample_count = len(x)
    if kmax == "Nope":
        kmax = int(np.floor(len(x) / 10))

    k_all = higuchi_scales(kmax)

    """
    ---------------------------------------------------------------------
    curve length for each vector:
    ---------------------------------------------------------------------
    """

    # k (scale) and m (start offset) follow Higuchi's notation [1].
    k_position = 0
    mean_curve_lengths = np.zeros(len(k_all))

    for k in k_all:
        curve_lengths = np.zeros(k.astype(int))
        for m in range(k.astype(int)):
            interval_indices = np.array(
                range(1, np.floor((sample_count - m - 1) / k).astype(int) + 1)
            )
            scale_factor = (sample_count - 1) / (
                np.floor((sample_count - m - 1) / k) * k
            )
            curve_lengths[m] = np.nansum(
                np.abs(
                    x[m + np.array(interval_indices) * k.astype(int)]
                    - x[m + (interval_indices - 1) * k.astype(int)]
                )
            ) * (scale_factor / k)

        mean_curve_lengths[k_position] = np.nanmean(curve_lengths)
        k_position += 1

    return k_all, mean_curve_lengths


def _higuchi_slope(k_all, mean_curve_lengths):
    """fd_higuchi from its scales and mean curve lengths."""
    """
    -------------------------------------------------------------------
     form log-log plot of scale v. curve length
    -------------------------------------------------------------------
    """

    log_k = np.log2(k_all)
    log_curve_length = np.log2(mean_curve_lengths)
    line_coefficients = np.polyfit(log_k, log_curve_length, 1)
    fractal_dimension = -line_coefficients[0]

    # y_fit = line_coefficients[0]*log_k + line_coefficients[1]
    # y_residuals = log_curve_length - y_fit
    # r2 = 1 - np.sum(y_residuals**2) / ((sample_count-1) * np.var(log_curve_length))

    # return fractal_dimension, r2, k_all, mean_curve_lengths
    return fractal_dimension


def fd_katz(x, dum=0):

    """Pass in an array or list and return how rough or complex the signal is
    (Katz fractal dimension, [2] in main_fd). Each sample step counts as 1
    unit of distance, so the result changes with the amplitude scale. The
    second argument is ignored; it lets main_fd call both methods the same
    way. Any NaN gives NaN. No units. A denominator of 0 (e.g. [0, 5, 0])
    gives infinity, with numpy's warning; main_fd with the reference
    missing-data rule gives NaN (utils.safe_divide).

    >fd_katz([3,7,8,9,1])
    2.3875
    """
    numerator, denominator = _katz_terms(x)
    return numerator / denominator


def _katz_terms(x):
    """The numerator and the denominator of fd_katz."""
    N = len(x)
    p = N - 1

    # 1. line-length
    L = np.empty(N - 1)
    for n in range(N - 1):
        L[n] = np.sqrt(1 + (x[n] - x[n + 1]) ** 2)

    L = np.sum(L)

    # 2. maximum distance
    d = np.zeros(p)
    for n in range(N - 1):
        d[n] = np.sqrt((n + 1) ** 2 + (x[0] - x[n + 1]) ** 2)

    d = np.max(d)

    return np.log(p), (np.log(d / L) + np.log(p))


def _band_fd(feat_name, band_samples, params):
    """main_fd's value of feat_name ('fd_higuchi' or 'fd_katz') for one band.
    With the reference missing-data rule (NEURAL_parameters.undefined_as_nan),
    as neural_eeg_features 0.6.1 (fractal.py): Higuchi NaN when a mean curve
    length is not finite or not above 0 (a flat band), Katz NaN when its
    denominator is 0 (its _numeric.divide), without warnings. Otherwise the
    same expressions; with 'original' exactly as before."""
    if feat_name == "fd_higuchi":
        if not NEURAL_parameters.undefined_as_nan(params):
            return fd_higuchi(band_samples, params["qmax"])
        k_all, lengths = _higuchi_curve_lengths(band_samples, params["qmax"])
        if not np.isfinite(lengths).all() or (lengths <= 0).any():
            return np.nan
        return _higuchi_slope(k_all, lengths)
    if feat_name == "fd_katz":
        if not NEURAL_parameters.undefined_as_nan(params):
            return fd_katz(band_samples)
        return utils.safe_divide(*_katz_terms(band_samples))
    raise ValueError("Feature function not found: %s" % feat_name)


def main_fd(x, fs, feat_name="fd_higuchi", params=None, filtered=None):
    """Return the fractal dimension (FD) of a signal for each frequency band.

    Syntax: band_features = main_fd(x, fs, feat_name, params, filtered)

    Inputs:
        x          - epoch of EEG data (1-D array of N samples)
        fs         - sampling frequency (in Hz)
        feat_name  - 'FD' (the name in FEATURE_SET_ALL, NEURAL_parameters.py)
                     uses params['method']: 'higuchi' or 'katz' (missing
                     or None means 'higuchi'); 'fd_higuchi' (default) or
                     'fd_katz' choose directly
        params     - FD settings (dictionary); None or empty uses the NEURAL
                     defaults (NEURAL_parameters.group_settings). Reads
                     'freq_bands', 'FILTER_RULE' (NEURAL_parameters.filter_rule;
                     none: 'reference'), 'MISSING_DATA_RULE' (see below),
                     with the original filter rule
                     'FILTER_REPLACE_ARTEFACTS', 'qmax' (kmax, read only for
                     fd_higuchi) and, for 'FD', 'method'
        filtered   - with params['FILTER_RULE'] = 'reference' only: the band
                     filtered samples of this epoch, one array per band (row of
                     'freq_bands'), cut from the filtered whole recording
                     (generate_all_features does this). None: x is taken for
                     the whole recording and filtered here
                     (utils.bandpass_bands). Ignored with the original rule.

    Outputs:
        band_features  - fractal dimension for each frequency band
                         (one value if 'freq_bands' is empty)

    Note: as in MATLAB fd_features.m, each row of 'freq_bands' is one band,
    with column 0 as the low and column 1 as the high cutoff; a single
    [low, high] pair (default 0.5-30 Hz) is one band. Every band is filtered
    from the original x. Empty 'freq_bands' gives one value from the
    unfiltered x.
    main_fd accepts any of these shapes; generate_all_features' column
    naming (generate_all_features.feature_band_edges) supports a flat list
    (a [low, high] pair, or a longer list such as [0.5, 4, 30], which works
    but uses only its first two values) or a list of one or more
    [low, high] bands; it fails for [].
    A missing or None params['method'] selects Higuchi, as main_fd did
    before it read 'method'. Results can still differ from that older code
    where the band handling changed (e.g. 4 bands now give 4 values, not 2).
    'method' must otherwise be the string 'higuchi' or 'katz'; any other
    value or type (array, list, number) raises ValueError (MATLAB's
    otherwise-branch was not run, so it is not matched).
    Missing samples, params['MISSING_DATA_RULE'] (NEURAL_parameters.
    missing_data_rule; none: 'reference'): with 'reference', any non-finite
    sample of x gives NaN for every band, as neural_eeg_features 0.6.1. With
    'original', NaN samples are not removed: NaNs left after filtering are
    skipped by fd_higuchi and make fd_katz return NaN; with the original
    filter rule, the 'zeros' and interpolation modes fill gaps during
    filtering. The reference filter (utils.bandpass_recording) restores
    every NaN.

    Example:
        from NEURAL_py_EEG import utils
        from NEURAL_py_EEG import fd_features

        Fs = 64
        data_st = utils.gen_test_EEGdata(32, Fs, 1)
        x = data_st['eeg_data'][data_st['ch_labels'][0]].values

        featx = fd_features.main_fd(x, Fs)

    [1] T Higuchi, "Approach to an irregular time series on the basis of the
    fractal theory," Phys. D Nonlinear Phenom., vol. 31, pp. 277-283, 1988.

    [2] MJ Katz, Fractals and the analysis of waveforms. Computers in Biology
    and Medicine, vol. 18, no. 3, pp. 145-156. 1988
    """
    if params is None:
        params = NEURAL_parameters.NEURAL_parameters()
        if "FD" in params:
            params = NEURAL_parameters.group_settings(params, "FD")
        else:
            raise ValueError("No default parameters found")
    elif len(params) == 0:
        params = NEURAL_parameters.NEURAL_parameters()
        if "FD" in params:
            params = NEURAL_parameters.group_settings(params, "FD")
        else:
            raise ValueError("No default parameters found")

    params, fs = NEURAL_parameters.plain_settings(params), NEURAL_parameters.plain_number(fs)

    # As in MATLAB, the generic name 'FD' takes its method from the settings.
    if feat_name == "FD":
        # Missing or None means Higuchi, as before 'method' was read.
        # Only None or a str: == on an array or list would not give a plain bool.
        method = params.get("method")
        if method is None or (isinstance(method, str) and method == "higuchi"):
            feat_name = "fd_higuchi"
        elif isinstance(method, str) and method == "katz":
            feat_name = "fd_katz"
        else:
            raise ValueError(
                "Unknown FD method: %r (use 'higuchi' or 'katz')" % (method,)
            )

    # One band per row, like MATLAB's size(freq_bands, 1): a flat list is one
    # row, and only its first two numbers are used as cutoffs.
    frequency_bands = np.atleast_2d(np.array(params["freq_bands"]))
    band_count = frequency_bands.shape[0]
    if frequency_bands.size == 0:
        band_count = 1

    # The reference missing-data rule (params['MISSING_DATA_RULE']; none:
    # 'reference'): any non-finite sample of x makes every band NaN, as
    # neural_eeg_features 0.6.1 (fractal.py: higuchi_fd and katz_fd). Before
    # the NaN the bands are checked (utils.check_feature_settings), so an
    # unusable band raises as on complete samples.
    any_gap = NEURAL_parameters.missing_data_rule(params) == "reference" and not np.isfinite(
        np.asarray(x, dtype=float)).all()

    if NEURAL_parameters.filter_rule(params) == "reference" and frequency_bands.size > 0:
        bands = utils.filter_bands(params["freq_bands"])
        if filtered is None:
            filtered = utils.bandpass_bands(x, fs, bands, "FD freq_bands", "x")
        if any_gap:
            utils.check_feature_settings(feat_name, params, fs, len(x))
            return np.full(len(bands), np.nan)
        band_features = np.empty(len(bands))
        for band_index in range(len(bands)):
            band_samples = np.array(filtered[band_index], dtype=float)
            try:
                band_features[band_index] = _band_fd(feat_name, band_samples, params)
            except Exception as error:
                raise utils.feature_error(feat_name, error) from error
        return band_features

    if any_gap:
        utils.check_feature_settings(feat_name, params, fs, len(x))
        return np.full(band_count, np.nan)
    band_features = np.empty(band_count)
    for band_index in range(band_count):
        # Filters can fill NaN gaps in place, so each band starts from a fresh
        # copy of x: bands stay independent and the caller's x is unchanged.
        band_samples = x.copy()
        if frequency_bands.size > 0:
            low_cutoff = frequency_bands[band_index, 0]
            high_cutoff = frequency_bands[band_index, 1]
            # The filter API expects the upper cutoff before the lower cutoff.
            band_samples, ignored_nan_indices = utils.filter_butterworth_withnans(
                band_samples,
                fs,
                high_cutoff,
                low_cutoff,
                5,
                params["FILTER_REPLACE_ARTEFACTS"],
            )

        try:
            # Only Higuchi takes kmax; Katz gets x alone (MATLAB line 71).
            band_features[band_index] = _band_fd(feat_name, band_samples, params)
        except Exception as error:
            raise utils.feature_error(feat_name, error) from error

    return band_features
