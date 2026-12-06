# Author:       Brian Murphy
# Date started: 30/01/2020
# Last updated: <25/07/2022 16:40:13 (BrianM)>

import re

import numpy as np
from NEURAL_py_EEG import spectral_features
import warnings
from NEURAL_py_EEG import utils
from scipy import signal
from scipy import stats
from NEURAL_py_EEG import NEURAL_parameters
import matplotlib as plt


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


def check_connectivity_windows(feat_name, params_st, Fs):
    """Raise ValueError naming params['connectivity']['L_window'] or ['overlap']
    unless the windows are usable (NEURAL_parameters.check_windows), for the
    features that use them (uses_windows). generate_all_features and
    main_connectivity call it before any spectrum is computed."""
    if uses_windows(feat_name, params_st):
        NEURAL_parameters.check_windows(params_st, "connectivity", Fs)


def uses_windows(feat_name, params_st):
    """True if the connectivity feature feat_name is made from windows:
    connectivity_coh_mean, and connectivity_BSI unless 'method' is
    'periodogram' (connectivity_corr never is)."""
    return feat_name == "connectivity_coh_mean" or (feat_name == "connectivity_BSI"
                                                    and params_st["method"].lower() != "periodogram")


def check_connectivity_fft_length(feat_name, params_st, Fs):
    """Raise ValueError naming params['connectivity']['n_fft'] unless it can be
    used for the connectivity feature feat_name, with the limits of
    neural_eeg_features 0.6.1 (config._fft_size and spectral.stft), as
    spectral_features.check_fft_length: None (an FFT as long as the window, the
    original NEURAL) or a whole number of at least 2 and, for the features that
    use windows, at least the window length in samples. A missing 'n_fft' is
    None. generate_all_features and main_connectivity call it before any
    spectrum is computed."""
    spectral_features.check_group_fft_length(feat_name, params_st, "connectivity",
                                             uses_windows(feat_name, params_st), Fs)


def coherence_window_count(n, Fs, params_st):
    """The number of windows that n samples give in the spectra of the
    coherence, as neural_eeg_features 0.6.1 counts them for its analytic
    threshold (connectivity.coherence_spectrum, lines 103-105). It is that of
    gen_STFT with the reference hop rule, except that a signal shorter than
    the window counts 0 or less (gen_STFT repeats it to fill one window). n is
    converted to a Python int: n - size would wrap in an unsigned NumPy type."""
    n = int(NEURAL_parameters.plain_number(n))
    size = int(NEURAL_parameters.plain_number(params_st["L_window"]) * NEURAL_parameters.plain_number(Fs))
    overlap = 0 if params_st["method"].lower() == "bartlett-psd" else params_st["overlap"]
    return (n - size) // utils.hop_length(size, overlap, "spectral") + 1


def gen_cross_spectrum(x, y, Fs, param_st):
    """

    gen_cross_spectrum: cross-spectrums

    Syntax:
        [pxy,Nfreq,f_scale,fp] = connectivity_features.gen_cross_spectrum(x,y,Fs,param_st)

    Inputs:
        x,y,Fs,param_st -

    Outputs:
        [pxy,Nfreq,f_scale,fp]

    Example:

    """
    Fs = NEURAL_parameters.plain_number(Fs)
    L_window = param_st["L_window"]
    window_type = param_st["window_type"]
    overlap = param_st["overlap"]
    # freq_bands = param_st['freq_bands']
    spec_method = param_st["method"]

    # remove nans
    # pandas 3 may give read-only arrays; copy before the original assignment.
    # It does nothing without NaN and raises with NaN.
    x = x.copy()
    x[np.isnan(x)] = []
    if spec_method.lower() == "bartlett-psd":
        # ---------------------------------------------------------------------
        # Bartlett PSD: same as Welch with 0 % overlap and rectangular window
        # ---------------------------------------------------------------------
        window_type = "rect"
        overlap = 0

        spec_method = "psd"

    # ---------------------------------------------------------------------
    # Welch cross - PSD
    # ---------------------------------------------------------------------
    # (the FFT length 'n_fft' and the hop rule as in gen_spectrum)
    hop_rule = NEURAL_parameters.hop_rule(param_st)
    S_x, Nfreq, f_scale, win_epoch = spectral_features.gen_STFT(
        x, L_window, window_type, overlap, Fs, 1, n_fft=param_st.get("n_fft"), hop_rule=hop_rule
    )
    S_y, Nfreq, f_scale, win_epoch = spectral_features.gen_STFT(
        y, L_window, window_type, overlap, Fs, 1, n_fft=param_st.get("n_fft"), hop_rule=hop_rule
    )

    S_xy = S_x * np.conjugate(S_y)  # check this

    if spec_method.lower() == "psd":
        # ---------------------------------------------------------------
        # Mean for Welch PSD
        # ---------------------------------------------------------------
        pxy = np.nanmean(S_xy, axis=0)  # Check this
    elif spec_method.lower() == "robust-psd":
        # ---------------------------------------------------------------
        # Mean for Welch PSD
        # ---------------------------------------------------------------
        pxy = np.nanmedian(S_xy, axis=0)  # Check this

    else:
        raise ValueError(
            "Unknown cross-spectral method %s - check spelling" % spec_method
        )

    # normalise (so similar to Welch's PSD)
    E_win = np.sum(np.abs(win_epoch) ** 2) / Nfreq
    pxy = pxy / (Nfreq * E_win * Fs)

    N = len(pxy)
    f_scale = Nfreq / Fs

    fp = np.array(range(N)) / f_scale

    return pxy, Nfreq, f_scale, fp


def gen_coherence(x, y, Fs, param_st):
    """
    ---------------------------------------------------------------------
     generate coherence (magnitude only) between x and y
    ---------------------------------------------------------------------
    :param x:
    :param y:
    :param Fs:
    :param param_st:
    :return: c, pxx, pyy, f_scale, fp
    """
    return _coherence(x, y, Fs, param_st)[:5]


def _coherence(x, y, Fs, param_st):
    """gen_coherence, also returning the FFT length Nfreq (from
    gen_cross_spectrum) as a sixth value, for band_bins."""
    pxx = spectral_features.gen_spectrum(x, Fs, param_st, total_band=False)[0]
    pyy = spectral_features.gen_spectrum(y, Fs, param_st, total_band=False)[0]
    pxy, Nfreq, f_scale, fp = gen_cross_spectrum(x, y, Fs, param_st)

    # Where pxx * pyy is 0 (e.g. an all-zero input) the coherence is NaN (0/0)
    # or inf, as before, but without numpy's RuntimeWarning. With the reference
    # missing-data rule (NEURAL_parameters.undefined_as_nan) it is NaN wherever
    # pxx * pyy is not above 0, as neural_eeg_features 0.6.1
    # (connectivity._raw_coherence); elsewhere the same values.
    with np.errstate(divide="ignore", invalid="ignore"):
        c = (np.abs(pxy) ** 2) / (pxx * pyy)
    if NEURAL_parameters.undefined_as_nan(param_st):
        c = np.where(pxx * pyy > 0, c, np.nan)
    return c, pxx, pyy, f_scale, fp, Nfreq


def rand_phase(x, N_iter=1):
    """

    Syntax: y = connectivity_features.rand_phase(x, N_iter)

    Inputs:
        x      - input signal, length-N
        N_iter - number of random signals required

    Outputs:
        y - output signal, same amplitude spectrum but with random phase
            (size N_iter x N)

    Example:
        import numpy as np
        import connectivity_features
        import matplotlib.pyplot as plt

        N = 1000
        N_iter = 500
        x = np.random.randn(N)
        y = connectivity_features.rand_phase(x, N_iter)

        plt.figure(1)
        plt.subplot(2, 1, 1)
        plt.plot(x)
        plt.subplot(2, 1, 2)
        plt.plot(y[1, :])
        plt.show()


    rand_phase: randomize phase (of FFT) for real-valued signal

    :param x: Input signal of length N
    :param N_iter: Number of random signals required
    :return: y - output signal, same amplitude spectrum but with random phase (size N_iter x N
    """
    if len(x) == 1:
        x = x.transpose()

    N = len(x)  # check
    Nh = np.floor(N / 2).astype(int)

    X = np.fft.fft(x)

    # ---------------------------------------------------------------------
    # 1. generate random phase
    # ---------------------------------------------------------------------
    # np.random.seed(ttt)
    if N % 2 == 1:
        rphase = np.array(-np.pi + 2 * np.pi * np.random.uniform(0, 1, [N_iter, Nh]))
        rphase = np.hstack([np.zeros([N_iter, 1]), rphase[:, :], -rphase[:, ::-1]])
    else:
        rphase = np.array(
            -np.pi + 2 * np.pi * np.random.uniform(0, 1, [N_iter, Nh - 1])
        )
        # rand is to be flipped.
        # rphase = np.array(-np.pi + 2 * np.pi * np.random.uniform(0, 1, [Nh-1, N_iter]))  # Note: to replicate MATLAB
        # rphase = np.transpose(rphase)
        rphase = np.hstack(
            [np.zeros([N_iter, 1]), rphase, np.zeros([N_iter, 1]), -rphase[:, ::-1]]
        )

    # ---------------------------------------------------------------------
    # apply to spectrum and FFT back to time domain:
    # ---------------------------------------------------------------------

    if N_iter > 1:
        Y = np.empty([N_iter, len(X)]).astype(complex)
        for i in range(N_iter):
            for j in range(len(X)):
                Y[i, j] = np.exp(complex(0, rphase[i, j])) * np.abs(X[j])

    else:
        Y = np.empty(len(X)).astype(complex)
        for j in range(len(X)):
            Y[j] = np.abs(X[j]) * np.exp(complex(0, rphase[j]))

    y = np.real(np.fft.ifft(Y, axis=1))

    return y


def connectivity_BSI(
    x,
    Fs,
    params_st,
    N_channels,
    ileft,
    iright,
    ipairs,
    N_freq_bands,
    freq_bands,
    feat_name,
):
    """
    ---------------------------------------------------------------------
     brain sysmetry index (revised version, Van Putten, 2007)

     van Putten, MJAM (2007). The revised brain symmetry index. Clinical
     Neurophysiology, 118(11), 2362â€“2367. http://doi.org/10.1016/j.clinph.2007.07.019
    ---------------------------------------------------------------------
    :param feat_name:
    :param freq_bands:
    :param N_freq_bands:
    :param ipairs:
    :param iright:
    :param ileft:
    :param N_channels:
    :param x: input epoch
    :param Fs: sampling frequency
    :param params_st: parameters
    :return:
    """

    # a) PSD estimate (Welch's periodogram)
    x_epoch = np.zeros([len(x)])
    X = np.zeros([N_channels, len(x_epoch)])
    for k in range(N_channels):
        x_epoch = x[k, :]
        x_epoch = np.delete(x_epoch, np.where(np.isnan(x_epoch))[0])

        tmp, dum, f_scale, Nfreq, fp = spectral_features.gen_spectrum(
            x_epoch, Fs, params_st, 1, total_band=False
        )
        if k == 0:
            X = np.zeros([N_channels, len(tmp)])
        X[k, :] = tmp

    dum, N = X.shape  # Double check this

    if len(ileft) > 1:
        X_left = np.nanmean(
            X[ipairs[0, :].astype(int), :], axis=0
        )  # Check what the 1 does
        X_right = np.nanmean(X[ipairs[1, :].astype(int), :], axis=0)  # Again check
    else:
        # One left channel: use it and its paired right channel as 1-D spectra,
        # so ibandpass indexes frequencies, as with the row vector X(ileft, :)
        # in MATLAB connectivity_features.m:119. X[ileft, :] kept a channel
        # axis of length 1, so ibandpass indexed channels: IndexError for any
        # band past the 0 Hz bin.
        # The only case where a value computed before changes: the old code
        # avoided the crash only when every band's bin indices (ibandpass,
        # after clipping) were just index 0, for any spectral method (e.g.
        # bands below 0.125 Hz with the default method). Index 0 then picked
        # the whole channel row, so it returned the BSI averaged over the
        # whole spectrum instead of the band, against the first right channel
        # in label order (not necessarily the pair). That value was wrong;
        # this is the band's value.
        # Deliberate difference from MATLAB: with 2+ right channels, X(iright, :)
        # (line 120) is a matrix and X_right(ibandpass) (line 150) indexes it
        # column-major, interleaving the right channels. Here the matched pair
        # is used; which is intended is an open question for the maintainer.
        X_left = X[ipairs[0, 0], :]
        X_right = X[ipairs[1, 0], :]

    featx = np.zeros(N_freq_bands)
    for n in range(N_freq_bands):
        ibandpass = spectral_features.band_bins(freq_bands[n][0], freq_bands[n][1], Nfreq, Fs)
        if ibandpass.size == 0:
            featx[n] = np.nan  # a band with no bins (as neural_eeg_features 0.6.1)
            continue

        if NEURAL_parameters.undefined_as_nan(params_st):
            # The reference missing-data rule: NaN where left + right is not
            # above 0 (no power on either side), left out of the band's mean,
            # and NaN without warnings if no bin is left, as
            # neural_eeg_features 0.6.1 (connectivity.py); elsewhere the
            # same values.
            left, right = X_left[ibandpass], X_right[ibandpass]
            denominator = left + right
            valid = denominator > 0
            ratio = np.full(ibandpass.size, np.nan)
            ratio[valid] = np.abs((left[valid] - right[valid]) / denominator[valid])
            featx[n] = np.nanmean(ratio) if valid.any() else np.nan
            continue

        featx[n] = np.nanmean(
            np.abs(
                (X_left[ibandpass] - X_right[ibandpass])
                / (X_left[ibandpass] + X_right[ibandpass])
            )
        )

    return featx


def connectivity_coh(
    x,
    Fs,
    params_st,
    N_channels,
    ileft,
    iright,
    ipairs,
    N_freq_bands,
    freq_bands,
    feat_name,
):
    """
    ---------------------------------------------------------------------
     coherence (using Welch's PSD)
    ---------------------------------------------------------------------
    With the 'analytic' threshold, coherence below 1 - alpha ** (1 / (L - 1)) is
    set to 0, L being the number of windows, for the Welch and the Bartlett PSD
    alike (coherence_window_count, as neural_eeg_features 0.6.1). With
    params['HOP_RULE'] = 'original', L is the original NEURAL's nominal number,
    floor(samples / (Fs * L_window)), for either PSD. The original used the
    analytic threshold only with the Bartlett PSD, to which it switched from
    the Welch PSD.

    :param x:
    :param Fs:
    :param params_st:
    :param N_channels:
    :param ileft:
    :param iright:
    :param ipairs:
    :param N_freq_bands:
    :param freq_bands:
    :return:
    """
    params_st, Fs = dict(NEURAL_parameters.plain_settings(params_st)), NEURAL_parameters.plain_number(Fs)

    # check to see if using the right PSD estimate
    # (only 'PSD' or 'bartlett-PSD' allowed; upper or lower case, as in gen_spectrum)
    if params_st["method"].lower() in ("periodogram", "robust-psd"):
        print("----------- -WARNING- ------------\n")
        print("Must use averaging PSD estimate (e.g. Welch PSD) for coherence.\n")
        print('To do so, set: feat_params_st.connectivity.method="PSD"\n')
        print("in " "NEURAL_parameters.py" " file.\n")

        if params_st["coherence_zero_level"].lower() == "analytic":
            params_st["method"] = "bartlett-PSD"

            warnings.warn(
                "Forcing PSD method for connectivity analysis to Bartlett PSD",
                DeprecationWarning,
            )

        else:
            warnings.warn(
                "Forcing PSD method for connectivity analysis to Welch PSD \
            (may need to adjust window type, window size, and overlap.)",
                DeprecationWarning,
            )

            params_st["method"] = "PSD"
        print("------------------------------------------------------------------")

    # PSD and x-PSD
    dum, N_pairs = ipairs.shape
    featx_pairs = np.empty([N_freq_bands, N_pairs])
    featx_pairs.fill(np.nan)

    coh = np.zeros([N_pairs, 1])

    for p in range(N_pairs):
        x1 = x[ipairs[0, p].astype(int), :]
        x2 = x[ipairs[1, p].astype(int), :]
        x1 = np.delete(x1, np.where(np.isnan(x1))[0])
        x2 = np.delete(x2, np.where(np.isnan(x2))[0])

        # 1) estimage the coherence function
        c, pxx, pyy, f_scale, fp, Nfreq = _coherence(
            x1, x2, Fs, params_st
        )  # Check size of coh
        if p == 0:
            coh = np.empty([N_pairs, len(c)])
        coh[p, :] = c

        # the bins of each band (Nfreq is the exact FFT length from
        # gen_cross_spectrum); if no band has a bin the result is NaN, without
        # computing a threshold (as neural_eeg_features 0.6.1)
        bins_per_band = [spectral_features.band_bins(freq_bands[n][0], freq_bands[n][1], Nfreq, Fs)
                         for n in range(N_freq_bands)]
        if not any(bins.size for bins in bins_per_band):
            return np.full(N_freq_bands, np.nan)

        # 2) if estimating a zero-level threshold for the coherence:
        if params_st["coherence_zero_level"] == "surr":
            # ---------------------------------------------------------------------
            # if generating a null-hypothesis distribution from surrogate data:
            # ---------------------------------------------------------------------

            L_surr = params_st["coherence_surr_iter"]

            # Generate surrogate signals
            x1_surr = rand_phase(x1, L_surr)
            x2_surr = rand_phase(x2, L_surr)

            coh_sur = []  # to suppress warning
            for m in range(L_surr):
                c_sur, dum, dum, dum, dum = gen_coherence(
                    x1_surr[m, :], x2_surr[m, :], Fs, params_st
                )
                if m == 0:
                    coh_sur = np.empty([L_surr, len(c_sur)])
                coh_sur[m, :] = c_sur

            # estimating frequency-dependent threshold at p < Î± level of significance
            coh_threshold = np.empty([1, len(c_sur)])
            for c in range(len(c_sur)):
                coh_threshold[:, c] = mat_percentile(
                    coh_sur[:, c], 100 * (1 - params_st["coherence_zero_alpha"])
                )

        elif params_st["coherence_zero_level"] == "analytic":
            # ---------------------------------------------------------------------
            # or if using an analytic method
            # ---------------------------------------------------------------------
            if NEURAL_parameters.hop_rule(params_st) == "original":
                # the nominal number of segments (no overlap), whatever the PSD
                L = np.floor(len(x1) / (Fs * params_st["L_window"]))

                coh_threshold = 1 - (params_st["coherence_zero_alpha"]) ** (1 / (L - 1))
            else:
                # The actual number of windows, and NaN for the pair if there
                # are fewer than two, as neural_eeg_features 0.6.1 (its
                # connectivity.py, lines 103-108). There both channels have the
                # same length, as here with the reference missing-data rule
                # (main_connectivity leaves out a pair with missing samples);
                # with the original rule, which removes the NaN from each
                # channel, the shorter one counts.
                count = coherence_window_count(min(len(x1), len(x2)), Fs, params_st)
                if count < 2:
                    continue
                coh_threshold = np.float64(1 - params_st["coherence_zero_alpha"] ** (1 / (count - 1)))

        elif params_st["coherence_zero_level"].lower() == "":
            # No threshold, as neural_eeg_features 0.6.1's threshold 'none'
            # (before, '.lower' was compared without being called, so '' failed
            # wherever a coherence was computed). With the reference hop rule a
            # pair with fewer than two windows is NaN, as there
            # (connectivity._raw_coherence), and as with 'analytic' above.
            if NEURAL_parameters.hop_rule(params_st) == "reference" and coherence_window_count(
                    min(len(x1), len(x2)), Fs, params_st) < 2:
                continue
            coh_threshold = np.array([])
        else:
            raise ValueError(
                "unknown option for 'coherence_zero_level'; see NEURAL_parameters.py for details"
            )

        # 3) threshold

        if coh_threshold.size != 0:
            coh[p, coh[p, :] < coh_threshold] = 0  # Check this

        # compute the mean coherence for each frequency band (the max and
        # max-frequency features were removed to match neural_eeg_features 0.6.1);
        # a band with no bins, or only NaN coherence (e.g. an all-zero input),
        # stays NaN without numpy's "Mean of empty slice" warning
        for n, ibandpass in enumerate(bins_per_band):
            values = coh[p, ibandpass]
            if values.size == 0 or np.isnan(values).all():
                continue

            if feat_name == "connectivity_coh_mean":
                featx_pairs[n, p] = np.nanmean(values)

    # median over pairs; a band with no value in any pair is NaN (without
    # numpy's "All-NaN slice encountered" warning)
    featx = np.full(N_freq_bands, np.nan)
    has_value = ~np.isnan(featx_pairs).all(axis=1)
    if has_value.any():
        featx[has_value] = np.nanmedian(featx_pairs[has_value, :], 1)  # compare this
    return featx


def envelope_correlation(env1, env2, params_st):
    """The Pearson correlation of two envelopes. With the reference
    missing-data rule (NEURAL_parameters.undefined_as_nan) as
    neural_eeg_features 0.6.1's connectivity.envelope_correlation: the dot
    product of the two envelopes minus their means over the product of their
    norms, clipped to [-1, 1]; NaN when that product is 0 (a flat channel).
    No warnings (scipy.stats.pearsonr warns for a nearly constant envelope,
    e.g. a constant channel after the band-pass filter); on 4,000 random
    epoch bands the two differ by at most 5.6e-16. With 'original'
    scipy.stats.pearsonr, as before."""
    if NEURAL_parameters.undefined_as_nan(params_st):
        left, right = env1 - env1.mean(), env2 - env2.mean()
        denominator = np.linalg.norm(left) * np.linalg.norm(right)
        if denominator == 0:
            return np.nan
        return float(np.clip(left @ right / denominator, -1, 1))
    return stats.pearsonr(env1, env2)[0]


def median_over_pairs(values, params_st):
    """The median of the pairs' correlations, np.nanmedian as before. With the
    reference missing-data rule (NEURAL_parameters.undefined_as_nan) of the
    finite values (utils.finite_median, the same value), NaN without numpy's
    warning when no pair has one (every pair flat), as neural_eeg_features
    0.6.1 (_numeric.median)."""
    if NEURAL_parameters.undefined_as_nan(params_st):
        return utils.finite_median(values)
    return np.nanmedian(values)


def connectivity_corr(
    x,
    Fs,
    params_st,
    N_channels,
    ileft,
    iright,
    ipairs,
    N_freq_bands,
    freq_bands,
    feat_name,
    filtered=None,
):
    """
    ---------------------------------------------------------------------
     cross-correlation (Pearson)
    ---------------------------------------------------------------------
    Pearson correlation of the squared Hilbert envelopes of each pair, per
    band, without the samples that are NaN in either channel; the median
    over the pairs. The band filter: params_st['FILTER_RULE'] (none:
    'reference'). 'reference': that of neural_eeg_features 0.6.1
    (utils.bandpass_recording): filtered, the band filtered samples of this
    epoch, [band][channel] arrays cut from the filtered whole recordings
    (generate_all_features gives them); None: each row of x is taken for the
    whole recording of its channel and filtered here. 'original': each epoch
    on its own (utils.filter_butterworth_withnans, order 5, with
    'FILTER_REPLACE_ARTEFACTS'); filtered is ignored.

    :param x:
    :param Fs:
    :param params_st:
    :param N_channels:
    :param ileft:
    :param iright:
    :param ipairs:
    :param N_freq_bands:
    :param freq_bands:
    :param feat_name:
    :param filtered: see above
    :return:
    """
    if NEURAL_parameters.filter_rule(params_st) == "reference":
        if filtered is None:
            # called directly: the checks of main_connectivity (channels named
            # by their row, as there are no labels here), then the filter
            bands = [(freq_bands[n][0], freq_bands[n][1]) for n in range(N_freq_bands)]
            utils.check_bandpass(bands, Fs, x.shape[1], "connectivity freq_bands")
            for p in range(N_channels):
                utils.check_finite_samples(x[p, :], p)
            filtered = [[utils.bandpass_recording(x[p, :], Fs, low, high) for p in range(N_channels)]
                        for low, high in bands]
        dum, N_pairs = ipairs.shape
        featx = np.empty(N_freq_bands)
        for n in range(N_freq_bands):
            x_filt = np.array([np.asarray(filtered[n][p], dtype=float) for p in range(N_channels)])
            inans = {p: np.flatnonzero(np.isnan(x_filt[p, :])) for p in range(N_channels)}

            cc_pairs = np.empty(N_pairs)
            cc_pairs.fill(np.nan)

            for p in range(N_pairs):
                all_inans = np.unique(
                    np.hstack(
                        [inans[ipairs[0, p].astype(int)], inans[ipairs[1, p].astype(int)]]
                    )
                )

                x1 = x_filt[ipairs[0, p].astype(int), :]
                x2 = x_filt[ipairs[1, p].astype(int), :]
                if all_inans.size != 0:
                    x1 = np.delete(x1, all_inans)
                    x2 = np.delete(x2, all_inans)

                env1 = np.abs(signal.hilbert(x1)) ** 2
                env2 = np.abs(signal.hilbert(x2)) ** 2

                cc_pairs[p] = envelope_correlation(env1, env2, params_st)

            featx[n] = median_over_pairs(cc_pairs, params_st)

        return featx

    x_orig = x.copy()
    dum, N_pairs = ipairs.shape
    featx = np.empty(N_freq_bands)
    for n in range(N_freq_bands):
        inans = dict()
        x_filt = np.empty([N_channels, x.shape[1]])
        for p in range(N_channels):
            x_filt[p, :], inans[p] = utils.filter_butterworth_withnans(
                x_orig[p, :],
                Fs,
                freq_bands[n][1],
                freq_bands[n][0],
                5,
                params_st["FILTER_REPLACE_ARTEFACTS"],
            )
            x_orig = x.copy()

        cc_pairs = np.empty(N_pairs)
        cc_pairs.fill(np.nan)

        for p in range(N_pairs):
            all_inans = np.unique(
                np.hstack(
                    [inans[ipairs[0, p].astype(int)], inans[ipairs[1, p].astype(int)]]
                )
            )

            x1 = x_filt[ipairs[0, p].astype(int), :]
            x2 = x_filt[ipairs[1, p].astype(int), :]
            if all_inans.size != 0:
                x1 = np.delete(x1, all_inans)
                x2 = np.delete(x2, all_inans)

            env1 = np.abs(signal.hilbert(x1)) ** 2
            env2 = np.abs(signal.hilbert(x2)) ** 2

            cc_pairs[p] = envelope_correlation(env1, env2, params_st)

        featx[n] = median_over_pairs(cc_pairs, params_st)

    return featx


def channel_hemispheres(channels_all):
    """
    Syntax: ipairs = channel_hemisphere_pairs(channels_all)

    Inputs:
        channels_all - list of bipolar channel names
                         e.g. ['C3-O1','C4-O2', 'F3-C3', 'F4-C4']

    Outputs:
        ileft  - indices of the channels on left hemispheres
        iright - indices of the channels on right hemispheres

    Example:
        import utils
        import connectivity_features
        import numpy as np
        
        Fs = 64
        data_st = utils.gen_test_EEGdata(32, Fs, 1)
        channel_labels = np.array(data_st['ch_labels'])
        
        ileft, iright = connectivity_features.channel_hemispheres(channel_labels)

    """
    N_channels = len(channels_all)
    ileft = np.array([])
    iright = np.array([])
    for n in range(N_channels):
        cname = channels_all[n]
        M = len(cname)
        il = np.array([])
        ir = np.array([])
        for p in range(M):
            if str.isdigit(cname[p]):
                num = int(cname[p])
                if num % 2 == 1:
                    il = np.append(il, n)
                else:
                    ir = np.append(ir, n)

        if il.size != 0 and ir.size != 0:
            raise ValueError("both odd and even in channel: %s" % cname)

        if il.size != 0:
            ileft = np.append(ileft, n)
        elif ir.size != 0:
            iright = np.append(iright, n)
        else:
            warnings.warn("left or right channel:  %s ?" % cname, DeprecationWarning)

    return ileft.astype(int), iright.astype(int)


# noinspection SpellCheckingInspection
def channel_hemisphere_pairs(channel_labels):
    """
    Inputs:
        channel_labels - list of bipolar channel names
                         e.g. ['C3-O1','C4-O2', 'F3-C3', 'F4-C4']

    Outputs:
        ipairs - indices of the channel-pairs across hemispheres
                 e.g. 'C3-O1' is paired with 'C4-O2', 'F3-C3' paired with 'F4-C4'

    Example:
        import utils
        import connectivity_features
        import numpy as np
        Fs = 64
        data_st = utils.gen_test_EEGdata(32, Fs, 1)
        channel_labels = np.array(data_st['ch_labels'])

        ipairs = connectivity_features.channel_hemisphere_pairs(channel_labels)
        channel_labels[ipairs]

    channel_hemisphere_pairs: pair left/right channels

    Syntax: ipairs=channel_hemisphere_pairs(channel_labels)
    """
    DBverbose = 0
    # N = len(channel_labels)
    ileft, iright = channel_hemispheres(channel_labels)
    N_left = len(ileft)

    ipairs = np.empty([2, N_left])
    ipairs.fill(np.nan)
    [channel_labels[xx].upper() for xx in range(len(channel_labels))]

    for n in range(N_left):
        ipairs[0, n] = ileft[n]
        ch_left = channel_labels[ileft[n]].upper()

        # change numbers from odd to even
        ch_left_match = str.replace(
            str.replace(
                str.replace(str.replace(ch_left, "1", "2"), "3", "4"), "5", "6"
            ),
            "7",
            "8",
        )  # check this

        imatch = np.array([])
        for i in range(len(iright)):
            if channel_labels[iright[i]] == ch_left_match:
                imatch = np.array(i)
                break
        # and check for reversed order
        sep = str.find(ch_left_match, "-")
        ch1 = ch_left_match[:sep]
        ch2 = ch_left_match[sep + 1 :]
        ch_left_match_rv = ch2 + "-" + ch1

        imatch_rv = np.array([])
        for i in range(len(iright)):
            if channel_labels[iright[i]] == ch_left_match_rv:
                imatch_rv = np.array(i)
                break

        if imatch.size != 0:
            ipairs[1, n] = iright[imatch]
        elif imatch_rv.size != 0:
            ipairs[1, n] = iright[imatch_rv]
        else:
            ipairs[0:1, n] = np.nan
            if DBverbose:
                print("no matching pair for channel: %s\n" % ch_left)

        # if left / right side share common electrode (e.g.Cz),
        # then should ignore
        if ch1 in ch_left or ch2 in ch_left:
            ipairs[0:1, n] = np.nan

    irem = []
    for n in range(N_left):
        if np.isnan(ipairs[:, n]).any():
            irem.append(n)

    if len(irem) != 0:
        ipairs = np.delete(ipairs, irem, axis=1)
        if DBverbose:
            print(channel_labels[ipairs])

    return ipairs.astype(int)


# The separators of a bipolar label, in the order they are tried:
# neural_eeg_features 0.6.1's '-', then this NEURAL's own '_'
# (utils.set_bi_montage writes 'C3_O1').
PAIR_SEPARATORS = ("-", "_")


def _bipolar_parts(label):
    """(separator, [first, second]) of an upper-case, stripped label: the
    first separator of PAIR_SEPARATORS that splits it into exactly two
    parts; (None, None) if none does."""
    for separator in PAIR_SEPARATORS:
        parts = label.split(separator)
        if len(parts) == 2:
            return separator, parts
    return None, None


def infer_channel_pairs(channel_labels):
    """
    The left/right channel pairs of bipolar labels, as neural_eeg_features
    0.6.1 (connectivity.infer_channel_pairs), also with this NEURAL's '_'
    labels; used by main_connectivity with the reference missing-data rule
    (params['MISSING_DATA_RULE'] = 'reference', the default). With 'original',
    channel_hemisphere_pairs, as before.

    Inputs:
        channel_labels - list (or array) of channel labels,
                         e.g. ['C3_O1', 'C4_O2', 'F3-C3', 'F4-C4']

    Outputs:
        ipairs - 2 x pairs array of indices into channel_labels: row 0 the
                 left channels, row 1 their right partners, in the order of
                 the left channels

    The rules, as the reference package's: labels compared without case and
    surrounding spaces; a label is bipolar if one separator, '-' (the
    reference package's) or else '_' (utils.set_bi_montage's), splits it into
    exactly two electrodes; a left channel has numbers that are all odd; its
    partner has each number one higher (C3 -> C4, F9 -> F10, Fp1 -> Fp2), the
    same separator, in the same or the reversed order (C3_O1 -> C4_O2 or
    O2_C4), the first of the two present; labels sharing an electrode (Cz_C3,
    C4_Cz) are not paired; each channel is in at most one pair. Labels that
    are not bipolar (C3, Cz-Pz-O1), have no number, or have an even number are
    not left channels; nothing raises.

    Example: infer_channel_pairs(['C3_O1', 'C4_O2', 'Cz_C3', 'C4_Cz'])
             -> [[0], [1]]
    """
    labels = [str(name).strip().upper() for name in channel_labels]
    # each normalised label's index (the last one with it, as the reference
    # package's dictionary of names)
    index = {label: i for i, label in enumerate(labels)}
    pairs = []
    used = set()
    for i, label in enumerate(labels):
        separator, parts = _bipolar_parts(label)
        if separator is None or label in used:
            continue
        numbers = [int(n) for n in re.findall(r"\d+", label)]
        if not numbers or any(n % 2 == 0 for n in numbers):
            continue
        mirrored = re.sub(r"\d+", lambda match: str(int(match.group()) + 1), label)
        reverse = separator.join(mirrored.split(separator)[::-1])
        target = next((t for t in (mirrored, reverse) if t in index and t not in used), None)
        if target is None or set(parts) & set(target.split(separator)):
            continue
        pairs.append((i, index[target]))
        used.update((label, target))
    return np.array(pairs, dtype=int).reshape(-1, 2).T


def kept_pairs(x, ileft, iright, ipairs, filtered=None):
    """x (channels x samples), the hemisphere indices ileft and iright, and
    filtered ([band][channel], or None) reduced to the channels of the pairs
    ipairs (2 x pairs, indices into x), in their order in x; the indices
    renumbered to match. Used by main_connectivity with the reference
    missing-data rule."""
    channels = sorted(set(int(c) for c in np.ravel(ipairs)))
    new = {c: i for i, c in enumerate(channels)}
    renumber = lambda indices: np.array([new[int(c)] for c in indices if int(c) in new], dtype=int)  # noqa: E731
    ipairs = np.array([renumber(ipairs[0]), renumber(ipairs[1])], dtype=int)
    if filtered is not None:
        filtered = [[band[c] for c in channels] for band in filtered]
    return x[channels, :], renumber(ileft), renumber(iright), ipairs, filtered


def main_connectivity(x, Fs, feat_name, ch_labels, params=None, filtered=None):
    """
    Syntax: featx = connectivity_features(x, Fs, feat_name, params, filtered)

    Inputs:
        x          - epoch of EEG data (size 1 x N)
        Fs         - sampling frequency (in Hz)
        feat_name  - feature type, defaults to 'connectivity_BSI';
                     see full list of 'connectivity_' features in params['FEATURE_SET_ALL'].
                     'connectivity_coh_max' and 'connectivity_coh_freqmax' were
                     removed (ValueError)
        params  - parameters (as dictionary)
                     see NEURAL_parameters() for examples. 'FILTER_RULE'
                     (NEURAL_parameters.filter_rule; none: 'reference') sets the
                     band filter of 'connectivity_corr' (the other features
                     do not filter). 'MISSING_DATA_RULE'
                     (NEURAL_parameters.missing_data_rule; none: 'reference'):
                     'reference', a pair with a non-finite sample in either
                     channel of x is left out (NaN for every band if none is
                     left), as neural_eeg_features 0.6.1; 'original', each
                     feature leaves out the NaN samples of each channel
        filtered   - for 'connectivity_corr' with params['FILTER_RULE'] =
                     'reference' only: the band filtered samples of this epoch,
                     [band][channel] arrays cut from the filtered whole
                     recordings (generate_all_features gives them). None: each
                     row of x is taken for the whole recording of its channel
                     and filtered here, after the checks of utils.check_bandpass
                     and utils.check_finite_samples (channels named by
                     ch_labels). Ignored otherwise.

    Outputs:
        featx  - feature at each frequency band

    Example:
        import utils
        import connectivity_features
        Fs = 64
        data_st = utils.gen_test_EEGdata(32, Fs, 1)
        x = data_st['eeg_data'].to_numpy().transpose()
        channel_labels = data_st['ch_labels']

        featx = connectivity_features.main_connectivity(x, Fs, 'connectivity_corr', channel_labels)


    [1] van Putten, MJAM (2007). The revised brain symmetry index. Clinical Neurophysiology,
        118(11), 2362â€“2367.
    [2] Prichard D, Theiler J (1994). Generating surrogate data for time series with several
        simultaneously measured variables. Physical Review Letters, 1994;73(7):951â€“954.
    [3] Faes L, Pinna GD, Porta A, Maestri R, Nollo G (2004). Surrogate data analysis for
        assessing the significance of the coherence function. IEEE Transactions on
        Biomedical Engineering, 51(7):1156â€“1166.
    [4] Halliday, DM, Rosenberg, JR, Amjad, AM, Breeze, P, Conway, BA, &
        Farmer, SF. (1995). A framework for the analysis of mixed time series/point
        process data--theory and application to the study of physiological tremor, single
        motor unit discharges and electromyograms. Progress in Biophysics and Molecular
        Biology, 64(2â€“3), 237â€“278.

    """
    NEURAL_parameters.check_feature_names(feat_name)

    if params is None:
        params = NEURAL_parameters.NEURAL_parameters()
        if "connectivity" in params:
            params = NEURAL_parameters.group_settings(params, "connectivity")
        else:
            raise ValueError("No default parameters found")
    elif len(params) == 0:
        params = NEURAL_parameters.NEURAL_parameters()
        if "connectivity" in params:
            params = NEURAL_parameters.group_settings(params, "connectivity")
        else:
            raise ValueError("No default parameters found")
    if "connectivity" in params:
        params = NEURAL_parameters.group_settings(params, "connectivity")
    check_connectivity_windows(feat_name, params, Fs)
    check_connectivity_fft_length(feat_name, params, Fs)

    params, Fs = NEURAL_parameters.plain_settings(params), NEURAL_parameters.plain_number(Fs)
    if feat_name == "connectivity_coh_mean":
        # before any calculation, with either rule, with or without a pair (a
        # pair would otherwise fail on an array: the threshold does not
        # broadcast)
        utils.check_coherence_alpha(params)

    freq_bands = np.array(params["freq_bands"])
    # Reject unusable bands before computing (as neural_eeg_features 0.6.1),
    # outside the try below, which reports any error of the calculation as
    # "Feature <name> failed" (utils.feature_error).
    for n, band in enumerate(freq_bands):
        spectral_features.check_band(band[0], band[1], Fs, "connectivity freq_bands[%d]" % n)
    # A direct call with the reference filter: x holds the whole recordings,
    # filtered in connectivity_corr; its limits are checked here, outside the
    # try below.
    filtering = (feat_name == "connectivity_corr" and NEURAL_parameters.filter_rule(params) == "reference")
    if filtering and filtered is None:
        utils.check_bandpass(utils.filter_bands(freq_bands), Fs, x.shape[1], "connectivity freq_bands")
        for c in range(x.shape[0]):
            utils.check_finite_samples(x[c, :], ch_labels[c] if ch_labels is not None and c < len(ch_labels)
                                       else c)

    N_channels, dum = x.shape

    # With the reference missing-data rule each shortcut below (fewer than 2
    # channels, no labels, no pair, no pair without missing samples) first
    # checks the settings that would fail on a complete pair
    # (utils.check_feature_settings: the bands, window, method, coherence
    # threshold, ...). Nothing is computed and no random number drawn. With
    # 'original', as before.
    reference_rule = NEURAL_parameters.missing_data_rule(params) == "reference"

    def check_settings():
        if reference_rule:
            utils.check_feature_settings(feat_name, params, Fs, x.shape[1])

    if N_channels < 2:
        check_settings()
        warnings.warn("Requires at least 2 channels", DeprecationWarning)
        return np.nan

    N_freq_bands, dum = freq_bands.shape
    if N_freq_bands == 0:
        N_freq_bands = 1

    # Pair channels by label for 2 or more channels; without labels, warn and
    # return NaN for each frequency band. This restores the Python fix of
    # 81a04e6 (lost in 6638773) and follows the intent of MATLAB 867849b.
    # Before, 2 channels were guessed as a pair with a 1-D ipairs (IndexError)
    # and 3+ channels without labels failed too.
    # Deliberate difference from MATLAB: NaN for each band (as the Python code
    # already returned for no pairs) where MATLAB returns a scalar NaN.
    if ch_labels is None or len(ch_labels) == 0:
        check_settings()
        warnings.warn("REQUIRED: channel names for connectivity functions.")
        return np.full(N_freq_bands, np.nan)
    # The pairs: with the reference missing-data rule those of
    # neural_eeg_features 0.6.1, also for '_' labels (infer_channel_pairs; the
    # left and right channels are those of the pairs); with 'original' as
    # before (channel_hemispheres and channel_hemisphere_pairs, which raise
    # for a label with both odd and even numbers).
    if reference_rule:
        ipairs = infer_channel_pairs(ch_labels)
        ileft, iright = ipairs[0], ipairs[1]
    else:
        ileft, iright = channel_hemispheres(ch_labels)
        ipairs = channel_hemisphere_pairs(ch_labels)

    # No left/right channel pairs: NaN for each frequency band (intent of
    # MATLAB c521173 and Python 81a04e6, lost in 6638773); was always 4 NaN
    # values. Deliberate differences from MATLAB: NaN per band, not a scalar
    # NaN; and no warning, so inputs that worked before behave exactly as before.
    if ipairs.shape[1] == 0:
        check_settings()
        return np.full(N_freq_bands, np.nan)

    # The reference missing-data rule (params['MISSING_DATA_RULE']; none:
    # 'reference'): a pair with a non-finite sample in either channel of this
    # epoch is left out, as neural_eeg_features 0.6.1 (extraction.py, its valid
    # pairs), and NaN for every band if no pair is left. Only the kept pairs'
    # channels are passed on, so another channel (one without data, or not in
    # a pair) cannot make a feature fail. With the original rule each feature
    # leaves out the NaN samples of each channel, as before.
    if reference_rule:
        kept = [p for p in range(ipairs.shape[1]) if np.isfinite(x[ipairs[:, p], :]).all()]
        if not kept:
            check_settings()
            return np.full(N_freq_bands, np.nan)
        x, ileft, iright, ipairs, filtered = kept_pairs(x, ileft, iright, ipairs[:, kept], filtered)
        N_channels = x.shape[0]
    try:
        if feat_name == "connectivity_coh_mean":

            featx = eval("connectivity_coh")(
                x,
                Fs,
                params,
                N_channels,
                ileft,
                iright,
                ipairs,
                N_freq_bands,
                freq_bands,
                feat_name,
            )
        elif filtering:
            featx = connectivity_corr(
                x,
                Fs,
                params,
                N_channels,
                ileft,
                iright,
                ipairs,
                N_freq_bands,
                freq_bands,
                feat_name,
                filtered,
            )
        else:
            featx = eval(feat_name)(
                x,
                Fs,
                params,
                N_channels,
                ileft,
                iright,
                ipairs,
                N_freq_bands,
                freq_bands,
                feat_name,
            )
    except Exception as error:
        raise utils.feature_error(feat_name, error) from error

    return featx
