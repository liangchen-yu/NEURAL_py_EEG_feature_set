# Author:       Brian Murphy
# Date started: 17/02/2020
# Last updated: <17/02/2020 12:42:22 (BrianM)>

import copy

import numpy as np

# Feature names removed to match neural_eeg_features 0.6.1 (see
# docs/CHANGES_vs_neural_eeg_features_0.6.1.md). Requesting one raises
# ValueError. rEEG_CV still uses the rEEG mean and SD internally.
REMOVED_FEATURES = (
    'amplitude_total_power',
    'amplitude_SD',
    'rEEG_mean',
    'rEEG_width',
    'rEEG_SD',
    'connectivity_coh_max',
    'connectivity_coh_freqmax',
)


def check_feature_names(feat_names):
    """Raise ValueError if any name in feat_names (a list of names, or one
    name) is in REMOVED_FEATURES. Other names are not checked here."""
    if isinstance(feat_names, str):
        feat_names = [feat_names]
    removed = [name for name in feat_names if name in REMOVED_FEATURES]
    if removed:
        raise ValueError(
            "Feature(s) %s removed to match neural_eeg_features 0.6.1; "
            "see docs/CHANGES_vs_neural_eeg_features_0.6.1.md"
            % ", ".join(repr(name) for name in removed)
        )


# Every feature name this package computes: the 23 names of
# neural_eeg_features 0.6.1, in its order (the default FEATURE_SET_ALL below;
# tests/test_params.py checks they are equal). A params['FEATURE_SET_ALL'] may
# list fewer, or another order; the names that generate_all_features accepts
# are these, whatever FEATURE_SET_ALL lists.
SUPPORTED_FEATURES = (
    'spectral_power', 'spectral_relative_power', 'spectral_flatness', 'spectral_diff', 'spectral_entropy',
    'spectral_edge_frequency', 'FD', 'amplitude_skew', 'amplitude_kurtosis', 'amplitude_env_mean',
    'amplitude_env_SD', 'connectivity_BSI', 'connectivity_corr', 'connectivity_coh_mean', 'rEEG_median',
    'rEEG_lower_margin', 'rEEG_upper_margin', 'rEEG_CV', 'rEEG_asymmetry', 'IBI_length_max',
    'IBI_length_median', 'IBI_burst_prc', 'IBI_burst_number',
)


def check_requested_features(feat_names):
    """Raise ValueError unless every name in feat_names (a list of names, or
    one name) is in SUPPORTED_FEATURES: first the removed names, with
    check_feature_names' message, then any other unknown name (e.g. a
    misspelt one), naming them all. generate_all_features calls this after
    loading the input and screening its channels, before computing any
    feature, so an unknown name cannot yield a column of NaN."""
    check_feature_names(feat_names)
    if isinstance(feat_names, str):
        feat_names = [feat_names]
    unknown = [name for name in feat_names if name not in SUPPORTED_FEATURES]
    if unknown:
        raise ValueError(
            "Unknown feature name(s) %s; the supported features are NEURAL_parameters.SUPPORTED_FEATURES: %s"
            % (", ".join(repr(name) for name in unknown), ", ".join(SUPPORTED_FEATURES))
        )


# Settings whose value may also be None: main_fd reads a None FD 'method' as
# 'higuchi'; the rEEG window settings and the FFT lengths (see below).
MAY_BE_NONE = {("FD", "method"),
               # None for both: rEEG on the ordinary epochs (the original NEURAL)
               ("rEEG", "EPOCH_LENGTH"), ("rEEG", "EPOCH_OVERLAP"),
               # None: an FFT as long as the window (the original NEURAL)
               ("spectral", "n_fft"), ("connectivity", "n_fft")}
# 0/1 switches, which may also be given as True / False.
SWITCHES = {("REMOVE_ART",), ("ART_REF_CHECK",), ("rEEG", "APPLY_LOG_LINEAR_SCALE")}
# Of those, the switches that must be exactly 0 or 1 (see switch_problem); the
# others keep their behaviour (any value that Python reads as true or false).
STRICT_SWITCHES = {("ART_REF_CHECK",)}
# Settings added after check_parameters, which a params dictionary written for
# an earlier version may lack: missing, they take this value (their default).
MAY_BE_MISSING = {("ART_REF_CHECK",): 1}


def switch_problem(value, keys):
    """None if value is a valid strict switch (STRICT_SWITCHES), else the
    problem, naming the setting at keys. Valid: True or False (Python's or
    NumPy's) and integers (Python's or NumPy's) equal to 0 or 1. Not floats
    (not even 0.0 or 1.0), NaN, strings, None, arrays (not even
    zero-dimensional ones), or NumPy's timedelta64 (an integer type for
    NumPy) and datetime64."""
    if isinstance(value, (bool, np.bool_)):
        return None
    if isinstance(value, (int, np.integer)) and not isinstance(value, np.timedelta64)             and int(value) in (0, 1):
        return None
    return "%s must be 0, 1, True or False; got %r" % (_setting_name(keys), value)


def art_ref_check(params):
    """True if the first artefact check (low correlation between referential
    channels) runs: params['ART_REF_CHECK'], 1 if the key is missing
    (MAY_BE_MISSING). Another value raises the ValueError of
    check_parameters, with the same message (see switch_problem)."""
    keys = ("ART_REF_CHECK",)
    value = params.get(keys[0], MAY_BE_MISSING[keys])
    problem = switch_problem(value, keys)
    if problem:
        raise ValueError(PARAMS_PROBLEM + problem)
    return bool(value)


def check_parameters(params):
    """Raise ValueError unless params has the structure of NEURAL_parameters():
    a dictionary with exactly the same keys at every level (none missing,
    except those in MAY_BE_MISSING; none unknown), each value of the same
    kind as its default: a dictionary, a
    string, a list (list, tuple or numpy array of at least one dimension; not
    a zero-dimensional array) or a number (int or float; not
    True or False, except for the 0/1 switches in SWITCHES; those in
    STRICT_SWITCHES must be exactly 0, 1, True or False, see
    switch_problem). The settings in
    MAY_BE_NONE may also be None. The message names every problem, e.g.
    "params['spectral']['L_window'] is missing". The values themselves (e.g.
    the name of a window type, or an overlap of 150 %) are checked, if at all,
    by the functions that use them (the ordinary epochs and rEEG's windows:
    generate_all_features.check_epoch_settings and check_reeg_window_settings;
    the spectral and connectivity windows: check_windows; their FFT lengths:
    spectral_features.check_fft_length and
    connectivity_features.check_connectivity_fft_length; the hop rule:
    check_hop_rule; the filter rule: check_filter_rule; the missing-data
    rule: check_missing_data_rule, and with 'reference' its threshold:
    check_missing_data_threshold).

    generate_all_features calls this on the params it is given, so a mistyped
    or missing setting is reported before any feature is computed instead of
    being ignored or failing deep inside a feature function.
    """
    problems = []
    _check_setting(params, NEURAL_parameters(), (), problems)
    if problems:
        raise ValueError(PARAMS_PROBLEM + "; ".join(problems))


PARAMS_PROBLEM = "params does not match the structure of NEURAL_parameters(): "


def plain_number(value):
    """value as a Python int or float if it is a NumPy number (a scalar or a
    zero-dimensional array), else value itself, unchanged. Arithmetic with a
    NumPy scalar is done in its own type, which can overflow (np.int8(4) * 64
    is 0) or round (np.float16(4097) is 4096), so the sampling frequency and
    every number of the settings are converted before any arithmetic."""
    if isinstance(value, np.ndarray) and value.ndim == 0:
        value = value[()]
    if isinstance(value, np.integer) and not isinstance(value, np.timedelta64):
        return int(value)
    if isinstance(value, np.floating):
        return float(value)
    return value


def plain_settings(settings):
    """settings (a dictionary, with its groups) with plain_number applied to
    every number in it. The same dictionary if there is nothing to convert,
    else a copy: the caller's is not changed. Lists are kept as they are."""
    plain = {key: plain_settings(value) if isinstance(value, dict) else plain_number(value)
             for key, value in settings.items()}
    return settings if all(plain[key] is settings[key] for key in settings) else plain


# How the hop between windows (or epochs) is computed, params['HOP_RULE']: as
# neural_eeg_features 0.6.1 or as the original NEURAL (utils.hop_length, and the
# number of windows in the analytic coherence threshold,
# connectivity_features.connectivity_coh).
HOP_RULES = ('reference', 'original')


def check_hop_rule(rule):
    """Raise ValueError naming params['HOP_RULE'] unless rule is in HOP_RULES."""
    if not isinstance(rule, str) or rule not in HOP_RULES:
        raise ValueError("params['HOP_RULE'] must be 'reference' or 'original'; got %r" % (rule,))


def hop_rule(settings):
    """The hop rule in settings: all the settings, or those of one group as
    group_settings gives them. 'reference' if there is none, e.g. in a group's
    dictionary passed directly to its feature function."""
    rule = settings.get('HOP_RULE', 'reference')
    check_hop_rule(rule)
    return rule


# Which band-pass filter the features that filter use, params['FILTER_RULE']
# (amplitude, FD, connectivity_corr and rEEG):
#   'reference': (default) as neural_eeg_features 0.6.1 (its _numeric.bandpass): the whole
#                recording of each channel, NaN set to 0 and restored after, a
#                Tukey taper (alpha 0.05), a zero-phase Butterworth band-pass of
#                design order 21 in second-order sections
#                (utils.bandpass_recording); the epochs are cut from the result.
#                FILTER_REPLACE_ARTEFACTS has no effect.
#   'original':  as the original NEURAL: each epoch (or rEEG window) filtered on
#                its own, order-5 low-pass then high-pass in (b, a) form
#                (utils.filter_butterworth_withnans), NaN handled as
#                FILTER_REPLACE_ARTEFACTS says.
FILTER_RULES = ('reference', 'original')
# The groups whose features filter: they get params['FILTER_RULE'] (group_settings).
FILTER_GROUPS = ('amplitude', 'FD', 'rEEG', 'connectivity')


def check_filter_rule(rule):
    """Raise ValueError naming params['FILTER_RULE'] unless rule is in FILTER_RULES."""
    if not isinstance(rule, str) or rule not in FILTER_RULES:
        raise ValueError("params['FILTER_RULE'] must be 'reference' or 'original'; got %r" % (rule,))


def filter_rule(settings):
    """The filter rule in settings: all the settings, or those of one group as
    group_settings gives them. 'reference' if there is none, e.g. in a group's
    dictionary passed directly to its feature function (as for HOP_RULE)."""
    rule = settings.get('FILTER_RULE', 'reference')
    check_filter_rule(rule)
    return rule


# How missing samples (NaN) are handled, params['MISSING_DATA_RULE']:
#   'reference': as neural_eeg_features 0.6.1 (its extraction._usable, spectral,
#                fractal, amplitude, connectivity, reeg and _numeric.median):
#                an ordinary epoch is used by the spectral, FD and amplitude
#                features if fewer than int(n * EPOCH_IGNORE_PRC_NANS // 100) of
#                its n raw samples are NaN (always with none missing, never
#                with all); the six spectral features and FD are NaN for an
#                epoch with any non-finite sample; connectivity leaves out each
#                pair with a non-finite sample in the epoch, with no threshold
#                (NaN if no pair is left); rEEG has no threshold, and its
#                summaries use the finite ranges; the medians over epochs and
#                channels use the finite values only; channels without any
#                sample are kept (their values are NaN). Since step c also its
#                undefined values (zero power, a flat channel: NaN where a
#                denominator is 0, as its spectral, fractal, connectivity and
#                _numeric.divide) and its pair labels
#                (connectivity_features.infer_channel_pairs). Since step 6b also
#                its burst detector and IBI summaries, bundled
#                (IBI_features.bundled_IBI; EEG at exactly 64 Hz, else
#                ValueError when an IBI feature is requested).
#   'original':  as the original NEURAL: an epoch (or rEEG window) is used by
#                every feature, connectivity included (all its channels
#                together), if less than EPOCH_IGNORE_PRC_NANS percent of its
#                samples are NaN; the features leave the NaN samples out;
#                the tables' medians are numpy's (any NaN gives NaN); channels
#                without any sample are dropped; undefined values and pair
#                labels as before (channel_hemisphere_pairs); the IBI features
#                as before (IBI_features.main_IBI, NaN without the separate
#                py_burst_detector).
# The IBI features have no setting of their own: this rule selects their path.
MISSING_DATA_RULES = ('reference', 'original')
# The groups computed per epoch: they get params['MISSING_DATA_RULE'] (group_settings).
MISSING_DATA_GROUPS = ('spectral', 'FD', 'amplitude', 'rEEG', 'connectivity')


def check_missing_data_rule(rule):
    """Raise ValueError naming params['MISSING_DATA_RULE'] unless rule is in MISSING_DATA_RULES."""
    if not isinstance(rule, str) or rule not in MISSING_DATA_RULES:
        raise ValueError("params['MISSING_DATA_RULE'] must be 'reference' or 'original'; got %r" % (rule,))


def missing_data_rule(settings):
    """The missing-data rule in settings: all the settings, or those of one
    group as group_settings gives them. 'reference' if there is none, e.g. in
    a group's dictionary passed directly to its feature function (as for
    HOP_RULE and FILTER_RULE)."""
    rule = settings.get('MISSING_DATA_RULE', 'reference')
    check_missing_data_rule(rule)
    return rule


def undefined_as_nan(settings):
    """True with the reference missing-data rule (missing_data_rule): a value
    whose denominator is 0 (zero power, a flat channel) is NaN, as in
    neural_eeg_features 0.6.1 (step c). False with 'original': as before
    (0, infinity or NaN, with numpy's warnings)."""
    return missing_data_rule(settings) == 'reference'


def check_missing_data_threshold(value):
    """With the reference missing-data rule: raise ValueError naming
    params['EPOCH_IGNORE_PRC_NANS'] unless value is a number from 0 to 100
    (percent), as neural_eeg_features 0.6.1 (config.py: max_nan_percent, from
    0 to 100). NaN fails the comparison. With the original rule nothing is
    checked, as before."""
    if _kind(value) != "a number" or not 0 <= plain_number(value) <= 100:
        raise ValueError("params['EPOCH_IGNORE_PRC_NANS'] must be from 0 to 100 percent; got %r" % (value,))


def group_settings(params, group):
    """A copy of the settings of one group, params[group], for its feature
    function (main_spectral, main_connectivity, main_rEEG, ...). The functions
    see only their group, so the groups that compute windows get params'
    'HOP_RULE' too, those that filter (FILTER_GROUPS) its 'FILTER_RULE', and
    those computed per epoch (MISSING_DATA_GROUPS) its 'MISSING_DATA_RULE'."""
    settings = copy.deepcopy(params[group])
    if group in ('spectral', 'connectivity', 'rEEG') and 'HOP_RULE' in params:
        settings['HOP_RULE'] = params['HOP_RULE']
    if group in FILTER_GROUPS and 'FILTER_RULE' in params:
        settings['FILTER_RULE'] = params['FILTER_RULE']
    if group in MISSING_DATA_GROUPS and 'MISSING_DATA_RULE' in params:
        settings['MISSING_DATA_RULE'] = params['MISSING_DATA_RULE']
    return settings


# The accepted range of a window length and of an overlap: those of
# neural_eeg_features 0.6.1 (config._window, which every one of its windows is
# checked with: _number(seconds, "window_seconds", 0), a finite number above 0,
# and _number(overlap, "overlap_percent", 0, 99, closed=True), from 0 to 99).
# Used by generate_all_features.check_epoch_settings and
# check_reeg_window_settings, by rEEG.main_rEEG, and by check_windows.
def check_window_length(value, name):
    """Raise ValueError naming the setting unless value is a finite number of
    seconds above 0. NaN fails the comparison."""
    if _kind(value) != "a number" or not 0 < plain_number(value) < np.inf:
        raise ValueError("%s must be a finite number of seconds above 0; got %r" % (name, value))


def check_window_overlap(value, name):
    """Raise ValueError naming the setting unless value is a number from 0 to
    99 (percent). NaN fails the comparison."""
    if _kind(value) != "a number" or not 0 <= plain_number(value) <= 99:
        raise ValueError("%s must be from 0 to 99 percent; got %r" % (name, value))


def check_windows(settings, group, Fs):
    """Raise ValueError naming the setting unless the windows of a group
    (settings: params[group], with 'L_window' and 'overlap') are usable with
    the reference package's hop formulas, with its limits: a finite length
    above 0 s of at least two samples (extraction._validate_recording_settings)
    and an overlap from 0 to 99 %. With the original hop rule nothing is
    checked here, as before."""
    if hop_rule(settings) == 'original':
        return
    name = "params['%s']" % group
    check_window_length(settings['L_window'], name + "['L_window']")
    check_window_overlap(settings['overlap'], name + "['overlap']")
    samples = plain_number(settings['L_window']) * plain_number(Fs)
    if samples < 2:
        raise ValueError("%s['L_window'] must span at least two samples; got %r, %g samples at %g Hz"
                         % (name, settings['L_window'], samples, Fs))


def _setting_name(keys):
    return "params" + "".join("[%r]" % (key,) for key in keys)


def _kind(value):
    if isinstance(value, dict):
        return "a dictionary"
    if isinstance(value, str):
        return "a string"
    if isinstance(value, np.ndarray) and value.ndim == 0:
        return "a zero-dimensional array"  # e.g. np.array("spectral_power"): not a list
    if isinstance(value, (list, tuple, np.ndarray)):
        return "a list"
    if isinstance(value, (bool, np.bool_)):
        return "True or False"
    if isinstance(value, (int, float, np.integer, np.floating)):
        return "a number"
    if value is None:
        return "None"
    return "a %s" % type(value).__name__


def _check_setting(value, default, keys, problems):
    """Add to problems every way in which value differs in structure from
    default (see check_parameters); keys is the path to value."""
    if isinstance(default, dict):
        if not isinstance(value, dict):
            problems.append("%s must be a dictionary like %s, not %s" % (
                _setting_name(keys), _setting_name(keys).replace("params", "NEURAL_parameters()", 1), _kind(value)))
            return
        problems.extend("%s is missing" % _setting_name(keys + (key,)) for key in default
                        if key not in value and keys + (key,) not in MAY_BE_MISSING)
        problems.extend("%s is not a setting of NEURAL_parameters()" % _setting_name(keys + (key,))
                        for key in value if key not in default)
        for key in default:
            if key in value:
                _check_setting(value[key], default[key], keys + (key,), problems)
        return
    if keys in STRICT_SWITCHES:
        problem = switch_problem(value, keys)
        if problem:
            problems.append(problem)
        return
    expected, found = _kind(default), _kind(value)
    if found == expected or (value is None and keys in MAY_BE_NONE) \
            or (found == "True or False" and keys in SWITCHES):
        return
    problems.append("%s must be %s%s, not %s (%r)" % (
        _setting_name(keys), expected, " or None" if keys in MAY_BE_NONE else "", found, value))


def NEURAL_parameters():
    """
    This function is to generate all the default NEURAL parameters

    :return: a dictionary containing all the system parameters
    """
    params = dict()

    '''
    ---------------------------------------------------------------------
    Proprocessing (lowpass filter and resample)
    ---------------------------------------------------------------------
    '''
    params['LP_fc'] = 30  # low pass filter cut-off
    params['Fs_new'] = 64  # down_sample to Fs_new

    '''
    ---------------------------------------------------------------------
    Directories - fill in directories
    ---------------------------------------------------------------------
    '''
    params['EEG_DATA_DIR'] = ''
    params['EEG_DATA_DIR_CSV'] = ''

    '''
    ---------------------------------------------------------------------
    Montage - bipolar mantage of NICU babies
    ---------------------------------------------------------------------
    '''
    params['BI_MONT'] = [['F4', 'C4'], ['F3', 'C3'], ['C4', 'T4'], ['C3', 'T3'], ['C4', 'Cz'], ['Cz', 'C3'],
                         ['C4', 'O2'], ['C3', 'O1']]

    '''
    ---------------------------------------------------------------------
    Artefacts
    ---------------------------------------------------------------------
    '''
    params['REMOVE_ART'] = 1  # simple procedure to remove artefacts; 0 to turn off
    # The first artefact check: remove the bipolar channels of an electrode whose mean correlation
    # with the other referential channels is low (ART_REF_LOW_CORR). 1 runs it; 0 skips it alone,
    # the other checks still run (preprocessing_EEG.main_preprocessing). Use 0 for a reference that
    # leaves the referential channels poorly correlated, e.g. the average of C3 and C4, where this
    # check can remove every channel. No effect when REMOVE_ART is 0.
    params['ART_REF_CHECK'] = 1

    # some default values used for preterm infants (<32 weeks of gestation)
    params['ART_HIGH_VOLT'] = 1500  # in mirco Vs
    params['ART_TIME_COLLAR'] = 10  # time collar( in seconds) around high - amplitude artefact

    params['ART_DIFF_VOLT'] = 200  # in mirco Vs
    params['ART_DIFF_TIME_COLLAR'] = 0.5  # time collar( in seconds) around fast jumps
    params['ART_DIFF_MIN_TIME'] = 0.1  # min time( in seconds) for flat(continuous) trace to be artefact

    params['ART_ELEC_CHECK'] = 1  # minimum length required for electrode check( in seconds)

    params['ART_REF_LOW_CORR'] = 0.15  # if mean correlation coefficent across referential channels
    # is < this value then remove

    # what to replace artefacts with before filtering?
    # options: 1) zeros('zeros')
    #          2) linear interpolation('linear_interp')
    #          3) cubic spline interpolation('cubic_interp')
    #          4) NaN('nans'): replace with cubic spline before filtering and then NaN's % after filtering
    # Only with params['FILTER_RULE'] = 'original': the reference filter always sets NaN to 0
    # before filtering and restores them after.
    params['FILTER_REPLACE_ARTEFACTS'] = 'nans'

    params['amplitude'] = dict()
    params['rEEG'] = dict()
    params['connectivity'] = dict()
    params['FD'] = dict()

    params['amplitude']['FILTER_REPLACE_ARTEFACTS'] = params['FILTER_REPLACE_ARTEFACTS']
    params['rEEG']['FILTER_REPLACE_ARTEFACTS'] = params['FILTER_REPLACE_ARTEFACTS']
    params['connectivity']['FILTER_REPLACE_ARTEFACTS'] = params['FILTER_REPLACE_ARTEFACTS']
    params['FD']['FILTER_REPLACE_ARTEFACTS'] = params['FILTER_REPLACE_ARTEFACTS']

    '''
    ---------------------------------------------------------------------
    Features
    ---------------------------------------------------------------------
    '''
    # The 23 feature names of neural_eeg_features 0.6.1 (same order). The
    # names in REMOVED_FEATURES (below) are no longer accepted.
    params['FEATURE_SET_ALL'] = [
        'spectral_power'
        , 'spectral_relative_power'
        , 'spectral_flatness'
        , 'spectral_diff'
        , 'spectral_entropy'
        , 'spectral_edge_frequency'
        , 'FD'
        , 'amplitude_skew'
        , 'amplitude_kurtosis'
        , 'amplitude_env_mean'
        , 'amplitude_env_SD'
        , 'connectivity_BSI'
        , 'connectivity_corr'
        , 'connectivity_coh_mean'
        , 'rEEG_median'
        , 'rEEG_lower_margin'
        , 'rEEG_upper_margin'
        , 'rEEG_CV'
        , 'rEEG_asymmetry'
        , 'IBI_length_max'
        , 'IBI_length_median'
        , 'IBI_burst_prc'
        , 'IBI_burst_number'
    ]

    '''
    Frequency bands
    '''
    params['FREQ_BANDS'] = [[0.5, 4], [4, 7], [7, 13], [13, 30]]

    # these bands often used for preterm infants( < 32 weeks GA):
    # params['FREQ_BANDS'] = [[0.5, 3], [3, 8], [8, 15], [15, 30]];

    '''
    ---------------------------------------------------------------------
    A.spectral features
    ---------------------------------------------------------------------
    '''

    # how to estimate the spectrum for 'spectral_flatness', 'spectral_entropy', % spectral_edge_frequency features:
    #    1) PSD: estimate power spectral density(e.g.Welch periodogram)
    #    2) robust - PSD: median(instead of mean) of spectrogram
    #    3) periodogram: magnitude of the discrete Fourier transform
    params['spectral'] = dict()
    params['spectral']['method'] = 'PSD'

    # Length of the time-domain analysis windows, their type and overlap, and the FFT length:
    # they apply to the spectra of 'spectral_flatness', 'spectral_entropy' and
    # 'spectral_edge_frequency' (unless 'method' is 'periodogram') and to the spectrogram of
    # 'spectral_diff'. 'spectral_power' and 'spectral_relative_power' always use the
    # periodogram of the whole epoch (no window, no padding).
    # As neural_eeg_features 0.6.1 (SpectralConfig.window_seconds, window, overlap_percent and
    # n_fft). The original NEURAL: 2, 'hamm', 50 and an FFT as long as the window (n_fft None).
    params['spectral']['L_window'] = 4  # in seconds
    params['spectral']['window_type'] = 'blackmanharris'  # type of window
    params['spectral']['overlap'] = 75  # overlap in percentage
    # FFT length in samples: the windows are padded with zeros to it, so it must be at least the
    # window length (spectral_features.check_fft_length; 4096 covers 4 s up to 1024 Hz)
    params['spectral']['n_fft'] = 4096
    params['spectral']['freq_bands'] = params['FREQ_BANDS']
    params['spectral']['total_freq_bands'] = [params['FREQ_BANDS'][0][0], params['FREQ_BANDS'][-1][-1]]
    params['spectral']['SEF'] = 0.95  # spectral edge frequency

    # fractal dimension(FD):
    params['FD']['method'] = 'higuchi'  # method to estimate FD, either 'higuchi' or 'katz'
    params['FD']['freq_bands'] = [params['FREQ_BANDS'][0][0], params['FREQ_BANDS'][-1][-1]]
    # $$$ params['FD']['freq_bands'] = params['FREQ_BANDS']
    params['FD']['qmax'] = 6  # Higuchi method: max.value of k

    '''
    ---------------------------------------------------------------------
    B. amplitude features
    ---------------------------------------------------------------------
    '''

    # $$$ params['amplitude']['freq_bands'] = [params['FREQ_BANDS'][0][0], params['FREQ_BANDS'][-1][-1]]
    params['amplitude']['freq_bands'] = params['FREQ_BANDS']

    # for rEEG(range - EEG, similar to aEEG) from [1]
    #
    # [1] DOâ€™Reilly, MA Navakatikyan, M Filip, D Greene, & LJ Van Marter(2012).Peak - to - peak amplitude in neonatal
    # brain monitoring of premature infants.Clinical Neurophysiology, 123(11), 2139 â€“53.
    #
    # settings in [1]: window = 2 seconds; overlap = 0 %; and no log - linear scale
    params['rEEG']['L_window'] = 2  # in seconds
    params['rEEG']['window_type'] = 'rect'  # type of window
    params['rEEG']['overlap'] = 0  # overlap in percentage
    # use this scale (either 0 or 1): ranges above 50 become 50 * log(range) / log(50)
    params['rEEG']['APPLY_LOG_LINEAR_SCALE'] = 0
    # One band, 1-20 Hz, as neural_eeg_features 0.6.1 (reeg_bands 'narrow_wide'; the
    # original NEURAL used the four common bands, params['FREQ_BANDS']):
    params['rEEG']['freq_bands'] = [1, 20]
    # rEEG's own summary windows, as neural_eeg_features 0.6.1 (RangeConfig.summary_seconds
    # and summary_overlap_percent): 128 s, 50 % overlap, independent of the ordinary
    # epochs; each window holds whole 2 s range windows (see
    # generate_all_features.reeg_windows). None for both: rEEG on the ordinary epochs
    # (EPOCH_LENGTH, EPOCH_OVERLAP), as the original NEURAL.
    params['rEEG']['EPOCH_LENGTH'] = 128  # seconds
    params['rEEG']['EPOCH_OVERLAP'] = 50  # percent

    '''
    ---------------------------------------------------------------------
    C. connectivity features
    ---------------------------------------------------------------------
    '''

    # how to estimate the spectra of 'connectivity_BSI' and 'connectivity_coh_mean', and the
    # cross spectrum of the coherence:
    # 1) PSD: estimate power spectral density (e.g. Welch periodogram)
    # 2) bartlett-PSD: Welch periodogram with 0% overlap and rectangular window
    # The analytic coherence threshold (see below) works with both. (The original NEURAL used it
    # only with bartlett-PSD, and switched to that.)
    # These settings are those of neural_eeg_features 0.6.1 (ConnectivityConfig.method,
    # window_seconds, overlap_percent, window and n_fft). The original NEURAL: 'bartlett-PSD', 8,
    # 75, 'hamm' (the overlap and the window type have no effect with 'bartlett-PSD') and an FFT
    # as long as the window (n_fft None).
    params['connectivity']['method'] = 'PSD'

    params['connectivity']['freq_bands'] = params['FREQ_BANDS']
    params['connectivity']['L_window'] = 4  # PSD window in seconds
    params['connectivity']['overlap'] = 75  # PSD window percentage overlap
    params['connectivity']['window_type'] = 'blackmanharris'  # PSD window type
    # FFT length in samples, as params['spectral']['n_fft']
    # (connectivity_features.check_connectivity_fft_length)
    params['connectivity']['n_fft'] = 4096

    # find lower coherence limit using either either a surrogate-data
    # approach [1] or an analytic threshold [2]
    # [1] Faes L, Pinna GD, Porta A, Maestri R, Nollo G (2004). Surrogate data analysis for
    #     assessing the significance of the coherence function. IEEE Transactions on
    #     Biomedical Engineering, 51(7):1156â€“1166.
    # [2] Halliday, DM, Rosenberg, JR, Amjad, AM, Breeze, P, Conway, BA, &
    #     Farmer, SF. (1995). A framework for the analysis of mixed time series/point
    #     process data--theory and application to the study of physiological tremor, single
    #     motor unit discharges and electromyograms. Progress in Biophysics and Molecular
    #     Biology, 64(2â€“3), 237â€“278.
    #
    # options for 'feat_params_st.connectivity.coherence_zero_level' are:
    # 1) 'surr' for [1]
    # 2) 'analytic' for [2]
    # 3) '' not to implement (no threshold)
    params['connectivity']['coherence_zero_level'] = 'analytic'
    # alpha value for null-hypothesis disribution cut-off:
    params['connectivity']['coherence_zero_alpha'] = 0.05
    # number of iterations required to generate null-hypothesis distribution if
    # using surrogate data approach ([2]):
    params['connectivity']['coherence_surr_iter'] = 500

    '''
    ---------------------------------------------------------------------
    Short-time analysis on EEG
    ---------------------------------------------------------------------
    '''

    # The ordinary epochs, as neural_eeg_features 0.6.1 (FeatureConfig.epoch_seconds and
    # overlap_percent): 16 s with 75 % overlap, one every 4 s. The original NEURAL: 64 s
    # with 50 % overlap. Accepted values: generate_all_features.check_epoch_settings.
    params['EPOCH_LENGTH'] = 16  # seconds
    params['EPOCH_OVERLAP'] = 75  # percent

    # How the hop (in samples) is computed from the length and overlap of every kind of window:
    # the ordinary epochs, the spectral and connectivity windows and rEEG's range windows.
    # 'reference': as neural_eeg_features 0.6.1; 'original': as the original NEURAL. They differ
    # for some lengths and overlaps (utils.hop_length). Also the number of windows in the analytic
    # coherence threshold: the actual number, or the original's nominal one.
    params['HOP_RULE'] = 'reference'

    # Which band-pass filter amplitude, FD, connectivity_corr and rEEG use (FILTER_RULES above):
    # 'reference': neural_eeg_features 0.6.1's, over the whole recording (utils.bandpass_recording;
    # FILTER_REPLACE_ARTEFACTS then has no effect); 'original': the original NEURAL's, per epoch.
    params['FILTER_RULE'] = 'reference'

    # How missing samples (NaN) are handled (MISSING_DATA_RULES above): 'reference', as
    # neural_eeg_features 0.6.1 (EPOCH_IGNORE_PRC_NANS then an integer limit for the spectral,
    # FD and amplitude features only; whole pairs left out for connectivity; finite medians;
    # empty channels kept; the IBI features by its bundled burst detector, at 64 Hz only);
    # 'original', as the original NEURAL (IBI by IBI_features.main_IBI).
    params['MISSING_DATA_RULE'] = 'reference'

    # Missing samples allowed in an epoch, in percent: 20, as neural_eeg_features 0.6.1
    # (FeatureConfig.max_nan_percent). With 'reference' an epoch is used by the spectral, FD and
    # amplitude features if fewer than int(n * EPOCH_IGNORE_PRC_NANS // 100) of its n samples
    # are missing; with 'original' (the original NEURAL: 50) by every feature if less than
    # EPOCH_IGNORE_PRC_NANS percent are missing.
    params['EPOCH_IGNORE_PRC_NANS'] = 20

    return params
