# Author:       Brian Murphy
# Date started: 30/01/2020
# Last updated: <25/07/2022 16:40:13 (BrianM)>

from NEURAL_py_EEG import amplitude_features
from NEURAL_py_EEG import spectral_features
from NEURAL_py_EEG import connectivity_features
from NEURAL_py_EEG import rEEG
from NEURAL_py_EEG import fd_features
from NEURAL_py_EEG import utils
import copy
import numpy as np
import pandas as pd
from NEURAL_py_EEG import IBI_features
from NEURAL_py_EEG import NEURAL_parameters


def size_feature(feat_name, params=None):
    """
    size_feature: size of feature (e.g. array or 1 point)

    Syntax: N = size_feature(feat_name, params)

    Inputs:
        feat_name - feature name (e.g. 'spectral_power')
        params    - settings, as returned by NEURAL_parameters() (default:
                    None, which uses NEURAL_parameters())

    Outputs:
        N - number of frequency bands

    Example:
        import generate_all_features
        N = generate_all_features.size_feature('spectral_power')
        print('Feature has %d frequency bands\n' % N)

    :param feat_name:  feature name (e.g. 'spectral_power')
    :param params: settings (default None: NEURAL_parameters())
    :return: N - number of frequency bands
    """

    if params is None:
        params = NEURAL_parameters.NEURAL_parameters()
    feat_group = feat_name.split("_")

    feat_group = feat_group[0]

    if feat_group == "IBI":
        return 1

    if feat_name == "spectral_edge_frequency":
        # ---------------------------------------------------------------------
        # SPECIAL cases
        # ---------------------------------------------------------------------
        N = 1
    else:
        # ---------------------------------------------------------------------
        # feature set is size number of frequency bands
        # ---------------------------------------------------------------------
        bands = np.array(params[feat_group]["freq_bands"])
        if bands.ndim == 1:
            N = 1
        else:
            N = bands.shape[0]

    return N


# The feature groups computed per epoch (IBI uses the whole recording).
EPOCH_GROUPS = ("spectral", "amplitude", "rEEG", "FD", "connectivity")


def check_epoch_settings(L_window, overlap, Fs):
    """Raise ValueError naming params['EPOCH_LENGTH'] or ['EPOCH_OVERLAP'] unless
    they describe usable ordinary epochs, with the limits of
    neural_eeg_features 0.6.1: a finite length above 0 s and an overlap from 0
    to 99 % (config._window, for epoch_seconds and overlap_percent), and an
    epoch of at least two samples (extraction._epochs). generate_all_features
    checks them for every request, before any window arithmetic: its rows are
    the ordinary epochs whatever is requested. So do the functions here that
    compute epochs (epoch_count, overlap_epochs, get_max_num_epochs and
    reeg_window_rows)."""
    NEURAL_parameters.check_window_length(L_window, "params['EPOCH_LENGTH']")
    NEURAL_parameters.check_window_overlap(overlap, "params['EPOCH_OVERLAP']")
    samples = NEURAL_parameters.plain_number(L_window) * NEURAL_parameters.plain_number(Fs)
    if samples < 2:
        raise ValueError("params['EPOCH_LENGTH'] must span at least two samples; got %r, %g samples at %g Hz"
                         % (L_window, samples, Fs))


def epoch_is_used(x, threshold, rule):
    """Whether an epoch x (its raw samples) is used, with the threshold
    params['EPOCH_IGNORE_PRC_NANS'] (percent) and the missing-data rule
    params['MISSING_DATA_RULE'].
    'reference': as neural_eeg_features 0.6.1 (extraction._usable): with m of
    its n samples NaN, if m < n and (m == 0 or m < int(n * threshold // 100));
    an epoch without NaN is used even at threshold 0, one without any sample
    never. generate_all_features applies it to the spectral, FD and amplitude
    features (not to rEEG or connectivity).
    'original': as the original NEURAL, if less than threshold percent of its
    samples are NaN (100 * m / n < threshold), for every feature.
    A NumPy threshold is converted first, as generate_all_features converts
    every setting (NEURAL_parameters.plain_number): computed in its own type, a
    float16 would overflow (15360 * 20) or round the percentage (19.99 to 20)."""
    threshold = NEURAL_parameters.plain_number(threshold)
    if rule == "original":
        L_nans = len(np.where(np.isnan(x))[0])
        return 100 * (L_nans / len(x)) < threshold
    missing = np.count_nonzero(np.isnan(x))
    limit = int(len(x) * threshold // 100)
    return missing < len(x) and (missing == 0 or missing < limit)


def median_over(values, rule, original):
    """The median of values over their first axis (epochs, or channels), with
    the missing-data rule: 'reference', of the finite values only, NaN where
    there are none, without warnings (utils.finite_median; as
    neural_eeg_features 0.6.1, which takes each channel's median over its
    epochs, then the median over the channels); 'original', the function
    original, as before: np.nanmedian, or np.median for the tables
    feats_median_ch and feats_median_all (any NaN then gives NaN)."""
    if rule == "reference":
        return utils.finite_median(values, axis=0)
    return original(values, axis=0)


def epoch_count(N, Fs, L_window, overlap=50, window_type="rect", hop_rule="reference"):
    """
    Number of complete epochs in N samples: (N - L_epoch) // L_hop + 1, or 0
    if N < L_epoch, with the epoch length L_epoch and hop L_hop of
    utils.gen_epoch_window. As in neural_eeg_features 0.6.1, trailing data
    shorter than an epoch do not make another (NaN-padded) epoch.
    overlap_epochs and get_max_num_epochs both use it (same hop, same rule),
    so the preallocated rows always equal the epochs.

    :param N: number of samples
    :param Fs: sampling frequency (Hz)
    :param L_window: epoch length (seconds)
    :param overlap: overlap (percent)
    :param window_type: window type (overlap_epochs' default 'rect'; with the
        original hop rule it changes the hop)
    :param hop_rule: params['HOP_RULE']: 'reference' (default; the hop of
        neural_eeg_features 0.6.1) or 'original' (utils.gen_epoch_window)
    :return: number of epochs
    """
    check_epoch_settings(L_window, overlap, Fs)
    N, Fs, L_window, overlap = (NEURAL_parameters.plain_number(v) for v in (N, Fs, L_window, overlap))
    L_hop, L_epoch, dum = utils.gen_epoch_window(overlap, L_window, window_type, Fs, hop_rule=hop_rule)
    if N < L_epoch:
        return 0
    return int((N - L_epoch) // L_hop) + 1


def shorter_than_one_epoch(N, Fs, L_window, overlap=50, window_type="rect", hop_rule="reference"):
    """The ValueError for a recording of N samples shorter than one epoch."""
    N, Fs, L_window, overlap = (NEURAL_parameters.plain_number(v) for v in (N, Fs, L_window, overlap))
    L_hop, L_epoch, dum = utils.gen_epoch_window(overlap, L_window, window_type, Fs, hop_rule=hop_rule)
    return ValueError(
        "Recording is shorter than one analysis epoch: %d samples (%g s at %g Hz); "
        "an epoch is %d samples (EPOCH_LENGTH = %g s)" % (N, N / Fs, Fs, L_epoch, L_window)
    )


def overlap_epochs(x, Fs, L_window, overlap=50, window_type="rect", hop_rule="reference"):
    """
        ---------------------------------------------------------------------
        overlapping epochs in one matrix
        ---------------------------------------------------------------------
    Complete epochs only (epoch_count), as in neural_eeg_features 0.6.1:
    epoch k holds samples k * L_hop to k * L_hop + L_epoch - 1; trailing
    samples that do not fill another epoch are not used. Before, a final
    epoch was padded with NaN. A recording shorter than one epoch raises
    ValueError (shorter_than_one_epoch).

    :param x:
    :param Fs:
    :param L_window:
    :param overlap:
    :param window_type:
    :param hop_rule: as in epoch_count
    :return:
    """

    check_epoch_settings(L_window, overlap, Fs)
    L_hop, L_epoch, win_epoch = utils.gen_epoch_window(
        overlap, L_window, window_type, Fs, hop_rule=hop_rule
    )
    N = len(x)
    N_epochs = epoch_count(N, Fs, L_window, overlap, window_type, hop_rule)
    if N_epochs < 1:
        raise shorter_than_one_epoch(N, Fs, L_window, overlap, window_type, hop_rule)

    nw = np.array(list(range(L_epoch)))

    x_epochs = np.empty([N_epochs, L_epoch])

    # Preserve pandas < 3 position/label indexing for x[nf].
    x = utils.index_like_pandas2(x)
    for k in range(N_epochs):
        nf = nw + k * L_hop
        x_epochs[k, :] = x[nf] * win_epoch

    return x_epochs


def reeg_window_samples(x, windows):
    """The samples of x (one channel) in each of rEEG's own windows
    (reeg_windows: (first sample, last sample + 1)), as float arrays. x[...]
    picks the samples as pandas < 3 did (utils.index_like_pandas2), as in
    overlap_epochs."""
    # Preserve pandas < 3 position/label indexing, as overlap_epochs.
    x = utils.index_like_pandas2(x)
    return [np.asarray(x[np.arange(start, stop)], dtype=float) for start, stop in windows]


def feature_filter_bands(params, feat_name):
    """The (low, high) bands that feature feat_name band-pass filters
    (utils.filter_bands of its group's 'freq_bands'): the amplitude, FD and
    rEEG features and connectivity_corr; [] for the others, which do not
    filter, and for an empty 'freq_bands' (no filter)."""
    group = feat_name.split("_")[0]
    if group in ("amplitude", "FD", "rEEG") or feat_name == "connectivity_corr":
        return utils.filter_bands(params[group]["freq_bands"])
    return []


class RecordingFilters:
    """The band filtered channels of one generate_all_features call with
    params['FILTER_RULE'] = 'reference', as neural_eeg_features 0.6.1
    (extraction._RecordingFilters): each (channel, band) is filtered once, on
    first use, over the whole recording as given to generate_all_features
    (after empty channels are dropped, with the original missing-data rule;
    with the reference rule an empty channel is not filtered), in row order
    (utils.bandpass_recording), and kept for every feature of the call. get
    returns it as a Series with the channel's row index, so that the epochs
    are cut from it by the same code as from the raw channel."""

    def __init__(self, eeg_data, Fs):
        self.eeg_data, self.Fs, self.cache = eeg_data, Fs, {}

    def get(self, label, band):
        low, high = band
        key = (label, low, high)
        if key not in self.cache:
            column = self.eeg_data[label]
            self.cache[key] = pd.Series(utils.bandpass_recording(column.to_numpy(dtype=float), self.Fs, low, high),
                                        index=column.index)
        return self.cache[key]


def range_windows(params, Fs):
    """(hop, length) in samples of rEEG's range windows (params['rEEG']), as
    rEEG.gen_rEEG uses them."""
    reeg = NEURAL_parameters.plain_settings(params["rEEG"])
    return utils.gen_epoch_window(reeg["overlap"], reeg["L_window"], reeg["window_type"], Fs,
                                  hop_rule=NEURAL_parameters.hop_rule(params), hop_of="range")[:2]


def check_reference_settings(params, feat_set, Fs):
    """With params['MISSING_DATA_RULE'] = 'reference': raise ValueError naming
    the setting if a band, window name or other setting of a requested feature
    cannot be used (utils.check_feature_settings, which includes
    utils.check_calculation_settings, on the settings its feature function
    gets).
    generate_all_features calls it once, before any epoch is cut, as
    neural_eeg_features 0.6.1 checks its settings once (its config dataclasses
    and extraction._validate_recording_settings), never per epoch: an epoch
    that missing samples keep from being computed must not skip a check that
    a computed one makes."""
    for feat_name in dict.fromkeys(feat_set):
        group = feat_name.split("_")[0]
        if group in ("spectral", "connectivity", "amplitude", "FD", "rEEG"):
            utils.check_feature_settings(feat_name, NEURAL_parameters.group_settings(params, group), Fs,
                                         epoch_samples(params, Fs))


def check_original_rule_settings(params, feat_set, Fs):
    """With params['MISSING_DATA_RULE'] = 'original': raise ValueError naming
    the setting if a method, Higuchi's 'qmax', the coherence threshold,
    'FILTER_REPLACE_ARTEFACTS', the band layout of the original amplitude
    filter or, with the original hop rule, a window of a requested feature
    cannot be used (utils.check_calculation_settings, which
    check_reference_settings includes). generate_all_features calls it once,
    before any epoch is cut. The bands and window names are checked as before
    with this rule, where the calculation uses them."""
    for feat_name in dict.fromkeys(feat_set):
        group = feat_name.split("_")[0]
        if group in ("spectral", "connectivity", "amplitude", "FD", "rEEG"):
            utils.check_calculation_settings(feat_name, NEURAL_parameters.group_settings(params, group), Fs,
                                             epoch_samples(params, Fs))


def epoch_samples(params, Fs):
    """The samples of an ordinary epoch, floor(EPOCH_LENGTH * Fs), as
    utils.gen_epoch_window computes it with either hop rule."""
    return int(np.floor(NEURAL_parameters.plain_number(params["EPOCH_LENGTH"]) * NEURAL_parameters.plain_number(Fs)))


def check_reeg_window_settings(params, Fs=None):
    """Raise ValueError naming the setting unless params['rEEG']['EPOCH_LENGTH']
    and ['EPOCH_OVERLAP'] are both None (rEEG on the ordinary epochs) or both
    usable numbers, and ['overlap'] (of the 2 s range windows) is usable, with
    the limits of neural_eeg_features 0.6.1 (config._window, for
    summary_seconds, summary_overlap_percent and overlap_percent): a finite
    length above 0 s and an overlap from 0 to 99 %. Given Fs, also that the
    range windows ('L_window') span at least two samples
    (NEURAL_parameters.check_windows), or with the original hop rule that they
    can be used (utils.check_original_hop_windows: before step d a hop of 0
    failed here with ZeroDivisionError). reeg_windows calls it before any
    window arithmetic, so only requests with an rEEG feature are checked."""
    reeg = params["rEEG"]
    NEURAL_parameters.check_window_overlap(reeg["overlap"], "params['rEEG']['overlap']")
    if Fs is not None:
        NEURAL_parameters.check_windows(NEURAL_parameters.group_settings(params, "rEEG"), "rEEG", Fs)
        utils.check_original_hop_windows("rEEG", NEURAL_parameters.group_settings(params, "rEEG"), Fs)
    length, overlap = reeg["EPOCH_LENGTH"], reeg["EPOCH_OVERLAP"]
    if length is None and overlap is None:
        return
    if length is None or overlap is None:
        raise ValueError("params['rEEG']['EPOCH_LENGTH'] and ['EPOCH_OVERLAP'] must both be numbers (rEEG's "
                         "own windows) or both None (rEEG on the ordinary epochs); got %r and %r"
                         % (length, overlap))
    NEURAL_parameters.check_window_length(length, "params['rEEG']['EPOCH_LENGTH']")
    NEURAL_parameters.check_window_overlap(overlap, "params['rEEG']['EPOCH_OVERLAP']")


def reeg_windows(N, Fs, params):
    """
    rEEG's own summary windows in a recording of N samples, as
    neural_eeg_features 0.6.1 makes them (reeg.range_summary_windows): a list
    of (first sample, last sample + 1). None when params['rEEG']['EPOCH_LENGTH']
    and ['EPOCH_OVERLAP'] are both None: rEEG then uses the ordinary epochs,
    as the original NEURAL. Unusable settings raise ValueError
    (check_reeg_window_settings).

    Each window holds whole range windows (params['rEEG']['L_window'],
    'overlap' and 'window_type': L samples, hop H, as utils.gen_epoch_window
    gives them to gen_rEEG): S = (floor(EPOCH_LENGTH * Fs) - L) // H + 1 of
    them, the range windows of the recording being numbered from its start.
    Window k starts at range window k * step, step = S - int(S * EPOCH_OVERLAP
    / 100), that is at sample k * step * H, and ends with range window
    k * step + S - 1. With an overlap above 0 there are (R - S) // step + 1
    windows, R = (N - L) // H + 1 range windows (complete windows only; none
    if R < S). At 0 % overlap there are ceil(R / S), the last one holding the
    remaining range windows. At the defaults (128 s, 50 %, 2 s rectangular
    range windows) a window is 128 s at whole-number sampling rates; at others
    it can be shorter (63.93 Hz: 64 range windows of 127 samples, 8128 samples
    rather than floor(128 * 63.93) = 8183). The minimum length of a recording
    is not checked here but by reeg_length_error (which
    generate_all_features calls first): 8182 samples at 63.93 Hz give the
    one window (0, 8128) here, and reeg_length_error rejects them.
    """
    check_reeg_window_settings(params, Fs)
    N, Fs = NEURAL_parameters.plain_number(N), NEURAL_parameters.plain_number(Fs)
    reeg = NEURAL_parameters.plain_settings(params["rEEG"])
    length, overlap = reeg["EPOCH_LENGTH"], reeg["EPOCH_OVERLAP"]
    if length is None:
        return None  # both are None
    range_hop, range_size = range_windows(params, Fs)
    size = (int(np.floor(Fs * length)) - range_size) // range_hop + 1
    if size < 1:
        raise ValueError("params['rEEG']['EPOCH_LENGTH'] (%g s) is shorter than one range window (%g s)"
                         % (length, reeg["L_window"]))
    n_ranges = (N - range_size) // range_hop + 1 if N >= range_size else 0
    step = size - int(size * overlap / 100)
    if overlap:
        count = (n_ranges - size) // step + 1 if n_ranges >= size else 0
    else:
        count = int(np.ceil(n_ranges / size))
    windows = []
    for k in range(count):
        first = k * step
        n_values = min(size, n_ranges - first)
        windows.append((first * range_hop, first * range_hop + (n_values - 1) * range_hop + range_size))
    return windows


def reeg_length_error(N, Fs, params):
    """The ValueError for a recording of N samples too short for rEEG's own
    windows, or None. As neural_eeg_features 0.6.1: with an overlap above 0,
    the recording must have int(EPOCH_LENGTH * Fs) samples (its
    'Recording is shorter than one rEEG summary window'); at 0 % overlap,
    one range window. None also when rEEG uses the ordinary epochs."""
    windows = reeg_windows(N, Fs, params)
    if windows is None:
        return None
    N, Fs = NEURAL_parameters.plain_number(N), NEURAL_parameters.plain_number(Fs)
    reeg = NEURAL_parameters.plain_settings(params["rEEG"])
    if reeg["EPOCH_OVERLAP"]:
        needed = int(Fs * reeg["EPOCH_LENGTH"])
        what = "rEEG window"
    else:
        needed = range_windows(params, Fs)[1]
        what = "rEEG range window"
    if N >= needed and windows:
        return None
    return ValueError(
        "Recording is shorter than one %s: %d samples (%g s at %g Hz); the rEEG features need %d samples "
        "(params['rEEG']['EPOCH_LENGTH'] = %g s, ['EPOCH_OVERLAP'] = %g %%)"
        % (what, N, N / Fs, Fs, needed, reeg["EPOCH_LENGTH"], reeg["EPOCH_OVERLAP"])
    )


def reeg_window_rows(windows, N, Fs, params):
    """The row of feats_median_ch / feats_per_epochs (one per ordinary epoch)
    for each rEEG window: that of the ordinary epoch starting at the same
    sample; if none starts there (a non-integer sampling rate, or other
    settings), the last complete ordinary epoch starting before it. The other
    rows of the rEEG columns are NaN. A row holds one rEEG value, so two or
    more windows in one row raise ValueError: the ordinary epochs are then too
    coarse for the rEEG windows, either because their hop is longer than the
    rEEG step, or because the last complete ordinary epoch starts well before
    the last rEEG windows (ordinary epochs longer than the rEEG windows)."""
    check_epoch_settings(params["EPOCH_LENGTH"], params["EPOCH_OVERLAP"], Fs)
    params = NEURAL_parameters.plain_settings(params)
    N, Fs = NEURAL_parameters.plain_number(N), NEURAL_parameters.plain_number(Fs)
    windows = [tuple(NEURAL_parameters.plain_number(v) for v in window) for window in windows]
    rule = NEURAL_parameters.hop_rule(params)
    L_hop = utils.gen_epoch_window(params["EPOCH_OVERLAP"], params["EPOCH_LENGTH"], "rect", Fs, hop_rule=rule)[0]
    n_rows = epoch_count(N, Fs, params["EPOCH_LENGTH"], params["EPOCH_OVERLAP"], hop_rule=rule)
    rows = [min(start // L_hop, n_rows - 1) for start, stop in windows]
    # the rows never decrease, so windows sharing a row are neighbours
    shared = list(dict.fromkeys(b for a, b in zip(rows, rows[1:]) if a == b))
    if shared:
        row = shared[0]
        starts = ["%g s" % (start / Fs) for (start, stop), r in zip(windows, rows) if r == row]
        listed = ", ".join(starts[:5]) + (" and %d more" % (len(starts) - 5) if len(starts) > 5 else "")
        raise ValueError(
            "The rEEG windows starting at %s share row %d of feats_median_ch and feats_per_epochs (the ordinary "
            "epoch starting at %g s; %d of %d rows are shared), but a row holds one rEEG value. The ordinary epochs "
            "(params['EPOCH_LENGTH'] = %g s, ['EPOCH_OVERLAP'] = %g %%: %d complete, one every %g s) are too coarse "
            "for the rEEG windows (params['rEEG']['EPOCH_LENGTH'] = %g s, ['EPOCH_OVERLAP'] = %g %%)"
            % (listed, row, row * L_hop / Fs, len(shared), n_rows, params["EPOCH_LENGTH"], params["EPOCH_OVERLAP"],
               n_rows, L_hop / Fs, params["rEEG"]["EPOCH_LENGTH"], params["rEEG"]["EPOCH_OVERLAP"])
        )
    return rows


def select_channels(eeg_data, ch_labels, channel_names):
    """The channels named in channel_names: (eeg_data with those columns,
    their labels as an array), both in the order of the recording, whatever
    the order of channel_names: a selection gives each channel's values as in
    the call with all channels, in the same order. None or an
    empty list: all channels, unchanged (as before). Otherwise channel_names
    is checked as neural_eeg_features 0.6.1 checks its channel names
    (extraction._prepare_input), else ValueError: a list (or tuple or array)
    of names, not one string; each a nonempty string; unique when case and
    surrounding spaces are ignored; and here also each the label of exactly
    one channel of the recording (as written in ch_labels). Before, any
    channel_names failed (pandas KeyError, or a NumPy error for an array)."""
    if channel_names is None:
        return eeg_data, ch_labels
    if isinstance(channel_names, str):
        raise ValueError("channel_names must be a list of channel labels, not one string; got %r (use [%r])"
                         % (channel_names, channel_names))
    try:
        names = list(channel_names)
    except TypeError:
        raise ValueError("channel_names must be a list of channel labels; got %r" % (channel_names,)) from None
    if not names:
        return eeg_data, ch_labels
    for n, name in enumerate(names):
        if not isinstance(name, str) or not name.strip():
            raise ValueError("channel_names must be nonempty strings; got %r at position %d" % (name, n))
    seen = {}
    for name in names:
        key = name.strip().upper()
        if key in seen:
            raise ValueError("channel_names must be unique (case-insensitive); got %r and %r" % (seen[key], name))
        seen[key] = name
    labels = list(ch_labels)
    unknown = [name for name in names if name not in labels]
    if unknown:
        raise ValueError("channel_names %s: not a channel of the recording; its channels are %s"
                         % (", ".join(repr(name) for name in unknown), ", ".join(repr(str(c)) for c in labels)))
    repeated = [name for name in names if labels.count(name) > 1]
    if repeated:
        raise ValueError("channel_names %s: more than one channel of the recording has this label; each name must "
                         "select one channel" % ", ".join(repr(name) for name in repeated))
    wanted = set(names)
    keep = [i for i, label in enumerate(labels) if label in wanted]  # the recording's order
    return eeg_data[[labels[i] for i in keep]], np.asarray(ch_labels)[keep]


def generate_all_features(data, save_p_l=None, channel_names=None, feat_set=None, params=None):
    """
    Syntax: feat_st = generate_all_features(data, save_path, channel_names, feat_set, params)

    Inputs:
        data          - either EEG filename or data dictionary with EEG
                         e.g. data dictionary: data_st = utils.gen_test_EEGdata(5*60, 64, 1)
        channel_names  - channel labels to process (default, process all)
                         e.g. ['C3-O1','C4-O2','F3-C3','F4-C4']; the outputs keep
                         the recording's channel order. None or [] processes all.
                         Each must be a nonempty string, unique without case, and
                         the label of exactly one channel; else ValueError
                         (select_channels). Connectivity uses the pairs among the
                         selected channels.
        feat_set       - list of features to compute,
                         e.g. ['spectral_relative_power','rEEG_CV', 'connectivity_BSI'];
                         a name in NEURAL_parameters.REMOVED_FEATURES, or any other name
                         not in NEURAL_parameters.SUPPORTED_FEATURES, raises ValueError
        params         - settings: a dictionary like NEURAL_parameters() returns,
                         e.g. params = NEURAL_parameters.NEURAL_parameters();
                         params['EPOCH_LENGTH'] = 32. Default None: NEURAL_parameters().
                         It must have the same keys at every level and the same
                         kinds of value (NEURAL_parameters.check_parameters raises
                         ValueError naming the setting otherwise). It is not changed;
                         each feature function gets its own copy of its group's
                         settings (params['spectral'], params['amplitude'],
                         params['rEEG'], params['FD'], params['connectivity']).
                         The epoch settings are params['EPOCH_LENGTH'],
                         ['EPOCH_OVERLAP'] and ['EPOCH_IGNORE_PRC_NANS'].
                         params['HOP_RULE'] sets how the hop of every kind of window is
                         computed: 'reference' (default, as neural_eeg_features 0.6.1)
                         or 'original' (as the original NEURAL; utils.gen_epoch_window);
                         each group that computes windows gets it with its settings
                         (NEURAL_parameters.group_settings).
                         params['FILTER_RULE'] sets the band-pass filter of the
                         amplitude, FD and rEEG features and connectivity_corr:
                         'reference' (default, as neural_eeg_features 0.6.1: each
                         channel's whole recording, as given here after empty channels
                         are dropped (original missing-data rule), filtered once per band and call (RecordingFilters,
                         utils.bandpass_recording), the epochs then cut from it by the
                         same code as the raw epochs; FILTER_REPLACE_ARTEFACTS has no
                         effect) or 'original' (each epoch, or rEEG window, filtered on
                         its own, as the original NEURAL). With 'reference' an epoch's
                         values depend on the whole recording: the taper scales the
                         first and last 2.5 % of it, and a gap (NaN, filtered as 0)
                         changes the samples near it, also in other epochs. With
                         'reference', for the features that filter and before any
                         is computed: each band must have a lower edge above 0 Hz and
                         an upper one below the Nyquist frequency, the recording more
                         samples than the filter pads (129), and no channel an
                         infinite sample (utils.check_bandpass and
                         check_finite_samples; ValueError naming the band or channel).
                         The epochs used (EPOCH_IGNORE_PRC_NANS) are decided on the
                         raw samples, as before.
                         params['MISSING_DATA_RULE'] sets how missing samples (NaN)
                         are handled: 'reference' (default since step 5, with
                         EPOCH_IGNORE_PRC_NANS 20, as neural_eeg_features 0.6.1:
                         EPOCH_IGNORE_PRC_NANS, which must be from 0 to 100, gives an
                         integer limit, int(n * EPOCH_IGNORE_PRC_NANS // 100) of an
                         epoch's n raw samples, for the spectral, FD and amplitude
                         features only (epoch_is_used); the six spectral features and
                         FD are NaN for an epoch with any non-finite sample;
                         connectivity leaves out each pair with a missing sample in
                         the epoch, NaN if none is left; rEEG has no threshold; every
                         median, over epochs and channels and in both tables, is of
                         the finite values only (median_over); channels without any
                         sample are kept, with NaN values) or 'original' (as the
                         original NEURAL, whose threshold was 50: an epoch, or rEEG
                         window, is used by every feature, connectivity included with
                         all its channels together, if less than EPOCH_IGNORE_PRC_NANS
                         percent of its samples are NaN; the features leave the NaN
                         out; the tables feats_median_ch and feats_median_all take
                         numpy's median, so any NaN there gives NaN; channels without
                         any sample are dropped). Each feature group gets it
                         with its settings (NEURAL_parameters.group_settings).
                         It also selects how the IBI features are computed (they
                         have no setting of their own): 'reference', with the burst
                         detector and IBI summaries of neural_eeg_features 0.6.1,
                         bundled (IBI_features.bundled_IBI), which need EEG sampled
                         at exactly 64 Hz: when an IBI feature is requested, any
                         other rate, or an infinite sample in a channel, raises
                         ValueError before anything is computed
                         (IBI_features.check_detector_rate, check_detector_samples);
                         resample first (preprocessing_EEG.main_preprocessing,
                         Fs_new=64, the default). 'original': IBI_features.main_IBI
                         as before (the separate py_burst_detector at a placeholder
                         path; without it, a printed message and NaN).
                         Unusable lengths and overlaps of the ordinary epochs
                         (check_epoch_settings, for every request) and of rEEG's
                         windows (check_reeg_window_settings, when an rEEG
                         feature is requested) raise ValueError naming the setting;
                         so do, with the reference hop rule, unusable spectral and
                         connectivity windows (NEURAL_parameters.check_windows), and a
                         spectral or connectivity FFT length shorter than the windows
                         (spectral_features.check_fft_length and
                         connectivity_features.check_connectivity_fft_length, when a
                         feature that uses them is requested: with the defaults, at
                         sampling rates of 1024.25 Hz or more; None or a longer n_fft
                         works).
                         params['FEATURE_SET_ALL'] is the feature set when feat_set
                         is None; a given feat_set decides both the features computed
                         and the columns (FEATURE_SET_ALL then only orders them, see
                         get_feature_names). Not read here: LP_fc, REMOVE_ART and
                         ART_*, which preprocessing_EEG.main_preprocessing reads
                         (from its own params, the same dictionary, or
                         NEURAL_parameters());
                         Fs_new, BI_MONT, EEG_DATA_DIR and EEG_DATA_DIR_CSV, which
                         nothing reads (main_preprocessing's Fs_new argument and
                         utils.set_bi_montage's montage have their own defaults); and
                         the top-level FREQ_BANDS and FILTER_REPLACE_ARTEFACTS, which
                         only set the groups' defaults in NEURAL_parameters(): to
                         change the bands or the NaN handling of a group, change
                         its own 'freq_bands' or 'FILTER_REPLACE_ARTEFACTS'.
                         Each band of a feature gets its own column (see
                         feature_column_names); two bands with the same edges
                         raise ValueError.

    Outputs:
        feats_per_epochs - features estimated over all epochs, of the last
                           per-channel feature of the call (not connectivity):
                           channels x epochs x its bands. For the IBI features
                           with the reference missing-data rule: each channel's
                           value of every IBI feature of the call, channels x 1
                           x the IBI columns (in the order of feat_pd_names), the
                           whole recording as the one epoch
        feat_pd_names - feature names for dataframe
        feat_st - dictionary containing results - not separated into individual frequency bands
        feats_median_ch - DataFrame containing the the median over all channels. Epoch output. Separated in freq bands
        feats_median_all - DataFrame containing the the median over all channels and epochs. Separated in freq bands

    The rows of feats_median_ch and feats_per_epochs are the ordinary epochs
    (EPOCH_LENGTH, EPOCH_OVERLAP; default 16 s with 75 % overlap, one every
    4 s, as neural_eeg_features 0.6.1). A recording shorter than one epoch
    raises ValueError when an epoch-based feature (any but IBI) is requested.
    The rEEG features use their own windows
    (params['rEEG']['EPOCH_LENGTH'] and ['EPOCH_OVERLAP'], default 128 s with
    50 % overlap, as neural_eeg_features 0.6.1; reeg_windows): each window's
    value is in the row of the ordinary epoch that starts with it (else the
    last one starting before it; reeg_window_rows), and the other rows are
    NaN; windows that would share a row raise ValueError. Their summaries
    are medians over the windows. A recording shorter
    than one rEEG window raises ValueError when an rEEG feature is requested
    (reeg_length_error). With both rEEG settings None, rEEG uses the ordinary
    epochs, as the original NEURAL.
    The IBI features use each channel's whole recording (no epochs): one value
    per channel, and their summary is the median over the channels (of the
    finite values with the reference missing-data rule), in feat_st and
    feats_median_all; their columns of feats_median_ch stay NaN. With the
    reference rule each channel is classified once per call, whichever IBI
    features are requested, and the per-channel values are returned in
    feats_per_epochs (above), as the reference package's per_channel rows;
    with the original rule they add nothing to feats_per_epochs, as before.

    Example:
        import utils
        import generate_all_features

        # generate 5 minutes of simulated multichannel EEG data, with 64 Hz sample frequency
        data_st = utils.gen_test_EEGdata(5 * 60, 64, 1)

        # select features to compute:
        feature_set = ['spectral_relative_power', 'rEEG_CV', 'connectivity_BSI']

        # generate all features:
        feats_per_epochs, feat_pd_names, feat_st, feats_median_ch, feats_median_all =
        generate_all_features.generate_all_features(data_st, feat_set=feature_set)

        # with other settings, e.g. 32 s epochs:
        from NEURAL_py_EEG import NEURAL_parameters
        params = NEURAL_parameters.NEURAL_parameters()
        params['EPOCH_LENGTH'] = 32
        feats_per_epochs, feat_pd_names, feat_st, feats_median_ch, feats_median_all =
        generate_all_features.generate_all_features(data_st, feat_set=feature_set, params=params)
    """

    if params is None:
        params = NEURAL_parameters.NEURAL_parameters()
        # ART_REF_CHECK is not read here (main_preprocessing reads it), but a
        # value in NEURAL_parameters.py that check_parameters would reject is
        # rejected here too, with the same message, as when params is given.
        NEURAL_parameters.art_ref_check(params)
    else:
        NEURAL_parameters.check_parameters(params)
        params = copy.deepcopy(params)  # the caller's settings are never changed
    # The missing-data rule, and with 'reference' its threshold (0 to 100 %),
    # before anything else is done.
    missing_rule = NEURAL_parameters.missing_data_rule(params)
    if missing_rule == "reference":
        NEURAL_parameters.check_missing_data_threshold(params["EPOCH_IGNORE_PRC_NANS"])

    # ---------------------------------------------------------------------
    # 1. load EEG data from .csv file
    # ---------------------------------------------------------------------

    if isinstance(data, dict):
        eeg_data = data["eeg_data"]
        Fs = data["Fs"]
        ch_labels = np.array(data["ch_labels"])
    else:
        eeg_data = pd.read_csv(data)
        Fs = int(data.split("_", -1)[-1][0:-4])
        ch_labels = np.array(eeg_data.columns)

    feats_per_epochs = np.array([])

    # select channels (before, any channel_names failed with a pandas KeyError)
    eeg_data, ch_labels = select_channels(eeg_data, ch_labels, channel_names)

    # or remove empty channels: with the original missing-data rule only; with
    # 'reference' they are kept, and their values are NaN (as
    # neural_eeg_features 0.6.1)
    irem = []
    if missing_rule == "original":
        for n in range(len(ch_labels)):
            if all(np.isnan(eeg_data[ch_labels[n]])):
                irem.append(n)

    if not not irem:
        for r in range(len(irem)):
            eeg_data = eeg_data.drop([ch_labels[irem[r]]], axis=1)
        ch_labels = np.delete(ch_labels, irem)

    N_channels = len(eeg_data.columns)

    # ---------------------------------------------------------------------
    # 2. generate features
    # ---------------------------------------------------------------------
    if feat_set is None:
        feat_set = params["FEATURE_SET_ALL"]
    # Removed and unknown (e.g. misspelt) names raise ValueError before any
    # feature is computed; a supported name missing from a custom
    # params['FEATURE_SET_ALL'] is still accepted.
    NEURAL_parameters.check_requested_features(feat_set)
    # The IBI features: with the reference missing-data rule, the bundled burst
    # detector of neural_eeg_features 0.6.1, which needs exactly 64 Hz and no
    # infinite sample: checked here, before anything is computed (as
    # neural_eeg_features checks the rate first). With 'original', main_IBI as
    # before.
    ibi_requested = [f for f in dict.fromkeys(feat_set) if f.split("_")[0] == "IBI"]
    bundled_ibi = missing_rule == "reference" and bool(ibi_requested)
    if bundled_ibi:
        IBI_features.check_detector_rate(Fs, ibi_requested)
        IBI_features.check_detector_samples(eeg_data, ch_labels)
    # The rows are the ordinary epochs, whatever is requested (the helpers
    # below check the same; here it comes before rEEG's windows).
    check_epoch_settings(params["EPOCH_LENGTH"], params["EPOCH_OVERLAP"], Fs)
    hop_rule = NEURAL_parameters.hop_rule(params)
    filter_rule = NEURAL_parameters.filter_rule(params)
    for feat_name in feat_set:
        feat_group = feat_name.split("_")[0]
        if feat_group == "spectral":
            spectral_features.check_spectral_windows(
                feat_name, NEURAL_parameters.group_settings(params, "spectral"), Fs)
            spectral_features.check_fft_length(feat_name, params["spectral"], Fs)
        elif feat_group == "connectivity":
            connectivity_features.check_connectivity_windows(
                feat_name, NEURAL_parameters.group_settings(params, "connectivity"), Fs)
            connectivity_features.check_connectivity_fft_length(feat_name, params["connectivity"], Fs)

    # The rEEG features need one of rEEG's own windows (as neural_eeg_features
    # 0.6.1, which checks this first: at least 128 s with the defaults), and
    # epoch-based features one complete ordinary epoch: raise before
    # computing anything. IBI-only requests (and an empty feature list) still
    # work on shorter recordings.
    reeg_requested = any(f.split("_")[0] == "rEEG" for f in feat_set)
    if reeg_requested:
        check_reeg_window_settings(params, Fs)
    # The settings are checked (the messages show them as given): from here on,
    # every number is a Python int or float.
    params, Fs = NEURAL_parameters.plain_settings(params), NEURAL_parameters.plain_number(Fs)
    if reeg_requested:
        error = reeg_length_error(len(eeg_data), Fs, params)
        if error is not None:
            raise error
    if any(f.split("_")[0] in EPOCH_GROUPS for f in feat_set) and epoch_count(
        len(eeg_data), Fs, params["EPOCH_LENGTH"], params["EPOCH_OVERLAP"], hop_rule=hop_rule
    ) < 1:
        raise shorter_than_one_epoch(len(eeg_data), Fs, params["EPOCH_LENGTH"], params["EPOCH_OVERLAP"],
                                     hop_rule=hop_rule)
    # The reference filter (whole recordings, filtered once per channel and
    # band, shared by the features of this call): its bands, the length it
    # needs and finite samples are checked before anything is computed.
    filters = None
    if filter_rule == "reference":
        filtering = [f for f in dict.fromkeys(feat_set) if feature_filter_bands(params, f)]
        for feat_name in filtering:
            group = feat_name.split("_")[0]
            utils.check_bandpass(feature_filter_bands(params, feat_name), Fs, len(eeg_data),
                                 "params[%r]['freq_bands']" % group)
        if filtering:
            for label in ch_labels:
                utils.check_finite_samples(eeg_data[label], label)
            filters = RecordingFilters(eeg_data, Fs)
    # The settings of the requested features are checked here, once, before
    # any epoch is cut: with the reference missing-data rule their bands and
    # window names too; with either rule the methods, Higuchi's qmax, the
    # coherence threshold, FILTER_REPLACE_ARTEFACTS and, with the original
    # hop rule, the windows (utils.check_calculation_settings).
    if missing_rule == "reference":
        check_reference_settings(params, feat_set, Fs)
    else:
        check_original_rule_settings(params, feat_set, Fs)
    # rEEG's own windows and the rows they go in (None: rEEG on the ordinary epochs)
    reeg_own_windows = reeg_windows(len(eeg_data), Fs, params) if reeg_requested else None
    if reeg_own_windows is not None:
        reeg_rows = reeg_window_rows(reeg_own_windows, len(eeg_data), Fs, params)

    N_feats = len(feat_set)

    # A) iterate over features

    max_num_epochs = get_max_num_epochs(params, len(eeg_data), Fs)
    feat_pd_names = get_feature_names(params, feat_set)
    tmp1 = np.zeros([1, len(feat_pd_names)])
    tmp2 = np.zeros([max_num_epochs, len(feat_pd_names)])
    tmp1.fill(np.nan)
    tmp2.fill(np.nan)
    feats_median_all = pd.DataFrame(data=tmp1, columns=feat_pd_names)
    feats_median_ch = pd.DataFrame(
        data=tmp2[:, :98], columns=feat_pd_names[:98]
    )  # keeps the first 98 columns; the 23-name default set has fewer (59 with
    # the default bands; 74 with the original's four rEEG bands), so this
    # includes the 4 IBI columns, which stay NaN here

    feat_st = dict()
    ibi_channels = None  # the bundled detector's IBI values of each channel, computed once
    for n in range(N_feats):
        # print('%i / %i' % (n, N_feats-1))
        L_feature = size_feature(feat_set[n], params)
        feat_group = feat_set[n].split("_")
        feat_group = feat_group[0]

        # ---------------------------------------------------------------------
        # SPECTRAL and AMPLITUDE
        # (analysis on a per-channel basis and divide each channel into epochs)
        # ---------------------------------------------------------------------
        if feat_group in ["amplitude", "spectral", "rEEG", "FD"]:

            # B) iterate over all channels
            feats_channel = np.empty([N_channels, L_feature])
            feats_channel.fill(np.nan)
            # rEEG on its own windows (reeg_windows): one value per window, in
            # the row of the ordinary epoch with the same start (reeg_window_rows)
            own_windows = feat_group == "rEEG" and reeg_own_windows is not None
            # The reference filter: the bands of this feature ([] if it does not
            # filter, or with the original filter rule, which filters each epoch
            # in its feature function)
            bands = feature_filter_bands(params, feat_set[n]) if filters is not None else []

            for c in range(N_channels):
                # With the reference missing-data rule a channel without a
                # finite sample is not filtered: its epochs are not computed
                # (below), and its values stay NaN.
                channel_bands = [] if missing_rule == "reference" and utils.no_finite_sample(
                    eeg_data[ch_labels[c]]) else bands
                if own_windows:
                    x_epochs = reeg_window_samples(eeg_data[ch_labels[c]], reeg_own_windows)
                    # each band's filtered whole recording, cut by the same code
                    filtered_epochs = [reeg_window_samples(filters.get(ch_labels[c], band), reeg_own_windows)
                                       for band in channel_bands]
                else:
                    x_epochs = overlap_epochs(
                        eeg_data[ch_labels[c]],
                        Fs,
                        params["EPOCH_LENGTH"],
                        params["EPOCH_OVERLAP"],
                        hop_rule=hop_rule,
                    )
                    filtered_epochs = [overlap_epochs(filters.get(ch_labels[c], band), Fs, params["EPOCH_LENGTH"],
                                                      params["EPOCH_OVERLAP"], hop_rule=hop_rule)
                                       for band in channel_bands]
                N_epochs = len(x_epochs)

                if c == 0:
                    feats_per_epochs = np.empty([N_channels, max_num_epochs if own_windows else N_epochs, L_feature])
                    feats_per_epochs.fill(np.nan)

                # C) iterate over epochs
                feats_epochs = np.empty([N_epochs, L_feature])
                feats_epochs.fill(np.nan)

                for e in range(N_epochs):
                    # With the reference missing-data rule, rEEG has no threshold
                    # (as neural_eeg_features 0.6.1); its summaries use the finite
                    # ranges. A window without a finite sample is NaN, not
                    # computed (nor filtered): epoch_is_used rejects it.
                    if (missing_rule == "reference" and feat_group == "rEEG"
                            and not utils.no_finite_sample(x_epochs[e])) or epoch_is_used(
                        x_epochs[e], params["EPOCH_IGNORE_PRC_NANS"], missing_rule
                    ):
                        # Each call gets its own copy of its group's settings
                        # (spectral_power, for one, changes the dictionary it is
                        # given), as before, when each made its own with
                        # NEURAL_parameters().
                        group_params = NEURAL_parameters.group_settings(params, feat_group)
                        # this epoch's filtered samples, one array per band
                        extra = {"filtered": [band_epochs[e] for band_epochs in filtered_epochs]} if channel_bands else {}
                        if feat_group == "spectral":
                            tmp = spectral_features.main_spectral(
                                x_epochs[e], Fs, feat_set[n], group_params
                            )
                        elif feat_group == "FD":
                            tmp = fd_features.main_fd(x_epochs[e], Fs, feat_set[n], group_params, **extra)
                        elif feat_group == "amplitude":
                            tmp = amplitude_features.main_amplitude(
                                x_epochs[e], Fs, feat_set[n], group_params, **extra
                            )
                        elif feat_group == "rEEG":
                            tmp = rEEG.main_rEEG(x_epochs[e], Fs, feat_set[n], group_params, **extra)
                        else:
                            raise ValueError(
                                'Incorrect "feat_group" - should not have entered here'
                            )

                        feats_epochs[e, :] = tmp
                if own_windows:
                    feats_per_epochs[c, reeg_rows, :] = feats_epochs  # the other rows stay NaN
                else:
                    feats_per_epochs[c, :, :] = feats_epochs
                # Median over all epochs
                feats_channel[c, :] = median_over(feats_epochs, missing_rule, np.nanmedian)
            # Median over all channels
            feat_st[feat_set[n]] = median_over(feats_channel, missing_rule, np.nanmedian)

            feats_median_ch = add_feat_data_to_array(
                feats_median_ch,
                median_over(feats_per_epochs, missing_rule, np.median),
                feat_pd_names,
                feat_set[n],
                params,
            )
            feats_median_all = add_feat_data_to_array(
                feats_median_all,
                np.array([median_over(feats_channel, missing_rule, np.median)]),
                feat_pd_names,
                feat_set[n],
                params,
            )
        # ---------------------------------------------------------------------
        # CONNECTIVITY FEATURES
        # (use over all channels but also divide into epochs)
        # ---------------------------------------------------------------------
        elif feat_group == "connectivity":
            dum_row = []
            x_epochs = []  # This is only to suppress warning
            for c in range(N_channels):
                tmp = overlap_epochs(
                    eeg_data[ch_labels[c]],
                    Fs,
                    params["EPOCH_LENGTH"],
                    params["EPOCH_OVERLAP"],
                    hop_rule=hop_rule,
                )
                if c == 0:
                    dum_row, dumy = tmp.shape
                    x_epochs = np.empty([N_channels, dum_row, dumy])
                    x_epochs.fill(np.nan)
                x_epochs[c, :, :] = tmp

            N_epochs = dum_row
            # The reference filter (connectivity_corr only): per band, the
            # epochs of each channel's filtered whole recording, cut by the
            # same code as the raw ones: [band][channel][epoch][sample]
            # With the reference missing-data rule a channel without a finite
            # sample is not filtered: its (NaN) samples stand for its filtered
            # ones, and main_connectivity leaves out its pairs.
            bands = feature_filter_bands(params, feat_set[n]) if filters is not None else []
            filtered_epochs = [np.array([overlap_epochs(
                eeg_data[ch_labels[c]] if missing_rule == "reference" and utils.no_finite_sample(eeg_data[ch_labels[c]])
                else filters.get(ch_labels[c], band), Fs, params["EPOCH_LENGTH"], params["EPOCH_OVERLAP"],
                hop_rule=hop_rule) for c in range(N_channels)]) for band in bands]

            # B) iterate over epochs:
            feats_epochs = np.empty([N_epochs, L_feature])
            feats_epochs.fill(np.nan)
            for e in range(N_epochs):
                x_ep = x_epochs[:, e, :]
                L_nans = len(np.where(np.isnan(x_ep))[0])
                # With the reference missing-data rule there is no threshold:
                # main_connectivity leaves out each pair with missing samples.
                if missing_rule == "reference" or 100 * (L_nans / x_ep.size) < params["EPOCH_IGNORE_PRC_NANS"]:
                    extra = {"filtered": [band_epochs[:, e, :] for band_epochs in filtered_epochs]} if bands else {}
                    tmp = connectivity_features.main_connectivity(
                        x_ep, Fs, feat_set[n], ch_labels,
                        NEURAL_parameters.group_settings(params, "connectivity"), **extra
                    )
                    feats_epochs[e, :] = tmp
            # Median over all epochs
            feat_st[feat_set[n]] = median_over(feats_epochs, missing_rule, np.nanmedian)
            feats_median_ch = add_feat_data_to_array(
                feats_median_ch, feats_epochs, feat_pd_names, feat_set[n], params
            )
            feats_median_all = add_feat_data_to_array(
                feats_median_all,
                np.array([median_over(feats_epochs, missing_rule, np.nanmedian)]),
                feat_pd_names,
                feat_set[n],
                params,
            )

        elif feat_group == "IBI":
            # B) iterate over epochs:
            feats_channel = np.empty([N_channels, L_feature])
            feats_channel.fill(np.nan)
            if bundled_ibi:
                # With the reference missing-data rule, as neural_eeg_features
                # 0.6.1: each channel's whole recording classified once, and all
                # the requested IBI features summarised from it, at the first
                # IBI feature of the call (IBI_features.bundled_IBI); then the
                # median over the channels of the finite values (median_over).
                if ibi_channels is None:
                    ibi_channels = [IBI_features.bundled_IBI(eeg_data[ch_labels[c]].to_numpy(), Fs, ibi_requested)
                                    for c in range(N_channels)]
                feats_channel[:, 0] = [values[feat_set[n]] for values in ibi_channels]
                # The per-channel values, as the reference package's per_channel
                # rows: each channel's value of every IBI feature of the call,
                # (channels, 1, IBI columns in the order of feat_pd_names); the
                # whole recording is the one "epoch". feats_median_ch has one
                # row per epoch, so its IBI columns stay NaN.
                ibi_columns = sorted(ibi_requested,
                                     key=lambda f: feat_pd_names.index(feature_column_names(params, f)[0]))
                feats_per_epochs = np.array([[values[f] for f in ibi_columns] for values in ibi_channels],
                                            dtype=float).reshape(N_channels, 1, len(ibi_columns))
            else:
                for c in range(N_channels):
                    feats_channel[c, :] = IBI_features.main_IBI(
                        eeg_data[ch_labels[c]].to_numpy(), Fs, feat_set[n]
                    )

            # and the median over all channels
            feat_st[feat_set[n]] = median_over(feats_channel, missing_rule, np.nanmedian)
            feats_median_all = add_feat_data_to_array(
                feats_median_all,
                np.array([median_over(feats_channel, missing_rule, np.nanmedian)]),
                feat_pd_names,
                feat_set[n],
                params,
            )

    if save_p_l is not None:
        save_p_l = save_p_l + "_all_med"
        utils.save_pd_as_file(feats_median_all, save_p_l)
        save_p_l = save_p_l + "_ch_med"
        utils.save_pd_as_file(feats_median_ch, save_p_l)

    return feats_per_epochs, feat_pd_names, feat_st, feats_median_ch, feats_median_all


def get_feature_names(params, feat_set):
    """
    The purpose of this function to create an array that contains all the features names. This is the feature name,
    channel and frequency band. Array will be nans and one for every channel in the 'BI_MONT' param except for the
    connectivity features

    The columns are those of the features in feat_set (each once), in the
    order of params['FEATURE_SET_ALL']; a feature of feat_set that is not in
    params['FEATURE_SET_ALL'] comes after those, in the order of feat_set.
    (Before, a feature missing from params['FEATURE_SET_ALL'] got no column,
    and generate_all_features failed after computing it.) Each feature has
    one column per frequency band (feature_column_names).

    :param feat_set: The feature set being examined
    :param params: The parameters for the neural dataset
    :return: numpy string array containing feature names for all different frequency bands
    """
    order = list(params["FEATURE_SET_ALL"])
    features = list(dict.fromkeys(feat_set))  # each feature once, in the order given
    features.sort(key=lambda feat: order.index(feat) if feat in order else len(order))  # stable
    names = []
    for feat in features:
        names.extend(feature_column_names(params, feat))

    return names


def feature_band_edges(params, feat_name):
    """The (low, high) edges in Hz of each frequency band of feature
    feat_name, one per column: the IBI features have the one band [0.5, 30],
    spectral_edge_frequency the spectral 'total_freq_bands', every other
    feature its group's 'freq_bands'. A flat list [low, high] is one band
    (only its first two values are used, as main_fd does); otherwise each
    row is a band, including a single row [[low, high]] (as a list or a
    numpy array; before, a single row was taken for a flat pair and failed
    with IndexError)."""
    feat_group = feat_name.split("_")[0]
    if feat_group == "IBI":
        bands = np.array([0.5, 30])
    elif (
        "total_freq_bands" in params[feat_group].keys()
        and feat_name == "spectral_edge_frequency"
    ):
        bands = np.array(params[feat_group]["total_freq_bands"])
    else:
        bands = np.array(params[feat_group]["freq_bands"])

    if bands.ndim == 1:
        return [(bands[0], bands[1])]
    return [(band[0], band[1]) for band in bands]


def band_edge_label(edge):
    """One band edge as written in a column name: a whole number as an
    integer ('4', '30') and 0.5 as '05', as before (so the default column
    names are unchanged); any other value in full, with 'p' for the decimal
    point ('4p1', '0p25', '1p5'). Distinct edges thus get distinct labels.
    (Before, every edge except a lower edge of 0.5 was cut to its integer
    part: bands [0.5, 4.1] and [0.5, 4.9] both gave '05_4', and the second
    band's values overwrote the first's.)"""
    edge = float(edge)
    if edge == 0.5:
        return "05"
    if edge.is_integer():
        return str(int(edge))
    return repr(edge).replace(".", "p")


def feature_column_names(params, feat_name):
    """The column names of feature feat_name, one per band of
    feature_band_edges: feat_name + '__' + low + '_' + high (band_edge_label),
    e.g. 'spectral_power__05_4'. Two bands with the same edges would give
    the same name, so that raises ValueError naming them."""
    edges = feature_band_edges(params, feat_name)
    names = [feat_name + "__" + band_edge_label(low) + "_" + band_edge_label(high) for low, high in edges]
    for i, name in enumerate(names):
        if name in names[:i]:
            first = names.index(name)
            raise ValueError(
                "%s: frequency bands %d %r and %d %r give the same column name %r; "
                "each band of a feature must differ"
                % (feat_name, first, [float(e) for e in edges[first]], i, [float(e) for e in edges[i]], name)
            )
    return names


def get_max_num_epochs(params, N, Fs):
    """
    The purpose of this function is to find what the maximum number of epochs is so an empty nan np array can be made

        Inputs:
        params:           the parameter set
        N:                the number of samples in a single channel of an EEG
        Fs:               sampling frequency

    Outputs:
        a:                returns the number of epochs that will be generated

    The count comes from epoch_count, as in overlap_epochs (same hop, same
    rule: complete epochs only), so it always equals the number of epochs; it
    is 0 for a recording shorter than one epoch, where epoch-based features
    raise ValueError and an IBI-only request leaves the table empty. (Before
    commit 90543fc it used the hop of a 'hamm' window, one sample shorter
    than overlap_epochs' 'rect' hop at 50 % overlap when the epoch length in
    samples is odd: the two counts could then differ and
    generate_all_features failed.)
    """
    return epoch_count(N, Fs, params["EPOCH_LENGTH"], params["EPOCH_OVERLAP"],
                       hop_rule=NEURAL_parameters.hop_rule(params))


def add_feat_data_to_array(all_data, new_data, feat_pd_names, feat_name, params):
    """
    Update all_data array by appending the new data. The new data contains the data from all freq bands

    Syntax: all_data = add_feat_data_to_array(all_data, new_data, feat_pd_names, feat_name, params)

    Inputs:
        all_data:               Full data array for all features
        new_data:               New data for all feat bands of 'feat_name'
        feat_pd_names:          All the feature names (with bands and channels)
        feat_name:              Name of current feature
        params:                 Needed to get the feature group

    Outputs:
        packaged_data:    dictionary including EEG data (referential montage), sampling
                          frequency, and channel labels. Data are pandas DataFrame
    """

    # the same column names as get_feature_names, band b of new_data in column b
    for b, a_feat_name in enumerate(feature_column_names(params, feat_name)):

        if a_feat_name not in feat_pd_names:
            raise ValueError(
                "Feature name %s does not exist - check code" % a_feat_name
            )

        # idx = [i for i, s in enumerate(feat_pd_names) if s == a_feat_name]

        # print(a_feat_name)
        if new_data.shape[0] == 1:
            all_data[a_feat_name] = [new_data[0][b]]
        else:
            all_data[a_feat_name] = new_data[:, b]

    return all_data
