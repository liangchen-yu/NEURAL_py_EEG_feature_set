# Author:       Brian Murphy
# Date started: 30/01/2020
# Last updated: <25/07/2022 16:40:13 (BrianM)>

import functools
import math
import numbers
import numpy as np
from scipy import signal
from scipy.interpolate import interp1d
from scipy.interpolate import PchipInterpolator
import random
import warnings
import matplotlib.pyplot as plt
import pandas as pd
import pyedflib
from NEURAL_py_EEG import mfiltfilt
from NEURAL_py_EEG.NEURAL_parameters import check_hop_rule, check_window_overlap, plain_number


# The window names get_window knows (in any case), and so the windows of the
# spectral and connectivity features (gen_epoch_window).
WINDOW_NAMES = ("hamm", "hamming", "hann", "hanning", "rect", "rectangular", "black", "blackman",
                "blackmanharris", "kaiser", "tuke", "tukey", "bart", "bartlett")


# noinspection SpellCheckingInspection
def get_window(win_length, win_type, Npad=0):
    """
    USE: win = get_window( win_length, win_type )

    INPUT:
          win_length = length of window - samples
          win_type   = type of window: { 'rect' | 'hamm' | 'hann' | 'tuke' | 'bart' }
          Npad       = (optional) zero-pad window to length Npad.

    OUTPUT:
          win = window

    EXAMPLE:
        import utils
        import matplotlib.pyplot as plt

        N = 64
        win = utils.get_window(N, 'hamm', 100)
        plt.plot(win)
        plt.show()

    (int,str) -> list

    Pass in a window length and window type string and return a window

    """

    win_type = win_type.lower()

    if win_type == "hamm" or win_type == "hamming":
        win = np.hamming(win_length)
    elif win_type == "hann" or win_type == "hanning":
        win = np.hanning(win_length)
    elif win_type == "rect" or win_type == "rectangular":
        win = np.ones(win_length)
    elif win_type == "black" or win_type == "blackman":
        win = np.blackman(win_length)
    # SciPy 1.13 removed these from signal; signal.windows has them since 1.1.
    elif win_type == "blackmanharris":
        win = signal.windows.blackmanharris(win_length)
    elif win_type == "kaiser":
        win = np.kaiser(win_length, 5)
    elif win_type == "tuke" or win_type == "tukey":
        win = signal.windows.tukey(win_length)
    elif win_type == "bart" or win_type == "bartlett":
        win = signal.windows.bartlett(win_length)
    else:
        raise ValueError("Name of window function incorrect. Name: %s" % win_type)

    win = np.roll(win, math.ceil(len(win) / 2))

    if Npad != 0:
        win = pad_win(win, Npad)

    return win


def pad_win(w, Npad):
    """
    --------------------------------------------------------------------------------

     Pad window to Npad.

     Presume that positive window indices are first.

     When N is even use method described in [1]

       References:
         [1] S. Lawrence Marple, Jr., Computing the discrete-time analytic
         signal via FFT, IEEE Transactions on Signal Processing, Vol. 47,
         No. 9, September 1999, pp.2600--2603.

    --------------------------------------------------------------------------------
    """
    w_pad = np.zeros(Npad)
    N = len(w)
    Nh = np.floor(N / 2).astype(int)
    if Npad < N:
        raise ValueError("Npad is less than N")

    # Trivial case
    if N == Npad:
        return w

    # For N odd:
    if N % 2 == 1:
        n = list(range(Nh + 1))
        w_pad[n] = w[n]
        n = np.array(range(Nh))
        w_pad[Npad - n - 1] = w[N - n - 1]

        # For N even:
        # split the Nyquist frequency in two and distribute over positive
        # and negative indices.
    else:
        n = list(range(Nh))
        w_pad[n] = w[n]
        w_pad[Nh] = w[Nh] / 2

        n = np.array(range(Nh - 1))
        w_pad[Npad - n - 1] = w[N - n - 1]
        w_pad[Npad - Nh] = w[Nh] / 2
    return w_pad


def index_like_pandas2(x):
    """Make x[positions] pick the same samples that pandas < 3 picked.

    pandas 3 uses labels. Keep Series with the listed index types unchanged;
    use array positions for other Series. Leave non-Series inputs unchanged.
    """
    if isinstance(x, pd.Series) and x.index.inferred_type not in (
        "integer",
        "mixed-integer",
        "floating",
        "complex",
    ):
        return x.to_numpy()
    return x


def no_finite_sample(x):
    """True if x has samples and none of them is finite (each NaN or
    +/-inf): an empty epoch or channel for the reference missing-data rule
    (params['MISSING_DATA_RULE'])."""
    x = np.asarray(x, dtype=float)
    return x.size > 0 and not np.isfinite(x).any()


def finite_median(values, axis=None):
    """The median of the finite values of values (NaN and +/-inf left out)
    along axis, NaN where there are none, without numpy's "All-NaN slice"
    (or "Mean of empty slice") warning: neural_eeg_features 0.6.1's
    _numeric.median, along an axis. On finite values it is np.nanmedian's
    (and np.median's) result."""
    values = np.asarray(values, dtype=float)
    finite = np.where(np.isfinite(values), values, np.nan)
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", "All-NaN slice encountered", RuntimeWarning)
        warnings.filterwarnings("ignore", "Mean of empty slice", RuntimeWarning)
        return np.nanmedian(finite, axis=axis)


def safe_divide(numerator, denominator):
    """numerator / denominator, or NaN if either is not finite or the
    denominator is 0 (neural_eeg_features 0.6.1's _numeric.divide)."""
    if not np.isfinite(numerator) or not np.isfinite(denominator) or denominator == 0:
        return np.nan
    return float(numerator / denominator)


def hop_length(size, overlap, hop_of, win_type="rect"):
    """
    The hop in samples between windows of size samples that overlap by overlap
    percent, as neural_eeg_features 0.6.1 computes it (its expressions, so
    that the floating-point results are the same too). hop_of is the kind of
    window:

        'epoch'     the ordinary epochs (extraction._epochs, line 210)
        'spectral'  the windows of a spectrum: spectral and connectivity
                    features (spectral.spectral_hop, lines 37-39; Bartlett:
                    overlap 0, so a hop of size)
        'range'     rEEG's range windows (_numeric.hop_size, lines 77-83)

    Only the range windows' hop depends on the type of window. Within the
    reference package's limits (overlap 0 to 99 %, at least two samples;
    ValueError otherwise): outside them these formulas give a hop for settings
    that have none. The original NEURAL's hops are in gen_epoch_window
    (hop_rule 'original').
    """
    size, overlap = plain_number(size), plain_number(overlap)
    check_window_overlap(overlap, "The overlap")
    if size < 2:
        raise ValueError("A window must span at least two samples; got %r" % (size,))
    if hop_of == "epoch":
        return size - int(size * overlap // 100)
    if hop_of == "spectral":
        return max(1, int(size - size * overlap / 100))
    if hop_of == "range":
        base = size - 1 if win_type == "hamm" else size + 1 if win_type == "hann" else size
        return max(1, int(np.ceil(base * (1 - overlap / 100))))
    raise ValueError("hop_of must be 'epoch', 'spectral' or 'range'; got %r" % (hop_of,))


# noinspection SpellCheckingInspection
def gen_epoch_window(L_overlap, L_epoch, win_type, Fs, GEN_PSD=None, hop_rule="reference", hop_of=None):
    """
    Syntax: L_hop, L_epoch, win_epoch = gen_epoch_window(L_overlap, L_epoch, win_type, Fs)

    Inputs:
        L_overlap - precentage overlap
        L_epoch   - epoch size (in seconds)
        win_type  - window type, e.g. 'hamm' for Hamming window
        Fs        - sampling frequency (in Hz)
        GEN_PSD   - 1 for the windows of a spectrum (default None: 0)
        hop_rule  - params['HOP_RULE']: 'reference' (default; the hop of
                    neural_eeg_features 0.6.1, hop_length) or 'original' (the hop of
                    the original NEURAL: ceil((L - 1) * ((100 - overlap) / 100)) for a
                    spectrum, else ceil(b * ((100 - overlap) / 100)) with b = L, L - 1 for
                    'hamm' and L + 1 for 'hann')
        hop_of    - the kind of window for the reference package's hop (hop_length);
                    default 'spectral' if GEN_PSD, else 'epoch'

    Outputs:
        L_hop     - hop size (in samples)
        L_epoch   - epoch size (in samples)
        win_epoch - window, of length L_epoch

    Example:
        import utils
        import matplotlib.pyplot as plt
        import numpy as np

        overlap = 50
        win_length = 2
        Fs = 64

        L_hop, L_epoch, win_epoch = utils.gen_epoch_window(overlap, win_length, 'hamm', Fs)

        print('hop length=%d; epoch length=%d' % (L_hop, L_epoch))
        plt.figure(1)
        ttime = np.array(range(len(win_epoch))) / Fs
        plt.plot(ttime, win_epoch)
        plt.show()

    (int, int, str, int) -> int, int, list

    L_hop, L_epoch, win_epoch = gen_epoch_window(win_overlap, win_length, win_type, fs)
    window

    """
    if GEN_PSD is None:
        GEN_PSD = 0

    # before any arithmetic: NumPy scalars can overflow or round in their type
    L_overlap, L_epoch, Fs = plain_number(L_overlap), plain_number(L_epoch), plain_number(Fs)
    check_hop_rule(hop_rule)
    if hop_rule == "reference":
        L_epoch = math.floor(L_epoch * Fs)
        L_hop = hop_length(L_epoch, L_overlap, hop_of or ("spectral" if GEN_PSD else "epoch"), win_type)
        win_epoch = get_window(L_epoch, win_type)
        win_epoch = np.roll(win_epoch, math.floor(len(win_epoch) / 2))
        # The end weights of a 'hamm' rEEG range window (hop_of 'range') of an
        # odd number of samples are halved, as in neural_eeg_features 0.6.1
        # (reeg.range_trace, its only such weighting). Every other window
        # keeps the original rule, as before step d: the end weights halved
        # for 2 and 3 samples (L // 2 == 1), as in the original branch below.
        halved = L_epoch % 2 == 1 if hop_of == "range" else L_epoch // 2 == 1
        if not GEN_PSD and win_type == "hamm" and halved:
            win_epoch[0] = win_epoch[0] / 2
            win_epoch[-1] = win_epoch[-1] / 2
        return L_hop, L_epoch, win_epoch

    # the original NEURAL
    L_hop = (100 - L_overlap) / 100
    L_epoch = math.floor(L_epoch * Fs)

    if GEN_PSD:
        # ---------------------------------------------------------------------
        # if PSD
        # ---------------------------------------------------------------------
        L_hop = np.ceil((L_epoch - 1) * L_hop)
        if np.isfinite(L_hop) and L_hop != 0:  # (a hop of 0 fails in gen_STFT, as before)
            L_hop = int(L_hop)

        win_epoch = get_window(L_epoch, win_type)
        win_epoch = np.roll(win_epoch, math.floor(len(win_epoch) / 2))
    else:
        """ ---------------------------------------------------------------------
        otherwise, if using an overlap-and-add method, then for window w[n]
        âˆ‘â‚˜ w[n - mR] = 1 over all n (R = L_hop )
        
        Smith, J.O. "Overlap-Add (OLA) STFT Processing", in 
        Spectral Audio Signal Processing,
        http://ccrma.stanford.edu/~jos/sasp/Hamming_Window.html, online book, 
        2011 edition, accessed Nov. 2016.
        
        
        there are some restrictions on this:
        e.g. for Hamming window, L_hop = (L_epoch-1)/2, (L_epoch-1)/4, ... 
        ---------------------------------------------------------------------
        """
        if win_type == "hamm":
            L_hop = (L_epoch - 1) * L_hop
        elif win_type == "hann":
            L_hop = (L_epoch + 1) * L_hop
        else:
            L_hop = L_epoch * L_hop

        L_hop = math.ceil(L_hop)
        win_epoch = get_window(L_epoch, win_type)
        win_epoch = np.roll(win_epoch, math.floor(len(win_epoch) / 2))

        if win_type == "hamm" and L_epoch // 2 == 1:
            win_epoch[0] = win_epoch[0] / 2
            win_epoch[-1] = win_epoch[-1] / 2

    return L_hop, L_epoch, win_epoch


def gen_test_EEGdata(dur, Fs, include_bipolar=0, discont_activity=0):
    """
    Syntax: data_st = gen_test_EEGdata(dur, Fs, include_bipolar, discont_activity)

    Inputs:
        dur:              duration of EEG-like data in seconds (default 300 seconds)
        Fs:               sampling frequency
        include_bipolar:  include the bipolar montage aswell as the referential
        discont_activity: discontinuous-like activity of preterm EEG (bursts and inter-bursts)

    Outputs:
        packaged_data:    dictionary including EEG data (referential montage), sampling
                          frequency, and channel labels. Data are pandas DataFrame

    Example:
        import utils
        import matplotlib.pyplot as plt
        import numpy as np
        Fs = 64
        data_st = utils.gen_test_EEGdata(32, Fs, discont_activity=1)
        x = data_st['eeg_data'][data_st['ch_labels'][0]].values

        plt.figure(1)
        ttime = np.array(range(len(x)))/Fs
        plt.plot(ttime, x)
        plt.xlabel('time (seconds)')
        plt.ylabel('$\\mu$V')
        plt.show()

    """
    N = int(np.floor(dur * Fs))

    """---------------------------------------------------------------------
    generate white Gaussian noise and filter with moving average filter
    (referential montage has common signal)
    ---------------------------------------------------------------------"""

    L_ma = Fs / 4
    L_ma_noise = np.ceil(Fs / 16)
    N_channels = 9

    eeg_common = 5 * signal.lfilter(
        [1 / L_ma for a in range(int(L_ma))], 1, np.random.randn(int(N))
    )

    eeg_data_ref = (
        signal.lfilter(
            [1 / L_ma for a in range(int(L_ma))], 1, np.random.randn(N_channels, N)
        )
        + (
            signal.lfilter(
                [1 / L_ma_noise for a in range(int(L_ma_noise))],
                1,
                np.random.randn(N_channels, N),
            )
        )
        / 100
        + eeg_common
    )

    if discont_activity:
        ibursts = np.array(
            [random.randint(0, N - 1) for a in range(int(dur / 100) * Fs)]
        )
        amps = np.abs(1 + np.random.uniform(0, 1, [1, int(dur / 100) * Fs]))

        bursts = np.zeros([1, N])
        bursts[0][ibursts] = 1 * amps

        L_win = Fs * 2
        bursts_smooth = 100 * signal.lfilter(np.hamming(L_win) / L_win, 1, bursts)

        eeg_data_ref = 10 * (eeg_data_ref + (eeg_data_ref * (20 * bursts_smooth)))

    else:
        eeg_data_ref = eeg_data_ref * 50

    ch_labels_bi = [
        ["F4", "C4"],
        ["F3", "C3"],
        ["C4", "T4"],
        ["C3", "T3"],
        ["C4", "Cz"],
        ["Cz", "C3"],
        ["C4", "O2"],
        ["C3", "O1"],
    ]

    ch_labels_ref = ["C3", "C4", "Cz", "F3", "F4", "O1", "O2", "T3", "T4"]

    eeg_data_ref = pd.DataFrame(data=np.transpose(eeg_data_ref), columns=ch_labels_ref)
    packaged_data = {
        "eeg_data_ref": eeg_data_ref,
        "Fs": Fs,
        "ch_labels_ref": list(eeg_data_ref.columns),
    }

    if include_bipolar:
        packaged_data["ch_labels_bi"] = ch_labels_bi
        eeg_data, dum = set_bi_montage(eeg_data_ref, Fs, ch_labels_bi)
        packaged_data["eeg_data"] = eeg_data
        packaged_data["ch_labels"] = list(eeg_data.columns)

    return packaged_data


def set_bi_montage(sigs, Fs, bi_mont=None):
    """
    set_bbiploar_montage: Convert monopolar (referential) to bi-polar montgage

    Syntax: bi_sigs, bi_labels = set_bi_montage(sigs,channel_names)

    Inputs:
        sigs          - EEG data in referential montage - pd dataframe
        channel_names - cell of referential channel names
                         e.g. ['C3','C4','F3','F4']
        bi_mont - Bipolar montage

    Outputs:
        bi_sigs   - EEG data in referential montage
        bi_labels - cell of bipolar channel names
                    e.g. ['C3-O1','C4-O2', 'F3-C3', 'F4-C4']

    Example:
        import utils
        Fs = 64
        data_st = utils.gen_test_EEGdata(32, Fs, 1)

        x_ref = data_st['eeg_data_ref']
        ch_labels_ref = data_st['ch_labels_ref']
        BI_MONT=[['F4','C4'], ['F3','C3'], ['C4','T4'], ['C3','T3'], ['C4','Cz'], ['Cz','C3'], ['C4','O2'], ['C3','O1']]

        x_bi, ch_labels_bi = utils.set_bi_montage(x_ref, ch_labels_ref, BI_MONT)
    """
    if bi_mont is None:
        bi_mont = [
            ["C3", "O1"],
            ["C4", "O2"],
            ["Cz", "C3"],
            ["C4", "Cz"],
            ["C3", "T3"],
            ["C4", "T4"],
            ["F3", "C3"],
            ["F4", "C4"],
        ]

    channel_names = list(sigs.columns)
    montage_data = pd.DataFrame()
    montage_channels = []
    loop_index = 0

    for pair in range(len(bi_mont)):
        if bi_mont[pair][0] in channel_names and bi_mont[pair][1] in channel_names:
            tmp = bi_mont[pair][0] + "_" + bi_mont[pair][1]
            montage_channels.append(tmp)
            tmp_data = sigs[bi_mont[pair][0]] - sigs[bi_mont[pair][1]]
            montage_data.insert(
                loop_index, bi_mont[pair][0] + "_" + bi_mont[pair][1], tmp_data
            )
            loop_index += 1

    return montage_data, montage_channels


def filter_zerophase(
    x, Fs=1, LP_fc=-1, HP_fc=-1, L_filt=0, win_type="hamming", DBplot=0
):
    """
    filter_zerophase: Simple implementation of zero-phase FIR filter using 'filtfilt'

    Syntax: x_filt = filter_zerophase(x, Fs, LP_fc, HP_fc, L_filt)

    Inputs:
        x      - input signal - 1 channel
        Fs     - sample frequency (Hz)
        LP_fc  - lowpass cut off (Hz)
        HP_fc  - highpass cut off (Hz)
        L_filt - length of filter (in samples) - filter order

    Outputs:
        y - filtered signal

    Sets NaN in x to 0 in place; use a writable array, e.g.
    .to_numpy(copy=True) with pandas 3.

    Example:
        import utils
        import matplotlib.pyplot as plt
        import numpy as np

        Fs = 64
        data_st = utils.gen_test_EEGdata(32, Fs, 1)
        x = data_st['eeg_data'][data_st['ch_labels'][0]].to_numpy(copy=True)
        LP_fc = 20
        HP_fc = 1

        y = utils.filter_zerophase(x, Fs, LP_fc, HP_fc, 501)

        plt.figure(1)
        ttime = np.array(range(len(x))) / Fs
        plt.plot(ttime, x, 'r')
        plt.plot(ttime, y, 'b')
        plt.show()

    """
    # replace NaNs with zeros
    inans = np.array(np.where(np.isnan(x)))[0]
    if inans.size != 0:
        x[inans] = 0

    N = len(x)

    if L_filt == 0 or L_filt > (N / 4):
        L_filt = make_odd(np.round(N / 4 - 2))

    # ---------------------------------------------------------------------
    # either bandpass, low - pass, or high - pass
    # ---------------------------------------------------------------------

    # The filter type is named explicitly, as in MATLAB filter_zerophase.m
    # (fir1 'bandpass', 'stop', 'low', 'high') and in the PyPI release 0.1.4
    # (Brian Murphy, 26 Jul 2022), which never reached GitHub. firwin's
    # default, pass_zero=True, keeps 0 Hz: right for low-pass and band-stop,
    # but it turned the band-pass into a band-stop and the high-pass into a
    # low-pass. The low-pass (the only type the default pipeline uses) and
    # band-stop filters are unchanged. A high-pass now needs an odd L_filt:
    # firwin refuses an even one (ValueError), where it used to give a
    # low-pass without warning.
    if LP_fc != -1 and HP_fc != -1:
        if LP_fc > HP_fc:
            # band-pass
            filt_passband = [HP_fc / (Fs / 2), LP_fc / (Fs / 2)]
            b = signal.firwin(
                L_filt, filt_passband, window=win_type, pass_zero="bandpass"
            )
        else:
            # or band-stop
            filt_passband = [LP_fc / (Fs / 2), HP_fc / (Fs / 2)]
            b = signal.firwin(
                L_filt, filt_passband, window=win_type, pass_zero="bandstop"
            )

    elif LP_fc != -1:
        filt_passband = LP_fc / (Fs / 2)
        b = signal.firwin(L_filt, filt_passband, window=win_type, pass_zero="lowpass")

    elif HP_fc != -1:
        L_filt = L_filt + 1
        filt_passband = HP_fc / (Fs / 2)
        b = signal.firwin(
            L_filt - 1, filt_passband, window=win_type, pass_zero="highpass"
        )

    else:
        raise ValueError("Need to specify cutoff frequency")

    # Do the filtering

    x_filt = mfiltfilt.mat_filtfilt(b, np.array([1]), x)
    x_filt = x_filt[0:N]

    # Add the nans back in
    if inans.size != 0:
        x_filt[inans] = np.nan

    return x_filt


def make_odd(x):
    x = np.floor(x)
    if x % 2 == 0:
        x = x - 1
    return int(x)


def gen_window(win_type, L):
    # ---------------------------------------------------------------------
    # window
    # ---------------------------------------------------------------------
    win_type = win_type.lower()

    if win_type == "hamm" or win_type == "hamming":
        w = np.hamming(L)
    elif win_type == "hann" or win_type == "hanning":
        w = np.hanning(L)
    elif win_type == "rect" or win_type == "rectangular":
        w = np.ones(L)
    elif win_type == "black" or win_type == "blackman":
        w = np.blackman(L)
    elif win_type == "blackmanharris":
        w = signal.windows.blackmanharris(L)  # removed from scipy.signal in SciPy 1.13
    elif win_type == "kaiser":
        w = np.kaiser(L, 5)
    else:
        raise ValueError("Name of window function incorrect. Name: %s" % win_type)

    return w


# noinspection SpellCheckingInspection
def filter_butterworth_withnans(
    x, Fs, F3db_lowpass, F3db_highpass, order, FILTER_REPLACE_ARTEFACTS="linear_interp"
):
    """
    Syntax: y, inans = filter_butterworth_withnans(x, Fs, F3db_lowpass, F3db_highpass, order, FILTER_REPLACE_ARTEFACTS)

    Inputs:
        x             - input signal
        Fs            - sample frequency (Hz)
        F3db_lowpass  - 3 dB lowpass cut off (Hz)
        F3db_highpass - 3 dB highpass cut off (Hz)
        order         - filter order
        FILTER_REPLACE_ARTEFACTS - what to do with NaNs?
            either replace with 0s ('zeros'), linear interpolation
            ('linear_interp', default), or cubic spline interpolation ('cubic_interp')

    Outputs:
        y - filtered signal
        inans - locations of nans

    'zeros' and default 'linear_interp' fill NaN in x in place; remove_artefacts
    relies on this. Use a writable array (pandas 3: .to_numpy(copy=True)).
    'cubic_interp' and 'nans' work on a copy of x.

    Example:
        import utils
        import matplotlib.pyplot as plt
        import numpy as np

        Fs = 64
        data_st = utils.gen_test_EEGdata(32, Fs, 1)
        x = data_st['eeg_data'][data_st['ch_labels'][0]].to_numpy(copy=True)
        F3db_lowpass = 30
        F3db_highpass = 0.5

        y, inans = utils.filter_butterworth_withnans(x, Fs, F3db_lowpass, F3db_highpass, 5)

        plt.figure(1)
        ttime = np.array(range(len(x))) / Fs
        plt.plot(ttime, x)
        plt.plot(ttime, y)
        plt.show()

    """
    inans = np.array([])

    if not F3db_highpass:
        b, a = signal.butter(order, F3db_lowpass / (Fs / 2), "lowpass")
    elif not F3db_lowpass:
        b, a = signal.butter(order, F3db_highpass / (Fs / 2), "highpass")
    else:
        if isinstance(order, list):
            order_low = order[0]
            order_high = order[1]
        else:
            order_low = order
            order_high = order

        y, isnans_low = filter_butterworth_withnans(
            x, Fs, F3db_lowpass, [], order_low, FILTER_REPLACE_ARTEFACTS
        )
        y, isnans_high = filter_butterworth_withnans(
            y, Fs, [], F3db_highpass, order_high, FILTER_REPLACE_ARTEFACTS
        )
        inans = np.unique(np.concatenate([isnans_low, isnans_high]))
        return y, inans

    # remove NaNs and replace with ?
    inans = np.array(np.argwhere(np.isnan(x)))
    if inans.size != 0:
        if FILTER_REPLACE_ARTEFACTS == "zeros":
            x[inans] = 0
        elif FILTER_REPLACE_ARTEFACTS == "linear_interp":
            x = replace_start_ends_NaNs_with_zeros(x)
            x, dum = naninterp(x, "linear")
        elif (
            FILTER_REPLACE_ARTEFACTS == "cubic_interp"
            or FILTER_REPLACE_ARTEFACTS == "nans"
        ):
            x = replace_start_ends_NaNs_with_zeros(x.copy())
            x, dum = naninterp(x.copy(), "pchip")

    y = mfiltfilt.mat_filtfilt(np.array(b), np.array(a), x)

    # special case if nans
    if FILTER_REPLACE_ARTEFACTS.lower() == "nans":
        if inans.size != 0:
            y[inans] = np.nan

    return y, inans


# ---------------------------------------------------------------------------
# The feature filter of neural_eeg_features 0.6.1 (params['FILTER_RULE'] =
# 'reference'): its _numeric._bandpass_sos and bandpass, lines 124-138. It has
# no setting for the order or the taper.
# ---------------------------------------------------------------------------
BANDPASS_ORDER = 21  # design order of the Butterworth band-pass (21 second-order sections)
BANDPASS_TAPER_ALPHA = 0.05  # Tukey taper over the whole recording: 2.5 % at each end


@functools.lru_cache(maxsize=128)
def _bandpass_sos(rate, low, high):
    return signal.butter(BANDPASS_ORDER, (low, high), btype="bandpass", fs=rate, output="sos")


def bandpass_sos(Fs, low, high):
    """The second-order sections of the reference package's band-pass filter
    for [low, high] Hz at Fs Hz: signal.butter(21, (low, high),
    btype='bandpass', fs=Fs, output='sos'). The design is cached per (Fs,
    low, high), as plain Python numbers; each call returns a new copy."""
    return _bandpass_sos(*(float(plain_number(v)) for v in (Fs, low, high))).copy()


def bandpass_pad_length(Fs, low, high):
    """The number of samples that signal.sosfiltfilt pads at each end with
    the design of bandpass_sos (its default padlen: 3 * (2 * sections + 1),
    less the sections without a zero coefficient): a signal must be longer
    (129 samples for the 21 sections of every band). As SciPy computes it,
    from the design."""
    sos = bandpass_sos(Fs, low, high)
    taps = 2 * len(sos) + 1 - min(int((sos[:, 2] == 0).sum()), int((sos[:, 5] == 0).sum()))
    return 3 * taps


def bandpass_recording(x, Fs, low, high):
    """The reference package's feature filter (neural_eeg_features 0.6.1,
    _numeric.bandpass): x, the whole recording of one channel, with NaN set to
    0, tapered by a Tukey window (alpha 0.05) over its whole length and
    filtered forwards and backwards (signal.sosfiltfilt, default padding) by
    bandpass_sos; NaN restored where they were. All NaN gives all NaN. Works
    on a float copy: x is not changed. A gap is a step to 0 in the filter's
    input, so samples near it change too; and the taper scales the first and
    last 2.5 % of the recording. check_bandpass gives the limits."""
    x = np.array(x, dtype=float)
    missing = np.isnan(x)
    if missing.all():
        return np.full_like(x, np.nan)

    y = np.where(missing, 0, x) * signal.windows.tukey(len(x), alpha=BANDPASS_TAPER_ALPHA)
    y = signal.sosfiltfilt(bandpass_sos(Fs, low, high), y)
    y[missing] = np.nan
    return y


def filter_bands(freq_bands):
    """(low, high) in Hz of each band that a feature filters, as plain Python
    numbers: each row of freq_bands; a flat list [low, high] (or longer: its
    first two values) is one band; [] none (no filter)."""
    bands = np.array(freq_bands)
    if bands.size == 0:
        return []
    if bands.ndim == 1:
        return [(plain_number(bands[0]), plain_number(bands[1]))]
    return [(plain_number(band[0]), plain_number(band[1])) for band in bands]


def check_bandpass(bands, Fs, n_samples, name):
    """Raise ValueError naming the band unless each (low, high) of bands can
    be filtered by bandpass_recording in a recording of n_samples samples:
    finite edges, the upper above the lower and below the Nyquist frequency
    (spectral_features.check_band), the lower above 0 Hz (as
    neural_eeg_features 0.6.1's config.Band), and more samples than
    bandpass_pad_length. name names the setting, e.g. "amplitude
    freq_bands"."""
    from NEURAL_py_EEG import spectral_features  # it imports this module

    for n, (low, high) in enumerate(bands):
        band = "%s[%d]" % (name, n)
        spectral_features.check_band(low, high, Fs, band)
        if not low > 0:
            raise ValueError("%s [%g, %g] Hz: the lower edge must be above 0 Hz for the band-pass filter "
                             "(params['FILTER_RULE'] = 'reference')" % (band, low, high))
        pad = bandpass_pad_length(Fs, low, high)
        if not n_samples > pad:
            raise ValueError("%s [%g, %g] Hz: the band-pass filter needs more than %d samples "
                             "(params['FILTER_RULE'] = 'reference'); the recording has %d"
                             % (band, low, high, pad, n_samples))


def _window_type_used(feat_name, settings):
    """True if the feature feat_name uses settings['window_type'] in its
    calculation: the rEEG features (the range windows, gen_rEEG) and
    spectral_diff always; the
    spectra of spectral_flatness, spectral_entropy, spectral_edge_frequency
    and connectivity_BSI with the method 'psd' or 'robust-psd' (Bartlett's
    uses a rectangular window, the periodogram none); connectivity_coh_mean
    with 'psd', or with 'periodogram' or 'robust-psd' when
    'coherence_zero_level' is not 'analytic' (connectivity_coh then uses
    'PSD'; with 'analytic', 'bartlett-PSD'). An unknown or missing method or
    zero level: False (those are not checked here)."""
    if feat_name == "spectral_diff" or feat_name.startswith("rEEG_"):
        return True
    method = settings.get("method")
    if not isinstance(method, str):
        return False
    method = method.lower()
    if feat_name in ("spectral_flatness", "spectral_entropy", "spectral_edge_frequency", "connectivity_BSI"):
        return method in ("psd", "robust-psd")
    if feat_name == "connectivity_coh_mean":
        if method == "psd":
            return True
        zero_level = settings.get("coherence_zero_level")
        return method in ("periodogram", "robust-psd") and isinstance(zero_level, str) and \
            zero_level.lower() != "analytic"
    return False


def _check_original_filter_band(low, high, Fs, name):
    """Raise ValueError naming the band if filter_butterworth_withnans (the
    original filter) cannot design it, with its own expressions: a false
    lower edge (0) gives a low-pass filter at high, a false upper edge a
    high-pass filter at low, else both; each edge used must give
    0 < edge / (Fs / 2) < 1 (scipy.signal.butter's condition)."""
    if not low:
        edges = [("upper", high)]
    elif not high:
        edges = [("lower", low)]
    else:
        edges = [("upper", high), ("lower", low)]
    for which, edge in edges:
        Wn = edge / (Fs / 2)
        if Wn <= 0 or Wn >= 1:
            raise ValueError("%s [%g, %g] Hz: the %s edge must be above 0 Hz and below the Nyquist frequency "
                             "(%g Hz) for the original filter (params['FILTER_RULE'] = 'original')"
                             % (name, low, high, which, Fs / 2))


def check_feature_settings(feat_name, settings, Fs, n_samples):
    """Raise ValueError naming the setting if a band or the window name that
    the feature feat_name uses, with these settings of its group (as its
    feature function gets them), cannot be used in its calculation, or one of
    the settings of check_calculation_settings (called last; n_samples, the
    samples of an epoch, is for it). Pure: plain
    comparisons, no state; it computes nothing. With
    params['MISSING_DATA_RULE'] = 'reference', generate_all_features calls it
    for each requested feature once, before any epoch is cut
    (check_reference_settings), and each feature function before it returns
    NaN without computing (missing samples, or no channel pair), so a setting
    is rejected whatever the data, as neural_eeg_features 0.6.1 checks its
    settings once, up front. The parity rule: a setting is rejected up front
    exactly when the calculation raises on a recording that exercises it (a
    valid hemisphere pair, non-flat signal); also, then, on a recording that
    never reaches that calculation (no pair, flat channels), where it gave
    NaN. The one exception, coherence_zero_level 'surr', is rejected whatever
    the calculation gives (check_calculation_settings):

    - spectral: each band of 'freq_bands' (the features of BAND_FEATURES)
      and 'total_freq_bands' (TOTAL_BAND_FEATURES), as main_spectral
      (spectral_features.check_band: finite edges, the upper above the lower
      and below Fs / 2);
    - connectivity: each band of 'freq_bands', as main_connectivity;
      connectivity_corr's filter as amplitude's;
    - amplitude, FD, rEEG (the bands they filter, utils.filter_bands), and
      connectivity_corr: with FILTER_RULE 'original' as
      filter_butterworth_withnans designs them (_check_original_filter_band:
      [0, high] is a low-pass filter). With 'reference' the band-pass filter
      checks its bands itself where it filters (check_bandpass: in
      generate_all_features before any epoch, in bandpass_bands before any
      shortcut of a feature function), and not when filtered samples are
      given, so they are not checked here;
    - 'window_type', where the calculation uses it (_window_type_used): a
      name that get_window knows (WINDOW_NAMES);
    - 'HOP_RULE' (NEURAL_parameters.hop_rule) for the spectral features and
      connectivity_BSI and connectivity_coh_mean, whose spectra read it;
      spectral_edge_frequency's 'SEF' a number;
    - rEEG's 'APPLY_LOG_LINEAR_SCALE' true or false (gen_rEEG's 'if').

    The window lengths, overlaps and FFT lengths are checked where they were
    (both rules); the methods, 'qmax', the coherence threshold,
    'FILTER_REPLACE_ARTEFACTS', the band layout of the original amplitude
    filter and, with HOP_RULE 'original', the window lengths and overlaps by
    check_calculation_settings (with either missing-data rule)."""
    from NEURAL_py_EEG import NEURAL_parameters, spectral_features  # they import this module

    group = "FD" if feat_name in ("FD", "fd_higuchi", "fd_katz") else feat_name.split("_")[0]
    Fs = plain_number(Fs)
    rows = []  # (setting, band) the calculation checks with check_band
    filtered = []  # (setting, band) the calculation band-pass filters
    if group == "spectral":
        if feat_name in spectral_features.BAND_FEATURES:
            rows += [("freq_bands[%d]" % n, band) for n, band in enumerate(settings["freq_bands"])]
        if feat_name in spectral_features.TOTAL_BAND_FEATURES and "total_freq_bands" in settings:
            rows.append(("total_freq_bands", settings["total_freq_bands"]))
    elif group == "connectivity":
        rows += [("freq_bands[%d]" % n, band) for n, band in enumerate(settings["freq_bands"])]
        if feat_name == "connectivity_corr":
            filtered = rows
    elif group in ("amplitude", "FD", "rEEG"):
        filtered = [("freq_bands[%d]" % n, band) for n, band in enumerate(filter_bands(settings["freq_bands"]))]
    rule = NEURAL_parameters.filter_rule(settings) if filtered else None
    for setting, band in rows:
        spectral_features.check_band(band[0], band[1], Fs, "params[%r][%r]%s" % (
            group, setting.split("[")[0], setting[len(setting.split("[")[0]):]))
    for setting, band in filtered if rule == "original" else []:
        name = "params[%r][%r]%s" % (group, setting.split("[")[0], setting[len(setting.split("[")[0]):])
        _check_original_filter_band(plain_number(band[0]), plain_number(band[1]), Fs, name)
    if group == "spectral" or feat_name in ("connectivity_BSI", "connectivity_coh_mean"):
        NEURAL_parameters.hop_rule(settings)
    if feat_name == "spectral_edge_frequency" and not isinstance(settings.get("SEF"), numbers.Real):
        raise ValueError("params['spectral']['SEF'] must be a number; got %r" % (settings.get("SEF"),))
    if group == "rEEG":
        try:
            bool(settings["APPLY_LOG_LINEAR_SCALE"])
        except (TypeError, ValueError):
            raise ValueError("params['rEEG']['APPLY_LOG_LINEAR_SCALE'] must be true or false; got %r"
                             % (settings["APPLY_LOG_LINEAR_SCALE"],)) from None
    if _window_type_used(feat_name, settings):
        window = settings["window_type"]
        if not (isinstance(window, str) and window.lower() in WINDOW_NAMES):
            raise ValueError("params[%r]['window_type'] must be one of %s; got %r"
                             % (group, ", ".join(WINDOW_NAMES), window))
    check_calculation_settings(feat_name, settings, Fs, n_samples)


def feature_error(feat_name, error):
    """The ValueError a feature function (main_spectral, main_fd,
    main_amplitude, main_rEEG, main_connectivity) raises, from error, when
    feat_name's calculation fails: "Feature <name> failed: <error type>:
    <error message>", also for an empty message (it then ends in ": "). Before
    step d every such error read "Feature function not found: <name>",
    whatever had failed. Still a ValueError, so a caller that catches it is
    unchanged."""
    return ValueError("Feature %s failed: %s: %s" % (feat_name, type(error).__name__, error))


# The spectrum methods gen_spectrum knows (in any case), for the spectral and
# connectivity 'method'; and the fills of filter_butterworth_withnans.
SPECTRUM_METHODS = ("PSD", "robust-PSD", "bartlett-PSD", "periodogram")
FILL_NAMES = ("nans", "zeros", "linear_interp", "cubic_interp")


def _spectrum_method(feat_name, settings):
    """The method of the spectra feat_name computes (lower case), or None if
    it computes none from settings['method']: spectral_flatness,
    spectral_entropy and spectral_edge_frequency (spectral_power and its
    relative power use the periodogram, spectral_diff its own spectrogram);
    connectivity_BSI; connectivity_coh_mean after its switch (periodogram and
    robust-PSD: Bartlett's PSD with the analytic threshold, else Welch's).
    ValueError naming the setting for a method gen_spectrum does not know."""
    from NEURAL_py_EEG import spectral_features  # it imports this module

    group = feat_name.split("_")[0]
    if feat_name not in spectral_features.METHOD_FEATURES + ("connectivity_BSI", "connectivity_coh_mean"):
        return None
    method = settings["method"]
    if not (isinstance(method, str) and method.lower() in [m.lower() for m in SPECTRUM_METHODS]):
        raise ValueError("params[%r]['method'] must be %s or %r (in any case); got %r"
                         % (group, ", ".join(repr(m) for m in SPECTRUM_METHODS[:-1]), SPECTRUM_METHODS[-1],
                            method))
    method = method.lower()
    if feat_name == "connectivity_coh_mean" and method in ("periodogram", "robust-psd"):
        level = settings["coherence_zero_level"]
        if not isinstance(level, str):  # connectivity_coh reads level.lower() for the switch
            raise ValueError("params['connectivity']['coherence_zero_level'] must be 'analytic' or '' (no "
                             "threshold); got %r" % (level,))
        method = "bartlett-psd" if level.lower() == "analytic" else "psd"
    return method


def _original_hop_window_problem(settings, Fs, method, rEEG):
    """With params['HOP_RULE'] = 'original': why the windows of settings
    ('L_window', 'overlap', 'window_type', 'n_fft') cannot be used, or None.
    The arithmetic of gen_epoch_window's original branch and the steps of the
    calculation that fail on it: gen_STFT for the windows of a spectrum
    (method, lower case; Bartlett's: no overlap) fails for a hop of 0 or not
    finite, a negative window, or a window of 0 samples without 'n_fft' (an
    FFT of 0 points); rEEG's range windows (rEEG, gen_rEEG) for a hop of 0
    or a window of no sample (its sample indices are then floats: IndexError;
    get_window fails first for a negative one of some types). A window name
    get_window does not know is left to the window-name check."""
    try:
        length = math.floor(plain_number(settings["L_window"]) * plain_number(Fs))
    except (ValueError, OverflowError, TypeError):
        return "a window length that is not finite"
    overlap = plain_number(settings["overlap"])
    if rEEG:
        window = settings["window_type"]
        base = length - 1 if window == "hamm" else length + 1 if window == "hann" else length
        try:
            hop = math.ceil(base * ((100 - overlap) / 100))
        except (ValueError, OverflowError, TypeError):
            return None  # an overlap that is not a number: rejected by the overlap check
        if hop == 0:
            return "a hop of 0 samples"
        return "a window of %d samples" % length if length < 1 else None
    if method == "bartlett-psd":
        overlap = 0
    with np.errstate(invalid="ignore"):
        hop = np.ceil((length - 1) * ((100 - overlap) / 100))
    if not np.isfinite(hop) or hop == 0:
        return "a hop of %s samples" % ("0" if hop == 0 else hop)
    if length < 0:
        return "a window of %d samples" % length
    if length == 0 and settings.get("n_fft") is None:
        return "a window of 0 samples and no 'n_fft'"
    return None


def _higuchi_problem(kmax, n_samples):
    """Why fd_higuchi fails with kmax (params['FD']['qmax']) on n_samples
    samples, or None: fewer than two scales (a line through one point, or
    none: kmax below 2, NaN, not a number), a scale not computable (infinity),
    or a largest scale above half the epoch (a curve length without any
    difference). kmax "Nope" (fd_higuchi's default) is len(x) / 10."""
    from NEURAL_py_EEG import fd_features  # it imports this module

    try:
        if isinstance(kmax, str) and kmax == "Nope":
            kmax = int(np.floor(n_samples / 10))
        scales = fd_features.higuchi_scales(kmax)
    except (TypeError, ValueError, OverflowError):
        return "Higuchi's scales cannot be computed from it"
    if len(scales) < 2:
        return "Higuchi needs at least the scales 1 and 2"
    if n_samples is not None and n_samples < 2 * scales[-1]:
        return "its largest scale, %d, is above half the epoch of %d samples" % (scales[-1], n_samples)
    return None


def check_coherence_alpha(settings):
    """Raise ValueError naming params['connectivity']['coherence_zero_alpha']
    unless it is a single real number (_single_real_number) where the
    analytic threshold is selected (coherence_zero_level 'analytic'), whatever
    the bands, windows and channels, as the reference package's
    ConnectivityConfig checks alpha. check_calculation_settings calls it (so
    generate_all_features and each shortcut of a direct call), and
    main_connectivity calls it for connectivity_coh_mean before computing, in
    every direct call, with either rule. generate_all_features' structure
    check rejects such a value before it."""
    level, alpha = settings["coherence_zero_level"], settings["coherence_zero_alpha"]
    if isinstance(level, str) and level == "analytic" and not _single_real_number(alpha):
        raise ValueError("params['connectivity']['coherence_zero_alpha'] must be a single real number (a Python "
                         "or NumPy scalar, not True or False, an array or a list); got %r" % (alpha,))


def _single_real_number(value):
    """True for a Python or NumPy real scalar (an int or a float, NaN and
    infinity included), not True or False, a complex number, an array (also
    one of no dimension) or a list."""
    return isinstance(value, (int, float, np.integer, np.floating)) and not isinstance(value, (bool, np.bool_))


def _coherence_threshold_problem(settings, Fs, n_samples, method):
    """(setting, why) if the analytic coherence threshold of connectivity_coh
    cannot be computed with these settings on epochs of n_samples samples,
    else None: its expressions for the hop rule, evaluated as there. The
    reference hop rule: the actual number of windows (coherence_window_count;
    fewer than 2: no threshold), 1 - alpha ** (1 / (count - 1)) as a real
    NumPy float (a negative alpha gives a complex number unless count is 2).
    The original: the nominal number floor(n / (Fs * L_window)), a division
    that fails for an 'L_window' of 0, then numpy's arithmetic."""
    from NEURAL_py_EEG import NEURAL_parameters, connectivity_features  # they import this module

    alpha = settings["coherence_zero_alpha"]
    if NEURAL_parameters.hop_rule(settings) == "original":
        window = plain_number(Fs) * plain_number(settings["L_window"])
        if window == 0:
            return "L_window", "the nominal number of windows, floor(n / (Fs * L_window)), divides by 0"
        count = np.floor(n_samples / window)
    else:
        count = connectivity_features.coherence_window_count(n_samples, Fs, dict(settings, method=method))
        if count < 2:
            return None
    try:
        with warnings.catch_warnings(), np.errstate(all="ignore"):
            warnings.simplefilter("ignore")
            threshold = 1 - alpha ** (1 / (count - 1))
            if NEURAL_parameters.hop_rule(settings) != "original":
                threshold = np.float64(threshold)
            bool(threshold.size != 0)
            bool((np.zeros(1) < threshold).any())
    except (TypeError, ValueError, ZeroDivisionError, AttributeError, OverflowError):
        return "coherence_zero_alpha", ("the threshold 1 - alpha ** (1 / (windows - 1)) is not a real number "
                                        "with %g windows per epoch" % count)
    return None


def check_original_hop_windows(feat_name, settings, Fs):
    """With params['HOP_RULE'] = 'original' (with 'reference'
    NEURAL_parameters.check_windows checks them): raise ValueError naming
    'L_window' and 'overlap' if the windows of feat_name (settings: its
    group's) cannot be used (_original_hop_window_problem). The windows of the
    spectral and connectivity features that use them (spectral_diff,
    connectivity_coh_mean, and a spectrum method other than the periodogram)
    and rEEG's range windows (feat_name 'rEEG' or any rEEG feature). The hop
    rule is read only for these."""
    from NEURAL_py_EEG import NEURAL_parameters  # it imports this module

    group = feat_name.split("_")[0]
    if group not in ("spectral", "connectivity", "rEEG"):
        return
    method = None if group == "rEEG" else _spectrum_method(feat_name, settings)
    windowed = group == "rEEG" or feat_name in ("spectral_diff", "connectivity_coh_mean") or (
        method is not None and method != "periodogram")
    if not windowed or NEURAL_parameters.hop_rule(settings) != "original":
        return
    problem = _original_hop_window_problem(settings, Fs, None if group == "rEEG" else (method or "psd"),
                                           group == "rEEG")
    if problem is not None:
        raise ValueError("params[%r]['L_window'] = %r s and ['overlap'] = %r %% give %s at %g Hz with "
                         "params['HOP_RULE'] = 'original'; use windows of at least two samples and an overlap "
                         "from 0 to 99 %%" % (group, settings["L_window"], settings["overlap"], problem,
                                              plain_number(Fs)))


def check_calculation_settings(feat_name, settings, Fs, n_samples):
    """Raise ValueError naming the setting and its accepted values if one of
    these settings of the feature feat_name (settings: its group's, as its
    feature function gets them) makes its calculation fail on a complete
    recording, with epochs of n_samples samples:

    - 'method': spectral_flatness, spectral_entropy and
      spectral_edge_frequency, connectivity_BSI and connectivity_coh_mean:
      one of SPECTRUM_METHODS, in any case; FD: 'higuchi' or 'katz' (or None);
    - params['FD']['qmax'] (Higuchi): at least the scales 1 and 2, the
      largest at most half the epoch (_higuchi_problem);
    - 'coherence_zero_level' (connectivity_coh_mean, where a band has a bin):
      'analytic' or '' (no threshold). 'surr' (the surrogate threshold) is
      rejected whatever the bands, the one exception to the rule below: it
      failed whenever a surrogate threshold was computed, and otherwise (no
      pair, no band with an FFT bin) returned NaN, so it never produced a
      value. 'coherence_surr_iter', read only with 'surr', is never used;
    - 'coherence_zero_alpha' with 'analytic': a single real number (a Python
      or NumPy scalar, not True or False, an array or a list: an array of two
      values fails on a pair), whatever the bands and windows, as the
      reference package checks its alpha (generate_all_features' structure
      check rejects any other value first; a feature function gets NumPy
      scalars and arrays of no dimension as numbers, plain_settings). The
      threshold of the hop rule must be a real number
      (_coherence_threshold_problem). With
      params['HOP_RULE'] = 'reference' a negative alpha is rejected when an
      epoch has 3 or more windows (13 at the defaults: 1 - alpha ** (1 / 12)
      is complex); with 'original' any number is accepted, as numpy's power
      computes with it (a negative alpha gives NaN with numpy's
      RuntimeWarning, so no coherence is set to 0); a value that is not a
      number is rejected with either;
    - 'FILTER_REPLACE_ARTEFACTS', with params['FILTER_RULE'] = 'original'
      and a band to filter (amplitude, FD, rEEG, connectivity_corr): a
      string (filter_butterworth_withnans reads its lower case);
    - params['amplitude']['freq_bands'] with the original filter: a list of
      [low, high] bands (main_amplitude reads band[0] and band[1]);
    - with params['HOP_RULE'] = 'original', the window lengths and overlaps of
      the spectral, connectivity and rEEG windows where they are used
      (check_original_hop_windows; with 'reference' NEURAL_parameters.
      check_windows checks them).

    A value is rejected exactly when the calculation raises with it on a
    recording that exercises it (the parity rule of check_feature_settings),
    except 'surr' (above): e.g. an unknown 'FILTER_REPLACE_ARTEFACTS' string, a
    'qmax' of 6.5 or an alpha above 1 are accepted, as they compute. Pure and cheap:
    plain arithmetic, no data, no random number. With
    params['MISSING_DATA_RULE'] = 'reference' check_feature_settings calls
    it (generate_all_features before any epoch is cut, the feature functions
    before a shortcut); with 'original' generate_all_features calls it
    before any epoch is cut (check_original_rule_settings)."""
    from NEURAL_py_EEG import NEURAL_parameters, spectral_features  # they import this module

    group = "FD" if feat_name in ("FD", "fd_higuchi", "fd_katz") else feat_name.split("_")[0]
    name = "params[%r]" % group
    method = _spectrum_method(feat_name, settings)

    if feat_name == "FD":
        fd_method = settings.get("method")
        if not (fd_method is None or (isinstance(fd_method, str) and fd_method in ("higuchi", "katz"))):
            raise ValueError("params['FD']['method'] must be 'higuchi' or 'katz' (or None: 'higuchi'); got %r"
                             % (fd_method,))
    if feat_name == "fd_higuchi" or (feat_name == "FD" and settings.get("method") in (None, "higuchi")):
        problem = _higuchi_problem(settings["qmax"], n_samples)
        if problem is not None:
            raise ValueError("params['FD']['qmax'] must be a number from 2 up to a largest scale of half the epoch "
                             "(Higuchi's kmax): %s; got %r" % (problem, settings["qmax"]))

    # The band filter of the original filter rule (filter_butterworth_withnans,
    # for each band the feature filters: amplitude and rEEG for a nonempty
    # 'freq_bands', FD for one with numbers, connectivity_corr always)
    filters = group in ("amplitude", "FD", "rEEG") or feat_name == "connectivity_corr"
    if filters and NEURAL_parameters.filter_rule(settings) == "original":
        bands = settings["freq_bands"]
        if group == "amplitude" and len(bands) != 0:
            try:
                for band in bands:
                    band[1], band[0]
            except (TypeError, IndexError):
                raise ValueError("params['amplitude']['freq_bands'] must be a list of [low, high] bands, e.g. "
                                 "[[1, 20]], with params['FILTER_RULE'] = 'original'; got %r" % (bands,)) from None
        try:
            filtering = np.atleast_2d(np.array(bands)).size > 0 if group == "FD" else (
                group == "connectivity" or len(bands) != 0)
        except ValueError:
            filtering = False  # a ragged list: the calculation fails on it before any filter
        if filtering:
            fill = settings["FILTER_REPLACE_ARTEFACTS"]
            try:
                bool(fill.lower() == "nans")
            except (AttributeError, TypeError, ValueError):
                raise ValueError("%s['FILTER_REPLACE_ARTEFACTS'] must be a string (%s or %r) with "
                                 "params['FILTER_RULE'] = 'original'; got %r"
                                 % (name, ", ".join(repr(f) for f in FILL_NAMES[:-1]), FILL_NAMES[-1], fill)
                                 ) from None

    check_original_hop_windows(feat_name, settings, Fs)

    if feat_name == "connectivity_coh_mean":
        try:
            n_fft = settings.get("n_fft")
            n_fft = n_fft if n_fft is not None else math.floor(plain_number(settings["L_window"]) * plain_number(Fs))
            has_bins = any(spectral_features._bins(band[0], band[1], n_fft, Fs).size
                           for band in settings["freq_bands"])
        except (TypeError, ValueError, IndexError, OverflowError):
            has_bins = False  # the bands and FFT length are checked by the band and n_fft checks
        level = settings["coherence_zero_level"]
        # 'surr' whatever the bands (and, in generate_all_features, whether or
        # not the recording has a pair): the one deliberate exception to the
        # parity rule, as it never produced a value (an IndexError wherever a
        # surrogate threshold was computed, else NaN)
        if (isinstance(level, str) and level == "surr") or (
                has_bins and not (isinstance(level, str) and (level == "analytic" or level.lower() == ""))):
            raise ValueError("params['connectivity']['coherence_zero_level'] must be 'analytic' or '' (no "
                             "threshold); 'surr' (the surrogate threshold) is not supported, as it never "
                             "produced a value; got %r" % (level,))
        check_coherence_alpha(settings)
        if has_bins and level == "analytic" and n_samples is not None:
            problem = _coherence_threshold_problem(settings, Fs, n_samples, method)
            if problem is not None and problem[0] == "L_window":
                raise ValueError("params['connectivity']['L_window'] must be above 0 s for the analytic coherence "
                                 "threshold with params['HOP_RULE'] = 'original' (%s); got %r"
                                 % (problem[1], settings["L_window"]))
            if problem is not None:
                # with the original hop rule numpy's power accepts any real alpha
                # (a negative one gives NaN and a RuntimeWarning: no threshold)
                accepted = ("a number" if NEURAL_parameters.hop_rule(settings) == "original" else
                            "a number, not below 0 unless an epoch has 2 windows or fewer "
                            "(params['HOP_RULE'] = 'reference')")
                raise ValueError("params['connectivity']['coherence_zero_alpha'] must be %s: %s; got %r"
                                 % (accepted, problem[1], settings["coherence_zero_alpha"]))


def check_finite_samples(x, channel):
    """Raise ValueError naming the channel if x has +inf or -inf: the band-pass
    filter would spread it over the whole channel. As neural_eeg_features
    0.6.1, which rejects infinity in every input; NaN marks missing samples."""
    if np.isinf(np.asarray(x, dtype=float)).any():
        channel = str(channel) if isinstance(channel, str) else channel  # e.g. numpy's str_
        raise ValueError("Channel %r: infinity is not a valid EEG sample; use NaN for missing values "
                         "(the band-pass filter of params['FILTER_RULE'] = 'reference')" % (channel,))


def bandpass_bands(x, Fs, bands, name, channel):
    """x filtered by bandpass_recording in each (low, high) of bands, as the
    whole recording of one channel: a list, in band order. For the feature
    functions called directly with params['FILTER_RULE'] = 'reference' and no
    filtered samples. First the bands are checked (check_bandpass), then the
    samples (check_finite_samples), before anything is filtered."""
    check_bandpass(bands, Fs, len(x), name)
    check_finite_samples(x, channel)
    return [bandpass_recording(x, Fs, low, high) for low, high in bands]


def replace_start_ends_NaNs_with_zeros(x):
    """
    ---------------------------------------------------------------------
     replace leading or trailing NaNs with zeros (needed for naninterp)
    ---------------------------------------------------------------------
    Changes x itself and returns it, so x must be a writable array. After
    leading NaN, the first non-NaN sample is set to 0 as well.
    """
    N = len(x)
    istart = np.argwhere(~np.isnan(x))[0][0]
    iend = np.argwhere(~np.isnan(x))[-1][0]

    if istart.size > 0 and istart > 0:
        x[0 : istart + 1] = 0
    if iend.size > 0 and iend < N - 1:
        x[iend + 1 : N + 1] = 0

    return x


def naninterp(X, method="linear"):
    """
    ---------------------------------------------------------------------
     fill 'gaps' in data (marked by NaN) by interpolating
    ---------------------------------------------------------------------
    Changes X itself and returns it, so X must be a writable array.

    """
    inan = np.argwhere(np.isnan(X))
    if inan.size == 0:
        return X, inan
    elif len(inan) == 1:
        if inan > 0:
            X[inan] = X[inan - 1]
        else:
            X[inan] = X[inan + 1]
    else:
        try:
            if method != "pchip":
                set_interp = interp1d(
                    np.transpose(np.argwhere(~np.isnan(X)))[0],
                    np.transpose(X[np.argwhere(~np.isnan(X))])[0],
                    kind=method,
                )
                X[inan] = set_interp(inan)
            else:
                set_interp = PchipInterpolator(
                    np.transpose(np.argwhere(~np.isnan(X)))[0],
                    np.transpose(X[np.argwhere(~np.isnan(X))])[0],
                    extrapolate=False,
                )
                X[inan] = set_interp(inan)

        except:
            raise ValueError("linear interpolation with NaNs")
    return X, inan


def len_cont_zeros(x, const=0):
    """
    len_cont_zeros: find length of continuous segments of zeros from binary mask x. Can contain NaNs.

    Syntax: [lens,istart,iend]=len_cont_zeros(x,conts)

    Inputs:
        x     - binary [0,1] vector - 1 row
        const - which to look for, either 0 (default) or 1

    Outputs:
        lens   - array of lengths of segments
        istart - indices: start of segments
        iend   - indices: end of segments

    Example:
        import utils
        import numpy as np

        u=np.zeros([256])
        u[49:130] = 1
        u[204:240] = 1
        u = u.astype(int)
        lens, istart, iend = utils.len_cont_zeros(u,1)

        print('%d segments of 1''s of length: \n' %len(lens) )
    """
    nan_loc = np.where(np.isnan(x))[0]
    DBplot = 0
    if np.array_equal(x, x.astype(bool)) or const not in [0, 1]:
        warnings.warn("Must be a binary signal", DeprecationWarning)

    if const == 1:
        y = np.abs(x - 1)
    else:
        y = x

    # Find run of zeros
    y = (y == 0).astype(float)
    y[nan_loc] = 0
    iedge = np.diff(np.concatenate(([0], y, [0])))
    istart = np.array(np.where(iedge == 1))[
        0
    ]  # Row zero only - input array should be 1d
    iend = np.subtract(np.where(iedge == -1), 1)[0]
    lens = np.array([iend - istart])[0]

    if DBplot:
        plt.figure(100)
        plt.plot(x)
        plt.plot(istart, np.array(x[istart]), marker="x")
        plt.plot(iend, np.array(x[iend]), marker="o", markerfacecolor="none")

    return np.array(lens), istart, iend


def save_pd_as_file(data_to_save, file_name, Fs=None):
    """
    (DataFrame, str) ->

    Pass in a pandas dataFrame and a file name. Then save as csv file in same directory

    > save_pd_as_file(pd, file_name)

    """
    if Fs is not None:
        file_name = file_name + "_Fs_" + str(Fs) + ".csv"
    else:
        file_name = file_name + ".csv"
    if isinstance(data_to_save, pd.DataFrame):
        data_to_save.to_csv(file_name, index=False)
    else:
        raise ValueError("Data needs to be pandas DataFrame to be saved!")


def save_pd_as_edf(data, file_save_name, original_edf_file=None, Fs=250):
    """

    save_pd_as_edf: Save pandas EEG dataframe as edf - nans are converted to zero.

    Syntax: save_pd_as_edf(data, file_save_name, original_edf_file, Fs)

    Inputs:
        data            - Pandas DataFrame containing the data. Column names correspond to channels
        file_save_name  - Name to save newly created EDF file as
        original_edf_file   - Original EDF files file (if present)
        Fs              - Sampling frequency (Hz)

    Outputs:

    Example:
        import utils
        Fs = 256
        data_st = utils.gen_test_EEGdata(5 * 60, Fs, 1)  # 5 minutes of fake data
        eeg_ref = data_st['eeg_data_ref']

        utils.save_pd_as_edf(eeg_ref, 'demo_data.edf', Fs=Fs)

    Note: Saving an edf using pyEDFlib will slightly change the values as it interpolates the signal from physical
          to digital values using the physical and digital maximum and minimum values (hardcoded below).
          The general shape should stay the same.
    """
    if file_save_name[-4:] != ".edf":
        file_save_name = file_save_name + ".edf"

    if original_edf_file is not None and original_edf_file[-4:] != ".edf":
        original_edf_file = original_edf_file + ".edf"

    channel_info = []
    data_list = []
    samples_in_file = []

    if original_edf_file is not None:
        f = pyedflib.EdfReader(original_edf_file)
        loc = f.getSignalLabels().index("F4")
        channels = list(data.columns)
        for ch in channels:
            ch_dict = dict()

            ch_dict["physical_min"] = f.getPhysicalMinimum(loc)
            ch_dict["physical_max"] = f.getPhysicalMaximum(loc)
            ch_dict["digital_min"] = f.getDigitalMinimum(loc)
            ch_dict["digital_max"] = f.getDigitalMaximum(loc)
            ch_dict["dimension"] = f.getPhysicalDimension(loc)
            # pyedflib 0.1.41+ rejects "sample_rate"; units remain samples/second.
            ch_dict["sample_frequency"] = f.getSampleFrequency(loc)
            ch_dict["label"] = ch
            ch_dict["transducer"] = f.getTransducer(loc)
            ch_dict["prefilter"] = f.getPrefilter(loc)

            samples_in_file.append(data.shape[0])
            # pandas 3 needs a writable copy; preserve the NaN-to-zero
            # writeback that pandas < 3 did through a view of the DataFrame.
            x = data[ch].to_numpy(copy=True)
            nan_indices = np.where(np.isnan(x))[0]
            x[nan_indices] = 0
            if nan_indices.size != 0:
                data[ch] = x
            data_list.append(x)
            channel_info.append(ch_dict)
    else:
        channels = list(data.columns)
        for ch in channels:
            ch_dict = dict()
            ch_dict["physical_min"] = -5482.288
            ch_dict["physical_max"] = 5482.288
            ch_dict["digital_min"] = -32767
            ch_dict["digital_max"] = 32767
            ch_dict["dimension"] = "uV"
            ch_dict["sample_frequency"] = Fs  # was "sample_rate", see above
            ch_dict["label"] = ch
            ch_dict["transducer"] = ""
            ch_dict["prefilter"] = ""

            samples_in_file.append(data.shape[0])
            # Preserve the same NaN writeback with a writable copy (see above).
            x = data[ch].to_numpy(copy=True)
            nan_indices = np.where(np.isnan(x))[0]
            x[nan_indices] = 0
            if nan_indices.size != 0:
                data[ch] = x
            data_list.append(x)
            channel_info.append(ch_dict)

    w = pyedflib.EdfWriter(
        file_save_name, len(list(data.columns)), file_type=pyedflib.FILETYPE_EDFPLUS
    )
    w.setSignalHeaders(channel_info)
    w.writeSamples(data_list)
    w.close()
