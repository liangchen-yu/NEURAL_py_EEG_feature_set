[![tests](../../actions/workflows/tests.yml/badge.svg)](../../actions/workflows/tests.yml)

> **About this version:** NEURAL_py by Brian M. Murphy and John M. O'Toole
> (UCC, BSD-3-Clause), forked at commit 78c9425 and updated to work with
> current Python libraries (pandas 3, SciPy 1.13+, pyedflib 0.1.41+).
> Regression tests show that, with the original settings passed, it gives the results of the
> original code with the corrections listed under [Maintenance](#maintenance).
> Used for INFANT neural-eeg-ui project. Details, tested versions and install
> notes: see [Maintenance](#maintenance).


NEURAL_py: A Neonatal EEG Feature Set in python
============================================

Python code that replicates the [MATLAB](https://github.com/otoolej/qEEG_feature_set) version of the NEURAL feature set. The code is used
to generate a set of quantitative features from multichannel EEG recordings. 
Features include amplitude measures, spectral measures, and basic connectivity
measures (across hemisphere's only). Also, for preterm EEG (assuming gestational age < 32
weeks), will generate features from bursts annotations (e.g. maximum inter-burst
interval). The burst annotations come from a bundled burst detector (below); the original
NEURAL needed a separate package, also available on
[github](https://github.com/otoolej/py_burst_detector). 

The bundled preterm EEG burst detector (`src/NEURAL_py_EEG/_burst_detector/`, since step 6a of
the changes to match neural_eeg_features 0.6.1) is based on John M. O'Toole's
[py_burst_detector](https://github.com/otoolej/py_burst_detector) (University College Cork,
2019, BSD 3-Clause), as adapted in neural_eeg_features 0.6.1, from which it is bundled with that
package's author's permission. Since step 6b `generate_all_features` computes the four IBI
features with it, as neural_eeg_features 0.6.1 does: each channel's whole recording, then the
median over the channels; each channel's values are returned in `feats_per_epochs` (channels x 1 x
the IBI columns, the whole recording as the one epoch). So a default 64 Hz call now returns each
channel's four IBI values in `feats_per_epochs`, in the block that held `rEEG_asymmetry`'s
per-epoch values: as before, `feats_per_epochs` holds the call's last per-channel feature.
The detector was trained at 64 Hz and needs EEG sampled at exactly
64 Hz: a request with an IBI feature (a default call included) at any other rate raises
`ValueError` before anything is computed, so resample first
(`preprocessing_EEG.main_preprocessing`, `Fs_new=64`, the default). With
`params['MISSING_DATA_RULE'] = 'original'` the IBI features are computed as before, with the
separate package above (without it they are NaN). See `NOTICE` and
`licenses/burst-detector.txt`.

Full details of the methods can be found in: `JM O’Toole and GB Boylan (2017). NEURAL:
quantitative features for newborn EEG using Matlab. ArXiv e-prints, arXiv:1704.05694`
available at https://arxiv.org/abs/1704.05694.

---

[Requirements](#requirements-original-2020-code) | [Use](#use) | [Quantitative
features](#quantitative-features) | [Files](#files) | [Test computer
setup](#test-computer-setup) | [Licence](#licence) | [References](#references) |
[Contact](#contact)

## Requirements (original 2020 code)

This maintained version needs Python 3.14 or newer (only 3.14 is tested) and at least the library versions in `pyproject.toml`; `uv.lock` holds the exact versions of a tested environment. See **Install** in [Maintenance](#maintenance).

Python 3.7 or newer with the following packages installed
| Package       | Version installed  |
| ------------- |:------------------:|
| mne           | 0.18.2             |
| pandas        | 0.25.1             |
| numpy         | 1.17.1             |
| matplotlib    | 3.1.1              |
| scipy         | 1.3.1              |
| pyEDFlib      | 0.1.14             |

## Use 

Install the package from this folder with [uv](https://docs.astral.sh/uv/) (see **Install** in [Maintenance](#maintenance), also for pip):
```
  uv sync --locked
```
Then, in Python started with `uv run python`, the following will load the main functions:
```
  from NEURAL_py_EEG import utils, preprocessing_EEG, generate_all_features
```

As an example, generate simulated EEG and calculate relative spectral power, coefficient
of variation of range-EEG, and brain symmetry index:
```
  # generate EEG-like data (coloured Gaussian noise)
  data_st = utils.gen_test_EEGdata(5*60,64,1)

  # define feature set (or can define in neural_parameters.m):
  feature_set = ['spectral_relative_power','rEEG_CV', 'connectivity_BSI']
  
  # estimate features:
  feats_per_epochs, feat_pd_names, feat_st, feats_median_ch, feats_median_all = generate_all_features.generate_all_features(data_st, feat_set=feature_set)

  print('Features extracted')
  print(feat_pd_names)
```

See the `demos.py` file (in `src/NEURAL_py_EEG/`) for further examples. To run the demo code after installing the package:
```
  from NEURAL_py_EEG import demos


  demos.artefact_removal_examples()
  demos.generate_a_subset_of_features_example()
  demos.generate_all_features_example()
  demos.preprocessing_and_feature_extraction()
  demos.load_edf_preprocessing_and_feature_extraction()
```

The last demo writes a file `demo_data.edf` in the current folder.



All default parameters are set in the function `NEURAL_parameters()` in the file
`src/NEURAL_py_EEG/NEURAL_parameters.py`. To use other settings, change a copy and pass it
to `generate_all_features` as `params`:
```
  from NEURAL_py_EEG import NEURAL_parameters

  params = NEURAL_parameters.NEURAL_parameters()
  params['EPOCH_LENGTH'] = 32  # seconds
  params['spectral']['freq_bands'] = [[0.5, 3], [3, 8], [8, 15], [15, 30]]
  feats_per_epochs, feat_pd_names, feat_st, feats_median_ch, feats_median_all = generate_all_features.generate_all_features(data_st, feat_set=feature_set, params=params)
```
`params` is not changed by the call. It must have the keys of `NEURAL_parameters()` at
every level, with values of the same kind (number, text, list or dictionary); otherwise
`ValueError` names the setting (`NEURAL_parameters.check_parameters`), before anything is
computed. Each feature group reads its own settings (`params['spectral']`, `['amplitude']`,
`['rEEG']`, `['FD']`, `['connectivity']`) and the epochs `params['EPOCH_LENGTH']`,
`['EPOCH_OVERLAP']` and `['EPOCH_IGNORE_PRC_NANS']`; `params['HOP_RULE']` applies to every
kind of window, `params['MISSING_DATA_RULE']` to every feature computed per epoch. A given `feat_set` decides which
features are computed and which columns there are; `params['FEATURE_SET_ALL']` is the
feature set when `feat_set` is not given (and orders the columns). Every requested name must
be one of the 23 supported features (`NEURAL_parameters.SUPPORTED_FEATURES`), else
`ValueError` names it (after loading the input and screening its channels, before computing any feature). Each band gets its own
column: edges that are whole numbers or 0.5 are named as before (`05_4`, `13_30`), any other
edge in full with `p` for the decimal point (`[0.5, 4.1]` gives `05_4p1`); two bands with the
same edges raise `ValueError`.

The top-level `FREQ_BANDS` and `FILTER_REPLACE_ARTEFACTS` are not read by
`generate_all_features`; they only give the groups their defaults inside
`NEURAL_parameters()`. Assigning a new value to them (`params['FREQ_BANDS'] = [...]`) therefore
changes nothing; change a group's own `freq_bands` or `FILTER_REPLACE_ARTEFACTS` instead (a
group's `FILTER_REPLACE_ARTEFACTS` acts only with the original filter, `FILTER_RULE = 'original'`,
and with the default missing-data rule only for the amplitude and rEEG features: FD and
`connectivity_corr` then never filter an epoch or a pair with a missing sample).
In `NEURAL_parameters()`, though, the spectral, amplitude and connectivity
`freq_bands` are the very list `FREQ_BANDS`, so editing that list in place
(`params['FREQ_BANDS'][0][1] = 3`) changes those three groups' bands (not rEEG's band, FD's
band or the spectral total band, which are separate lists). `FILTER_REPLACE_ARTEFACTS` is text, which
cannot be edited in place. There is no warning for either. The preprocessing settings are not
read by `generate_all_features` either: `preprocessing_EEG.main_preprocessing` reads `LP_fc`,
`REMOVE_ART` and the `ART_*` settings from its own `params` (the same dictionary can be passed to
both), or from `NEURAL_parameters()` without it (see the table below), and nothing reads `Fs_new`, `BI_MONT`, `EEG_DATA_DIR`
or `EEG_DATA_DIR_CSV` (the sampling rate after preprocessing is the `Fs_new` argument of
`preprocessing_EEG.main_preprocessing`, default 64 Hz; the montage is that of
`utils.set_bi_montage`).

Steps 3 to 5 of the changes to match neural_eeg_features 0.6.1 changed several defaults of the
original NEURAL (commit 78c9425) to that package's (see
`docs/CHANGES_vs_neural_eeg_features_0.6.1.md`): the ordinary epochs are 16 s with
75 % overlap, one every 4 s (`params['EPOCH_LENGTH']` and `['EPOCH_OVERLAP']`; before: 64 s
with 50 %), so features other than rEEG and IBI need at least 16 s; the spectral windows are
4 s Blackman-Harris windows with 75 % overlap, padded with zeros to a 4096-point FFT
(`params['spectral']['L_window']`, `['window_type']`, `['overlap']` and `['n_fft']`; before: 2 s
Hamming, 50 % and an FFT as long as the window, `n_fft = None`), for `spectral_flatness`,
`spectral_entropy`, `spectral_edge_frequency` and `spectral_diff` (the two power features use
the periodogram of the whole epoch, as before); the connectivity windows are the same, with the
Welch PSD (`params['connectivity']['method'] = 'PSD'`, `['L_window']`, `['window_type']`, `['overlap']`
and `['n_fft']`; before: the Bartlett PSD of 8 s windows, with an FFT as long as the window, `n_fft = None`),
for `connectivity_BSI` and `connectivity_coh_mean`, whose analytic threshold uses the 13 windows of a 16 s
epoch (0.22); and rEEG has one band,
1-20 Hz, and its own 128 s windows with 50 % overlap (`params['rEEG']['freq_bands']`, `['EPOCH_LENGTH']` and
`['EPOCH_OVERLAP']`); each of its values is in the row of `feats_median_ch` and
`feats_per_epochs` of the ordinary epoch that starts with its window or, if none starts there,
of the last complete one starting before it, the other rows being NaN; and it needs at least
one such window (128 s) and one complete ordinary epoch. A row holds one rEEG value: when the
ordinary epochs are coarser than the rEEG windows, several windows can fall in one row, above
all that of the last complete ordinary epoch (192 s with one 192 s epoch: the windows at 0 and
64 s), and `ValueError` names them. `EPOCH_LENGTH` must be above 0 s and at least two samples,
and `EPOCH_OVERLAP` from 0 to 99 %; rEEG's `EPOCH_LENGTH` must be above 0 s and its
`EPOCH_OVERLAP` from 0 to 99 %, or both `None`, and its `overlap` (of the 2 s range windows)
from 0 to 99 %; otherwise `ValueError` names the setting (rEEG's are checked when an rEEG
feature is requested, the others always). The spectral and the connectivity `n_fft` must be `None` or a
whole number of at least 2 and, only for the features that use a window (those four; with the method
`'periodogram'`, only `spectral_diff`; and of the connectivity features, coherence, and BSI unless its
method is `'periodogram'`), at least the window length in samples; otherwise
`ValueError` names it. With the default 4096 that limits the four windowed spectral features, BSI and
coherence to rates below 1024.25 Hz; use `None` or a longer `n_fft` above. This applies to requests
without the IBI features: a default call, or any request with an IBI feature, needs exactly 64 Hz
(the bundled burst detector, at the top of this README: other rates raise `ValueError`).

The hop between windows follows neural_eeg_features 0.6.1 for every kind of window
(`params['HOP_RULE'] = 'reference'`): the ordinary epochs, the spectral and connectivity windows
and rEEG's range windows. `'original'` gives the original NEURAL's hops, which differ for
Bartlett windows (by one sample), at some non-integer sampling rates (a 4 s window at 63.93 Hz:
64 samples instead of 63) and at some overlaps. The rule also sets the number of windows in the
analytic coherence threshold (which works with the Welch and the Bartlett PSD): the actual number,
or the original's nominal one. With `'reference'`
the spectral, connectivity and rEEG windows must be at least two samples long and overlap by 0 to
99 %; otherwise `ValueError` names the setting. Any other rule raises `ValueError`.

`params['FILTER_RULE']` selects the band-pass filter of the amplitude, FD and rEEG features and
`connectivity_corr`. Step 4 made the filter of neural_eeg_features 0.6.1 the default
(`'reference'`, `utils.bandpass_recording`): each channel's whole recording, with missing samples
set to 0 and a Tukey taper over its first and last 2.5 % (7.5 s of 5 min, 90 s of 60 min), is
filtered forwards and backwards by an order-21 Butterworth band-pass (second-order sections),
once per band and call; missing samples are restored and the epochs are cut from the result.
`FILTER_REPLACE_ARTEFACTS` has no effect with it. An epoch's values therefore depend on the whole
recording, not only on its own samples: the same 16 s give other values in a recording that is
cut differently or has a gap elsewhere, since the taper scales the ends and a gap (filtered as 0)
changes the samples near it. Whoever processes a recording in pieces gets other values than for
the whole. `'original'` keeps the original NEURAL's filters: each epoch (or rEEG window) filtered
on its own, order 5, NaN handled as `FILTER_REPLACE_ARTEFACTS` says.
With `'reference'`, each band of these features must have finite edges, a lower edge above
0 Hz and an upper edge above the lower one and below the Nyquist frequency (half the sampling
rate), the recording more than 129 samples, and no channel an infinite sample; otherwise
`ValueError` names the band or the channel, before anything is computed. The feature functions
called directly check the same, for the array they are given. Any other rule raises
`ValueError`.

`params['MISSING_DATA_RULE']` selects how missing samples (NaN) are handled. Step 5 made the rules
of neural_eeg_features 0.6.1 the default, `'reference'`, with `params['EPOCH_IGNORE_PRC_NANS'] = 20`
(before: `'original'` and 50). `EPOCH_IGNORE_PRC_NANS` (from 0 to 100) is then a whole-number limit
of missing samples, `int(n * EPOCH_IGNORE_PRC_NANS // 100)` of an epoch's n, for the spectral, FD
and amplitude features: an epoch is used if fewer samples are missing (an epoch without missing
samples always). The six spectral features and FD are NaN for an epoch with any missing sample;
connectivity leaves out each pair with a missing sample in the epoch, with no threshold (NaN if no
pair is left); rEEG has no threshold and summarizes the finite ranges; every median uses only the
finite values; channels without any sample are kept, with NaN values, and an epoch, rEEG window or
channel without any finite sample is NaN before anything is filtered. A group's settings passed to a
feature function without the key use `'reference'`. The settings a feature uses are checked once,
before any epoch is cut, and before a feature function returns NaN for missing samples, so a setting
that fails is rejected whatever the data. With either rule `generate_all_features` rejects, before
any epoch, the settings with which the calculation raises on a recording that exercises them, a
valid hemisphere pair and non-flat signal (a spectrum or FD method it does not know, Higuchi's
`qmax`, the coherence threshold and its `alpha`, `FILTER_REPLACE_ARTEFACTS` and a flat amplitude
band with the original filter, windows with `HOP_RULE = 'original'`), also on a recording that never
reaches that calculation (no pair, flat channels), with a `ValueError` naming the setting and the
values it accepts, and the surrogate coherence threshold (`coherence_zero_level = 'surr'`) whatever
the recording, as it never produced a value; an error inside a feature's calculation reads
`Feature <name> failed: <error type>: <message>` (before: `Feature function not found: <name>`).
`'original'` keeps the original NEURAL's rule: an epoch (or rEEG window) is used if less than
`EPOCH_IGNORE_PRC_NANS` percent (50 in the original) of its samples are missing, by every
feature, connectivity with all its channels together; the features leave the missing samples out;
the tables `feats_median_ch` and `feats_median_all` take numpy's median, so a channel or epoch
without a value makes them NaN; channels without any sample are dropped. Details: section 13 of
[the changes document](docs/CHANGES_vs_neural_eeg_features_0.6.1.md).

With the reference rules a recording with gaps gives more NaN epochs than before: an epoch
(spectral features, FD) or a pair (connectivity) with any missing sample is left out, and an
amplitude epoch from 20 % missing instead of 50 %. Artefact removal marks the same samples in every retained
channel, so every epoch that touches an artefact is NaN for the spectral features, FD and
connectivity: on the artefacts test recording, 35 of 72 epochs instead of 16, and 21 for the
amplitude features; rEEG is unchanged. Channels that preprocessing removed (all NaN) are now kept,
as NaN rows. `EPOCH_IGNORE_PRC_NANS` no longer affects connectivity or rEEG.
With `'original'` the original rule's failures stay, also with the new windows: missing samples are
removed from each channel separately, so the two channels of a pair can have different numbers of
4 s windows, and then `connectivity_coh_mean` fails (`ValueError`: operands could not be
broadcast together); at 64 Hz one
missing sample in one channel of a pair is enough (12 windows and 13). A gap that fills an epoch in
one channel also makes BSI and correlation fail (with three or more channels; with two, such an
epoch is skipped), and so do staggered gaps that leave a pair no shared samples (correlation, in
`signal.hilbert`).

Across two timing runs on eight channels at 64 Hz, the 19 non-IBI features took 3.8–4.2 times
as long as at the original settings for 300 s of data, and 3.4–4.6 times as long for 60 min
(with two later measurements), with the 16 s epochs alone. With the spectral windows as well, they
took 4.4 times as long for 300 s (single runs 3.9–5.3) and 4.0 times for 60 min. With the connectivity
windows too they took 4.7 times as long for 300 s (4.4 times without the connectivity
windows, in the same runs) and 4.1 times for 60 min (3.8). With all the defaults (the whole-recording
filter of step 4 too, which is faster than the per-epoch one) they took 2.8 times as long for 300 s and
2.6 times for 60 min (4.7 and 4.4 times with the per-epoch filter, in the same runs); with the
missing-data rules of step 5 they took 2.7 and 2.6 times, unchanged on recordings without gaps, and
after step d 2.7 and 2.5 times: about 2.5 to 2.9 times the original settings, depending on recording
length and machine. `connectivity_corr`
then needs more memory: a peak of 434 MB for 60 min of 8 channels (88 MB with the per-epoch filter).
The IBI features (step 6b), all four in one call, take 3.1 s for 5 min of 8 channels at 64 Hz and
38.6 s for 60 min (plain Python; the 19 other features took 7.2 s and 88 s in the same runs); one
IBI feature takes as long as four, as each call classifies every channel once, so request them
together.
The paired timings are in sections 8, 9, 11, 12, 13, 15 and 17 of [the changes document](docs/CHANGES_vs_neural_eeg_features_0.6.1.md).

These lines restore the original values of the
settings that steps 3 to 5 changed:
```
  params = NEURAL_parameters.NEURAL_parameters()
  params['EPOCH_LENGTH'], params['EPOCH_OVERLAP'] = 64, 50
  params['HOP_RULE'] = 'original'
  params['FILTER_RULE'] = 'original'  # the original per-epoch filters
  params['MISSING_DATA_RULE'], params['EPOCH_IGNORE_PRC_NANS'] = 'original', 50
  params['spectral'].update(L_window=2, overlap=50, window_type='hamm', n_fft=None)
  params['connectivity'].update(method='bartlett-PSD', L_window=8, overlap=75, window_type='hamm', n_fft=None)
  # rEEG: the four common bands, on the ordinary epochs
  params['rEEG'].update(freq_bands=[[0.5, 4], [4, 7], [7, 13], [13, 30]], EPOCH_LENGTH=None, EPOCH_OVERLAP=None)
```
The tests pass all of the original settings, written out in `tests/neural_outputs.py`
(`original_settings()`), to compare with the original NEURAL. These restore the original
settings, not the original's exact outputs: the corrections of definition (the removed features,
bias-corrected skewness and kurtosis, independent band bins, complete epochs only; see
[Maintenance](#maintenance)) still apply.

Artefact removal follows `REMOVE_ART` (default 1, on), as in MATLAB NEURAL;
`preprocessing_EEG.main_preprocessing(file, remove_art=False)` turns it off for
one run. Warning: this skips every artefact check, so use it only for data
already checked for artefacts.

The preprocessing settings, given to `main_preprocessing` as `params` or set in
`NEURAL_parameters.py`:

| Setting | Default | Effect |
|---|---|---|
| `params` (argument of `main_preprocessing`) | `None`: `NEURAL_parameters()` | The settings below for one call. Checked as `generate_all_features` checks its `params` (`ValueError` naming the setting, before the file is read); not changed by the call |
| `remove_art` (argument of `main_preprocessing`) | `None`: `REMOVE_ART` | `True` or `False` overrides `REMOVE_ART` for one call |
| `REMOVE_ART` | 1 | 0 skips all six artefact checks |
| `ART_REF_CHECK` | 1 | 0 skips only the first check (low correlation between referential channels); the other five still run. For a reference that leaves the referential channels poorly correlated, e.g. the average of C3 and C4, where that check can remove every channel. Exactly 0 or 1: True or False, or an integer 0 or 1 (NumPy's too); not 1.0, so `ValueError` from every entry point. No effect when `REMOVE_ART` is 0. `remove_artefacts` called directly reads it too. A `params` without this key (written for an earlier version) is accepted: the key counts as 1 |
| `ART_REF_LOW_CORR`, `ART_HIGH_VOLT`, `ART_TIME_COLLAR`, `ART_DIFF_VOLT`, `ART_DIFF_TIME_COLLAR`, `ART_DIFF_MIN_TIME`, `ART_ELEC_CHECK` | see `NEURAL_parameters.py` | Thresholds of the checks (values for preterm infants, as in the original) |
| `LP_fc` | 30 Hz | Low-pass cut-off before downsampling |

For example, for a recording referenced to the average of C3 and C4:
```
  params = NEURAL_parameters.NEURAL_parameters()
  params['ART_REF_CHECK'] = 0
  data, amount_removed = preprocessing_EEG.main_preprocessing('recording.edf', params=params)
  feats_per_epochs, feat_pd_names, feat_st, feats_median_ch, feats_median_all = generate_all_features.generate_all_features(data, params=params)
```


## Quantitative features

The feature set contains amplitude, spectral, connectivity, and burst annotation features.
Amplitude features include range-EEG (D. O’ Reilly et al., 2012;
see [references](#references)), a clearly-defined alternative to amplitude-integrated EEG
(aEEG). All features are generated for four different frequency bands (typically 0.5–4,
4–7, 7–13, and 13–30 Hz), with some exceptions. The following table describes the features
in more detail:

| feature name               | description                                                                   | FB  |
|----------------------------|-------------------------------------------------------------------------------|-----|
| spectral\_power            | spectral power: absolute                                                      | yes |
| spectral\_relative\_power  | spectral power: relative (normalised to total spectral power)                 | yes |
| spectral\_flatness         | spectral entropy: Wiener (measure of spectral flatness)                       | yes |
| spectral\_entropy          | spectral entropy: Shannon                                                     | yes |
| spectral\_diff             | difference between consecutive short-time spectral estimates                  | yes |
| spectral\_edge\_frequency  | cut-off frequency (fc): 95% of spectral power contained between 0.5 and fc Hz | no  |
| FD                         | fractal dimension                                                             | yes |
| amplitude\_skew            | time-domain signal: skewness (absolute value, bias-corrected)                 | yes |
| amplitude\_kurtosis        | time-domain signal: kurtosis (Pearson, bias-corrected)                        | yes |
| amplitude\_env\_mean       | squared Hilbert envelope: mean value                                          | yes |
| amplitude\_env\_SD         | squared Hilbert envelope: standard deviation (SD)                             | yes |
| connectivity\_BSI          | brain symmetry index (see Van Putten 2007)                                    | yes |
| connectivity\_corr         | correlation (Pearson) of squared Hilbert envelopes of hemisphere pairs        | yes |
| connectivity\_coh\_mean    | coherence: mean value                                                         | yes |
| rEEG\_median               | range EEG: median                                                             | yes |
| rEEG\_lower\_margin        | range EEG: lower margin (5th percentile)                                      | yes |
| rEEG\_upper\_margin        | range EEG: upper margin (95th percentile)                                     | yes |
| rEEG\_CV                   | range EEG: coefficient of variation                                           | yes |
| rEEG\_asymmetry            | range EEG: measure of skew about median                                       | yes |
| IBI\_length\_max           | burst annotation: maximum (95th percentile) inter-burst interval              | no  |
| IBI\_length\_median        | burst annotation: median inter-burst interval                                 | no  |
| IBI\_burst\_prc            | burst annotation: burst percentage                                            | no  |
| IBI\_burst\_number         | burst annotation: number of bursts                                            | no  |

FB: features generated for each frequency band (FB)

These are the 23 feature names of neural_eeg_features 0.6.1. Seven features of the original
NEURAL were removed to match it: `amplitude_total_power`, `amplitude_SD`, `rEEG_mean`,
`rEEG_width`, `rEEG_SD`, `connectivity_coh_max` and `connectivity_coh_freqmax`; requesting one
raises `ValueError`. `rEEG_CV` still uses the rEEG mean and standard deviation internally.
As in neural_eeg_features 0.6.1, the spectral and connectivity features use, for each
frequency band, the FFT bins of the closed interval [low, high] Hz, independently of the
other bands (MATLAB NEURAL started each later band at the previous band's last bin; apart
from empty bands and edges within floating-point rounding of a bin, the two select the
same bins exactly when each later band's first bin is the previous band's last bin, usually
because they share an edge that lies exactly on a bin). A band that a
feature uses whose upper edge is not above its lower edge, or not below the Nyquist
frequency, raises `ValueError`; a band that contains no FFT bin gives NaN. Only complete
epochs are used, as in neural_eeg_features 0.6.1: samples at the end that do not fill
another epoch are not used, and a recording shorter than one epoch (16 s by default, with
75 % overlap, also as in neural_eeg_features 0.6.1) raises
`ValueError` when an epoch-based feature is requested. The rEEG features have one band,
1-20 Hz, and use their own 128 s windows with 50 % overlap, as in neural_eeg_features
0.6.1, so they need at least 128 s; their values are in the rows of the ordinary epochs
starting with their windows or, if none starts there, of the last complete one starting
before; if two rEEG windows fall in one row (ordinary epochs too coarse for the rEEG
windows), `ValueError` says which. The amplitude, FD and rEEG features and `connectivity_corr`
use the band-pass filter of neural_eeg_features 0.6.1 on each channel's whole recording
(`params['FILTER_RULE']`, above). See
[docs/CHANGES_vs_neural_eeg_features_0.6.1.md](docs/CHANGES_vs_neural_eeg_features_0.6.1.md).

The NEURAL paper specifies Pearson correlation for `connectivity_corr` ([arXiv:1704.05694](https://arxiv.org/abs/1704.05694), Table B.3).


## Files
This section describes the original 2020 code. The files are now in `src/NEURAL_py_EEG/`
(since the original's version 0.1.3, 2022); this maintained version added `tests/` and `docs/`.

Some python files (.py files) have a description and an example in the header. To read this
header, type `help(filename)` in the console after importing (`import filename`).  Directory structure is as follows: 
```
├── amplitude_features.py                  # amplitude features
├── connectivity_features.py               # hemisphere connectivity features
├── demos.py                               # python file to give examples on how to use the code
├── fd_features.py                         # fractal dimension features
├── generate_all_features.py               # main function: generates feature set on EEG
├── IBI_features.py                        # features from the burst annotations  
├── LICENSE.md                             # license file  
├── mfiltfilt.py                           # MATLAB implementation of filtfilt function 
├── preprocessing_EEG.py                   # loads EEG from EDF files (including artefact removal)
├── README.md                              # readme file describing project
├── rEEG.py                                # range-EEG (similar to aEEG)
├── spectral_features.py                   # spectral features
└── utils.py                               # misc. functions
```




## Test computer setup
This describes the computer used to test the original 2020 code; for this maintained version
see **Tested versions** in [Maintenance](#maintenance).

- hardware:  Intel Core i7-8700K @ 3.2GHz; 32GB memory.
- operating system: Windows 10 64-bit
- software: python 3.7


## Licence

```
Copyright (c) 2020, Brian M. Murphy and John M. O' Toole, University College Cork
All rights reserved.

Redistribution and use in source and binary forms, with or without modification,
are permitted provided that the following conditions are met:

  Redistributions of source code must retain the above copyright notice, this
  list of conditions and the following disclaimer.

  Redistributions in binary form must reproduce the above copyright notice, this
  list of conditions and the following disclaimer in the documentation and/or
  other materials provided with the distribution.

  Neither the name of the University College Cork nor the names of its
  contributors may be used to endorse or promote products derived from
  this software without specific prior written permission.

THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS "AS IS" AND
ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED TO, THE IMPLIED
WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR PURPOSE ARE
DISCLAIMED. IN NO EVENT SHALL THE COPYRIGHT HOLDER OR CONTRIBUTORS BE LIABLE FOR
ANY DIRECT, INDIRECT, INCIDENTAL, SPECIAL, EXEMPLARY, OR CONSEQUENTIAL DAMAGES
(INCLUDING, BUT NOT LIMITED TO, PROCUREMENT OF SUBSTITUTE GOODS OR SERVICES;
LOSS OF USE, DATA, OR PROFITS; OR BUSINESS INTERRUPTION) HOWEVER CAUSED AND ON
ANY THEORY OF LIABILITY, WHETHER IN CONTRACT, STRICT LIABILITY, OR TORT
(INCLUDING NEGLIGENCE OR OTHERWISE) ARISING IN ANY WAY OUT OF THE USE OF THIS
SOFTWARE, EVEN IF ADVISED OF THE POSSIBILITY OF SUCH DAMAGE.
```

The bundled burst detector (`src/NEURAL_py_EEG/_burst_detector/`) is under its own BSD 3-Clause
notice, `Copyright (c) 2019, John M. O'Toole, University College Cork`: the full text is in
`licenses/burst-detector.txt` and in the header of each of its six modules; its `__init__.py` has
the copyright line, the SPDX identifier and a pointer to that file. `NOTICE` describes what is
bundled.


## References

1. JM O’Toole and GB Boylan (2017). NEURAL: quantitative features for newborn EEG using
Matlab. ArXiv e-prints, arXiv:[1704.05694](https://arxiv.org/abs/1704.05694).

2. D O’Reilly, MA Navakatikyan, M Filip, D Greene, & LJ Van Marter (2012). Peak-to-peak
amplitude in neonatal brain monitoring of premature infants. Clinical Neurophysiology,
123(11):2139–2153.

3. MJAM van Putten (2007). The revised brain symmetry index. Clinical Neurophysiology,
118(11):2362–2367.

4. T Higuchi (1988). Approach to an irregular time series on the basis of the fractal theory,
Physica D: Nonlinear Phenomena, 31:277–283.

5. MJ Katz (1988). Fractals and the analysis of waveforms. Computers in Biology and
Medicine, 18(3):145–156.

6. AV Oppenheim, RW Schafer. Discrete-Time Signal Processing. Prentice-Hall, Englewood
Cliffs, NJ 07458, 1999.

7. JM O’ Toole, GB Boylan, S Vanhatalo, NJ Stevenson (2016). Estimating functional brain
maturity in very and extremely preterm neonates using automated analysis of the
electroencephalogram. Clinical Neurophysiology, 127(8):2910–2918

8. JM O’ Toole, GB Boylan, RO Lloyd, RM Goulding, S Vanhatalo, NJ Stevenson
(2017). Detecting Bursts in the EEG of Very and Extremely Premature Infants using a
Multi-Feature Approach. Medical Engineering and
Physics, vol. 45, pp. 42-50, 2017. 
[DOI:10.1016/j.medengphy.2017.04.003](https://dx.doi.org/10.1016/j.medengphy.2017.04.003)
  
9. JM O'Toole and GB Boylan (2019). Quantitative Preterm EEG Analysis: The Need for
Caution in Using Modern Data Science Techniques. Frontiers in Pediatrics 7, 174
[DOI:10.3389/fped.2019.00174](https://doi.org/10.3389/fped.2019.00174)
  

## Contact

Brian M. Murphy

Neonatal Brain Research Group,  
[INFANT Research Centre](https://www.infantcentre.ie/),  
Department of Paediatrics and Child Health,  
Room 2.18 UCC Academic Paediatric Unit, Cork University Hospital,  
University College Cork,  
Ireland

- email: Brian.M.Murphy AT umail dot ucc dot ie 


## Maintenance

This maintained version keeps NEURAL_py working with current Python libraries and fixes a few
places where the Python port did not do what MATLAB NEURAL does. Regression tests compare it with
the original code (commit
[78c9425](https://github.com/BrianMur92/NEURAL_py_EEG_feature_set/commit/78c94258e4a3e6504e469f418443c78926e1a6be)).
Default parameters are those of the original, except those changed to match
neural_eeg_features 0.6.1 (steps 3 to 5, below; the original settings can be passed as `params`).
Results differ from the original only:

- for `spectral_diff`, by design: it includes the fix of MATLAB commit a279ddd (2020-04-23),
  which the Python port never received, so default `spectral_diff` values change (they can only
  increase or stay the same; see CHANGELOG). The tests compare it with the original plus only
  that one-line fix;
- to match neural_eeg_features 0.6.1 (see CHANGELOG and
  `docs/CHANGES_vs_neural_eeg_features_0.6.1.md`): seven features are removed, and
  `amplitude_skew` and `amplitude_kurtosis` are bias-corrected. In the test data every value
  rose slightly (skewness +0.04-0.06 %, kurtosis +0.04-0.16 %). The skewness magnitude always
  increases with the correction (unless it is 0); the kurtosis usually does for EEG-like data
  but can decrease for very flat signals. The tests compare these two with the original plus
  only the reference package's definitions. Also, each frequency band now selects its FFT
  bins as an independent closed interval (`spectral_features.band_bins`), instead of starting
  at the previous band's last bin as MATLAB NEURAL does. Apart from empty bands and edges
  within floating-point rounding of a bin, the two rules select the same bins exactly when
  each later band's first bin is the previous band's last bin (usually a shared edge exactly
  on a bin; disjoint bands never, and a non-integer sampling rate can move even
  the default bands off the bin grid); in the test
  data (64 Hz, default bands) the bins differ only for `spectral_power` and
  `spectral_relative_power` in epochs that contain NaN (the artefacts recording; up to 3.5 %
  per value, lower than before), and the tests compare these two with the original plus only
  the new bin rule. A band that a feature uses with the upper edge not above the lower edge
  or not below Nyquist now raises `ValueError`, and a band with no FFT bin gives NaN, as in
  neural_eeg_features 0.6.1. Finally, only complete epochs are used: a recording that does not
  end on an epoch boundary no longer gets a final NaN-padded epoch (in the 300 s test
  recordings 8 instead of 9 of the original's 64 s epochs), and a recording shorter than one
  epoch raises `ValueError` for epoch-based features. In the 300 s test recordings the summaries of 18 of
  19 features change, by up to 42.9 %, because they have only 9 epochs; with the same
  generator the largest change is 3.9 % at 30 min and 2.1 % at 60 min. Step 3 then changes
  default settings to the reference package's, so far for rEEG (one 1-20 Hz band, its own
  128 s windows with 50 % overlap; the rEEG features need at least 128 s) and the epochs (16 s
  with 75 % overlap instead of 64 s with 50 %; the features other than rEEG and IBI need at
  least 16 s) and the spectral windows (4 s Blackman-Harris with 75 % overlap and a 4096-point FFT
  instead of 2 s Hamming with 50 %; for the four windowed spectral features), the hops between
  windows and the window count of the coherence threshold (`params['HOP_RULE']`) and the
  connectivity windows (Welch PSD of 4 s Blackman-Harris windows with 75 % overlap and a
  4096-point FFT instead of Bartlett with 8 s windows; for BSI and coherence), and epoch lengths,
  overlaps and FFT lengths that cannot be used raise `ValueError`. Step 4 makes the reference
  package's filter the default for the amplitude, FD and rEEG features and `connectivity_corr`
  (`params['FILTER_RULE']`: the whole recording, a Tukey taper, an order-21 Butterworth
  band-pass; before: each epoch on its own, order 5); with the original
  settings passed as `params` (see "All default parameters" above) the results are those
  above, as the tests check. rEEG's log-linear scaling (`APPLY_LOG_LINEAR_SCALE`, off by
  default) now works: it never changed a value before;
- at the rates changed by the downsampling fix, and for recordings that are not a whole number
  of seconds at non-integer rate ratios (e.g. 200 or 250 Hz; now resampled by the ratio of the
  two rates, as in MATLAB, exact for whole-number rates);
- with artefact removal turned off (`REMOVE_ART = 0` or `remove_art=False`), or only its first
  check (`ART_REF_CHECK = 0`);
- for FD with three or more frequency bands or `params['FD']['method'] = 'katz'`: `main_fd`
  now counts one band per row of `freq_bands` and reads `method`, as in MATLAB. Called
  directly, it also accepts the empty `[]` and single-row `[[low, high]]` band layouts, which
  raised `IndexError` before;
- for band-pass and high-pass filters built by `utils.filter_zerophase`, which now names the
  filter type for `scipy.signal.firwin` (the default pipeline uses only its low-pass).

Calling `preprocessing_EEG.remove_artefacts` without referential data no longer fails when the
electrode-coupling check runs.

Notes for reviewers (changes, checks, numerical differences, open questions): [docs/REVIEW_NOTES.md](docs/REVIEW_NOTES.md).

**What "the same" covers.**

*Exactly the same* (largest difference 0), compared with the original code
run with the same library versions on the same computer:

- the default pipeline: EDF file → `preprocessing_EEG.main_preprocessing` →
  `generate_all_features`, for all 19 non-IBI features (summary, per-epoch and
  per-channel values; the reference files also hold the original's 7 features
  removed to match neural_eeg_features 0.6.1, which the tests skip), the
  artefact report and the removed channels, on a
  clean and an artefact-laden synthetic EDF file. `spectral_diff` is compared
  with the original plus the MATLAB a279ddd fix, `amplitude_skew` and
  `amplitude_kurtosis` with the original plus the neural_eeg_features 0.6.1
  definitions, `spectral_power` and `spectral_relative_power` with the
  original plus the neural_eeg_features 0.6.1 band-bin rule (see above).
  Since the complete-epochs change, all 19 features are compared with the
  original plus all of these changes and complete epochs only; the artefact
  report, the removed channels and the preprocessed EEG with the original
  itself;
- data that already contain NaN when given to `remove_artefacts`: the
  artefact report, every feature's summary values (one per frequency band;
  per-channel and per-epoch values are not stored for this case), sampled
  checks of the cleaned and preprocessed EEG (where it is NaN, sums, minimum
  and maximum, every 997th sample), and the change the original also makes
  to the referential DataFrame it is given;
- the step of `remove_artefacts` that turns +inf into NaN, checked in the same
  way (no input reaches it, so the test supplies the infinities through a
  stand-in);
- EDF export with `utils.save_pd_as_edf`: the same digital samples and the
  same values in the checked header fields (label, unit, sample frequency,
  physical and digital range), and the same change to the DataFrame it is
  given;
- the same EEG with a datetime, text or integer row index, through
  `generate_all_features` (feature summaries), the preprocessing steps and
  `preprocessing_EEG.overlap_epochs`: the same results, and the same errors
  where the original stopped;
- `connectivity_features.gen_coherence` given read-only arrays (as pandas 3
  gives): the original's values, with its inputs left unchanged.

*Within a tolerance*, because other library versions change the last digits:

- the window types `'tuke'`, `'bart'` and `'blackmanharris'`, compared with
  the original in its 2020 environment (old SciPy): the windows themselves
  are identical, and the listed features agree to within 2e-15 relative
  under the tested settings: spectral flatness, entropy, diff and edge
  frequency; the rEEG features without their frequency-band filter; and BSI
  with method "PSD". Coherence with the Welch PSD, the default since 3f, also depends
  on the window; it is compared with neural_eeg_features 0.6.1, not here;
- the one-off comparison with the 2020 environment and the web-browser check
  described below.

Not covered by the comparison with the original: IBI (burst) features, which the original
computes only with the separate burst detector (the bundled one, which `generate_all_features`
uses since step 6b, is compared with neural_eeg_features 0.6.1 in
`tests/test_burst_detector.py` and `tests/test_neural_eeg_features_defaults.py`); real
recordings; parameter settings other than those above; categorical, interval
or multi-level row indexes; macOS. Windows has been tested locally, and CI
runs on Windows and Ubuntu.

**What changed and why**

- `preprocessing_EEG.remove_artefacts`: each channel is copied before it is
  filtered (`.to_numpy(copy=True)`), because pandas 3 (Copy-on-Write) gives
  read-only arrays and NEURAL writes into them.
- `preprocessing_EEG.remove_artefacts`, referential and electrode-coupling
  checks: when a channel already contains NaN, the filter's filled-in values
  are written back to the DataFrame. The original did this without saying so
  (pandas < 3 gave a view of the DataFrame), and the cleaned output depends
  on it; without it, data with NaN gave different results.
- `preprocessing_EEG.remove_artefacts`: `data[col][idx] = np.nan` became one
  `.loc` assignment with a True/False mask, because pandas 3 silently ignores
  this "chained assignment". No input reaches this line: an infinity either
  makes one of NEURAL's filters stop with an error first (as in the
  original), or, right next to a run of zeros of 1 s or more, is turned into
  NaN before it.
- `generate_all_features.overlap_epochs` and `preprocessing_EEG.overlap_epochs`:
  with pandas < 3, `x[positions]` on a pandas Series picked samples by
  position when the row index holds no numbers (for example dates or text)
  and by label otherwise; pandas 3 always uses labels, so a datetime or text
  index failed. The new `utils.index_like_pandas2` keeps the pandas < 3 rule.
- `connectivity_features.gen_cross_spectrum` (and so `gen_coherence`): works on
  a private copy of its input. One of its lines never changes the values but
  still needed a writable array, and pandas 3 gives read-only ones.
- The docstrings of the functions that change their input in place say so
  (see "Known limitations" below), and two docstring examples use
  `.to_numpy(copy=True)` instead of `.values`.
- `utils.save_pd_as_edf`: works on a copy (pandas 3 gives read-only arrays)
  and, as before, also sets NaN to 0 in the DataFrame it is given; uses the
  header key `sample_frequency`, because pyedflib 0.1.41 and later refuse the
  old name `sample_rate` (same meaning).
- `utils.get_window`, `utils.gen_window`: `'tuke'`, `'bart'` and
  `'blackmanharris'` come from `scipy.signal.windows`, because SciPy 1.13
  removed them from `scipy.signal` (same functions, same values).
- `utils.py`: a docstring now writes `'$\\mu$V'` instead of `'$\mu$V'` (the
  same text), because `\m` is an invalid escape sequence (`SyntaxWarning`).
- `spectral_features`: `spectral_diff` takes the median of the N_epochs - 1
  window-to-window differences, as MATLAB does since commit a279ddd; the
  original also included one unfilled 0 (`tests/test_spectral_diff_fix.py`).
- `fd_features.main_fd`: one band per row of `freq_bands`, each filtered from
  the original signal, and the generic name `'FD'` reads `params['method']`
  (`'higuchi'`, the default, or `'katz'`), as MATLAB `fd_features.m` does.
  Before, the band count was the array's number of dimensions and `method`
  was never read (`tests/test_fd_bands.py`).
- `utils.filter_zerophase`: names the filter type (`pass_zero`) for
  `scipy.signal.firwin`, as MATLAB does and as the original's PyPI release
  0.1.4 did; before, a band-pass gave a band-stop and a high-pass a low-pass.
  A high-pass whose filter length, as used, is even now raises `ValueError`
  (`tests/test_filter_zerophase_type.py`).
- `preprocessing_EEG.remove_artefacts`: the electrode-coupling check sizes its
  work array from the bipolar channels, as MATLAB does, so calling it without
  referential data no longer fails with `IndexError`
  (`tests/test_referential_crash.py`).
- The fork's own comments and code layout were tidied for readability
  (results unchanged).
- `pyproject.toml`: the package metadata, moved here from `setup.cfg` (now
  removed). The dependencies are declared (none were before), with the oldest
  tested versions as lower bounds and `requires-python >=3.14`.
- New: `tests/` (regression tests and reference values), `requirements-dev.txt`,
  pytest settings in `pyproject.toml`, `.gitignore`,
  `.github/workflows/tests.yml` (automatic tests on GitHub), `uv.lock` (the
  exact version of every package), `.python-version` (3.14) and
  `.github/workflows/uv-drift.yml` (the tests in the `uv.lock` environment on
  GitHub, for information only).

**Install** (Python 3.14; from this folder)

With [uv](https://docs.astral.sh/uv/), which installs the exact versions in
`uv.lock` into `.venv`:

    uv sync --locked

`--locked` stops with an error instead of changing `uv.lock`. uv installs
NEURAL in editable mode (Python uses the code in this folder), pytest and
pytest-xdist (the `dev` group in `pyproject.toml`).

With pip instead (versions not fixed: `pyproject.toml` gives only minimum
versions; ideally in a virtual environment):

    python -m pip install -e .
    python -m pip install -r requirements-dev.txt

`-e` ("editable") means Python uses the code in this folder. pyedflib 0.1.42
has no ready-made package for Python 3.14, so uv or pip compiles it: on
Windows this needs the Microsoft C++ Build Tools, on Linux a C compiler.

**Run the tests**

    uv run pytest

(with pip: `python -m pytest`). The tests run in parallel, one worker per CPU
core (pytest-xdist, set in `pyproject.toml`): about 2 minutes on 24
cores, about 15 minutes in one process (`uv run pytest -n 0`); `-n 4` uses
four workers. pytest first shows which NEURAL and library
versions it uses (and stops if it would test any copy of NEURAL other than
this folder's `src/`); at the end it prints the largest difference from the
reference values for each group.

**How the results were verified**

- Inputs: two synthetic EDF files (300 s, 256 Hz, 9 electrodes; no real
  recordings): "clean", and "artefacts", whose deliberate artefacts trigger
  each of NEURAL's artefact checks and both channel-removal checks.
  `tests/synthetic_edf.py` makes them from a fixed seed with whole-number
  arithmetic only, so they are byte-identical on every computer; the tests
  check their SHA-256 checksums. An EDF file cannot contain NaN or infinity,
  so the edge cases build their inputs from the same signals and call
  NEURAL's functions directly (`tests/edge_cases.py`).
- Reference values (`tests/data/`): made by `tests/make_reference.py` with the
  original NEURAL. The script first checks that every NEURAL module is
  identical to commit 78c9425 after normalising line endings (SHA-256) and
  refuses to run otherwise. The
  main and edge-case values come from the original with pandas 2.3.3; the
  window values from the original in its 2020 environment, the only place
  the old window functions still exist. The script's header lists the exact
  commands. `spectral_diff` is compared with values the same run makes with
  the original plus only the one-line fix of MATLAB commit a279ddd
  (2020-04-23), which this repository includes (see CHANGELOG);
  `amplitude_skew` and `amplitude_kurtosis` with values the same run makes
  with the original plus only the bias-corrected definitions of
  neural_eeg_features 0.6.1 (not in the window reference, which has no
  amplitude features); `spectral_power` and `spectral_relative_power` with
  values the same run makes with the original plus only the band-bin rule of
  neural_eeg_features 0.6.1 (not in the window reference, which has no
  `spectral_power`); all 19 features with values the same run makes with
  the original plus all of these and complete epochs only (not in the window
  reference, which computes its features on one 64 s array, without
  epochs). The tests apply these four sets of values in that order, a later
  one replacing an earlier one; each file's "about" text states it. All
  these values were made with the original's settings (its defaults); the
  tests compute this repository's values with the same settings, written out
  in `tests/neural_outputs.py` (`original_settings()`) and passed explicitly
  (`generate_all_features(..., params=...)` and the feature functions'
  `params`), so the reference values stay valid when the defaults change.
- Comparison: the tests check every stored value, allowing a relative
  difference of 1e-9 (absolute 1e-12) so that they can also run with other
  library versions; NaN must be NaN in both, and counts, positions and text
  must be equal. With the versions in the "Main" row below, the actual
  differences are 0, except for the comparison with the 2020 environment.
  The main tests store every feature value; the EEG is checked through
  summaries and sampled values (every 500th sample). The edge cases store sampled checks of
  the EEG (see above) and, for the features, only the summary values (one
  per frequency band).
- Reproducibility: the EDF inputs are byte-identical on any computer. The
  reference values are reproducible in the environment recorded in each file
  (`made_with`): running `tests/make_reference.py` there again gives
  byte-identical files. `made_with` records the operating system as Python
  reports it (Python 3.7, for example, calls Windows 11 "Windows 10").
- The reference package: `tests/data/reference_neural_eeg_features_0.6.1.json`
  holds the outputs of neural_eeg_features 0.6.1 at its default settings for
  three synthetic inputs (`tests/neural_eeg_features_inputs.py`), made once by
  `tests/make_reference_neural_eeg_features.py` in that package's environment
  (its header lists the command; the file records its provenance).
  `tests/test_neural_eeg_features_defaults.py` compares this repository's
  defaults with them, per feature, input and level. At the defaults all 23
  features match it on the tested recordings: all 170 comparisons pass (the
  8 IBI summaries since step 6b), and a test checks that exactly these 170
  are run. The reference package is not needed to run the tests.
- The bundled burst detector (step 6a): `tests/test_burst_detector.py` checks
  it against values frozen from neural_eeg_features 0.6.1 (annotations
  exactly, summaries to 1e-15; the raw scores within 1e-7 relative, as other
  platforms round their last digits differently) and, when that
  package is next to this repository (or in `NEURAL_EEG_FEATURES_REFERENCE`),
  bit for bit against it on synthetic 64 Hz recordings. Numba is optional:
  without it the detector's Higuchi loop runs as plain Python, with the same
  results. Since step 6b also through `generate_all_features`: each channel
  classified once per call, the median over the channels, the 64 Hz check
  before any work, and the original rule's path unchanged; and each channel's
  values in `feats_per_epochs`, bit for bit the reference package's
  per-channel values on three synthetic recordings of 3 and 4 channels.
- The installed package: CI builds the sdist and the wheel, installs the
  wheel into a new virtual environment and checks it from outside the
  checkout (`tests/check_installed_package.py`: the burst detector's
  resources read as package data, `detect_bursts` run, the licence files).

**Tested versions** (native, Windows 11, Python 3.14.7; historical: all 28 tests of the suite at that time passed)

| | numpy | scipy | pandas | mne | matplotlib | pyedflib | Largest difference |
|---|---|---|---|---|---|---|---|
| Main | 2.5.3 | 1.18.1 | 2.3.3, 3.0.2, 3.0.6 and 3.1.0 | 1.13.2 | 3.11.2 | 0.1.42 | 0 |
| Minimum versions | 2.4.6 | 1.18.0 | 2.3.3 and 3.0.2 | 1.13.2 | 3.10.8 | 0.1.42 | 3e-15 relative |
| Newest (22 October 2026) | 2.5.4 | 1.18.1 | 3.1.0 | 1.13.2 | 3.11.2 | 0.1.42 | 0 |

The "Largest difference" column leaves out the window-type comparison with the
2020 environment, which every run also makes: at most 1.6e-15 relative.
The lower bounds in `pyproject.toml` are the "Minimum versions" row, plus Python
3.14; `uv.lock` has the versions of the "Newest" row. The "Requirements" table
above lists the versions the original code was written with.

**Comparison with the original 2020 environment** (a one-off check, not part
of the tests). The original NEURAL was also run on the same synthetic files
with the versions in the Requirements table: Python 3.7.9, numpy 1.17.1,
scipy 1.3.1, pandas 0.25.1, mne 0.18.2, matplotlib 3.1.1, and pyEDFlib 0.1.15
(0.1.14 has no Python 3.7 build for Windows). The artefact report, the
removed channels and the NaN placement were identical. Spectral, BSI and
coherence features agreed to about 1e-14; amplitude, rEEG, connectivity_corr
and FD features to within 3e-7 relative. These small differences likely come
from last-digit changes in SciPy's filter routines, amplified by NEURAL's
0.5 Hz Butterworth high-pass filter.

**Web browser check** (a separate experiment, not included in this
repository). NEURAL with the same pandas-3 fix also ran in a web browser
(Pyodide 314.0.7: Python 3.14.2, numpy 2.4.6, scipy 1.18.0, pandas 3.0.2,
mne 1.13.2, matplotlib 3.10.8; pyedflib cannot be installed there, and NEURAL
only needs it for EDF export). All 26 non-IBI features ran; largest absolute
difference vs native 3.7e-8 (relative about 2e-8; up to 2e-6 for values near
zero), likely due to floating-point rounding in recursive filters. Spectral
features agree to about 1e-15.

**Automatic tests on GitHub.** `.github/workflows/tests.yml` runs the tests on
every push and pull request, on Windows and Ubuntu, with Python 3.14 and with
pandas 2.3.3 and the latest pandas 3.x; the other libraries are fixed to the
versions the reference values were made with. Each job first runs the original
code (commit 78c9425, pandas 2.3.3) in an isolated environment to regenerate the
main, edge-case and input-type references on that runner. The tests compare
this maintained version with those values at the unchanged tolerance (relative 1e-9, absolute
1e-12). The window references (`reference_windows.json`) stay committed: they
need the 2020 environment and are still tested. The tests run in parallel. A
last step builds the sdist and the wheel, installs the wheel into a new virtual
environment with the tested versions and checks it with `python -I` from
outside the checkout (`tests/check_installed_package.py`); it runs even if the
tests fail.

The dd7235e drift-guard step reported maximum runner-versus-PC differences of
1.6e-7 relative on the Windows runner and 3.2e-7 on the Ubuntu runner. The first
GitHub run failed on all four jobs and reported about 1e-8 relative for
amplitude_skew and rEEG, while preprocessed EEG differed by about 1e-14. That
earlier feature figure was a lower bound: each failed comparison stopped later
comparisons, so some per-epoch arrays were never checked. For example, the clean
amplitude group recorded 708 values on GitHub, versus 1,992 in the complete local run.
Differences in the runner environment likely affect last digits amplified by
NEURAL's 0.5 Hz high-pass filter; the exact cause of that run's differences has
not been determined.

A separate simulation added 1-4 ULP (units in the last place) of noise to the
preprocessed EEG and reran the real feature pipeline. Relative changes in
median-channel values were about 2e-9 to 9e-9, while per-epoch amplitude_skew
and rEEG_asymmetry reached about 4e-7. These are sensitivity estimates, not
measurements from a hosted runner.

A separate check, `tests/check_reference_drift.py`, also gates the job. Once the
workflow has recorded `REFERENCE_TEMP`, it runs even if pytest fails. It prints
the largest committed-versus-runner drift and fails above
`1e-12 + 1e-5 * abs(committed)`. The relative limit is about 25 times the
simulated 4e-7 estimate; the absolute floor stays at 1e-12
because a larger allowance near zero has not been established. Structures,
checksums, NaN positions, text, booleans and integers must match exactly. Only
the recorded OS and Python version may differ without failing, and those
changes are printed. This catches larger changes that affect the original and
this maintained version equally, including shared-helper bugs. Shared changes smaller than roughly
1e-5 relative can escape the guard, and the absolute floor matters near zero.
The guard may flag new environments for investigation; it does not establish
the cause of drift or guarantee every environment passes.

**Known limitations inherited from the original** (unchanged; the same with
pandas 2.3.3 and pandas 3)

- `utils.gen_test_EEGdata(..., discont_activity=1)` fails with an `IndexError`
  for recordings shorter than 100 s (they get no bursts); 100 s or longer
  works.
- Row index: like pandas < 3, NEURAL looks samples up by label when the row
  index holds integers. An integer index that does not start at 0 therefore
  makes `generate_all_features` fail with a `KeyError`, and one in another
  order uses the samples in label order. `remove_artefacts` with any index
  other than 0, 1, 2, ... fails with a `KeyError` once it finds artefacts.
- Some functions change the array they are given, so it must be writable;
  from pandas 3 on, pass for example `.to_numpy(copy=True)` rather than
  `.values`: `preprocessing_EEG.art_per_channel` (marks artefacts as NaN),
  `utils.filter_zerophase` (sets NaN to 0), `utils.filter_butterworth_withnans`
  (fills NaN, except in its `'cubic_interp'` and `'nans'` modes),
  `utils.replace_start_ends_NaNs_with_zeros` and `utils.naninterp`.
  `remove_artefacts` relies on this and passes copies itself.
- Infinite values (+/-inf): with the default filter (`FILTER_RULE = 'reference'`), a channel
  with an infinite sample makes `generate_all_features` raise `ValueError` naming it, before
  any feature is computed, when a feature that filters is requested (amplitude, FD, rEEG,
  `connectivity_corr`; the reference package rejects infinity in any input). With the original
  filter, an infinite sample makes the feature fail with an `IndexError`, as before. In
  preprocessing, infinite values that reach one of NEURAL's Butterworth filters
  make `remove_artefacts` stop with an `IndexError` (in
  `utils.replace_start_ends_NaNs_with_zeros`). An infinity right next to a
  run of zeros of 1 s or more can be turned into NaN by the flat-zero check
  first, and processing then completes, but only if no earlier step filters
  the raw data: the referential check always filters the referential data,
  and the electrode-coupling check filters the bipolar data when there are
  more than 4 bipolar channels.
- `utils.len_cont_zeros` warns "Must be a binary signal" when the signal *is*
  binary (its check is the wrong way round). This is harmless; the tests hide
  this one message.
- `save_pd_as_edf`'s default physical minimum (-5482.288) has 9 characters but
  an EDF header field holds 8, so pyedflib warns and stores -5482.28.
- Further inherited behaviour is described in
  [docs/REVIEW_NOTES.md](docs/REVIEW_NOTES.md#original-behaviour-kept-on-purpose):
  preprocessing fails at sample rates of 80 Hz or below (unless every channel
  has already been removed as artefact); if all
  channels are removed, feature extraction fails with an `IndexError`; and MNE
  upsamples files with mixed sample rates to the highest loaded rate.
  (The original also downsampled some rates, such as 96, 160 and 480 Hz, to
  the wrong rate while labelling them 64 Hz, never read
  `params['FD']['method']`, and failed without referential data when the
  electrode-coupling check ran; these are fixed to match MATLAB.)
