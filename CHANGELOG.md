# Change Log
All notable changes to this project will be documented in this file. Project first added to GitHub on
2020-02-20.

## Unreleased
Maintained fork (see README, "Maintenance"). With the same library versions, the results are
identical to release 0.1.3 (commit 78c9425), except at the rates changed by the downsampling fix
(odd multiples of 32 Hz above 64 Hz), for recordings that are not a whole number of seconds at
non-integer rate ratios (e.g. 200 or 250 Hz), when artefact removal is turned off
(`REMOVE_ART = 0` or `remove_art=False`) or only its first check (`ART_REF_CHECK = 0`), for `spectral_diff` (see "Output changes"), for FD
with three or more frequency bands or `method = 'katz'` (and `main_fd`, called directly, now
accepts the empty `[]` and single-row `[[low, high]]` band layouts, which raised `IndexError`
before), for band-pass and high-pass filters
built by `utils.filter_zerophase` (not used by the default pipeline), and for two connectivity
edge cases (see the `connectivity_features` entry); the tests in `tests/` check this. To match
neural_eeg_features 0.6.1, seven features were removed, `amplitude_skew` and
`amplitude_kurtosis` are now bias-corrected, frequency bands select their FFT bins
independently, and only complete epochs are used, which changes the epoch-based features of
recordings that do not end on an epoch boundary; and default settings are changed to the
reference package's, for rEEG, the epochs (16 s with 75 % overlap), the spectral and the
connectivity windows (4 s Blackman-Harris, 75 % overlap, 4096-point FFT; Welch PSD), the hops
between windows, the feature filters (the whole recording, a Tukey taper and an order-21
Butterworth band-pass, for the amplitude, FD and rEEG features and `connectivity_corr`) and the
handling of missing samples (an epoch with 20 % or more of its samples missing is left out of the
spectral, FD and amplitude features, the spectral features and FD are NaN for an epoch with any
missing sample, and a pair with a missing sample is left out of connectivity), which changes the
default values of all these features; with it, values that are undefined on a flat channel or with
zero power are NaN, and the connectivity features pair channels by the reference package's label
rules (see "Changes to match neural_eeg_features 0.6.1"). Settings that fail in a feature's
calculation are rejected before any epoch with a `ValueError` naming them, and an error in a
feature's calculation names the feature and the error. The IBI features are computed with the
reference package's burst detector and IBI summaries, bundled with its author's permission; they
need EEG sampled at exactly 64 Hz, and at any other rate a request with an IBI feature, a default
call included, raises `ValueError`; each channel's IBI values are returned in `feats_per_epochs`.
With the original settings passed as `params`, the results are those described above: the
original settings restore the original's settings, not its exact outputs, as the corrections
above (removed features, bias-corrected moments, independent band bins, complete epochs only)
still apply.

### Changes to match neural_eeg_features 0.6.1
The reference package neural_eeg_features 0.6.1 revises the NEURAL feature set. Its changes are
ported one at a time; each is listed, with before, after, reason and verification, in
`docs/CHANGES_vs_neural_eeg_features_0.6.1.md`.
- **Seven features removed** (as in the reference package): `amplitude_total_power`,
  `amplitude_SD`, `rEEG_mean`, `rEEG_width`, `rEEG_SD`, `connectivity_coh_max` and
  `connectivity_coh_freqmax`. `FEATURE_SET_ALL` now has the reference package's 23 names, in
  the same order (19 non-IBI features; with the default bands, 74 feature columns instead of
  102). Requesting a removed name, in `generate_all_features` or in `main_amplitude`,
  `main_rEEG` or `main_connectivity`, raises `ValueError` naming it
  (`NEURAL_parameters.REMOVED_FEATURES`, `NEURAL_parameters.check_feature_names`). The public
  functions `amplitude_features.amplitude_total_power`, `amplitude_features.amplitude_SD`,
  `rEEG.rEEG_mean`, `rEEG.rEEG_width` and `rEEG.rEEG_SD` are deleted (nothing else used them);
  the coherence max and max-frequency branches of `connectivity_features.connectivity_coh` are
  removed. Kept internally: `rEEG_CV` still computes the rEEG sample SD / mean, `rEEG_asymmetry`
  the margins and median, and `connectivity_coh_mean` the shared coherence calculation.
  - `generate_all_features`: `feats_median_ch` is still preallocated with the first 98 columns
    (`[:98]` unchanged; not a cap: a non-IBI column past the 98th is added when its values are
    assigned, and only IBI columns past the 98th are left out). The same explicit feature list
    gives the same `feats_median_ch` columns as
    before. A default call (`feat_set=None`) changes from 98 to 74 columns: the 28 columns of
    the removed features (7 features x 4 bands) are gone, and as the full set now has only 74
    columns, the 4 IBI columns (always NaN in `feats_median_ch`) now fall inside `[:98]`; before,
    the full set had 102 columns and `[:98]` kept only the non-IBI ones.
  - Remaining features: values unchanged (exact comparison with the previous code on all test
    cases). The regression tests skip the removed features; the original's values in
    `tests/data/` are unchanged and still hold them. New: `tests/test_removed_features.py`.
  - Examples (README, `demos.py`, docstrings) use `rEEG_CV` instead of `rEEG_SD`.
- **`amplitude_skew` and `amplitude_kurtosis` bias-corrected** (as in the reference package):
  absolute bias-corrected skewness, `abs(scipy.stats.skew(x, bias=False))`, and bias-corrected
  Pearson kurtosis, `scipy.stats.kurtosis(x, fisher=False, bias=False)` (before: biased moments,
  `bias=True`). Also as in the reference package: only finite values are used (NaN and
  +/-inf ignored; before, kurtosis gave NaN for NaN and both gave NaN for +/-inf when called
  directly), and the result is NaN for fewer than 3 (skewness) or 4 (kurtosis) values or for
  constant values (range not above eps * max(1, max |value|)); before, 2 values gave skewness 0
  and kurtosis 1, and 3 values gave a kurtosis. Both now return a Python `float`.
  **Default `amplitude_skew` and `amplitude_kurtosis` values change; all other outputs are
  unchanged** (exact comparison with the previous code on all test cases). In the test data
  every value rose slightly (per channel and epoch: skewness +0.04-0.06 %, kurtosis
  +0.04-0.16 %; summary per band: skewness +0.037-0.048 %, kurtosis +0.052-0.081 %). The
  skewness magnitude always increases with the correction (unless it is 0): it is multiplied by
  sqrt(n(n-1))/(n-2), +0.037 % for a full 64 s epoch at 64 Hz (n = 4096), more where NaN
  samples were removed. The kurtosis usually increases for EEG-like (peaked) data but can
  decrease for very flat signals (4096 alternating -1/+1 values: 1.0 becomes 0.99902;
  `tests/test_amplitude_moments.py`).
  The values agree exactly with the reference package's `amplitude_features()` on the same
  arrays (488 arrays, 456 of them real band-filtered epochs; NaN in the same places).
  - Reference files: `tests/make_reference.py` also runs the original NEURAL with only these two
    functions replaced (in memory) by the reference package's definitions, and stores their
    values in section `with_neural_eeg_features_0.6.1_moments` of the clean, artefacts, edge
    cases and input types references (`reference_windows.json` has no amplitude features).
    `neural_outputs.with_fixes` (which replaces `with_matlab_fix`) applies the fix sections in
    order: first the MATLAB `spectral_diff` fix (`with_matlab_fix_a279ddd`), then the 0.6.1
    moments section. So the tests compare `spectral_diff` with the first, `amplitude_skew` and
    `amplitude_kurtosis` with the second, and every other feature with the original NEURAL's
    output. The original's values in the reference files are unchanged. New:
    `tests/test_amplitude_moments.py`.
- **Band bins: each frequency band an independent closed interval** (as in the reference
  package). New `spectral_features.band_bins(low, high, n_fft, Fs)`: the FFT bins
  `ceil(low * n_fft / Fs)` to `floor(high * n_fft / Fs)`, inclusive, with two floating-point steps
  allowed at each edge for roundoff, at most the Nyquist bin. It is used by `spectral_power` (and
  so `spectral_relative_power`), `spectral_flatness`, `spectral_entropy`, `spectral_diff`,
  `connectivity_BSI`, `connectivity_coh` and the total band of `gen_spectrum` (relative power
  and `spectral_edge_frequency`). Before, as in MATLAB NEURAL, each later band started at the
  previous band's last bin: when a band edge was not on a bin, the band also took the bin
  below its lower edge, and gaps between disjoint bands were filled; bands above Nyquist
  repeated the Nyquist bin. For non-empty, unclipped band selections whose edges are not within
  about two floating-point steps of a bin, the two rules select the same bins exactly when, for
  every band after the first, its first bin `ceil(low * N / Fs)` is the previous band's last
  bin `floor(high * N / Fs)` (the two edges fall within the same bin step; usually one shared
  edge exactly on a bin); the first band's lower edge and the last band's upper edge do not
  matter. A band left empty under both rules can agree although the equation fails.
  Disjoint bands never satisfy this (the old rule filled the gap), and a non-integer sampling
  rate can break it for the default bands (at 63.93 Hz a 2 s window has 127 samples: theta
  started at bin 7, now at bin 8). Edges within about two floating-point steps of a bin can
  agree or differ under the two rules (`band_bins` allows two steps, the old rule none).
  - At 64 Hz with the default bands and windows (the settings of the test data), the
    condition holds for every spectrum whose length is set by a window (all these features except
    `spectral_power` and `spectral_relative_power`). The periodogram of `spectral_power` is
    shortened when NaN samples are removed from an epoch, and its edges can then fall between
    bins. **In the test data only `spectral_power` and `spectral_relative_power` change, and
    only in epochs that contain NaN**: the clean recording is unchanged (byte-identical
    outputs; its only NaN, the padding of the final epoch, leaves 44 s and the edges on bins);
    in the artefacts recording (NaN in every epoch) 108 of 168 values per feature change, by up
    to 3.5 % (median 0.15 %), and the summary per band by up to 0.42 % (`spectral_power`, theta)
    and 2.4 % (`spectral_relative_power`, theta); delta, the first band, is unchanged. In the
    test data these values decreased.
  - Unusable bands, as in the reference package: a band whose upper edge is not above its lower
    edge, or not below the Nyquist frequency (Fs / 2), raises `ValueError` naming the band (e.g.
    `spectral freq_bands[1] [40, 50] Hz: the upper edge must be below the Nyquist frequency
    (32 Hz)`), before any computation (`spectral_features.check_band`). Each feature checks only
    the bands it uses: `freq_bands` for the five band-indexed spectral features and the
    connectivity features, the spectral `total_freq_bands` for `spectral_relative_power` and
    `spectral_edge_frequency` (which needs no `freq_bands`, as before; the reference package
    checks every configured band for every feature). Edges must also be finite numbers. The
    total band is computed (`gen_spectrum`, new keyword `total_band`) and checked only for
    those two features, so its setting cannot affect the others. Before, such bands gave
    values (old rule)
    or, with `band_bins`, 0, NaN with warnings, or a crash in `spectral_diff` reported as
    "Feature function not found". A valid band that contains no bin (e.g. [4.101, 4.102] Hz with
    2 bins per Hz) gives NaN for every feature that uses it, without warnings
    (`spectral_edge_frequency` uses only the total band); a total band with no bin gives NaN for
    `spectral_relative_power` and `spectral_edge_frequency`. Coherence is also NaN without
    warnings when no band has a bin (no threshold is computed) and for an all-zero input (which
    warned before too). Bands entirely below Nyquist, as the defaults at 64 Hz, are not
    affected.
  - `connectivity_coh` uses the exact FFT length from `gen_cross_spectrum` (new internal
    `connectivity_features._coherence`; `gen_coherence` still returns five values), not
    `round(f_scale * Fs)`, which was off by one with a float16 sampling rate.
  - Checked against the reference package: `band_bins` gives the same bins as its
    `band_slice` for 61,864 band/length/rate combinations (including off-grid edges and edges
    within a few floating-point steps of a bin); `spectral_power` and `spectral_relative_power`
    agree with its `spectral_features()` on 38 NaN-free arrays (off-grid and on-grid lengths;
    default, preterm, off-grid and disjoint bands; 1,140 values) to 3.2e-15 relative.
  - Reference files: section `with_neural_eeg_features_0.6.1_band_bins` (spectral_power and
    spectral_relative_power, from the original NEURAL with only its band-bin selection replaced
    in memory) in the clean, artefacts, edge cases and input types references; applied after the
    other two sections. For every stored setting (read from the reference files), the other
    bin-based features give the same values under both rules, so they are compared with the
    original (checked by `tests/test_band_bins.py`). Their "about" texts now also state the order of the fix
    sections. `reference_windows.json` is unchanged. New: `tests/test_band_bins.py`.
- **Complete epochs only** (as in the reference package): `generate_all_features` uses
  `(N - L_epoch) // L_hop + 1` epochs (`generate_all_features.epoch_count`, also used by
  `get_max_num_epochs`, so the preallocated rows of `feats_median_ch` always equal the epochs).
  Before, it also made a final epoch padded with NaN whenever the recording did not end on an
  epoch boundary (`ceil((N - (L_epoch - L_hop)) / L_hop)` epochs; at 50 % overlap the padding
  alone stayed below the 50 % NaN threshold, so that epoch was kept unless NaN already in the
  signal brought its NaN share to 50 % or more: the rule skipped an epoch whose NaN share
  reached or exceeded 50 %). The hop, the 50 % NaN rule,
  the windows within an epoch and the unused copy `preprocessing_EEG.overlap_epochs` are
  unchanged.
  - A recording shorter than one epoch (64 s with the settings of that commit) raises `ValueError`
    naming both lengths when an epoch-based feature (spectral, amplitude, FD, rEEG,
    connectivity) is requested, before any feature is computed, e.g. `Recording is shorter
    than one analysis epoch: 4032 samples (63 s at 64 Hz); an epoch is 4096 samples
    (EPOCH_LENGTH = 64 s)`. IBI-only requests and an empty feature list still return
    (`feats_median_ch` with 0 rows). Before: values from one padded epoch if more than half of
    it was data, otherwise NaN. (The minimum is 16 s since 3d, see below.)
  - In the test data the complete epochs are bit-identical and only the padded final epoch is
    dropped (300 s recordings: 9 to 8 epochs; 120 s edge-case inputs: 3 to 2). The summaries of
    18 of the 19 non-IBI features change (`spectral_edge_frequency` did not change there): up
    to 15.7 % (clean recording, `amplitude_skew`) and 42.9 % (artefacts, `rEEG_asymmetry`);
    the median over features of each feature's largest change is 4.2 % and 4.4 %. These sizes
    are large because the 300 s recordings have only 9 epochs. With the same synthetic
    generator, at 30 min (56 to 55 epochs) the largest change is 3.9 % (clean) and 3.7 %
    (artefacts), median 0.42 % and 0.37 %; at 60 min (112 to 111 epochs) 1.4 % and 2.1 %,
    median 0.23 % and 0.24 %.
  - Checked against the reference package on identical preprocessed arrays (the clean 300 s
    test recording) with NEURAL_py-like settings (64 s / 50 % epochs, 2 s Hamming windows with
    50 % overlap, `n_fft` 128, default bands): `spectral_diff` now agrees to 4.7e-16 relative
    per band, 1.1e-15 per channel and 2.2e-15 per channel and epoch (256 values); before, the
    summary differed by -8.4 % to +10.1 % per band.
  - Reference files: section `with_neural_eeg_features_0.6.1_complete_epochs` (all 19 non-IBI
    features, from the original NEURAL with all the fixes above and its epoch count replaced
    in memory) in the clean, artefacts, edge cases and input types references, applied last.
    `neural_outputs.with_fixes` now takes all sections out before applying them and limits
    this one to the `generate_all_features` outputs; `reference_windows.json` (no epochs) is
    unchanged. New: `tests/test_complete_epochs.py`.
- **Settings passed to `generate_all_features`** (prepares the adoption of the reference
  package's default settings; no output changes): new keyword argument
  `generate_all_features(..., params=None)`, last, so positional calls are unaffected. `None`
  uses `NEURAL_parameters()` as before. Otherwise `params` is checked first
  (`NEURAL_parameters.check_parameters`): the keys of `NEURAL_parameters()` at every level,
  none missing and none unknown, and values of the same kind (number, text, list, dictionary;
  FD `method` may be `None`; `REMOVE_ART` and rEEG `APPLY_LOG_LINEAR_SCALE` may be
  `True`/`False`); otherwise `ValueError` names each problem, before anything is computed. It
  is copied and never changed; every feature function call gets its own copy of its group's
  settings, as when each made its own with `NEURAL_parameters()`. `size_feature` also takes
  `params`. `generate_all_features` does not read the preprocessing settings (`LP_fc`,
  `REMOVE_ART` and `ART_*` are read by `preprocessing_EEG`; nothing reads `Fs_new`, `BI_MONT`,
  `EEG_DATA_DIR` or `EEG_DATA_DIR_CSV`: the rate after preprocessing is
  `main_preprocessing`'s `Fs_new` argument) or the top-level `FREQ_BANDS` and
  `FILTER_REPLACE_ARTEFACTS` (the groups have their own; editing the `FREQ_BANDS` list in
  place does change the spectral, amplitude and connectivity groups, which share it; rEEG
  too until 3c).
  - Column names (`get_feature_names`, `add_feat_data_to_array`, now through
    `feature_band_edges`, `band_edge_label` and `feature_column_names`), three faults that
    also occur with an edited `NEURAL_parameters()` on the previous code: a single band
    `[[low, high]]` (list or array) failed with `IndexError` and now works; distinct bands
    could share a name, as every edge but a lower 0.5 was cut to an integer (`[0.5, 4.1]` and
    `[0.5, 4.9]` were both `05_4`, both columns holding the second band's summary), now any
    edge that is not a whole number or 0.5 is written in full with `p` for the point (`05_4p1`,
    `05_4p9`; non-default bands with such edges are renamed), and the same band twice raises
    `ValueError`; a given `feat_set` now decides the columns (a feature missing from
    `FEATURE_SET_ALL` was computed and then failed); `FEATURE_SET_ALL` still orders them.
    All default column names are unchanged.
  - Feature names: a requested name that is not one of the 23 supported features
    (`NEURAL_parameters.SUPPORTED_FEATURES`, `check_requested_features`) raises `ValueError`
    naming it, after the input is loaded and its channels screened and before any feature is computed (before: also `ValueError`, but later and with
    varying messages); the 7 removed names keep their own message. A supported feature
    missing from a custom `FEATURE_SET_ALL` is accepted.
  - The tests now pass the original NEURAL's settings explicitly: `tests/neural_outputs.py`
    writes them out (`original_settings()`, as the original's `NEURAL_parameters()` makes them,
    with its `FEATURE_SET_ALL` less the 7 removed features), and the regression tests, the
    edge cases and the unit tests whose values were recorded with them pass them through
    `params`, so they keep testing the original settings when the defaults change. Checked
    against the original's `NEURAL_parameters()`: equal in its own environment and in the 2020
    environment. `make_reference.py` is unchanged and still makes byte-identical reference
    files. The sensitivity experiment also runs with the original settings (passed when the
    NEURAL in use takes `params`).
  - Exact comparison with the previous code (commit c205097) on all test cases, with
    `params=None` and with the original settings passed: every output of every
    `generate_all_features` call, the printed text and the warnings are identical (only the
    line numbers of the warnings raised in `generate_all_features.py` moved). New:
    `tests/test_params.py`.
- **Fixtures from the reference package** (no output changes):
  `tests/data/reference_neural_eeg_features_0.6.1.json`, the outputs of neural_eeg_features
  0.6.1 at its default settings for three synthetic inputs (64 Hz 300 s; 256 Hz 128 s; 64 Hz
  192 s with NaN runs; `tests/neural_eeg_features_inputs.py`), with their provenance (package
  version and module hashes, library versions, settings, input recipe, seed and checksums,
  generator hash). Made once by `tests/make_reference_neural_eeg_features.py` in the reference
  package's environment; the tests need only the file. `tests/test_neural_eeg_features_defaults.py`
  compares this NEURAL at its defaults with them, per feature, input and level (summary, per
  channel, per epoch); each comparison that could not pass yet was a strict expected failure
  naming the change that would make it pass (3c-3f, steps 4-6; none since 6b, and the mechanism
  was removed in the wrap-up, below). Existing reference files unchanged.
- **rEEG at the reference package's defaults** (3c): **default rEEG values change.**
  - One band, 1-20 Hz (`params['rEEG']['freq_bands'] = [1, 20]`; before: the four common
    bands), so a default call has 59 columns instead of 74 (`rEEG_<feature>__1_20`).
  - rEEG's own summary windows, 128 s with 50 % overlap (new `params['rEEG']['EPOCH_LENGTH']`
    and `['EPOCH_OVERLAP']`; before: the ordinary epochs), made as in the reference package
    (`generate_all_features.reeg_windows`): each window holds whole 2 s range windows and
    starts at a multiple of the step (64 s at whole-number rates; at 63.93 Hz a window is
    8128 samples). Checked against the reference package on 28 recording lengths at 64, 256
    and 63.93 Hz (starts, lengths, counts and minimum length all equal), and at 0 % overlap.
  - In `feats_median_ch` and `feats_per_epochs` (one row per ordinary epoch), each window's
    value is in the row of the ordinary epoch starting with it, else of the last complete one
    starting before it (non-integer rates); the other rows of the rEEG columns are NaN (300 s
    at 64 Hz: rows 0, 2 and 4 of 8; since 3d 0, 16 and 32 of 72). Windows sharing a row (ordinary epochs too coarse for the
    rEEG windows) raise `ValueError` naming the windows, the row and both pairs of settings.
    rEEG's `EPOCH_LENGTH` must be above 0 s and its `EPOCH_OVERLAP` from 0 to 99 % (as in the
    reference package), or both `None`; otherwise `ValueError` names the key.
  - A recording shorter than one rEEG window (128 s, `int(128 * Fs)` samples) raises
    `ValueError` when an rEEG feature (or the default set) is requested, before any feature
    is computed, as in the reference package; other requests are unaffected.
  - `APPLY_LOG_LINEAR_SCALE` (default 0, as the reference package's `log_linear=False`) now
    scales ranges above 50 to `50 * log(range) / log(50)`, as the reference package (equal
    bit for bit on the tested arrays). Before, its condition was inverted (also in the
    original NEURAL) and it never changed a value.
  - The original rEEG: `params['rEEG'].update(freq_bands=[[0.5, 4], [4, 7], [7, 13], [13, 30]],
    EPOCH_LENGTH=None, EPOCH_OVERLAP=None)` (both None: the ordinary epochs); the tests pass
    it, and all stored outputs at the original settings are identical to before. The rEEG
    comparisons with the reference fixtures still needed step 4 (filters; they pass since 4c):
    with the reference's whole-recording filter emulated in memory they all passed.
    Other inputs could also need step 5: a window at least half missing gave NaN here, a value
    in the reference package (since step 5, a value here too).
    New: `tests/test_reeg_windows.py`.
- **Ordinary epochs of 16 s with 75 % overlap, as the reference package** (3d): **every default
  value computed on the ordinary epochs changes** (spectral, amplitude, FD, connectivity; rEEG
  and IBI values do not).
  - `params['EPOCH_LENGTH'] = 16`, `['EPOCH_OVERLAP'] = 75` (before: 64 and 50). One row every
    4 s: 300 s has 72 rows (was 8), 60 min 897 (was 111). rEEG values are in rows 0, 16 and 32 of
    the 72. Minimum recording 16 s without rEEG features, 128 s with them (and for a default
    call). The original epochs: `params['EPOCH_LENGTH'], params['EPOCH_OVERLAP'] = 64, 50`; all
    stored outputs at the original settings are identical to before.
  - Unusable settings raise `ValueError` naming the setting, before any window arithmetic, with
    the reference package's limits: `EPOCH_LENGTH` finite, above 0 s and at least two samples;
    `EPOCH_OVERLAP` from 0 to 99 % (both for every request; new
    `generate_all_features.check_epoch_settings`); `params['rEEG']['overlap']`, of the 2 s range
    windows, from 0 to 99 % (when an rEEG feature is requested). **Behaviour change for such
    values only**: a negative overlap (e.g. -50 %, epochs with gaps between them), one above 99 %
    and below 100 %, and one-sample epochs were accepted; others failed with `ZeroDivisionError`,
    `OverflowError` or an unrelated message.
  - `spectral_power` and `spectral_relative_power` now match the reference fixtures on both
    inputs without NaN, at all three levels (12 comparisons that were expected failures).
  - Across two timing runs on 8 channels at 64 Hz, the 19 non-IBI features took 3.8–4.2 times
    as long as at the original settings for 300 s of data, and 3.4–4.6 times as long for 60 min
    (with two later measurements).
  - Before the missing-data rules of step 5 (resolved there; still so with
    `MISSING_DATA_RULE = 'original'`): coherence failed when missing samples left the two channels
    of a pair different numbers of windows (since 3f below; at 64 Hz one missing sample), and BSI
    and correlation when a gap filled an epoch in one channel (with three or more channels) or when
    staggered gaps left a pair with no shared samples. (Until 3f, coherence
    at the defaults was finite on the clean test recording. It used two windows and a threshold
    of 0.95, which set most frequency bins to zero.) `tests/test_params.py` records these;
    details in `docs/CHANGES_vs_neural_eeg_features_0.6.1.md`,
    section 8.
  - New: `tests/test_epoch_settings.py`. `tests/test_complete_epochs.py` and
    `tests/test_epoch_count.py` check the epoch rules at the default and the original settings.
- **Spectral windows of the reference package: 4 s Blackman-Harris, 75 % overlap, 4096-point FFT**
  (3e): **default `spectral_flatness`, `spectral_entropy`, `spectral_diff` and
  `spectral_edge_frequency` values change**; every other output is bit-identical.
  - `params['spectral']`: `L_window = 4` (before: 2), `window_type = 'blackmanharris'` (`'hamm'`),
    `overlap = 75` (50), and the new `n_fft = 4096`: each window is padded with zeros to that
    length (None: the window's length, as before). `spectral_power` and `spectral_relative_power`
    use the periodogram of the whole epoch, without windows or padding, as before and as in the
    reference package. The original windows: `params['spectral'].update(L_window=2, overlap=50,
    window_type='hamm', n_fft=None)`; all stored outputs at the original settings are identical
    to before. A complete `params` dictionary now needs the key `n_fft`.
  - `n_fft` must be None or a whole number of at least 2, and at least the window length for the
    features that use windows; otherwise `ValueError` names it, before any feature is computed
    (new `spectral_features.check_fft_length`). At the defaults this concerns sampling rates of
    1024.25 Hz or more, as in the reference package; before, they gave values.
  - The 24 comparisons of these features with the reference fixtures on both inputs without NaN
    now pass, and the 12 of 3d still do. The summary of `spectral_edge_frequency` on the input
    with NaN passes too, by coincidence (the median hides the step 5 difference). Largest relative
    difference 3.8e-15; below 1e-13 with other FFT algorithms, CPU features, library
    versions and perturbed inputs (tolerance 1e-9).
  - At non-integer rates where the 4 s window has 4k + 2 or 4k + 3 samples (63.93 Hz: 255), the PSD
    hop was one sample longer than the reference package's, and these four features differed
    (63.93 Hz: up to 10 % in a summary), until the hop change below.
  - Timed in the same runs, the 19 non-IBI features take 4.4 times as long as at the original
    settings for 300 s (single runs 3.9–5.3; 3d: 3.8), and 4.0 times for 60 min (3d: 3.5).
  - NumPy numbers in the settings, and as the sampling frequency, are converted to Python numbers
    before any arithmetic (`NEURAL_parameters.plain_number`, `plain_settings`): computed in their
    own type they could overflow (`L_window = np.int8(4)` at 64 Hz gave a window of 0 samples) or
    round. Python numbers give the same results as before. New: `tests/test_numpy_numbers.py`.
  - New: `tests/test_spectral_windows.py`. Details in
    `docs/CHANGES_vs_neural_eeg_features_0.6.1.md`, section 9.
- **Hops and window counts of the reference package**: **default `connectivity_BSI` and
  `connectivity_coh_mean` values change at every rate** (the Bartlett windows no longer overlap by
  one sample), **and the four windowed spectral features at some non-integer rates** (63.93 Hz: hop
  63 instead of 64). Every other output is bit-identical.
  - New `params['HOP_RULE'] = 'reference'` for every kind of window: ordinary epochs
    `size - int(size * overlap // 100)`, spectral and connectivity windows
    `max(1, int(size - size * overlap / 100))`, rEEG's range windows
    `max(1, int(np.ceil(base * (1 - overlap / 100))))` (`utils.hop_length`). `'original'` keeps the
    original NEURAL's hops and all stored outputs bit for bit, also at non-integer rates. A complete
    `params` dictionary now needs the key; a feature function called directly uses `'reference'`
    unless its settings have a `HOP_RULE` (`NEURAL_parameters.group_settings`).
  - The analytic coherence threshold uses the actual number of windows (of the shorter channel,
    where NaN were removed); with fewer than two the pair is NaN, without the former
    divide-by-zero warning and zero coherence. At 63.93 Hz clean epochs now have coherence.
  - At the defaults the six spectral features agree with the reference package to 3.8e-15 relative at
    ten rates (63.93 Hz included), and, with the same Bartlett windows, BSI and coherence to 1.2e-15.
    At 100 Hz with 44 % overlap, 2,496 samples have two 16 s epochs (starts 0 and 896), as there.
  - With `'reference'`, spectral, connectivity and rEEG windows of less than two samples or with an
    overlap outside 0-99 % raise `ValueError` naming the setting (before: `Feature function not found`,
    `ZeroDivisionError`, or accepted if negative).
  - Runtime unchanged within noise. New: `tests/test_hops.py`. Details in
    `docs/CHANGES_vs_neural_eeg_features_0.6.1.md`, section 10.

- **Connectivity windows of the reference package: Welch PSD, 4 s Blackman-Harris, 75 % overlap,
  4096-point FFT** (3f): **default `connectivity_BSI` and `connectivity_coh_mean` values change**;
  every other output is bit-identical.
  - `params['connectivity']`: `method = 'PSD'` (before: `'bartlett-PSD'`), `L_window = 4` (8),
    `window_type = 'blackmanharris'` (`'hamm'`), `overlap = 75` (unchanged) and the new `n_fft = 4096`
    (None: the window's length, as before). `n_fft` has the limits of the spectral one (new
    `connectivity_features.check_connectivity_fft_length`); at the defaults they concern sampling
    rates of 1024.25 Hz or more, for BSI and coherence. A complete `params` dictionary now needs the
    key. The original windows: `params['connectivity'].update(method='bartlett-PSD', L_window=8,
    overlap=75, window_type='hamm', n_fft=None)`; all stored outputs at the original settings are
    identical to before.
  - The analytic coherence threshold now works with the Welch PSD: `connectivity_coh` no longer
    switches to Bartlett, whose warning (a list as its message) made the second epoch fail. A 16 s
    epoch has 13 windows, a threshold of 0.2209, at 64 and at 63.93 Hz (before: two 8 s windows, 0.95).
  - BSI and coherence now match the reference fixtures on both inputs without NaN (8 comparisons),
    and, on 22 arrays at 15 rates from 63.5 to 1024 Hz, agree with the reference package to 1.1e-15
    relative (1.8e-14 on random walks). 45 of the 170 comparisons pass, 8 of 23 features match.
  - `connectivity_features.coherence_window_count` converts NumPy numbers: called directly with
    `np.uint16(511)` it gave 128 instead of 0 (8 s windows at 64 Hz).
  - Before step 5, missing samples in one channel of a pair made coherence, and so a default call,
    fail (at 64 Hz one is enough; resolved in step 5); since the hop change such a pair was NaN.
  - Runtime: the 19 non-IBI features take 4.7 times as long as at the original settings for 300 s
    and 4.1 times for 60 min (4.4 and 3.8 before this change, in the same runs).
  - New: `tests/test_connectivity_windows.py`. Details in
    `docs/CHANGES_vs_neural_eeg_features_0.6.1.md`, section 11.
- **The reference package's feature filter, selectable** (4b; no output changes: the default
  stays the original filter until the next change).
  - New `params['FILTER_RULE']`: `'original'` (default) or `'reference'`; anything else raises
    `ValueError`. It applies to the amplitude, FD and rEEG features and `connectivity_corr`
    (`NEURAL_parameters.FILTER_GROUPS`, which `group_settings` gives it); a group's dictionary
    without it means `'original'`. A complete `params` dictionary now needs the key.
  - `'reference'`: the filter of neural_eeg_features 0.6.1 (`utils.bandpass_recording`, its
    `_numeric.bandpass`): each channel's whole recording, NaN set to 0, a Tukey taper (alpha
    0.05), an order-21 Butterworth band-pass in second-order sections forwards and backwards, NaN
    restored. `generate_all_features` filters each channel and band once per call
    (`RecordingFilters`) and cuts the epochs and rEEG windows from the result with the same code
    as the raw ones; which epochs are used is still decided on the raw samples.
    `FILTER_REPLACE_ARTEFACTS` has no effect. Before anything is computed: each band of these
    features needs a lower edge above 0 Hz and an upper one below the Nyquist frequency, the
    recording more than 129 samples (the filter's padding), and every channel finite samples;
    otherwise `ValueError` names the band or the channel.
  - `main_amplitude`, `main_fd`, `main_rEEG` and `main_connectivity` take the filtered samples of
    an epoch (`filtered`); called directly without them, they (and `connectivity_corr`) filter the
    given array as the whole recording, after the same checks, with the same messages. Without settings, `main_amplitude` and `main_fd` now use `group_settings`, as the
    others, so an edited `NEURAL_parameters()` reaches them with its filter rule.
  - With `'reference'` passed, the 11 features agree with the reference package: on the fixture
    inputs, the 79 comparisons that need only this filter pass, and one more by coincidence; on
    recorded values at 63.93, 127.99 and 100 Hz (`tests/feature_filter_reference_0.6.1.json`,
    made by `tests/make_feature_filter_reference.py`), with the reference's design and filtered
    samples, which CI checks on every platform.
  - New: `tests/test_feature_filter.py`.
- **The reference package's feature filter by default** (4c): **default values of the amplitude
  features, FD, `connectivity_corr` and the rEEG features change**; every other output is
  bit-identical.
  - `params['FILTER_RULE'] = 'reference'` (before: `'original'`), also for a group's dictionary
    without the key, as for `HOP_RULE`. The original filters: `params['FILTER_RULE'] =
    'original'`; all stored outputs at the original settings are identical to before.
  - An epoch's values now depend on the whole recording: the taper scales the first and last
    2.5 % (7.5 s of 300 s, 90 s of 60 min), and a gap changes the samples near it. Per epoch, the
    taper changes the first and last two rows of 300 s by more than 1 % in some channel (the
    envelope mean, median over channels, by -19.9 to -33.3 %), and about 21 rows at each end of
    60 min (the first by -99.9 %).
  - Summary change on the two 300 s test recordings, per band: amplitude envelope mean +0.4 to
    +45.9 %, its SD -1.5 to +49.2 %, skewness -78.6 to +7.7 %, kurtosis -2.5 to +0.5 %,
    correlation -8.3 to +7.7 %, FD +0.1 %, rEEG -1.3 to +5.5 % (asymmetry +46.7 and +61.0 %).
  - The reference fixture comparisons that needed step 4 pass: 125 of 170 (was 45); 37 waited
    for step 5 (they pass since 5b) and 8 for step 6. One more comparison passed by coincidence on
    the input with missing samples (`STEP_5_HIDDEN`: `amplitude_kurtosis`, summary; removed in
    5b). 19 of the 23 features match at the defaults on the tested recordings (all but IBI); the
    11 filtered ones also at 63.93, 127.99 and 100 Hz.
  - With a channel that has no sample left in an epoch, `connectivity_corr` at the defaults
    still failed until step 5 (since then only with the original missing-data rule), now in
    `signal.hilbert` (`N must be positive`; with the original settings in the filter, `IndexError`).
  - Runtime: the 19 non-IBI features take 2.8 times as long as at the original settings for
    300 s and 2.6 times for 60 min (4.7 and 4.4 times with the per-epoch filter, in the same
    runs). `connectivity_corr` needs more memory: a peak of 434 MB for 60 min of 8 channels
    (88 MB before).
  - Details in `docs/CHANGES_vs_neural_eeg_features_0.6.1.md`, section 12.
- **Stricter comparisons with the reference package** (tests only; no output change): in
  `tests/test_neural_eeg_features_defaults.py` an expected failure accepts only the frozen
  mismatch of its values (`EXPECTED_MISMATCHES`, with NEURAL's differing values frozen in
  `tests/neural_eeg_features_mismatch_values.json`) or the exactly matched known coherence failure;
  any other error of `generate_all_features`, an `AssertionError` raised inside it included,
  fails. Every returned table is checked first (columns with written-out labels, rows,
  dimensions, the summaries agreeing with each other), and the 170 comparisons and the 45
  expected failures are written out, so a level lost from the fixture fails a test. Details in
  `docs/CHANGES_vs_neural_eeg_features_0.6.1.md`, section 6 ("Strictness since the audit"). The
  expected-failure part was removed in the wrap-up (below); the table checks and the written-out
  comparisons stay.
- **The reference package's missing-data rules, selectable** (5a; no output changes: the default
  stayed the original rules until 5b, below).
  - New `params['MISSING_DATA_RULE']`: `'reference'` or `'original'` (the default in 5a; since 5b
    `'reference'`); anything else raises `ValueError`. The groups computed per epoch get it from `group_settings`
    (`NEURAL_parameters.MISSING_DATA_GROUPS`); a group's dictionary without it means
    `'reference'`, as for `HOP_RULE` and `FILTER_RULE`. A complete `params` dictionary now needs
    the key.
  - `'reference'`, as neural_eeg_features 0.6.1: an ordinary epoch is used by the spectral, FD and
    amplitude features if fewer than `int(n * EPOCH_IGNORE_PRC_NANS // 100)` of its n samples are
    missing (always with none, never with all), and the threshold must be from 0 to 100; the six
    spectral features and FD are NaN for an epoch with any missing (or infinite) sample; the
    amplitude features use the finite samples (the envelope SD of one is 0); connectivity leaves
    out each pair with a missing sample in the epoch, NaN if none is left, without a threshold;
    rEEG has no threshold, and its summaries use the finite ranges; every median is of the finite
    values only, so `feat_st` equals `feats_median_all`; channels without any sample are kept,
    with NaN values. On 4,061 values recorded from the reference package the largest difference
    is 9.0e-15 relative; with the rule passed, the 54 non-IBI fixture comparisons of the input with
    missing samples pass (the 37 that were expected failures at the default included).
  - With `'reference'`, an epoch, rEEG window or channel without any finite sample is NaN before
    anything is filtered, with either filter rule (before, with the original filter, rEEG failed on
    such a channel, or with the `'zeros'` fill counted it as a range of 0).
  - With `'reference'`, the settings are checked as in the reference package, once, before any
    epoch is cut, and by each feature function before it returns NaN for missing samples or a
    missing pair (`utils.check_feature_settings`, a pure function): a band, used window name
    (rEEG's included), hop rule, `SEF` or rEEG log-scale switch that the calculation rejects on a
    complete recording is rejected on any, and nothing else is. Left to a later step: the
    spectral, FD and connectivity `method`, FD `qmax`, `coherence_zero_level`,
    `coherence_surr_iter`, `coherence_zero_alpha` (negative values; non-numbers in a direct
    call), `FILTER_REPLACE_ARTEFACTS`, a flat amplitude band with the original filter, and the
    window lengths and overlaps with `HOP_RULE = 'original'`.
  - With `'original'` (the default in 5a) every output is identical to before, failures
    included: coherence when missing samples leave the channels of a pair different numbers of
    windows, BSI with a channel without data in an epoch, a recording without any sample.
  - New: `tests/test_missing_data.py`. Details in
    `docs/CHANGES_vs_neural_eeg_features_0.6.1.md`, section 13.
- **The reference package's missing-data rules by default** (5b). **Default values change on
  recordings with missing samples**; without missing samples no output changes.
  - `params['MISSING_DATA_RULE'] = 'reference'` (before: `'original'`) and
    `params['EPOCH_IGNORE_PRC_NANS'] = 20` (before: 50; the reference package's
    `max_nan_percent`). The original settings (`tests/neural_outputs.original_settings()`) pass
    `'original'` and 50, and with them every stored output is identical to before. They restore
    the old settings, not the old outputs exactly: the corrections of definition (the removed
    features, bias-corrected moments, independent band bins, complete epochs only) still apply.
  - More epochs are NaN on recordings with gaps. On the synthetic artefacts test recording (the
    same 23.5 % of every retained channel missing) the spectral features, FD and connectivity are
    NaN in 35 of 72 epochs (16 before), the amplitude features in 21; rEEG is unchanged. Summaries
    change by up to 8.4 % (BSI), 8.2 % (`spectral_diff`) and 6.9 % (power). The two channels that
    artefact removal empties are kept as NaN rows of `feats_per_epochs` (8 rows instead of 6).
  - The connectivity features no longer fail on missing samples at the defaults (coherence when a
    gap leaves the channels of a pair different numbers of windows, from one missing sample at
    64 Hz; BSI and correlation with a channel without data in an epoch): the pair is left out of
    the epoch. With `'original'` and 50 they fail as before.
  - At the defaults the settings are checked before any feature (5a, with `'reference'`): a band at
    or above the Nyquist frequency now raises `ValueError` with "params['spectral']['freq_bands'][1]
    [40, 50] Hz: the upper edge must be below the Nyquist frequency (32 Hz)" (before: "spectral
    freq_bands[1] [40, 50] Hz ..." from the feature function).
  - `FILTER_REPLACE_ARTEFACTS` (only with `FILTER_RULE = 'original'`) now acts only for the
    amplitude and rEEG features: FD and `connectivity_corr` never filter an epoch or a pair with a
    missing sample. Feature functions called directly without settings (`main_fd(x, Fs)`) follow
    the new default: the spectral features and FD are NaN for any missing sample.
  - The reference fixture comparisons: 162 of 170 pass (the 37 that waited for step 5 too); the 8
    IBI summaries wait for step 6. `STEP_5_HIDDEN`, the 35 frozen step-5 mismatches and the coherence
    known failure are removed; `tests/neural_eeg_features_mismatch_values.json` keeps the 8 IBI
    comparisons. 19 of the 23 features match at the defaults on the tested recordings (all but IBI).
  - The tests that pinned the old default pass the original rule explicitly and check the new
    default on the same input, with the same number of test cases; the coherence failure on a gap
    stays pinned with `'original'` only
    (`test_known_coherence_failure_with_missing_samples_with_the_original_rule`).
  - Runtime unchanged on recordings without gaps: the 19 non-IBI features take 2.7 times as long
    as at the original settings for 300 s and 2.6 times for 60 min (the 5a defaults 2.8 and 2.6
    times, in the same runs).
  - Details in `docs/CHANGES_vs_neural_eeg_features_0.6.1.md`, section 13.
- **Flat channels, channel selection and pair labels** (step c). **Default values change on
  recordings with a flat channel or zero power, and with channel labels that now pair differently**;
  other recordings, and the original settings, give the same outputs as before.
  - Flat channels and zero power, with `MISSING_DATA_RULE = 'reference'` (the default): NaN where a
    denominator of the reference package is 0, without numpy's or scipy's warnings
    (`NEURAL_parameters.undefined_as_nan`). Relative power NaN when the total power is 0 (was 0,
    also for a constant channel); flatness, entropy and the edge frequency NaN when the band's
    power is 0 (were infinity, -0 and 0 Hz); entropy of a one-bin band NaN (was -infinity);
    `spectral_diff`, Higuchi FD, BSI and correlation NaN as before but without warnings; Katz FD
    NaN for a zero denominator (was infinity); coherence NaN where the product of the two spectra
    is 0 (was infinity where it underflows). The amplitude features and rEEG already matched.
    `fd_higuchi` and `fd_katz` called directly are unchanged. `connectivity_corr` uses the
    reference package's formula (the dot product of the centred envelopes over the product of
    their norms, clipped to [-1, 1]) instead of `scipy.stats.pearsonr`: the same value to 5.6e-16,
    and no `NearConstantInputWarning` for a constant channel in a pair.
  - `generate_all_features(..., channel_names=[...])` works: it selects the named channels, and the
    outputs keep the recording's channel order whatever the order of the names; connectivity uses
    the pairs among the selected channels (before, any list failed with a pandas `KeyError`, an
    array with a NumPy error).
    The names are checked as the reference package checks its channel names: a list, not one
    string; nonempty strings; unique when case is ignored; and each the label of exactly one
    channel, else `ValueError` naming the problem. `None` and `[]` still mean all channels. With
    either missing-data rule (a crash fix).
  - Channel pairs of the connectivity features, with `'reference'`: the reference package's
    `infer_channel_pairs`, which also reads this NEURAL's `_` labels
    (`connectivity_features.infer_channel_pairs`). Labels are compared without case and spaces;
    odd numbers pair with the next even number (F9-T9 with F10-T10, X11 with X12), in the same or
    the reversed order; labels sharing an electrode are not paired; each channel is in at most one
    pair; nothing raises. The fork's montage gives the same pairs. Labels in lower case, 9/10 and
    two-digit numbers now pair (9/10 and two-digit numbers raised `ValueError`); other separators
    (`C3/O1`, `C3O1`) and digits read one by one (11 with 22) no longer pair. With `'original'`,
    `channel_hemisphere_pairs` as before.
  - The original settings (`original_settings()`): every output, error, warning and printed text
    identical to before, except that `channel_names` now works.
  - New tests: `tests/test_flat_channels.py` (against values recorded from the reference package)
    and `tests/test_channel_labels.py`. The reference fixture comparisons are unchanged: 162 of 170
    pass, the 8 IBI summaries wait for step 6.
  - Details in `docs/CHANGES_vs_neural_eeg_features_0.6.1.md`, section 14.
- **Settings checks, error messages and two small fixes** (step d). No output changes at the
  defaults or with the original settings; nondefault settings that failed now fail earlier, with a
  clearer `ValueError`.
  - Settings checked before any epoch with either missing-data rule
    (`utils.check_calculation_settings`; with `'reference'` also before each feature function's
    NaN shortcut): the spectral and connectivity `method` ('PSD', 'robust-PSD', 'bartlett-PSD'
    or 'periodogram', in any case), FD's `method` ('higuchi', 'katz' or None) and Higuchi's
    `qmax` (at least the scales 1 and 2, the largest at most half the epoch),
    `coherence_zero_level` ('analytic' or '' for none), `coherence_zero_alpha` (a single real
    number, a Python or NumPy scalar, with either hop rule, whatever the bands and windows: not
    an array, a list, True or False; with `HOP_RULE = 'reference'` also a finite negative alpha
    when an epoch has 3 or more windows, 13 at the defaults, as the analytic threshold is then
    complex; with `'original'` any number is accepted, as before. Verified with -0.05 and -1:
    with the original hop rule and four windows numpy's power gives NaN and a `RuntimeWarning`,
    so no coherence is set to 0; with two windows per epoch the threshold is 1 - alpha with either
    hop rule, every coherence 0, without a warning), `FILTER_REPLACE_ARTEFACTS` (a string, with the original filter), the
    amplitude bands with the original filter (a list of [low, high] bands) and, with
    `HOP_RULE = 'original'`, window lengths and overlaps that give a hop of 0 or no window. A setting is
    rejected exactly when the calculation raises on a recording that exercises it (a valid
    hemisphere pair and non-flat signal), and then whatever the data, as the reference package
    checks its settings: also on a recording that never reaches that calculation, where it gave
    NaN (two channels on the same side with `coherence_zero_level = 'nope'`; a pair of zero
    channels with `qmax = 1` and the reference rule). Values that compute stay accepted (e.g. an
    alpha above 1, a `qmax` of 6.5, an overlap of 150 % with the original hop rule). The one
    exception is `coherence_zero_level = 'surr'` (the surrogate threshold): it failed whenever a
    surrogate threshold was computed, and otherwise returned NaN; rejected up front because it
    never produced a value, whatever the bands and channels.
  - `coherence_zero_level = ''` (no threshold, the reference package's 'none') works; it failed
    wherever a coherence was computed ('.lower' was compared without being called), and returned
    NaN where none was (no band with an FFT bin, or no pair).
  - Errors inside a feature's calculation: `ValueError("Feature <name> failed: <error type>:
    <message>")` raised from the error (`utils.feature_error`), in each `main_*` function, also for
    an empty message (`RuntimeError()`: `Feature <name> failed: RuntimeError: `); before,
    `ValueError("Feature function not found: <name>")` whatever had failed. The type is unchanged;
    `KeyboardInterrupt` and `SystemExit` are no longer turned into it.
  - With `MISSING_DATA_RULE = 'reference'`: `spectral_diff` with a single spectral window per
    epoch is NaN without numpy's "Mean of empty slice" warning, as in the reference package (its
    bands are checked first: an invalid band raises with one window too, as before); with
    `HOP_RULE = 'reference'`, the end weights of a `'hamm'` rEEG range window are halved for an odd
    number of samples, as in the reference package (before: for 2 and 3 samples only, as every
    other window still does: ordinary `'hamm'` epochs are unchanged with either hop rule).
    Through `generate_all_features` neither is reached at the defaults (a 16 s epoch has 13
    spectral windows). A direct `spectral_diff` call at the defaults on an input with a single
    window (shorter than 5 s at 64 Hz) now returns NaN without the warning with `'reference'`
    (before: NaN with the warning).
  - Runtime at the defaults: about 2.5 to 2.9 times that at the original settings, depending on
    recording length and machine (here 2.7 times for 5 min, 2.5 times for 60 min).
  - Details in `docs/CHANGES_vs_neural_eeg_features_0.6.1.md`, section 15.
- **The reference package's burst detector bundled** (6a; no output changes by itself: used from
  6b, below). `src/NEURAL_py_EEG/_burst_detector/` (private) holds the burst detector and IBI summaries
  of neural_eeg_features 0.6.1, bundled with its author's permission, with the numerical code
  unchanged: `detect_bursts` (one bipolar channel in microvolts at exactly 64 Hz; annotations,
  scores and the filters' metadata) and `compute_ibi_features`; the stored filter coefficients
  and states (`_resources/detector_filters.json`) and the original elliptic coefficients
  (`_resources/ellip_filters.npz`), byte for byte, as package data read with
  `importlib.resources`. Only imports and packaging are adapted (each module's header lists its
  changes). Numba is optional and not a dependency: with it the Higuchi loop is compiled as in
  the reference package, without it the same loop runs as plain Python, with the same results.
  - Licence: the detector's BSD 3-Clause notice (`Copyright (c) 2019, John M. O'Toole,
    University College Cork`) in each bundled module's header, in the new
    `licenses/burst-detector.txt` and `NOTICE` (both listed as licence files in
    `pyproject.toml`, so the wheel and the sdist carry them) and in the README.
  - `.gitattributes`: the stored-filter JSON is never converted to other line endings (its
    SHA-256 is checked), the NPZ is binary.
  - `generate_all_features` and `IBI_features.main_IBI` were unchanged in 6a: the IBI features
    still needed the separate py_burst_detector package and were NaN without it (6b switched them,
    below). The defaults and the original settings were unchanged.
  - `tests/test_burst_detector.py`: the bundled files (SHA-256 of the modules and resources,
    the stored filters, the licence files and packaging metadata), the stored filters used
    without any filter designed, values frozen from the reference package (annotations,
    summaries and scores of synthetic recordings; summaries of hand-made annotations; the
    per-channel IBI values of the two 64 Hz inputs of
    `tests/data/reference_neural_eeg_features_0.6.1.json`), the rules after the classifier,
    the reference package's errors (the 64 Hz requirement included), bit for bit with the
    reference package when it is present, and Numba optional.
  - Details in `docs/CHANGES_vs_neural_eeg_features_0.6.1.md`, section 16.
- **The IBI features through the bundled burst detector** (6b). **Default IBI values change; at a
  rate other than 64 Hz, a request with an IBI feature, a default call included, raises
  `ValueError`.** With `params['MISSING_DATA_RULE'] = 'reference'` (the default),
  `generate_all_features` computes `IBI_length_max`, `IBI_length_median`, `IBI_burst_prc` and
  `IBI_burst_number` as neural_eeg_features 0.6.1: each channel's whole recording classified once
  by the bundled detector (`IBI_features.bundled_IBI`), the requested IBI features summarised from
  its annotations, and the median over the channels of the finite values. Runs are counted in full
  (N samples are N / Fs s), missing annotations are left out before runs are counted, intervals of
  at least a quarter second count, percentiles are Hazen's, a channel without annotations (all
  missing, flat or shorter than 2 s) is NaN, and a channel without an eligible interval gives 0 for
  both lengths. With `'original'` (the original settings) `IBI_features.main_IBI` is called as
  before (it needs the separate py_burst_detector; without it, a printed message and NaN). No new
  setting: the missing-data rule selects the IBI path.
  - 64 Hz: the detector was trained at 64 Hz and accepts no other rate. With the reference rule and
    an IBI feature requested, `IBI_features.check_detector_rate` raises `ValueError` before anything
    is computed ("IBI burst detection requires EEG sampled at exactly 64 Hz (got 256 Hz): ...
    Resample the recording to 64 Hz first (preprocessing_EEG.main_preprocessing, Fs_new=64), or
    leave the IBI features out"), and `check_detector_samples` for an infinite sample, naming the
    channel. Before: the other features were computed, IBI was NaN and the detector-missing message
    printed, at any rate. `generate_all_features` does not resample; `main_preprocessing` does
    (`Fs_new=64` by default). Requests without IBI, and the original rule, accept any rate as
    before.
  - At 64 Hz the IBI summaries in `feat_st` and `feats_median_all` are numbers, and the message is
    no longer printed. Every other output is unchanged (369 calls on 14 synthetic recordings
    compared with the previous commit: only the IBI summaries, the message and the rate error
    differ); with the original settings every output, printed text and warning is identical. The IBI
    columns keep their names and positions; their `feats_median_ch` columns stay NaN, and in 6b
    they added nothing to `feats_per_epochs` (each channel's values since the wrap-up, below).
  - Each call classifies every channel once, whichever IBI features are requested: request them
    together. Runtime at the defaults (plain Python, no Numba): 3.1 s for 5 min of 8 channels at
    64 Hz and 38.6 s for 60 min, about 4.8 s per channel-hour; one IBI feature takes as long as
    four. A default call takes about 1.44 times as long as the 19 other features alone.
  - Tests: all 170 comparisons with the reference package's fixtures pass, none an expected
    failure; `tests/neural_eeg_features_mismatch_values.json` had no comparison left, and the
    expected-failure mechanisms stayed in 6b, tested with entries planted in memory (removed in the
    wrap-up, below). 4 new tests in
    `tests/test_burst_detector.py` (each channel classified once and summarised, the median, the
    request subsets and channel selection; the reference values through `generate_all_features`;
    the 64 Hz and infinity checks before any work; the original rule's `main_IBI`, with a stand-in
    for the external detector). 15 tests that requested IBI at another rate check the 64 Hz error at
    the defaults and their old result with the original rule.
  - CI fix from 6a: `test_bundled_detector_gives_the_frozen_reference_values` failed on Linux, as 5
    of the 15 frozen detector scores differed in their last digits (up to 3.7e-9 relative). The raw
    scores are now compared within 1e-7 relative plus 1e-9, after a check that every frozen score
    is farther from 0 than that; annotations, runs and summaries are compared as before. No value
    frozen again, the bundled code unchanged.
  - Details in `docs/CHANGES_vs_neural_eeg_features_0.6.1.md`, section 17 (and section 16 for the
    CI fix).
- **Wrap-up before review**: each channel's IBI values returned, the tests' unused expected-failure
  mechanism removed, the tests run in parallel, and the built package checked in CI. **With the
  reference rule, `feats_per_epochs` changes for a call whose last per-channel feature is an IBI
  feature (a default call, an IBI-only call)**; nothing else changes.
  - Each channel's IBI values: with `params['MISSING_DATA_RULE'] = 'reference'` (the default),
    `feats_per_epochs` holds each channel's value of every IBI feature of the call, channels x 1 x
    the IBI columns in the order of `feat_pd_names` (the whole recording as the one epoch), as the
    reference package's `extract_features` per-channel rows. Before: the values were computed for
    the summary and not returned; an IBI-only call gave an empty `feats_per_epochs`, a default call
    that of `rEEG_asymmetry`. `feats_median_ch` keeps one row per epoch, and its IBI columns stay
    NaN. With `'original'` nothing changes. Tested bit for bit against the reference package on
    three synthetic 64 Hz recordings of 3 and 4 channels (values frozen from it, and its
    `extract_features` when it is present). The committed app never requests IBI: no change there.
  - Tests: the expected-failure mechanism of `tests/test_neural_eeg_features_defaults.py`, unused
    since 6b (the change registry, `EXPECTED_MISMATCHES`, `KNOWN_FAILURES`, the strict marks and
    `tests/neural_eeg_features_mismatch_values.json`, deleted), is removed with its 8 tests; the
    170 comparisons are plain tests, and a new test checks that exactly those 170 are collected.
  - pytest-xdist is a dev dependency, and `pytest` runs the tests in parallel (`-n auto --dist
    worksteal` in `pyproject.toml`); `pytest -n 0` runs them in one process. The workers' regression
    table and filter tolerance report are collected in `tests/conftest.py`. One test runs its
    overlap-99 cases on 20 s of its input instead of 130 s (`tests/test_numpy_numbers.py`).
    5,747 tests: 916 s in one process, 127 s in parallel on a 24-core machine.
  - CI: a new step in each of the 4 jobs builds the sdist and the wheel from it, installs the wheel
    into a new virtual environment, and checks it with `python -I` from outside the checkout
    (`tests/check_installed_package.py`: imported from site-packages, the burst detector's two
    resources read as package data, `detect_bursts` on a synthetic 64 Hz recording, the licence
    files).
  - Proposed, not done: removing the three `'original'` switches after the review (the end of
    `docs/CHANGES_vs_neural_eeg_features_0.6.1.md`, "Proposal: remove the 'original' switches").
  - Details in `docs/CHANGES_vs_neural_eeg_features_0.6.1.md`, section 18.

### Output changes
- `spectral_diff` (default feature set): fix ported from the MATLAB NEURAL, MATLAB commit
  a279ddd (2020-04-23; `spectral_features.m`: `spec_diff=zeros(1,N_epochs - 1)`). The feature is
  the median of the N_epochs - 1 differences between consecutive spectrogram windows; the array
  had N_epochs entries, so one unfilled 0 was also in the median, lowering it.
  **Default `spectral_diff` values change**; they can only increase or stay the same. With no
  valid window-to-window difference the result is now NaN instead of 0, as in MATLAB, and numpy
  warns: "Mean of empty slice" for a single window (with the defaults, any input shorter than
  3 s, including inputs shorter than 2 s), "All-NaN slice encountered" if every window contains
  NaN. No other output changes.
  Measured with the default settings (64 Hz, 2 s windows, 50 % overlap), change per band
  (0.5-4 / 4-7 / 7-13 / 13-30 Hz):
  - white noise, 200 seeds, median [range]: 64 s (63 windows) +1.3 / +1.4 / +1.2 / +0.6 %
    [0 to +10 %]; 8 s (7 windows) +13 / +13 / +12 / +6 % [0 to +281 %].
  - synthetic EEG (`tests/synthetic_edf.py`, channel C3: every 4th sample of the 256 Hz signal,
    `[::4]`, i.e. 64 Hz; first 64 s / first 8 s): 64 s +3.9 / +0.05 / +6.0 / +1.1 %;
    8 s +14 / +24 / +27 / +15 %.
  - full pipeline on the synthetic test recordings (64 s epochs, median over channels and
    epochs): clean +0.9 / +2.2 / +2.9 / +0.5 %, artefacts +2.7 / +3.0 / +1.1 / +0.8 %; per
    channel and epoch, +0.01 % to +27 %.
  The regression tests compare every other output with the original's reference values, and
  `spectral_diff` with the original plus this one-line fix (see "Added").
  `tests/test_spectral_diff_fix.py` shows that the fixed `spectral_diff` is right.

### Changed
- Readability pass on the fork's own changes (comments and layout only; results unchanged).
- Package metadata moved from `setup.cfg` (removed) to the `[project]` table of `pyproject.toml`
  (build backend setuptools >= 77). The dependencies are declared there: Python >= 3.14,
  numpy >= 2.4.6, scipy >= 1.18.0, pandas >= 2.3.3 (pandas 3 supported), mne >= 1.13.2,
  matplotlib >= 3.10.8, pyedflib >= 0.1.42. pytest and pytest-xdist (parallel test runs) are in
  the `dev` dependency group.
- `utils.save_pd_as_edf` uses the pyedflib header key `sample_frequency` instead of `sample_rate`,
  which pyedflib 0.1.41 and later refuse (same meaning).

### Fixed
- `utils.filter_zerophase` names the filter type for `scipy.signal.firwin`, as MATLAB
  `filter_zerophase.m` does. Before, firwin's default kept 0 Hz, so a band-pass gave a band-stop
  and a high-pass gave a low-pass. Ported from Brian Murphy's PyPI release 0.1.4 (26 Jul 2022),
  which was never on GitHub. Low-pass and band-stop filters are unchanged, and the default
  pipeline uses only the low-pass, so default results do not change
  (`tests/test_filter_zerophase_type.py`). A high-pass now needs an odd number of filter
  coefficients (scipy's rule): if the length actually used is even, it raises `ValueError`,
  where it used to return a low-pass. That length is the given `L_filt` only when it is between
  1 and a quarter of the signal length; `L_filt = 0` (the default) or a longer `L_filt` is
  replaced, as before, by an odd length, so those calls do not raise.
- pandas 3 (Copy-on-Write): `preprocessing_EEG.remove_artefacts` filters copies of the channels and
  keeps, explicitly, the original's in-place filling of pre-existing NaN in the DataFrames it is
  given (the cleaned output depends on it).
- pandas 3: the +inf to NaN step of `remove_artefacts` uses `.loc` instead of chained assignment,
  which pandas 3 ignores.
- pandas 3: `utils.save_pd_as_edf` works on copies (it crashed); as before, it also sets NaN to 0
  in the DataFrame it is given.
- pandas 3: `overlap_epochs` (in `generate_all_features` and `preprocessing_EEG`) failed for a
  datetime or text row index; the new `utils.index_like_pandas2` keeps the pandas < 3 rule
  (positions for such indexes, labels for integer ones).
- pandas 3: `connectivity_features.gen_cross_spectrum` (and `gen_coherence`) failed for read-only
  arrays; it now works on a private copy (its input was never changed).
- SciPy >= 1.13: window types 'tuke', 'bart' and 'blackmanharris' in `utils.get_window` and
  `utils.gen_window` now come from `scipy.signal.windows` (same values).
- Docstrings now say which functions change their input in place and need writable arrays.
- Invalid escape sequence in a `utils.py` docstring (SyntaxWarning); the text is unchanged.
- `preprocessing_EEG.signal_downsample`: the integer check uses `round(x)` instead of
  `round(x, 1)`, as in MATLAB `resample_savemat.m`. Before, odd multiples of 32 Hz above 64 Hz
  (e.g. 96, 160, 480 Hz) were downsampled to the wrong rate but labelled 64 Hz; only these rates
  change. Calling `signal_downsample` directly at 32 Hz now upsamples to 64 Hz instead of raising
  `ValueError`; `main_preprocessing` is unaffected, because it already fails at 80 Hz or below.
  `tests/test_downsample_rates.py` covers 11 rates.
- `preprocessing_EEG.main_preprocessing` now reads NEURAL's `REMOVE_ART` setting, as in MATLAB
  `resample_savemat.m` and the NEURAL paper (section 3): `REMOVE_ART = 0` turns artefact removal
  off. Before, the setting was never read. The new `remove_art` argument overrides it for one run;
  with removal off, the artefact report is `None`. The default (1) keeps results identical.
  `tests/test_remove_art_switch.py` covers this.
- `preprocessing_EEG.signal_downsample`: at non-integer rate ratios (e.g. 200, 250, 500 Hz),
  `resample_poly` now uses the ratio Fs_new/Fs, as MATLAB `resample(x, Fs_new, Fs)` in
  `resample_savemat.m`: exact when both rates are whole numbers, otherwise approximated by a
  fraction with denominator <= 10000. Before, the ratio depended on the recording length, so a
  recording that is not a whole number of seconds came out at a slightly wrong rate labelled 64 Hz
  (e.g. 1001 samples at 200 Hz gave 63.936 Hz). Whole-second recordings at whole-number rates give
  identical results. `tests/test_downsample_rates.py` covers odd and whole-second lengths, all-NaN
  channels, a 64.5 Hz target rate and the inherited growth of NaN gaps.
- `fd_features.main_fd` now matches MATLAB `fd_features.m`:
  - Bands: each row of `freq_bands` is one band, using columns 0 and 1 as the cutoffs. Every
    band is filtered from the original signal. Before, the band count was the array's number of
    dimensions, so three or more bands gave only the first two values.
  - Empty `freq_bands`: `[]` gives one value from the unfiltered signal (before: `IndexError`).
  - One band as a nested list: `[[low, high]]` works (before: `IndexError`).
  - Method: the name `'FD'` reads `params['method']`, `'higuchi'` or `'katz'`. Before, the
    setting was never read and FD was always Higuchi. A missing or `None` `method` selects
    Higuchi, as before; results can still differ from before where the band fix above applies
    (e.g. 4 bands now give 4 values instead of 2). Any other value or type (including arrays,
    lists and numbers) raises `ValueError`. `fd_katz` is called without `qmax`, as in MATLAB.
  - Unchanged: the default settings (one 0.5-30 Hz band, Higuchi), a single `[low, high]` pair,
    a flat list of more numbers (only the first two are used) and exactly two bands.
  - Limitation: `generate_all_features` column naming (`get_feature_names`,
    `add_feat_data_to_array`) still supports only a flat list or a list of two or more bands for
    FD. A flat list is a `[low, high]` pair or a longer list such as `[0.5, 4, 30]`, which works
    but uses only its first two values. It fails for `[[low, high]]` and `[]`, which only
    `main_fd` accepts.
  - Tests: `tests/test_fd_bands.py`.
- `preprocessing_EEG.remove_artefacts` called without referential data (an empty DataFrame) no
  longer stops with `IndexError` when the electrode-coupling check runs (more than 4 bipolar
  channels, at least 2 on each side). That check's work array is now sized from the bipolar
  channels, as in MATLAB `remove_artefacts.m` (line 111), not from the referential data. No change
  to results that previously worked. `tests/test_referential_crash.py` covers this.
- `preprocessing_EEG.remove_artefacts` no longer stops with `IndexError` ("arrays used as indices
  must be of integer (or boolean) type") when the referential check flags an electrode that is in
  no bipolar channel, e.g. T3 in a recording without C3 (C3_T3 cannot be formed). Such an
  electrode now removes nothing, as in MATLAB `remove_artefacts.m` (line 84); other flagged
  electrodes remove their channels as before. Recordings with all 9 electrodes are not affected.
  No change to results that previously worked. `tests/test_flagged_electrode_without_channel.py`
  covers this.
- `connectivity_features`: crashes fixed, following the intent of MATLAB `connectivity_features.m`.
  Inputs that worked before give identical results, with two documented exceptions: the number of
  NaN values when there are no left/right pairs (below), and one BSI case (below).
  - `main_connectivity` crashed for exactly 2 channels (IndexError) and for missing channel
    labels. Channels are now paired by label whenever there are 2 or more; without labels it warns
    and returns NaN for each frequency band (the Python fix of 0.1.2, lost in the 2022 restructure;
    MATLAB 867849b). With no left/right pairs it returns NaN for each frequency band instead of
    always 4 values (MATLAB c521173); this changes only non-default numbers of bands, for which
    `generate_all_features` crashed on the 4 values.
  - `connectivity_BSI` crashed with a single left channel (reported as "Feature function not
    found"). It now uses that channel and its paired right channel.
  - Exception, the only case where a value computed before changes: BSI with a single
    left channel (3 or more channels). The old code indexed the channel axis instead of the
    frequency axis, so it avoided a crash only when every band's computed bin indices (after
    clipping) were just index 0, for any spectral method. Index 0 then selected the whole channel,
    so it returned the BSI averaged over the whole spectrum instead of the band, against the first
    right channel in label order (not necessarily the pair). Example with the default method (bins
    0.125 Hz apart): `freq_bands = [[0, 0.1]]` with C3_O1, C4_O2, C4_T4 gave 0.1711 instead of the
    0 Hz band value 0.2443. The old value was wrong, so it is not kept.
  - Deliberate differences from MATLAB: NaN for each frequency band where MATLAB returns a scalar
    NaN; no warning when there are no left/right pairs (MATLAB warns), so that inputs that worked
    before behave exactly as before; with one left channel and 2 or more right channels, BSI uses
    the matched pair, whereas MATLAB's `X(iright, :)` is a matrix that `X_right(ibandpass)`
    indexes column-major (`connectivity_features.m:150`), interleaving the right channels. Which of
    these is intended is an open question for the maintainer.
  - `tests/test_connectivity_crashes.py` covers these cases and the unchanged 8-channel results.
- `generate_all_features` crashed at some non-integer sampling rates ("Length of values ... does
  not match length of index"), e.g. at 63.93 Hz with 6137 samples (96 s). `get_max_num_epochs`,
  which preallocates the rows of `feats_median_ch`, used the hop of a 'hamm' window, while
  `overlap_epochs` used that of a 'rect' window; at the default 50 % overlap they differ by one
  sample when the epoch length in samples is odd, so the row count and the epoch count could
  disagree. Both now count epochs with the new `generate_all_features.epoch_count` (the same hop
  and the same rule as before: `ceil((N - (L_epoch - L_hop)) / L_hop)`; `overlap_epochs` still
  makes one epoch when that is below 1). At even epoch lengths (e.g. 64, 100, 250 and 256 Hz)
  results are unchanged: on all stored test cases, and on short recordings at 64 and 256 Hz
  with IBI-only, empty, single and default feature sets, every output is identical to before. `tests/test_epoch_count.py` checks the row count
  against the epoch count at 64, 100, 250, 256, 63.93 and 127.99 Hz for many recording lengths.

### Added
- Regression tests (`tests/`) that compare every output with reference values from the original
  code (78c9425), on deterministic synthetic inputs, including NaN, +/-inf, EDF export, other
  kinds of row index, read-only arrays and the window types above.
- Reference files: `tests/make_reference.py` also runs the original NEURAL with only the
  one-line fix of MATLAB commit a279ddd (2020-04-23) applied in memory, and stores its
  `spectral_diff` values in each reference file (section `with_matlab_fix_a279ddd`). They are
  made in the same run and environment as the rest of the file. On GitHub Actions, the four
  modern reference files (clean, artefacts, edge cases, input types) are regenerated on each
  runner, this section included; the committed 2020 window reference (`reference_windows.json`)
  is kept, with its section made in the 2020 environment. The tests
  compare `spectral_diff` with them and every other output with the original's values, with the
  same strict tolerance (`neural_outputs.with_fixes`). All original values in the reference
  files are unchanged.
- `tests/test_spectral_diff_fix.py`: proves the fixed `spectral_diff` is right, against an
  independent computation of the window-to-window differences on synthetic signals, including
  NaN windows and inputs with no valid difference.
- GitHub Actions workflow (`.github/workflows/tests.yml`), `requirements-dev.txt`, `.gitignore`.
- Same-machine GitHub Actions comparison against the original code in an isolated
  environment, retaining the strict tolerance and committed 2020 window references.
- Independent committed-versus-runner reference drift guard: fails above relative
  1e-5 plus absolute 1e-12, or on structural/discrete changes; logs OS/Python changes.
  The relative limit is about 25 times a simulated 4e-7 sensitivity estimate; the
  first hosted run's reported 1e-8 drift was a lower bound because comparisons stopped
  at their first failure. Shared changes below roughly 1e-5 relative can escape.
  Differences in the runner environment can affect rounding; the exact cause of the
  first hosted run's differences has not been determined.
- `uv.lock`, with the exact version of every package, and `.python-version` (3.14):
  `uv sync --locked` builds that environment.
- GitHub Actions workflow `.github/workflows/uv-drift.yml`: on Windows and Ubuntu, builds the
  `uv.lock` environment and runs the tests against the committed reference values. It is for
  information only: a tolerance failure does not fail the workflow.
- `preprocessing_EEG.main_preprocessing(..., params=None)`: the preprocessing settings per call,
  as `generate_all_features` takes them, so one dictionary can be passed to both. `params` is
  checked with `NEURAL_parameters.check_parameters` before the file is read (`ValueError` naming
  the setting) and is not changed by the call. It gives `REMOVE_ART`, `ART_REF_CHECK`, the
  `ART_*` thresholds and `LP_fc`; the `remove_art` argument still overrides `REMOVE_ART`.
  `remove_artefacts`, `art_per_channel` and `LPF_zero_phase` take the same `params` (not checked
  there). Without `params`, the settings come from `NEURAL_parameters()`, as before: default
  results do not change. `tests/test_preprocessing_params.py`.
- New setting `ART_REF_CHECK` (default 1): 0 skips only the first artefact check (low correlation
  between referential channels); the other five checks still run. `main_preprocessing` then
  passes no referential data to `remove_artefacts`, as MATLAB `remove_artefacts.m` skips that
  check without them. For recordings whose reference leaves the referential channels poorly
  correlated, e.g. the average of C3 and C4, where that check can remove every channel. Must be
  exactly 0 or 1: True or False, or an integer equal to 0 or 1 (Python's or NumPy's; not 1.0,
  NaN, text, None or a timedelta64). `check_parameters`, `generate_all_features`,
  `main_preprocessing` and `remove_artefacts` accept the same values and reject the others with
  the same `ValueError` message, whether the value is given in `params` or comes from
  `NEURAL_parameters.py` (checked as it is, before any NumPy number is converted). No effect when artefact removal is off.
  `remove_artefacts` called directly reads it from its `params` too: with 0 it skips the check
  even when referential data are given. A `params` dictionary written for an earlier version,
  without this key, is still accepted by `generate_all_features`, `main_preprocessing` and
  `remove_artefacts`: the missing key counts as 1 (`NEURAL_parameters.MAY_BE_MISSING`). Default
  results do not change. `tests/test_remove_art_switch.py`.

## [0.1.3] - 25-08-2022
### Changed
- Changed the file structure to be package compliant
### Removed
### Fixed
### Added






### Added
- Added entire NEURAL_py_EEG_Features repository
- Using [semantic versioning](http://semver.org/)
## [0.1.0] - 2020-02-20



[0.1.0]: https://github.com/BrianMur92/NEURAL_py_EEG_feature_set/releases/tag/0.1.0
[0.1.3]: https://github.com/BrianMur92/NEURAL_py_EEG_feature_set/releases/tag/0.1.3
