# Changes to match neural_eeg_features 0.6.1

The reference package neural_eeg_features 0.6.1 revises the NEURAL feature set
and its filters. This file lists every change made to this NEURAL_py to match
it, one row per change, in the order they were made. Section names refer to
the reference package's `docs/definitions.md`.

## Summary for review

NEURAL_py is matched to neural_eeg_features 0.6.1 ("your package"), one change at a time; each has
a row in "All changes" and a section below.

**What changed, and why.** To give your package's values at its defaults:

- Corrections of definition (rows 1-4): 7 features removed (your 23 remain, in your order);
  bias-corrected skewness and kurtosis; each frequency band its own FFT bins; complete epochs only.
- Settings passed as `params`, and your package's results stored as fixtures (rows 5-6).
- Your defaults (step 3, rows 7-11): rEEG (1-20 Hz, 128 s windows), 16 s epochs with 75 % overlap,
  4 s Blackman-Harris windows with a 4096-point FFT and the Welch PSD, your hops.
- Your feature filter (step 4, row 12) and your missing-data rules (step 5, row 13).
- From an audit of the fork (steps c and d, rows 14-15): your NaN for flat channels and zero power,
  `channel_names`, your pair rules; settings checked before computing; errors naming the cause.
- Your burst detector and IBI summaries, bundled with your permission, for the IBI features (step
  6, rows 16-17); each channel's IBI values returned (wrap-up, row 18).

**Result.** All 170 comparisons with your fixtures pass, none an expected failure: 23 of 23
features agree with yours at the defaults on the tested recordings (synthetic; 64 and 256 Hz, one
with missing samples), at each level you report, to 2.2e-12 relative at most. Each channel's IBI
values equal your `extract_features` per-channel rows bit for bit on three more recordings.

**Practical effects at the defaults.**

- Runtime: about 2.5 to 2.9 times that at the original settings for the 19 features without IBI;
  the IBI features add about 44 % to a default call (38.6 s for 60 min of 8 channels, no Numba).
- IBI needs exactly 64 Hz: at any other rate a request with an IBI feature (a default call has all
  four) raises `ValueError`. The fork's preprocessing resamples to 64 Hz by default.
- More NaN epochs on recordings with gaps (artefacts test recording: 35 of 72 instead of 16 for the
  spectral features, FD and connectivity); channels without any sample kept as NaN rows.
- A default 64 Hz call now returns each channel's four IBI values in `feats_per_epochs` (channels x
  1 x 4), in the block that held `rEEG_asymmetry`'s per-epoch values: as before, `feats_per_epochs`
  holds the last per-channel feature of the call, and the IBI features are now last with values.

**The `'original'` switches.** `FILTER_RULE`, `HOP_RULE` and `MISSING_DATA_RULE` (with
`EPOCH_IGNORE_PRC_NANS = 50`) set to `'original'` restore the original NEURAL's filter, hops and
missing-data handling; the last also restores its flat-channel values, pairs and IBI path. Together
(`original_settings()` in the tests) they restore the original's settings, not its exact outputs:
the corrections of rows 1-4 still apply.

**Please confirm.**

1. The copyright line for the 0.6.1 additions to the bundled detector: the modules, `NOTICE`,
   `licenses/burst-detector.txt` and the README carry `Copyright (c) 2019, John M. O'Toole,
   University College Cork`, the line your package ships for the detector (section 16).
2. Removing the three `'original'` switches after your review: see the proposal at the end.
3. Pair labels with `_` (the fork's montage writes `C3_O1`), read with your rules (section 14).
4. A constant channel beside noise: your exact-zero check leaves its correlation at rounding noise,
   not NaN, in both packages; a relative threshold would be yours to set (section 14, "Review").
5. The scope of `MISSING_DATA_RULE`: it also selects the flat-channel values, the pair rules and
   the IBI path, rather than settings of their own (sections 14 and 17).
6. Each channel's IBI values in `feats_per_epochs` (row 18): a default 64 Hz call now returns them
   there (channels x 1 x 4) instead of `rEEG_asymmetry`'s per-epoch values, as the last feature of
   the call wins that output, as before; `feats_median_ch` has no per-channel place for them.
7. Also open: the runtime; where rEEG values go in the fork's tables (section 7); `channel_names`
   selecting channels; settings your configuration rejects that compute here (section 15).
   Deferred work: "Open items", near the end.

## The summary in detail

The fork was matched to neural_eeg_features 0.6.1 in small steps. The details
of every change are in the table and sections below.

**1. Status.**

- Done: feature set and names; skewness and kurtosis; frequency bands; complete
  epochs; settings as an argument; stored reference results to compare with;
  defaults for rEEG, the ordinary epochs, the spectral windows and the connectivity
  windows; hops and the coherence window count (step 3, the defaults); your feature filter
  (step 4); your missing-data rules (step 5: `params['MISSING_DATA_RULE'] = 'reference'` with
  `EPOCH_IGNORE_PRC_NANS = 20`, the defaults since 5b); from an independent audit of the fork,
  flat channels and zero power, channel selection and pair labels (step c, section 14); the
  settings checked before computing with either missing-data rule, error messages that name what
  failed, and two parity fixes for nondefault windows (step d, section 15); your burst detector and
  IBI summaries, bundled with the author's permission (25 Nov) (step 6a, section 16), and the IBI
  features computed with them by default, at 64 Hz (step 6b, section 17); each channel's IBI
  values returned, the tests' expected-failure mechanism removed, the tests run in parallel and the
  built package checked in CI (wrap-up, section 18). All 170 comparisons with your package pass.
- Remaining: the open items ("Open items", near the end; among them the validation of the input,
  an infinite sample, at the entry points).

**2. Changes so far.** "Definitions" is the reference package's `docs/definitions.md`.
Effects are on the fork's two synthetic 300 s test recordings unless stated.

| Change | Basis in the reference package | Effect |
| --- | --- | --- |
| 7 features removed | Definitions, "Version changes and validation limits" and "Deliberate settings and feature-selection differences" | 30 features become your 23; the others are unchanged |
| Bias-corrected skewness and kurtosis | `amplitude.py`; Definitions, "Skewness and kurtosis: correction to the earlier audit" | every value rose: skewness by 0.04-0.06 %, kurtosis by 0.04-0.16 % |
| Each frequency band selects its own bins | `spectral.py`; Definitions, "Feature conventions retained from version 0.1" | only the two power features, in epochs with missing samples: up to 3.5 % per value, 2.4 % in a summary |
| Complete epochs only, no padded last epoch | Definitions, "Missing data and recording boundaries" | summaries change by up to 15.7 % (clean) and 42.9 % (artefacts) for 5 min; up to 2.1 % for 60 min |
| Settings passed as an argument | none (the original settings can be restored) | none |
| Reference results stored and compared | the package at its defaults | none |
| rEEG: one 1-20 Hz band, its own 128 s windows with 50 % overlap; log-linear scaling fixed | `config.py`, `reeg.py`; Definitions, "Processing defaults" | all rEEG values change; 20 rEEG columns become 5 |
| Ordinary epochs of 16 s with 75 % overlap | `config.py`; Definitions, "Processing defaults" | all other non-IBI values change. Clean recording, largest band: FD 0.1 %, power -14 %, BSI +78.5 %, skewness +122 %, spectral difference +163 %. Such large changes are expected: they come from switching to your 16 s / 75 % epochs, not from a change of definition |
| Spectral windows: 4 s Blackman-Harris, 75 % overlap, 4096-point FFT | `config.py`, `spectral.py`; Definitions, "Processing defaults" | four features. Clean recording, largest band: flatness -1.0 %, edge frequency +2.2 %, entropy +7.8 %, difference -27 % |
| Hops and coherence window count (before the next row) | `extraction.py`, `spectral.py`, `connectivity.py`, `_numeric.py` | BSI up to 1.8 %; coherence up to 0.7 % (clean) and 17 % (artefacts). At 63.93 Hz the summaries of the four windowed spectral features move by up to 10 %, onto yours |
| Connectivity windows: Welch PSD of 4 s Blackman-Harris windows, 75 % overlap, 4096-point FFT; the analytic coherence threshold with them | `config.py`, `connectivity.py`, `spectral.py`; Definitions, "Processing defaults" | two features. Clean recording, per band: BSI -49 to -56 %, coherence 3.6 to 4.9 times as large. Such large changes are expected: an epoch now has 13 windows (threshold 0.22); with the former 8 s Bartlett windows it had two (threshold 0.95) |
| Feature filters: each channel's whole recording, NaN set to 0, a Tukey taper, an order-21 Butterworth band-pass forwards and backwards; the epochs cut from it | `_numeric.py`, `extraction.py`; Definitions, "Feature filters" | the 11 features that filter. Clean recording, per band: amplitude envelope mean +4.4 to +45.9 %, its SD -1.5 to +49.2 %, skewness -78.6 to +1.6 %, kurtosis -2.5 to -0.0 %, correlation -3.4 to +7.7 %, FD +0.1 %, rEEG -1.3 to +5.5 % (asymmetry +46.7 %). Changes of definition, not errors: before, each 16 s epoch was filtered on its own (order 5) |
| Missing-data rules: an epoch is used by the spectral, FD and amplitude features if fewer than `int(n * 20 // 100)` of its n samples are missing; the spectral features and FD are NaN for an epoch with any missing sample; connectivity leaves out each pair with a missing sample in the epoch; no threshold for rEEG; every median of the finite values only; channels without any sample kept (NaN) | `extraction.py`, `spectral.py`, `reeg.py`, `_numeric.py`; Definitions, "Missing data and recording boundaries" | none without missing samples. Artefacts recording (the same 23.5 % of each retained channel missing): the epochs that are NaN go from 16 to 35 of 72 for the spectral features, FD and connectivity, and to 21 for the amplitude features; rEEG unchanged; summaries by up to 8.4 % (BSI), 8.2 % (spectral difference), 6.9 % (power) and 5.0 % (amplitude skewness). On the stored input with missing samples, coherence no longer fails |
| Flat channels and zero power: NaN where your denominator is 0; your channel-name checks for `channel_names`; your `infer_channel_pairs` for the pairs, also with the fork's `_` labels | `_numeric.py`, `spectral.py`, `fractal.py`, `connectivity.py`, `extraction.py` | none without a flat channel or zero power, and none with the fork's montage labels. A flat channel: relative power, flatness, entropy and edge frequency NaN (were 0, infinity, -0 and 0 Hz), and no warnings. `channel_names` works (it always failed). Labels in lower case, 9/10 and two-digit numbers now pair |
| Settings that fail in the calculation rejected before any epoch, with either missing-data rule; error messages that name the failure; `spectral_diff` with one window; rEEG's Hamming end weights | `config.py` (its checks), `spectral.py`, `reeg.py`, `connectivity.py` | none at the defaults. A setting that failed in the calculation now raises `ValueError` naming it before any epoch; no coherence threshold (`''`, your `'none'`) works (it failed wherever a coherence was computed); with a nondefault single window per epoch `spectral_diff` is NaN without a warning, and a nondefault `'hamm'` range window of an odd length gives your rEEG values |
| Your burst detector and IBI summaries bundled (6a) | `ibi.py`, `_detector.py`, `_detector_filters.py`, `_detector_parameters.py`, `_numeric.py`, `fractal.py` and the two stored-filter resources; Definitions, "Burst detector and IBI conventions" | none by itself: `generate_all_features` uses it from 6b (next row) |
| The IBI features with your bundled detector and summaries: each channel's whole recording classified once, the median over the channels of the finite values; 64 Hz required (6b) | `extraction.py` 389-405, `ibi.py`, `_detector.py`; Definitions, "Burst detector and IBI conventions" | the four IBI summaries are numbers at 64 Hz (were NaN: the separate detector was missing); (0, 0, 100, 1) on both 64 Hz inputs, as yours. At other rates a request with an IBI feature, a default call included, raises `ValueError` |
| Each channel's IBI values returned (wrap-up) | `extract_features`' per-channel rows (`extraction.py` 389-405) | `feats_per_epochs` of a call whose last per-channel feature is an IBI feature (a default call, an IBI-only call): each channel's IBI values (channels x 1 x IBI columns), as your per-channel rows; every other output unchanged |

**3. Where the fork matches now.**

At the defaults, all 23 features agree with yours on the tested recordings (IBI since step 6b).
These are synthetic, with the channel pairs the fork finds given to your package explicitly;
since step 5 they include the stored input with missing samples. The accuracies below are the
largest differences on these inputs; the tests allow 1e-9 relative plus 1e-12 absolute.

- The six spectral features, to 4e-15 relative, per epoch, per channel and in the
  summary, at ten sampling rates from 63.5 to 256 Hz, 63.93 Hz included.
- BSI and coherence, to 1.1e-15 relative on EEG-like signals and noise (1.8e-14 on random
  walks), per epoch and in the summary, at 15 sampling rates from 63.5 to 1024 Hz, 63.93 Hz
  included. (They have no per-channel values; the spectra of the single channels and the
  coherence of the single pairs agree too, at 64, 63.93, 127.99 and 256 Hz.)
- The four amplitude features, FD, correlation and the five rEEG features, to 2.2e-12 relative
  (the amplitude features bit for bit), per epoch, per channel (correlation has none) and in the
  summary, at eight sampling rates from 63.5 to 256 Hz, 63.93 Hz included. Your filter's design
  and filtered samples are recorded and checked in CI.
- With missing samples, your two rules: for the single-channel features an epoch with 20 % or
  more of its samples missing is left out (fewer than `int(n * 20 // 100)` of n must be missing),
  and the spectral features and FD are NaN for an epoch with any missing sample; for
  connectivity, one missing sample takes the pair out of that epoch. On the stored input with
  missing samples every non-IBI comparison passes, and 4,061 further values recorded from your
  package on three such inputs agree to 9.0e-15 relative (section 13).
- Flat channels and zero power (one zero channel, one constant channel, a zero channel in a pair,
  a zero pair, all channels zero): all 19 features agree with yours, at every level and without
  warnings (section 14).
- Pairs: the fork's pairs are your `infer_channel_pairs`'s on the 19 tested sets of labels without
  `_`; it also reads the fork's `_` labels, with your rules (point 4).
- Nondefault settings compared directly with your functions in step d (section 15): coherence
  without a threshold (`''` here, `'none'` in yours) to 3.3e-16 on 15 epochs; `spectral_diff` with
  one or two windows per epoch; rEEG range traces with `'hamm'`, `'hann'`, `'rect'` and `'bart'`
  windows of 2 to 128 samples (18 traces, to 1e-12 relative).
- The four IBI features, at 64 Hz: your detector and summaries, bundled with the numerical code
  unchanged (6a), agree with your package bit for bit on ten synthetic 64 Hz recordings (section
  16). Through `generate_all_features` (6b) each channel's whole recording is classified once and
  the summary is the median over the channels of the finite values, as in your `extract_features`;
  with one channel of bursts beside flat or empty ones, the summaries are your frozen values for
  that channel (section 17). Each channel's values are returned (`feats_per_epochs`) and equal your
  `extract_features` per-channel rows bit for bit on three synthetic recordings of 3 and 4
  channels: bursts at different rates, a gap, a flat and an empty channel (section 18).

All 170 stored comparisons with your package at its defaults pass, the 8 IBI summaries since step
6b; none is an expected failure, and the tests no longer have a mechanism for one (section 18).

**4. Decided and open.**

Decided with you (25 Nov):

- neural_eeg_features 0.6.1 is the reference.
- Its default settings are adopted.
- The order-21 filter with the Tukey taper is adopted (step 4, done: section 12).
- The burst detector is bundled (step 6): bundled with the author's permission (25 Nov), under
  BSD 3-Clause, credited to you (6a, done: section 16), and used for the IBI features at the
  defaults (6b, done: section 17).

Please confirm (open):

- Licence of the bundled burst detector (6a, section 16): each bundled module's header, the new
  `licenses/burst-detector.txt` and `NOTICE`, and the README carry the BSD 3-Clause notice with the
  line `Copyright (c) 2019, John M. O'Toole, University College Cork`, the one of the notice your
  package ships for the detector (`licenses/burst-detector.txt`). Please confirm the copyright line
  for the 0.6.1 additions, or give the line to use for your adaptations (the IBI summaries, the
  stored filters, the numeric and Higuchi code).

- Missing data: done (step 5, section 13). Your rules are the default, including no
  missing-data threshold for rEEG and channels without any sample kept as NaN. Please confirm.
- rEEG placement: the fork's tables have one row per ordinary epoch. Each rEEG value
  goes in the row of the epoch that starts with its window (or the last complete one
  before it), and the other rEEG rows are NaN. Two windows in one row are an error.
- Old behaviour kept: the old filter is selectable (`FILTER_RULE = 'original'`), and so is the
  old missing-data rule (`MISSING_DATA_RULE = 'original'` with `EPOCH_IGNORE_PRC_NANS = 50`).
  The original settings (`original_settings()` in the tests) restore the original NEURAL's
  settings, not its exact outputs: the corrections of definition in point 2 (the removed
  features, bias-corrected skewness and kurtosis, independent band bins, complete epochs only)
  still apply.
- Referential check: skipping it will be possible both as a NEURAL_py parameter and as
  an app setting.
- IBI (sections 16 and 17): the burst detector is bundled with its numerical code unchanged (6a),
  and the IBI features follow your code at the defaults (6b). They come with
  `MISSING_DATA_RULE = 'reference'`, not with a setting of their own; with `'original'` the old
  path stays (`main_IBI`, which needs the separate detector). They need exactly 64 Hz, as yours: at
  another rate a request with an IBI feature, a default call included, raises `ValueError` before
  anything is computed; the fork's preprocessing resamples to 64 Hz by default.
- Each channel's IBI values (wrap-up, section 18): the fork's tables have one row per ordinary
  epoch, and the IBI features have none, so each channel's values go in `feats_per_epochs` as
  channels x 1 x IBI columns, the whole recording as the one epoch (your per-channel rows), and
  `feats_median_ch`'s IBI columns stay NaN.
- Hops: one setting, `HOP_RULE`, selects your hop formulas and window count (default)
  or the original NEURAL's. Where missing samples leave the two channels of a pair
  different lengths, the shorter one counts; since step 5 that happens only with
  `MISSING_DATA_RULE = 'original'`.
- Runtime: with the settings adopted so far, the fork takes about 2.5 to 2.9 times as long as at
  the original settings, depending on recording length and machine (point 5; 4.4 to 4.7 times
  before your filter). Is that acceptable?
- Flat channels and pair labels (step c, section 14): your NaN for a zero denominator and your pair
  rules come with `MISSING_DATA_RULE = 'reference'`, not with a setting of their own; with
  `'original'` the old values (relative power 0, flatness infinity, entropy -0, edge frequency
  0 Hz) and the old pairs stay.
- Pair labels with `_`: the fork's montage writes `C3_O1`, which your `infer_channel_pairs` does
  not read (`-` only). The fork reads `_` too, with your rules; otherwise its default montage would
  have no pairs and the three connectivity features would be NaN.
- `channel_names` selects channels here (yours names every column): the names are checked as
  yours, and each must also be the label of exactly one channel, matched as written. The outputs
  keep the recording's channel order; connectivity uses the pairs among the selected channels.
- Entropy of a band with one bin is NaN, as yours (`power.size > 1`); it was -infinity.
- Correlation: the fork now uses your `envelope_correlation` formula (it differs from
  `scipy.stats.pearsonr` by at most 5.6e-16, without its warnings). With a constant channel in a
  pair, your filter leaves that channel at rounding level in most epochs, and the correlation there
  (yours and the fork's, equal bit for bit) is rounding noise rather than NaN: your check is a
  denominator of exactly 0. The fork follows you; a relative threshold would be your decision
  (section 14, "Review").
- Settings checks (step d, section 15): a setting is rejected before computing only where the
  calculation raises on a recording that exercises it (a valid hemisphere pair, non-flat signal),
  and then whatever the data, as yours; so some values your configuration rejects are
  accepted here (`coherence_zero_alpha` above 1 or NaN, a `qmax` of 6.5, an unknown
  `FILTER_REPLACE_ARTEFACTS` string); a `qmax` whose largest scale is above half the epoch is
  rejected (your package gives NaN there). The one exception is the surrogate threshold (`'surr'`):
  it failed whenever a surrogate threshold was computed, and otherwise returned NaN; it is rejected
  up front, rather than fixed, because it never produced a value.

**5. Practical effects at the new defaults.**

- Minimum recording length: 16 s, or 128 s when an rEEG feature is requested (a
  default call requests them).
- Sampling rate: exactly 64 Hz when an IBI feature is requested (a default call requests all four);
  any other rate raises `ValueError` before anything is computed. Resample first
  (`preprocessing_EEG.main_preprocessing`, `Fs_new=64`, the default), or leave IBI out.
- IBI runtime: the four IBI features at the defaults (plain Python, no Numba) take 3.1 s for 5 min
  of 8 channels at 64 Hz and 38.6 s for 60 min, about 4.8 s per channel-hour; one IBI feature takes
  as long as four. A default call takes about 1.44 times as long as the 19 other features alone
  (7.2 s and 88 s in the same runs). With Numba the detector is about 4 times as fast (section 17).
- Runtime: measured at the defaults after step 5, 2.7 times (5 min) and 2.6 times (60 min) that
  of the original settings, for the 19 features without IBI (after step 4: 2.8 and 2.6; after
  step d: 2.7 and 2.5, section 15; about 2.5 to 2.9 times overall, depending on recording length
  and machine; your missing-data rules change nothing measurable on recordings without gaps); your
  filter is
  faster than the per-epoch one (4.7 and 4.4 times with it, in the step-4 runs). Correlation
  needs more memory: 434 MB for 60 min, with the measuring harness's copy of the input (419 MB
  without; section 12).
- An epoch's values depend on the whole recording, as in your package: the taper scales the
  first and last 2.5 % (7.5 s of 5 min, 90 s of 60 min), and a gap changes the samples near
  it. A recording processed in pieces gives other values than the whole.
- Researchers will see more NaN epochs on recordings with gaps, because your rules leave out
  an epoch (spectral features, FD) or a pair (connectivity) with any missing sample, and an
  amplitude epoch from 20 % missing instead of 50 %: on the artefacts test recording, 35 of 72
  epochs instead of 16 for the spectral features, FD and connectivity, and 21 for the amplitude
  features (NEURAL's artefact removal marks the same samples in every channel, so every epoch
  that touches an artefact is affected). Channels left empty by artefact removal are now kept as
  NaN rows in `feats_per_epochs` (8 rows instead of 6 on the artefacts test recording).
- An infinite sample raises `ValueError` naming the channel when a feature that filters is
  requested; a band's lower edge must be above 0 Hz.
- A default call gives 59 columns, in the per-epoch table and in the summary: the same
  59 feature and band combinations as your default summary. The original NEURAL gives 98
  in its per-epoch table, which drops the 4 IBI columns, and 102 in its summary.
- At 1024.25 Hz and above, the four windowed spectral features, BSI and coherence need a longer
  FFT: set the spectral and the connectivity `n_fft`, as in your package. This is for requests
  without the IBI features: a default call, or any request with an IBI feature, needs exactly
  64 Hz (the sampling-rate point above).

**6. Release.** Before step 5, gaps in single channels could make connectivity, and so a default
call, fail (coherence from one missing sample at 64 Hz). With your rules, the default since 5b,
none of these fails; with `MISSING_DATA_RULE = 'original'` they still do, as before (section 13).
Our own plan: the app that uses the fork moves to this branch only after step 5 is reviewed and an
end-to-end test (synthetic EDF -> app -> feature CSV) passes in its CI. Flat channels, channel
selection and the pair labels are fixed in step c (section 14; with `MISSING_DATA_RULE =
'original'` flat channels and pairs as before). The settings are checked at the entry points since
step d (section 15). Step 6a changes no output (section 16); step 6b computes the IBI features with
the bundled detector at the defaults, at 64 Hz only (section 17). The committed app does not
request IBI, and its EDF upload resamples to 64 Hz; when it enables IBI, it should request the four
features in one call, and its per-channel table, the median over the epochs of `feats_per_epochs`,
then gets each channel's IBI values (section 18). For direct use of the library, one caveat stays
documented until it is fixed:
the validation of the input at the entry points (an infinite sample gives NaN spectral and FD
epochs, and an error in the features that filter).

## All changes

| # | Change | Before | After | Reason (reference `docs/definitions.md`) | Verification |
| --- | --- | --- | --- | --- | --- |
| 1 | Remove 7 features: `amplitude_total_power`, `amplitude_SD`, `rEEG_mean`, `rEEG_width`, `rEEG_SD`, `connectivity_coh_max`, `connectivity_coh_freqmax` | `FEATURE_SET_ALL` has 30 names (26 non-IBI); with the default bands, 102 feature columns; a default call's `feats_median_ch` has 98 columns (the non-IBI ones) | `FEATURE_SET_ALL` has the reference package's 23 names in the same order (19 non-IBI); 74 columns. `feats_median_ch` is still preallocated with at most 98 columns (`[:98]` unchanged; a non-IBI column past the 98th is added when its values are assigned, so every requested non-IBI column is kept, and only IBI columns past the 98th are not): the same explicit feature list gives the same columns; a default call gives 74 (28 removed-feature columns gone, the 4 always-NaN IBI columns now included). Requesting a removed name raises `ValueError` naming it, in `generate_all_features`, `main_amplitude`, `main_rEEG` and `main_connectivity`. Public functions `amplitude_total_power`, `amplitude_SD`, `rEEG_mean`, `rEEG_width`, `rEEG_SD` deleted; coherence max and max-frequency branches removed | "Version changes and validation limits" (0.2 removes the two coherence features, 0.3 the two amplitude features, 0.4 `rEEG_mean`, 0.5 `rEEG_width` and `rEEG_SD`; requesting a removed name raises `ValueError`); "Deliberate settings and feature-selection differences" (the seven names deliberately removed; 23 remain); "Feature catalogue" (the amplitude pair removed as largely redundant measures of band energy) | Exact comparison with the previous code (commit dc272ea) on all test cases, with the same explicit feature lists: 16,299 values, 0 differ, same columns (details below). Regression tests against `tests/data/` (removed features skipped): all pass, 0 values outside tolerance. New `tests/test_removed_features.py`: each removed name raises `ValueError`; `FEATURE_SET_ALL` equals the reference package's `ALL_FEATURES` and the removed names equal those in its `docs/definitions.md`; `feats_median_ch` keeps all columns of a request with fewer than 98 columns, as before (73 for all features except FD; 4 with empty rEEG bands and `spectral_power` only; 74 for the default call, including the 4 always-NaN IBI columns) |
| 2 | `amplitude_skew` and `amplitude_kurtosis`: bias-corrected moments, as in the reference package | Biased moments: `abs(scipy.stats.skew(x, nan_policy="omit"))` and `scipy.stats.kurtosis(x, fisher=False)` (Pearson). `main_amplitude` removed NaN first; called directly, kurtosis gave NaN for NaN and both gave NaN for +/-inf. No explicit rule for short input: 2 values gave skewness 0 and kurtosis 1, 3 values gave a kurtosis. Constant input: NaN from scipy's own check | `abs(scipy.stats.skew(x, bias=False))` and `scipy.stats.kurtosis(x, fisher=False, bias=False)` (Pearson) on the finite values only (NaN and +/-inf ignored). NaN for fewer than 3 (skewness) or 4 (kurtosis) values, and for constant values (range not above eps * max(1, max abs value)), as in the reference package's `amplitude.py`. In the test data every value rose slightly (skewness +0.04-0.06 %, kurtosis +0.04-0.16 %). The skewness magnitude always increases with the correction (factor sqrt(n(n-1))/(n-2), +0.037 % for a full 64 s epoch, n = 4096), unless it is 0; the kurtosis usually does for EEG-like data but can decrease for very flat signals (4096 alternating -1/+1 values: 1.0 becomes 0.99902). No other output changes | "Skewness and kurtosis: correction to the earlier audit" (the reference package uses `bias=False`, and `fisher=False` for Pearson kurtosis; the older NEURAL Python port uses biased moments; example `[-2, -1, 0, 1, 2]`: kurtosis 1.8, original 1.7); "Feature catalogue" (absolute bias-corrected skewness; bias-corrected Pearson kurtosis, not excess kurtosis) | Same arrays through the reference package's `amplitude_features()` (in its own environment) and this repository's functions: 488 arrays (456 real band-filtered epochs of the synthetic test recordings, 32 synthetic edge cases), every finite value exactly equal (max abs and rel difference 0), NaN in the same places (skewness 10, kurtosis 12). Exact comparison with the previous code (commit 2bd0742) on all test cases: 15,070 values of other features, 0 differ; of each moment's 748 values, 684 changed, 64 NaN in both. Regression tests against the new reference section `with_neural_eeg_features_0.6.1_moments` and the original: all pass, difference 0. New `tests/test_amplitude_moments.py` (closed-form formulas, the reference package's example, short, constant, NaN and +/-inf inputs) |
| 3 | Band bins: each frequency band an independent closed interval (new `spectral_features.band_bins`), in all six band loops (`spectral_power`, `spectral_flatness`, `spectral_entropy`, `spectral_diff`, `connectivity_BSI`, `connectivity_coh`) and the total band of `gen_spectrum` (relative power, `spectral_edge_frequency`) | Chained rule, as in MATLAB NEURAL: the first band from `ceil(low * f)` to `floor(high * f)` (f = FFT bins per Hz); each later band from the previous band's last bin to `floor(high * f)`; indices clipped to [0, Nyquist], so a band above Nyquist repeated the Nyquist bin; no roundoff allowance. When an edge lay between bins, the later band also took the bin below its lower edge; gaps between disjoint bands were filled | Each band: bins `ceil(low * N / Fs)` to `floor(high * N / Fs)`, inclusive, independently of the other bands, with two floating-point steps allowed at each edge, at most the Nyquist bin (the reference package's `spectral.band_slice`). **This departs from MATLAB NEURAL's chained rule.** For bands that are not empty and not clipped at 0 or Nyquist, with no edge within about two floating-point steps of a bin, the two rules select the same bins exactly when, for every band after the first, `ceil(low * N / Fs)` equals the previous band's `floor(high * N / Fs)` (the two edges fall within the same bin step; usually one shared edge exactly on a bin); the first band's lower edge and the last band's upper edge do not matter. Exceptions: a band left empty under both rules can agree although the equation fails, and an edge within about two floating-point steps of a bin can agree or differ because of the two-step allowance. At 64 Hz with the default bands and windows this holds for every window-based spectrum; disjoint bands never satisfy it, and a non-integer sampling rate can break it for the default bands (63.93 Hz, 2 s window: theta started at bin 7, now 8). A band that a feature uses whose upper edge is not above its lower edge, or not below the Nyquist frequency, raises `ValueError` naming the band; a band with no bin gives NaN without warnings (details below). In the test data only `spectral_power` and `spectral_relative_power` change, and only in epochs that contain NaN (the periodogram is shortened by NaN removal): in the artefacts recording 108 of 168 values per feature, by up to 3.5 % (median 0.15 %), all lower; summary per band up to -0.42 % (`spectral_power`, theta) and -2.4 % (`spectral_relative_power`, theta); delta unchanged. The clean recording is unchanged | The reference package's `docs/definitions.md` documents independent closed intervals as the intended definition: "Feature conventions retained from version 0.1" (each band uses bins from `ceil(low * N / fs)` through `floor(high * N / fs)`, inclusive, with two floating-point steps for roundoff; shared boundary bins; a 4 Hz tone in a 16-second epoch at 98 Hz contributes bin 64 to both delta and theta). "NEURAL Python and MATLAB spectral comparison" (band bins: independent closed intervals in the reference package, chained in NEURAL Python and MATLAB; the chained loops can include a bin below the band's lower limit and fill gaps between disjoint bands). "Spectral details beyond the equations" (the paper's band sums include both endpoints; independent closed intervals follow that interpretation) | (a) `band_bins` against the reference package's `band_slice`: 61,864 band/length/rate cases (3,864 on and off the bin grid, 4,000 random off-grid bands, 54,000 edges within 4 floating-point steps of a bin; the two-step allowance changes the bins in over 21,000 of them): 0 differences. (b) `spectral_power` and `spectral_relative_power` against its `spectral_features()` on 38 NaN-free arrays (off-grid and on-grid lengths at 64 and 100 Hz; default, preterm, off-grid and disjoint bands; 1,140 values): max abs difference 1.7e-13, max rel 3.2e-15, 422 exactly equal (the previous rule: up to 6 % with preterm bands, and far more where an edge bin carried a strong component). (c) Exact comparison with the previous code (commit bac1c62) on all test cases: only `spectral_power` and `spectral_relative_power` change (342 of the 16,566 values compared, all lower; every other value is identical), only in epochs that contain NaN; the clean recording's 21 outputs are byte-identical. Regression tests against the new reference section `with_neural_eeg_features_0.6.1_band_bins` and the original: all pass, difference 0. New `tests/test_band_bins.py`: the rule; `ValueError` for inverted, above-Nyquist and partly above-Nyquist bands and total bands, in each feature that uses the band; NaN without warnings for bands and total bands with no bin, and for coherence also with one 8 s window or an all-zero input; each feature checks only the bands it uses (the edge frequency needs no `freq_bands`, 27.5 Hz as before on the test signal); the exact FFT length in coherence (float16 sampling rate); the condition under which the two rules agree (3,000 seeded random draws); and, for every setting read from the stored reference files, identical values of the six other bin-based features under both rules |
| 4 | Complete epochs only (`generate_all_features.overlap_epochs`, `epoch_count`, `get_max_num_epochs`) | `ceil((N - (L_epoch - L_hop)) / L_hop)` epochs, at least 1: a final epoch padded with NaN whenever the recording did not end on an epoch boundary (at 50 % overlap the padding alone stayed below the 50 % NaN threshold, so it was kept unless NaN already in the signal brought its NaN share to 50 % or more: the rule skipped an epoch whose NaN share reached or exceeded 50 %); a recording shorter than one epoch gave one padded epoch (values if more than half of it was data, else NaN) | `(N - L_epoch) // L_hop + 1` complete epochs, no padding; the rows of `feats_median_ch` always equal the epochs. A recording shorter than one epoch raises `ValueError` naming both lengths when an epoch-based feature is requested, before any feature is computed; IBI-only and empty requests return (0 rows). The hop, the 50 % NaN rule and the windows within an epoch are unchanged. In the test data the complete epochs are bit-identical and only the padded epoch is dropped (300 s: 9 to 8 epochs); the summaries of 18 of 19 features change, by up to 15.7 % (clean) and 42.9 % (artefacts) at 300 s, because there are only 9 epochs; with the same generator up to 3.9 % / 3.7 % at 30 min and 1.4 % / 2.1 % at 60 min | The reference package's `docs/definitions.md`, "Missing data and recording boundaries": "Ordinary epochs are complete windows only: trailing incomplete data do not create an additional epoch. A recording shorter than one ordinary epoch raises `ValueError` when ordinary features are requested." "Version changes and validation limits": version 0.1's "... padded ordinary final epochs are replaced by the processing defaults above". Its README: "Shorter recordings raise `ValueError`; incomplete trailing windows are discarded." | (a) The reference package on identical preprocessed arrays (clean 300 s test recording) at NEURAL_py-like settings: `spectral_diff` agrees to 4.7e-16 relative per band, 1.1e-15 per channel and 2.2e-15 per channel and epoch (256 values); before, -8.4 % to +10.1 % per band. (b) Exact comparison with commit 90543fc on all test cases: 80 per-epoch arrays lose exactly the final epoch, every kept epoch bit-identical; the window, read-only and few-channel connectivity outputs are unchanged; IBI outputs unchanged (NaN on these signals). (c) Recording lengths L - 1, L, L + H - 1, L + H and L + 3H at 64, 256 and 63.93 Hz. Regression tests against the new section `with_neural_eeg_features_0.6.1_complete_epochs` and the original: all pass; a guard checks that the section equals the earlier values on the complete epochs. New `tests/test_complete_epochs.py` |
| 5 | Settings can be passed to `generate_all_features` (`params`), and the tests pass the original NEURAL's settings explicitly; prepares the adoption of the reference package's default settings. No output change | `generate_all_features` took no settings: it and every feature function it called made their own `NEURAL_parameters()`, so other settings needed an edited `NEURAL_parameters.py` (or a replaced function). The tests used the defaults, which equal the original's settings | `generate_all_features(data, save_p_l=None, channel_names=None, feat_set=None, params=None)`: `None` as before; otherwise `params` is checked (`NEURAL_parameters.check_parameters`: the structure of `NEURAL_parameters()`, `ValueError` naming each problem, before anything is computed), copied and never changed, and every feature call gets its own copy of its group's settings. `size_feature` also takes `params`. Not read from `params` (as before, not read by `generate_all_features`): the preprocessing settings, and the top-level `FREQ_BANDS` and `FILTER_REPLACE_ARTEFACTS` (each group has its own). Column names: a single band `[[low, high]]` now works (it failed with `IndexError`), distinct bands get distinct names (fractional edges were cut to integers, so `[0.5, 4.1]` and `[0.5, 4.9]` shared one name and value), the same band twice raises `ValueError`, and a given `feat_set` decides the columns (a feature missing from `FEATURE_SET_ALL` failed), while a name that is not one of the 23 supported features raises `ValueError` after the input is loaded and its channels screened, before any feature is computed (`check_requested_features`); every default column name is unchanged, and all three faults also occur on the previous code with an edited `NEURAL_parameters()` (section 5). `tests/neural_outputs.py` writes out the original's settings (`original_settings()`), which the regression tests, the edge cases, the sensitivity experiment and the unit tests with recorded values pass explicitly | The reference package's configuration is explicit too (`FeatureConfig`, passed as `config` to `extract_features`); the regression tests must keep checking the original's settings once the defaults are the reference package's (step 3, settings) | (a) Exact comparison with commit c205097 on every stored case (52, incl. the default call with IBI): every output of all 48 `generate_all_features` calls (336,614 numbers, 2,451 other values), the helpers' results, the printed text (31,495 characters) and the 130 warnings are identical with `params=None` and with the original settings passed; only the line numbers of 16 warnings raised in `generate_all_features.py` moved (+51 lines: the new docstrings and helpers). (b) `original_settings()` equals the original's `NEURAL_parameters()` (its `FEATURE_SET_ALL` less the 7 removed names), in its own environment and in the 2020 environment. (c) `make_reference.py`, unchanged, run with the original through the changed test helpers: all five reference files byte-identical to the committed ones. New `tests/test_params.py` (114 tests, one a strict expected failure): each setting read by `generate_all_features` and the five feature groups reaches its feature (values equal to the feature function's with the same settings, and different from the defaults); `params` unchanged by a call; calls with different settings independent; bad `params` raise `ValueError` naming the setting; the 74 default column names, one-band lists and arrays, fractional and repeated bands, `feat_set` against `FEATURE_SET_ALL`, and unknown feature names |
| 6 | Fixtures from the reference package at its default settings, and tests comparing this NEURAL at its defaults with them. No output change | No comparison with the reference package in the tests (only one-off comparisons, reported here) | `tests/data/reference_neural_eeg_features_0.6.1.json` (963,387 bytes): the reference package's summary, per-channel and per-epoch values at its defaults, `FeatureConfig()`, for three synthetic inputs (64 Hz 300 s; 256 Hz 128 s, no IBI; 64 Hz 192 s with NaN runs), with their provenance. Made once by `tests/make_reference_neural_eeg_features.py` in the reference package's environment; the tests need only the file. `tests/test_neural_eeg_features_defaults.py` compares each feature per input and level (summary, per channel, per epoch by start time) within the regression tolerance; each comparison that could not pass yet was a strict expected failure naming the change that would make it pass (none since step 6b; the mechanism was removed in the wrap-up, row 18) | Step 3 adopts the reference package's defaults, and steps 4-6 its filters, missing-data rules and burst detector; the fixtures check each of these changes against the reference package itself, in CI, without it | The generator stops unless the imported package is 0.6.1 with 15 pinned module files (SHA-256); run twice, it wrote byte-identical files, and left the reference package's folder unchanged. At this commit: 7 tests pass (provenance, inputs rebuilt bit for bit, NEURAL's channel pairs, the stored settings are the reference defaults); all 170 comparisons are expected failures. Checked that the comparisons can pass: with 16 s / 75 % epochs set in memory (what 3d changes), `spectral_power` and `spectral_relative_power` agree at all three levels on both inputs without NaN, and every other comparison still fails for its stated reason (section 6) |
| 7 | rEEG at the reference package's defaults: one 1-20 Hz band, its own 128 s / 50 % summary windows, values placed by start time, a 128 s minimum; log-linear scaling fixed. **Default rEEG values change** | rEEG on the ordinary epochs (64 s / 50 %), four bands (20 columns), no minimum beyond one epoch; `APPLY_LOG_LINEAR_SCALE` never changed a value (inverted condition, also in the original) | `params['rEEG']['freq_bands'] = [1, 20]`; new `params['rEEG']['EPOCH_LENGTH'] = 128`, `['EPOCH_OVERLAP'] = 50` (both None: the ordinary epochs, the original behaviour); windows as the reference package's (`reeg_windows`); each window's value in the row of the ordinary epoch starting with it, else of the last one before it, other rows NaN, `ValueError` if windows share a row (`reeg_window_rows`); `ValueError` for a length not above 0 s or an overlap outside 0-99 % (`check_reeg_window_settings`), and below one rEEG window when an rEEG feature is requested, before any feature is computed; log-linear scaling `50 * log(range) / log(50)` above 50. Default call: 59 columns (was 74) | "Processing defaults" (rEEG band: single `narrow_wide` 1-20 Hz; rEEG summaries: independent 128 s windows, 50 % overlap); "Missing data and recording boundaries" (overlapping rEEG summaries require one complete summary window, else `ValueError`); `reeg.py` 80-109 and 36-38; `config.py` 141-143, 228; `extraction.py` 169-174 | (a) With the original settings passed, every stored case identical to commit 8dedbb0 (52 cases, all outputs, columns, printed text; the same warning statements, at shifted line numbers). (b) Windows equal to the reference package's on 28 lengths at 64, 256 and 63.93 Hz (127.99 s, 128 s and one sample less, + one step - 1, + one step, 300 s, 300.5 s, 1000 s, 3600 s): starts, lengths, counts, minimum length; and 8 cases at 0 % overlap. (c) With the reference's whole-recording filter emulated, all 15 rEEG comparisons of each input pass; without it they are expected failures needing step 4 (on these inputs; section 7). (d) Log-linear traces bit-identical to the reference's on 6 arrays below, at and above 50, mixed, with a NaN window. New `tests/test_reeg_windows.py` (74 tests) |
| 8 | Ordinary epochs at the reference package's defaults: 16 s with 75 % overlap; their settings, and the overlap of rEEG's range windows, are checked. **Every default value computed on the ordinary epochs changes** | `params['EPOCH_LENGTH'] = 64` s, `['EPOCH_OVERLAP'] = 50` %: one row every 32 s (300 s: 8 rows; 60 min: 111), minimum recording 64 s (128 s with rEEG). Unusable lengths and overlaps failed with `ZeroDivisionError`, `OverflowError` or an unrelated message, or were accepted (an overlap of -50 % left gaps between the epochs) | `16` s and `75` %: one row every 4 s (300 s: 72 rows; 60 min: 897), minimum recording 16 s (128 s with rEEG and for a default call, as before); rEEG values in rows 0, 16, 32 of 72 (were 0, 2, 4 of 8), their values unchanged. `EPOCH_LENGTH` must be finite, above 0 s and at least two samples, `EPOCH_OVERLAP` from 0 to 99 % (`check_epoch_settings`, every request), and `params['rEEG']['overlap']` from 0 to 99 % when an rEEG feature is requested; else `ValueError` naming the setting, before any window arithmetic. Runtime relative to the original settings was 3.8–4.2× for 300 s and 3.4–4.6× for 60 min (section 8) | "Processing defaults" (ordinary epochs: 16 s, 75 % overlap); `config.py` 223-224; accepted values: `config.py` 65-89 and 246, `extraction.py` 203-206 | (a) With the original settings passed, every stored case identical to commit cf7d939 (52 cases, 48 calls, 336,614 numbers). (b) Epochs (starts, lengths, counts) equal to the reference package's `_epochs` on 54 recording lengths at 64, 100, 256, 63.93, 64.1 and 127.99 Hz (7,405 epochs), and both raise on 18 shorter ones. (c) `spectral_power` and `spectral_relative_power` now match the reference fixtures on both inputs without NaN, at all three levels (12 comparisons). (d) With the reference package set to NEURAL's 2 s Hamming windows, all 6 spectral features agree with it (at most 3e-15 relative at 64 and 256 Hz). (e) Accepted and rejected values equal to the reference's. New `tests/test_epoch_settings.py` (137 tests) |
| 9 | Spectral windows at the reference package's defaults: 4 s Blackman-Harris windows, 75 % overlap, padded to a 4096-point FFT. **Default `spectral_flatness`, `spectral_entropy`, `spectral_diff` and `spectral_edge_frequency` values change** | `params['spectral']`: `L_window = 2` s, `window_type = 'hamm'`, `overlap = 50` %; the FFT as long as the window | `4` s, `'blackmanharris'`, `75` %; new `n_fft = 4096`: each window padded with zeros to that length (None: the window's length, the original behaviour). Which spectrum each feature uses is unchanged: the periodogram of the epoch, never windowed or padded, for power and relative power. `n_fft` must be None or a whole number of at least 2 that covers the window of the features that use one; else `ValueError` naming it, before any feature is computed, e.g. for the defaults at 1024.25 Hz or more. Runtime relative to the original settings: 4.4× for 300 s and 4.0× for 60 min (3d in the same runs: 3.8× and 3.5×; section 9). At non-integer rates such as 63.93 Hz the hop still differed from the reference package's (fixed in row 10) | "Processing defaults" (spectral windows); `config.py` 121-124 and 92-94; `spectral.py` 50-52 and 64 (FFT length), 130, 144 and 174 (which spectrum) | (a) With the original settings passed, every stored case identical to commit 5e5d4da (52 cases, 48 calls, 336,614 numbers); at the defaults, every other feature identical. (b) The 24 comparisons of these four features with the reference fixtures on both inputs without NaN now pass, the 12 of 3d still do, and one more passes by coincidence (section 9). (c) On 13 identical arrays at 64 to 1024 Hz the six spectral features agree with the reference package to 3.8e-15 relative on EEG-like signals and 3.4e-14 on random walks, wherever the hops are equal; with its hop put in place in memory, also at 63.93, 127.99 and 255.9 Hz (the random walk at 63.93 Hz to 1.4e-13). (d) The largest relative difference from the stored fixture is 3.8e-15, and stays below 1e-13 with other FFT algorithms, CPU features, library versions and perturbed inputs (tolerance 1e-9). New `tests/test_spectral_windows.py` (224 tests) |
| 10 | Hops between windows by the reference package's formulas, for every kind of window, and the actual number of windows in the analytic coherence threshold; new setting `params['HOP_RULE']`. **Default `connectivity_BSI` and `connectivity_coh_mean` change at every rate, and the four windowed spectral features at some non-integer rates** | `utils.gen_epoch_window`: `ceil((L - 1) * ((100 - overlap) / 100))` for a spectrum (so Bartlett windows overlapped by one sample), else `ceil(b * ((100 - overlap) / 100))`, b = L, L - 1 ('hamm') or L + 1 ('hann'). Coherence threshold: the nominal number of windows, `floor(len(x1) / (Fs * L_window))`, dividing by zero for one | `params['HOP_RULE'] = 'reference'` (default): epochs `size - int(size * overlap // 100)`; spectral and connectivity windows `max(1, int(size - size * overlap / 100))`; rEEG's range windows `max(1, int(np.ceil(base * (1 - overlap / 100))))`. Threshold from `(n - size) // hop + 1` windows, n the samples of the shorter channel; fewer than 2: the pair is NaN. `'original'`: exactly as before. With `'reference'`, window lengths below two samples and overlaps outside 0-99 % raise `ValueError` naming the setting | `extraction.py` 210; `spectral.py` 37-39; `connectivity.py` 103-108; `_numeric.py` 77-83; limits: `config.py` 85-87, `extraction.py` 161-167 | (a) Hops equal to the reference package's functions in 1,094,270 comparisons, and epoch starts and frame counts in 2,368 cases. (b) At the defaults all six spectral features now agree with it to 3.8e-15 relative at 10 rates (63.93 Hz: was up to 10 % in a summary), and, with its Bartlett windows set as here, BSI and coherence to 1.2e-15. (c) `'original'`: every stored case identical to commit 49b6374 (52 cases, 336,614 numbers), and 682 further feature outputs at 10 rates and with NaN, warnings included. (d) At the defaults only the features above change. New `tests/test_hops.py` (391 tests) |
| 11 | Connectivity windows at the reference package's defaults: the Welch PSD of 4 s Blackman-Harris windows with 75 % overlap, padded to a 4096-point FFT, and the analytic coherence threshold with it. **Default `connectivity_BSI` and `connectivity_coh_mean` values change** | `params['connectivity']`: `method = 'bartlett-PSD'`, `L_window = 8` s, `window_type = 'hamm'` and `overlap = 75` % (both unused by Bartlett); the FFT as long as the window. Two windows in a 16 s epoch: a threshold of 0.95. With the Welch PSD and the analytic threshold `connectivity_coh` switched to Bartlett, with a warning that failed from the second epoch on (`Feature function not found`) | `'PSD'`, `4` s, `'blackmanharris'`, `75` %; new `n_fft = 4096` (None: the window's length, the original behaviour), with the limits of the spectral one. No switch: the threshold works with both PSDs. 13 windows in a 16 s epoch, a threshold of 0.2209, at 64 and at 63.93 Hz. `coherence_window_count` converts NumPy numbers (`np.uint16(511)` gave 128 instead of 0). Runtime relative to the original settings: 4.7× for 300 s and 4.1× for 60 min. Before step 5, missing samples in one channel of a pair made coherence fail (section 8); since 5b only with `MISSING_DATA_RULE = 'original'` (section 13) | "Processing defaults" (connectivity spectra; coherence significance; "a 16-second epoch contains 13 four-second windows"); `config.py` 178-182 and 92-94; `connectivity.py` 58-69, 102-108 and 160-166; `spectral.py` 50-52 and 64 | (a) With the original settings passed, every stored case identical to commit 93e4228 (62 outputs, 59 `generate_all_features` calls), and 205 further outputs at ten rates; with the former connectivity defaults passed, 84 outputs identical to its defaults. (b) The 8 comparisons with the reference fixtures on both inputs without NaN now pass, the earlier 37 still do. On 22 arrays without NaN at 15 rates BSI and coherence agree with the reference package to 1.1e-15 relative on EEG-like signals and noise and 1.8e-14 on random walks. (c) At the defaults the other 17 non-IBI features, and IBI, identical to commit 93e4228. New `tests/test_connectivity_windows.py` (153 tests) |
| 12 | The reference package's feature filter for the amplitude features, FD, `connectivity_corr` and rEEG: each channel's whole recording, NaN set to 0, a Tukey taper (alpha 0.05), an order-21 Butterworth band-pass in second-order sections forwards and backwards, NaN restored; the epochs cut from it; new setting `params['FILTER_RULE']` (4b; default since 4c). **Default values of these 11 features change** | Each epoch (or rEEG window) filtered on its own: order-5 low-pass then high-pass in (b, a) form (`utils.filter_butterworth_withnans`), NaN filled as `FILTER_REPLACE_ARTEFACTS` says, then NaN again | `'reference'` (default): `utils.bandpass_recording`, once per channel and band per call (`generate_all_features.RecordingFilters`), the epochs cut by the same code as the raw ones; the feature functions take the filtered samples (`filtered`), or filter the array they are given. An epoch's values depend on the whole recording (the taper scales the first and last 2.5 %). Lower band edge above 0 Hz, more than 129 samples, no infinite sample; else `ValueError` naming the band or channel. `FILTER_REPLACE_ARTEFACTS` has no effect. `'original'`: exactly as before. Runtime relative to the original settings: 2.8× for 300 s and 2.6× for 60 min (4.7× and 4.4× before, in the same runs); `connectivity_corr` needs more memory (section 12) | "Feature filters" (definitions 58, 106-109, 274, 569-571, 768); `_numeric.py` 124-138; `extraction.py` 50-64, 104-107, 241-256, 290-304, 329-331 | (a) With the original settings passed, every stored case identical to commit 5ba4bbd (246 calls, printed text and warnings included). (b) At the defaults the other 8 non-IBI features and IBI identical (492 calls). (c) On identical arrays at 8 rates from 63.5 to 256 Hz, 63.93 Hz included, all 120,048 values of the 11 features within the tolerance of the reference package's (at most 2.2e-12 relative); 125 of the 170 fixture comparisons pass, 19 of 23 features match on the tested recordings without missing samples (since 5b also with them: 162 of 170, section 13). (d) The filter design and filtered samples recorded from the reference package, checked in CI. New `tests/test_feature_filter.py` (235 tests) |
| 13 | The reference package's missing-data rules: new setting `params['MISSING_DATA_RULE']` (5a), the default since 5b with `EPOCH_IGNORE_PRC_NANS = 20`. **Default values change on recordings with missing samples**; without missing samples, and with `'original'` and 50, no output changes | An epoch (or rEEG window) is used by every feature, connectivity included (all its channels together), if less than `EPOCH_IGNORE_PRC_NANS` percent (50) of its samples are NaN; the features leave the NaN out; `feats_median_ch` and `feats_median_all` take `np.median` (a NaN there gives NaN); channels without any sample are dropped | `'reference'` (the default since 5b, with `EPOCH_IGNORE_PRC_NANS` 20, the reference package's `max_nan_percent`; was `'original'` and 50): an ordinary epoch is used by the spectral, FD and amplitude features if fewer than `int(n * EPOCH_IGNORE_PRC_NANS // 100)` of its n raw samples are missing (always with none, never with all; the threshold from 0 to 100, else `ValueError`); the six spectral features and FD NaN for an epoch with any non-finite sample; amplitude on the finite samples (the envelope SD of one sample 0); connectivity without threshold, each pair with a non-finite sample in the epoch left out (NaN if none is left); rEEG without threshold, its summaries of the finite ranges; every median of the finite values only, so `feat_st` equals `feats_median_all`; channels without any sample kept (NaN); an epoch, rEEG window or channel without any finite sample NaN before anything is filtered. `'original'`: exactly as before (`original_settings()` sets it, with 50). A group's dictionary without the key means `'reference'`. The settings are checked once, up front, as in the reference package, never per epoch: one pure check (`utils.check_feature_settings`: the bands, used window names, hop rule, `SEF` and rEEG's log-scale switch of each feature, rejected only where the calculation on a complete recording rejects them) before any epoch is cut, and before each feature function's NaN shortcut | "Missing data and recording boundaries" (definitions 104-125); `extraction.py` 197-200 (`_usable`), 230, 292-296, 387, 405; `spectral.py` 124; `fractal.py` 34, 53; `reeg.py` 43; `_numeric.py` 42-67; `config.py` 225, 247 | HEAD and 5a identical on 1,120 `generate_all_features` calls (900,612 values; outputs, errors, warnings, printed text) and 114 direct calls. With `'reference'`: 4,061 values recorded from the reference package on three inputs, 0 differ (largest 9.0e-15 relative); the 54 non-IBI fixture comparisons of the input with missing samples pass, the 37 that were expected failures at the default included; without missing samples both rules give bit-identical outputs. Parity on 1,110 cases (214 settings covering every settings key each feature's calculation reads, their features, both filter rules): rejected up front exactly when the calculation on a complete recording rejects (the step-d1 settings never by the new check); a direct call on missing samples exactly as on complete ones (1,748 comparisons). 33 planted faults each fail named tests. New `tests/test_missing_data.py` (section 13). 5b (the default): without `params` identical to `'reference'` and 20 passed (160 calls, 4,648 direct calls, 8 synthetic recordings with gaps below, at and above the limit); with the original settings and the 5a defaults identical to 5a (320 calls, 9,296 direct calls); 162 of the 170 fixture comparisons pass, the 8 IBI summaries are strict expected failures (step 6); runtime unchanged (2.7× and 2.6× the original settings); 4 planted faults fail named tests |
| 14 | Flat channels and zero power, `channel_names` and pair labels (step c, the audit's items 6 and 7). **Default values change on recordings with a flat channel or zero power, and for labels that now pair differently** | A zero denominator gave 0 (relative power, also of a constant channel), infinity (flatness; Katz FD; coherence where the product of the spectra underflows), -0 or, for a band of one bin, -infinity (entropy), 0 Hz (edge frequency), or NaN with numpy's or scipy's warnings (`spectral_diff`, Higuchi FD, BSI, correlation). `channel_names` failed for any list (pandas `KeyError`) or array. Pairs by `channel_hemisphere_pairs`: case-sensitive on the right side, digits read one by one (11 -> 22), other separators accepted, `ValueError` for a label with odd and even numbers (F10, C3-C4) | With `MISSING_DATA_RULE = 'reference'` (the default): NaN where the reference package's denominator is 0, without warnings (`NEURAL_parameters.undefined_as_nan`; `fd_higuchi` and `fd_katz` called directly unchanged); the pairs of `connectivity_features.infer_channel_pairs`, the reference package's rules, also with `_`. The correlation by the reference package's formula, without warnings. With either rule, `generate_all_features.select_channels`: the named channels, in the recording's order; `ValueError` for one string, a name that is not a nonempty string, a name twice without case, a name that is not the label of exactly one channel. `'original'`: every output as before | `_numeric.py` 62-65 (`divide`); `spectral.py` 141, 147, 153, 165, 190-191; `fractal.py` 46, 59; `amplitude.py` 28-36; `reeg.py` 72, 75; `connectivity.py` 13-38, 48-50, 71-76, 204-209; `extraction.py` 109-116 | (a) Five recordings with flat channels: all 270 comparisons with the reference package agree, without warnings (before, 42 differed and 8 features warned). (b) 26 sets of labels: the reference package's pairs, except the 7 sets with `_` (deliberate). (c) With the original settings every output, error, warning and printed text identical to 5b (18 recordings, 362 calls and 4,510 direct calls); at the defaults only the flat and relabelled recordings change, and since the review `connectivity_corr` by rounding (at most 3.3e-16). (d) 35 planted faults each fail named tests. (e) Suite: 4,727 passed, 8 strict expected failures (IBI); 162 of the 170 fixture comparisons pass. New `tests/test_flat_channels.py` and `tests/test_channel_labels.py` (5 tests each) |
| 15 | Settings checks before computing with either missing-data rule, error messages that name the failure, and two parity fixes for nondefault windows (step d: the audit's settings validation and the step-d1 list of section 13; `spectral_diff` with one window; rEEG's Hamming end weights). **No output changes at the defaults or with the original settings** | 5a checked the bands, window names, `SEF` and rEEG's log-scale switch, with `'reference'` only; the methods, `qmax`, the coherence threshold, `FILTER_REPLACE_ARTEFACTS`, the original filter's amplitude band layout and the windows with `HOP_RULE = 'original'` failed in the calculation (mostly as "Feature function not found"), or gave NaN on missing samples. `coherence_zero_level = ''` failed wherever a coherence was computed (NaN where none was: no band with an FFT bin, no pair). Every error of a feature's calculation read "Feature function not found". With one spectral window per epoch `spectral_diff` warned "Mean of empty slice"; the reference hop branch halved a `'hamm'` range window's end weights for 2 and 3 samples | `utils.check_calculation_settings` (with `'reference'` inside `check_feature_settings`, with `'original'` through `check_original_rule_settings`): each of these settings rejected before any epoch, with a `ValueError` naming it and the values it accepts, exactly where the calculation raises on a recording that exercises it (a valid hemisphere pair, non-flat signal), and then whatever the data (also with no pair or flat channels), except `'surr'`, rejected whatever the recording (it never produced a value: an `IndexError` wherever a surrogate threshold was computed, else NaN); `''` no threshold; `coherence_zero_alpha` a single real number. `ValueError("Feature <name> failed: <error type>: <message>")` raised from the error (`utils.feature_error`), also for an empty message. With `'reference'`: `spectral_diff` NaN without a warning for fewer than two windows; with `HOP_RULE = 'reference'`, the end weights of a `'hamm'` rEEG range window halved for an odd number of samples (ordinary epochs unchanged) | `config.py` (the configuration's checks); `connectivity.py` 64-65, 88-125 (`'none'`); `spectral.py` 173-195; `reeg.py` 19-27 | With step c: at the defaults identical (385,791 values; outputs, errors, warnings, printed text); with the original settings every output identical (74,816 values), 38 of the 57 errors with the new message, same type and cause. Of 1,624 runs with the settings checked since step d, 480 change: an earlier `ValueError` naming the setting (440), the new message (24), `''` computing (8), `spectral_diff` with one window NaN without the warning (8). With the reference package: `''` and `'none'` to 3.3e-16 (15 epochs); `spectral_diff` with one and two windows; 18 range traces to 1e-12 relative. Parity on 1,746 cases (262 settings), on a recording that exercises each setting (a valid hemisphere pair, non-flat signal), with every settings check bypassed in the calculation; the d1 list is empty. 62 planted faults each fail named tests. Suite: 5,734 passed, 8 strict expected failures (IBI); 162 of the 170 fixture comparisons pass |
| 16 | The reference package's burst detector and IBI summaries bundled, private (step 6a; used from step 6b, row 17), bundled with the author's permission (25 Nov). **No output changes** | `IBI_features.main_IBI` needs the separate py_burst_detector package at a placeholder path; without it it prints that the detector is missing and every IBI feature is NaN (the 8 IBI comparisons are strict expected failures). No `NOTICE`, no `licenses/` | `src/NEURAL_py_EEG/_burst_detector/`: `detect_bursts` (64 Hz only) and `compute_ibi_features` of 0.6.1 with their stored filters (`_resources/detector_filters.json`, `_resources/ellip_filters.npz`, byte for byte, package data read with `importlib.resources`); numerical code unchanged, only imports and packaging adapted; Numba optional (same results without it). The BSD 3-Clause notice (`Copyright (c) 2019, John M. O'Toole, University College Cork`) in each module's header, `licenses/burst-detector.txt`, `NOTICE` (both licence files of the distribution) and the README; `.gitattributes` keeps the JSON's bytes. `generate_all_features`, `IBI_features` and the settings unchanged (changed in step 6b) | "Burst detector and IBI conventions"; the 25 Nov decision to bundle the detector | Bit for bit with the reference package (with and without Numba) on ten synthetic 64 Hz recordings, 90 summaries and 52 calls with their errors; in this environment (NumPy 2.5.4) the same annotations and summaries, scores within 1.4e-14. The frozen per-channel IBI values of the two 64 Hz scoreboard inputs (64 values), called directly. Wheel, sdist and wheel from the sdist installed outside the repository and checked. New `tests/test_burst_detector.py` (7 tests); planted faults (section 16). Scoreboard 162 of 170 and 8 strict expected failures, as before; defaults and `original_settings()` identical to HEAD |
| 17 | The IBI features through the bundled burst detector (step 6b), with `MISSING_DATA_RULE = 'reference'`; no new setting. **Default IBI values change; at a rate other than 64 Hz a request with an IBI feature, a default call included, raises `ValueError`** | `IBI_features.main_IBI`, once per channel and feature, needs the separate py_burst_detector at a placeholder path; without it (always, at the placeholder) it prints that the detector is missing and every IBI feature is NaN, at any rate. Its arithmetic, given annotations: runs one sample short, NaN ending a run and counted in the burst percentage's denominator, an all-missing channel 0 | With `'reference'` (the default): `IBI_features.check_detector_rate` and `check_detector_samples`, before anything is computed when an IBI feature is requested: exactly 64 Hz (the reference package's message, then what to do) and no infinite sample (the channel named); then `IBI_features.bundled_IBI` once per channel and call (`detect_bursts`, then `compute_ibi_features` for the requested IBI features), and the median over the channels of the finite values. Runs counted in full, NaN left out, intervals of at least a quarter second, Hazen percentiles, an all-missing or flat channel NaN, no eligible interval 0. Names and positions of the IBI columns unchanged; nothing in `feats_per_epochs` (each channel's values since the wrap-up, row 18); `feats_median_ch`'s IBI columns NaN. `'original'` (`original_settings()`): `main_IBI` as before. The step-6 expected failures retired: `DONE` includes `"6"`, the mismatch file has no comparison (the mechanism removed in the wrap-up, row 18) | `extraction.py` 389-405 (each channel's detection and summary, then the median of the finite values), `_resolve_config_and_rate` (the rate checked first); `ibi.py`; Definitions, "Burst detector and IBI conventions"; the step-6 plan's section 6 (the existing rule as the switch) | Scoreboard 170 of 170, no expected failure. Against HEAD on 14 synthetic recordings: at the defaults 120 of 369 calls change, only in the IBI summaries, the printed message and, at 256 Hz, the rate error; with `original_settings()` all 369 calls, and 40 with a stand-in external detector, identical (outputs, printed text, warnings). New tests in `tests/test_burst_detector.py` (4; 11 in all); 15 tests in 5 files check the 64 Hz error at the defaults and their old result with the original rule. Planted faults (section 17) |
| 18 | Wrap-up before review: each channel's IBI values returned (W1); the tests' unused expected-failure mechanism removed (W2); the tests run in parallel (W3); the built package checked in CI (W4). **With the reference rule, `feats_per_epochs` changes for a call whose last per-channel feature is an IBI feature; nothing else** | The bundled detector's per-channel IBI values computed for the summary and not returned: an IBI-only call gave an empty `feats_per_epochs`, a default call that of `rEEG_asymmetry`. The expected-failure mechanism of the scoreboard (`DONE`, `EXPECTED_MISMATCHES`, `KNOWN_FAILURES`, strict marks, `tests/neural_eeg_features_mismatch_values.json`) unused since 6b, tested with entries planted in memory; 190 tests in that file. The suite run in one process. The wheel and sdist checked once, by hand (6a) | With `'reference'`: `feats_per_epochs` set at each IBI feature to each channel's value of every IBI feature of the call, channels x 1 x the IBI columns in the order of `feat_pd_names`, the whole recording as the one epoch; `feats_median_ch`'s IBI columns NaN, as before; `'original'` unchanged. The scoreboard: the manifest, the provenance checks, `check_tables` and the 170 comparisons as plain tests, and `test_the_scoreboard_is_the_170_comparisons`; 182 tests. pytest-xdist in the dev dependencies; `pytest` runs in parallel (`-n auto --dist worksteal`), `pytest -n 0` in one process. A CI step in each of the 4 jobs builds the sdist and the wheel, installs the wheel into a new environment and checks it with `python -I` (`tests/check_installed_package.py`) | Your `extract_features` per-channel rows (`extraction.py` 389-405); the former open items 9 (test duration), 10 (the unused mechanism; a package check in CI) and 12 (per-channel IBI values) | Per-channel IBI values bit for bit with your `extract_features` and with values frozen from it, on three synthetic recordings. Against HEAD (a57f8e2): at the defaults only `feats_per_epochs` of those calls changes; with `original_settings()` every output identical. Suite: 5,747 tests, all passing, 916 s in one process and 127 s in parallel. Planted faults (section 18) |

## 1. Removal of 7 features

**Kept internally.** As in the reference package, calculations that remaining
features need are kept:

- `rEEG_CV` still computes the sample SD and the mean of the range trace
  itself (`SD / mean`); it never called `rEEG_SD` or `rEEG_mean`.
- `rEEG_asymmetry` still uses the lower and upper margins and the median; it
  never called `rEEG_width`.
- `connectivity_coh_mean` still uses the shared coherence calculation in
  `connectivity_features.connectivity_coh` (coherence estimate, zero-level
  threshold, frequency-band indices); only the max and max-frequency branches
  were removed.
- No remaining amplitude feature used `amplitude_total_power` or
  `amplitude_SD`.

**Error message.** Requesting a removed name raises `ValueError` with a message
that names the feature, e.g. `Feature(s) 'rEEG_SD' removed to match
neural_eeg_features 0.6.1; ...`. The reference package also raises
`ValueError`, but its message ("Feature names must be unique members of
ALL_FEATURES") does not name the feature. Names that never existed behave as
before (no new check; as of this row: since row 5 every requested name must be one of the 23
supported features, section 5).

**Reference values.** The original's values in the regression reference files
in `tests/data/` are unchanged: they were made by the original NEURAL and still
hold the 7 removed features. The tests skip them when loading the files
(`tests/neural_outputs.py`, `without_removed_features`), and check that the
reference holds the original's 26 non-IBI features and this repository the
same 19 others, in the same order.

**Exact comparison.** The previous code (commit dc272ea) and the changed code
were run on the same inputs, and every output was compared exactly (NaN equal
to NaN): the two synthetic EDF recordings of the regression tests (each
remaining feature in its own `generate_all_features` call and all 19 in one
call; `feats_median_all`, `feat_st`, `feats_median_ch` and
`feats_per_epochs`), a subset call with an IBI feature, NEURAL's
`gen_test_EEGdata` (fixed seed) with the 23 features, the edge-case inputs
(pre-existing NaN, the +inf line, row-index types, read-only arrays, window
types) and the connectivity features with 2, 3 and 8 channels. Both versions
were given the same explicit feature lists. 16,299 values were compared; none
differ, and every output has the same columns. Entries present only in the
previous code were those of the 7 removed features.

**`feats_median_ch` columns.** `generate_all_features` still preallocates
`feats_median_ch` with the first 98 columns (the hard-coded `[:98]`,
unchanged). That is not a cap: a non-IBI column past the 98th is added when
its values are assigned, so every requested non-IBI column is kept (105
spectral-power bands give 105 columns), and only IBI columns past the 98th
are not (step d; before, this paragraph said "keeps the first 98 columns").

- The same explicit feature list gives the same `feats_median_ch` columns as
  before (for example 73 for all features except FD, 4 for `spectral_power`).
- A default call (`feat_set=None`) changes from 98 to 74 columns. Before, the
  full set had 102 columns, and `[:98]` kept its 98 non-IBI columns. Now the
  28 columns of the removed features (7 features x 4 bands) are gone, leaving
  70 non-IBI columns, and as the full set has only 74 columns, the 4 IBI
  columns (always NaN in `feats_median_ch`) now fall inside `[:98]` too.

**Not changed here (possible later, separate change).** Whenever a request has
fewer than 98 columns, which now includes the full 23-name set,
`feats_median_ch` keeps the IBI columns, which are always NaN there because
IBI features are computed for the whole recording, not per epoch. Before, this
happened for every call with fewer than 98 columns, but not for the full set,
which had 102 columns (the first 98 are the non-IBI ones).
Keeping only the non-IBI columns would remove them; that change must work out
the column names from the requested features only, as a feature group that is
not requested may have an unusable band setting.

## 2. Bias-corrected skewness and kurtosis

**Definitions.** As in the reference package's `amplitude.py`:

- `amplitude_skew`: `abs(scipy.stats.skew(x, bias=False))`, the absolute
  bias-corrected sample skewness G1 = sqrt(n(n-1))/(n-2) * g1;
- `amplitude_kurtosis`: `scipy.stats.kurtosis(x, fisher=False, bias=False)`,
  the bias-corrected Pearson kurtosis (excess kurtosis G2 plus 3);
- only the finite values of `x` are used;
- NaN for fewer than 3 (skewness) or 4 (kurtosis) values, and for constant
  values: range not above eps * max(1, max abs value).

Differences from before: the bias correction (`bias=False`); +/-inf now
ignored, and NaN ignored by kurtosis when it is called directly (the pipeline
already removed NaN); the explicit short and constant input rules. The
absolute value (of the signed skewness, after summation) and the Pearson
convention are unchanged. Both functions now return a Python `float`. The
filters and the other amplitude features are unchanged.

**Size of the change.** With the settings of that commit (64 s epochs at
64 Hz) every epoch has 4096 samples, unless NaN samples (artefacts) were
removed. The skewness factor is then 1.000366 (1.001468 for the 1024 samples
of the 16 s epochs since section 8), and the kurtosis change depends on the data. In the test data
(the synthetic test recordings) every value rose slightly, per channel and
epoch: skewness +0.037 % to +0.057 %, kurtosis +0.039 % to +0.159 %. The
summary per band (median over channels and epochs) rose by 0.037-0.048 %
(skewness) and 0.052-0.081 % (kurtosis). This direction is not general. The
skewness magnitude always increases with the correction (unless it is 0), as
the factor sqrt(n(n-1))/(n-2) is above 1. The kurtosis usually increases for
EEG-like (peaked) data but can decrease for very flat signals: for 4096
alternating -1/+1 values the biased Pearson kurtosis is 1.0 and the corrected
one 0.99902 (`tests/test_amplitude_moments.py`).

**Comparison with the reference package.** The same arrays were given to the
reference package's `amplitude_features()`, run in its own environment, and to
this repository's `amplitude_skew` and `amplitude_kurtosis`: the 456
band-filtered amplitude epochs (4 bands) of the two synthetic test recordings,
as `main_amplitude` filters them, with their NaN kept; and 32 synthetic cases
(0 to 6 values, the docstring example, `[-2, -1, 0, 1, 2]`, constant and
nearly constant values at amplitudes 1 and 1e6, tiny and large amplitudes,
NaN and +/-inf inside, only NaN and +/-inf, and noise, gamma and sine signals
of 64 to 16384 values). Every finite value is exactly equal (largest absolute
and relative difference 0; skewness 478, kurtosis 476 values), and NaN is in
the same places (skewness 10, kurtosis 12 arrays). The two environments differ
slightly (numpy 2.4.6 and 2.5.4, scipy 1.18.1 in both).

**Reference values.** `tests/make_reference.py` also runs the original NEURAL
with only these two functions replaced, in memory, by the reference package's
definitions (written out independently in that script), and stores their
values in a new section, `with_neural_eeg_features_0.6.1_moments`, at the same
places as in the rest of each file: clean and artefacts (each feature in its
own call), edge cases (pre-existing NaN, +inf line) and input types (row-index
types). `reference_windows.json` has no amplitude features, so it has no such
section and was not remade. The four files were remade with the original
NEURAL (commit 78c9425) and the library versions in the script's header.
Without the new section (and its description in `about`), each is
byte-identical to the committed file; the only other change is the comma that
JSON needs after the former last `about` entry. `neural_outputs.with_fixes`
applies the fix sections in order: first the MATLAB `spectral_diff` fix
(`with_matlab_fix_a279ddd`), then the 0.6.1 moments section
(`with_neural_eeg_features_0.6.1_moments`). The tests therefore compare
`spectral_diff` with the first, `amplitude_skew` and `amplitude_kurtosis` with
the second, and every other feature with the original NEURAL's output.

## 3. Band bins: independent closed intervals

**Definition.** `spectral_features.band_bins(low, high, n_fft, Fs)` returns
the one-sided FFT bins `ceil(low * n_fft / Fs)` to `floor(high * n_fft / Fs)`,
inclusive, computed exactly as the reference package's `spectral.band_slice`:
two floating-point steps are allowed at each edge for roundoff in the
multiplication and division, the last bin is at most the Nyquist bin
`n_fft // 2`, and each band is independent of the others. Adjacent bands share
a bin that lies exactly on their common edge. All six band loops and the total
band of `gen_spectrum` use it. For coherence the FFT length comes from
`gen_cross_spectrum` (internal `connectivity_features._coherence`;
`gen_coherence` still returns five values).

**Departure from MATLAB NEURAL.** MATLAB NEURAL and the original Python port
start each later band at the previous band's last bin. This change follows
the reference package, whose `docs/definitions.md` documents independent
closed intervals as the intended definition (see row 3), not MATLAB.

**When the two rules agree.** For bands whose selections are not empty and
not clipped (at bin 0 or the Nyquist bin), and whose edges are not within
about two floating-point steps of a bin, the two rules select the same bins
exactly when, for every band after the first, its first bin
`ceil(low * N / Fs)` is the previous band's last bin `floor(high * N / Fs)`:
the band's lower edge and the previous band's upper edge fall within the
same bin step. The usual case is
one shared edge exactly on a bin; overlapping bands whose edges round to the
same bin also agree, and disjoint bands never do (the old rule filled the
gap). The first band's lower edge and the last band's upper edge do not
matter. This was checked on 39,912 random sets of 2 to 4 bands whose edges
are either on bins or at least 1 % of a bin away from one, on grids where the
bins are exact binary fractions (`tests/test_band_bins.py` repeats it on
3,000 random draws; both checks leave out the cases below). Two exceptions
lie outside this scope. A band left empty under both rules can agree even
though the equation fails. And an edge within about two floating-point
steps of a bin, for example a decimal edge meant to be on a bin that is not
exact in binary, can agree or differ: `band_bins` allows two steps and
computes `low * N / Fs`, the old rule allowed none and computed
`low * (N / Fs)`. With 3 bands whose
shared edges were meant to lie on bins, the rules still differed in 2,811 of
4,000 random sets at 63.93 Hz with a 127-point FFT, and in 90 of 4,000 at
64 Hz with 4000 points.

**Where the bins differ in practice.** With the default bands at 64 Hz (the
settings of the test data) the condition holds for every
spectrum whose length is set by a window: 2 bins per Hz for the spectral
features (2 s window), 8 for connectivity (8 s window), and 64 for the
periodogram of a full 64 s epoch, at 64 Hz (16 for the 16 s epochs since
section 8; 64 for the spectral features' padded windows since section 9). The
periodogram of
`spectral_power` is computed on the epoch's samples after NaN removal, so its
length, and with it the bins per Hz, changes when an epoch contains NaN; band
edges can then fall between bins. Example at 64 Hz: 4000 samples (62.5 bins
per Hz) gave alpha the extra bin 437 (6.992 Hz) and beta the extra bin 812
(12.99 Hz); 3999 samples also gave theta the extra bin 249 (3.985 Hz). Custom
bands whose edges are not on the bin grid are also affected, and so are
disjoint bands, whose gap the old rule filled. A non-integer sampling rate
can move even the default bands off the grid: at 63.93 Hz a 2 s window has
127 samples (1.987 bins per Hz), and theta started at bin 7 (delta's last
bin), now at bin 8 (`tests/test_band_bins.py`).

**Unusable bands and bands with no bins.** A band whose upper edge is not
above its lower edge, or not below the Nyquist frequency Fs / 2, is rejected
before any computation with a `ValueError` that names it (e.g. `spectral
freq_bands[1] [40, 50] Hz: the upper edge must be below the Nyquist frequency
(32 Hz)`), as in the reference package. Each feature checks only the bands
it uses: `freq_bands` for `spectral_power`, `spectral_relative_power`,
`spectral_flatness`, `spectral_entropy`, `spectral_diff` and the connectivity
features; the spectral `total_freq_bands` for `spectral_relative_power` and
`spectral_edge_frequency`. So the edge frequency needs no `freq_bands`, as
before. (The reference package checks every configured band for every
feature.) Edges must also be finite numbers. The total band is computed
(`gen_spectrum`, new keyword `total_band`) and checked only for the two
features that use it, so even `total_freq_bands = [NaN, NaN]` leaves absolute
power, flatness and entropy at their values. The checks are in `spectral_features.check_band`, called by
`band_bins`, by the two total-band features, and by `main_spectral` and
`main_connectivity` outside their error-masking `try`. A valid band that
contains no bin gives NaN, without warnings. Measured per feature on the
same synthetic 64 Hz signals in all three ("before" is commit bac1c62, the
old rule; the reference package through `extract_features`; "the 7 band
features" are all eight outputs except `spectral_edge_frequency`):

| Case (bands; total band) | Reference package | Before | Now |
| --- | --- | --- | --- |
| `[[1, 2], [4.101, 4.102]]`; `[1, 4.102]`: second band has no bin | 7 band features NaN; SEF a value (its own settings: 3.41 Hz) | all values (the old rule took the previous band's last bin); SEF 3.5 Hz | 7 band features NaN, no warnings; SEF 3.5 Hz (it uses only the total band) |
| `[[1, 2], [7, 4]]`; `[1, 4]`: inverted band | `ValueError` (band creation) | values; SEF 3.5 Hz | 7 band features `ValueError` naming the band; SEF 3.5 Hz (does not use `freq_bands`) |
| `[[1, 2], [40, 50]]`; `[1, 50]`: band and total above Nyquist | `ValueError` ("upper edge must be below Nyquist") | values (Nyquist bin repeated); SEF 29.5 Hz | `ValueError` for all 8 (SEF: the total band) |
| `[[1, 2], [30, 40]]`; `[1, 40]`: partly above Nyquist | `ValueError` | values; SEF 29.5 Hz | `ValueError` for all 8 (SEF: the total band) |
| `[[4.101, 4.102]]`; `[4.101, 4.102]`: band and total band have no bin | NaN, all 8 | 7 features `ValueError` "Feature function not found"; SEF 0 Hz with a warning | NaN, all 8, no warnings |
| default bands; `[40, 50]`: total band above Nyquist | not possible (the total band spans the bands) | values; SEF 32 Hz | `spectral_relative_power` and SEF `ValueError` naming `total_freq_bands`; the other 6 unchanged |
| default bands; `[4.101, 4.102]`: total band has no bin | not possible | `spectral_relative_power` `ValueError` "Feature function not found", SEF 0 Hz with a warning (the new rule before this fix: relative power inf with a warning) | `spectral_relative_power` and SEF NaN, no warnings; the other 6 unchanged |

Coherence is also NaN without warnings when no band has a bin and the input
is a single 8 s window (the analytic threshold, which divides by zero then,
is not computed), and for an all-zero input (the 0 / 0 coherence is computed
under a local `np.errstate`, and empty means and medians are skipped). The
all-zero input warned the same way before this change.

Before this fix, the new rule alone gave such bands 0 (power), NaN with
"Mean of empty slice" warnings (flatness, BSI, coherence), 0 with a
divide-by-zero warning (entropy), and a crash in `spectral_diff` that
`main_spectral` reported as "Feature function not found". With the default
bands below Nyquist none of this applies, and no stored value changes.

**Size of the change in the test data.** Only `spectral_power` and
`spectral_relative_power` change, and only in epochs that contain NaN. In the
artefacts recording every computed epoch contains some NaN: 108 of 168 values
per feature change (delta, the first band, never does), by a median of 0.15 %
and at most 3.5 %; the summary per band changes by 0, -0.42, -0.058 and
-0.16 % (`spectral_power`) and 0, -2.4, -1.1 and -0.031 % (`spectral_relative_power`)
for delta, theta, alpha and beta. In the edge cases (pre-existing NaN, +inf
line) up to 0.42 %. Every changed value in the test data is lower. The clean
recording is unchanged: its only NaN, the padding of the final epoch, leaves
44 s (2816 samples, 44 bins per Hz), so the edges stay on bins.

**Reference values.** `tests/make_reference.py` also runs the original NEURAL
with only its band-bin selection (the band loop of `spectral_power` and the
total band of `gen_spectrum`) replaced, in memory, by an independent copy of
`band_slice`, and stores the `spectral_power` and `spectral_relative_power`
values in a new section, `with_neural_eeg_features_0.6.1_band_bins`, of the
clean, artefacts, edge cases and input types references.
`neural_outputs.with_fixes` applies it after the other two sections. The other
bin-based features get the same bins under both rules for every stored setting
(64 Hz, the default bands, 2 s and 8 s windows; checked by
`tests/test_band_bins.py`), so they are compared with the original. The
"about" texts of the three fix sections in these four files now also state
the order in which the tests apply them. The four files were remade with the
original NEURAL (commit 78c9425) and the library versions in the script's
header. The unchanged script first reproduced the committed files byte for
byte. After undoing the new section, the new "about" entry and the added
order text in the two existing "about" entries, each new file is
byte-identical to the committed one (only those two lines changed; the rest
is added). CI's drift guard passes on them. `reference_windows.json` (no
`spectral_power`) is unchanged; the script keeps its original "about" text.

**Measured gap in `spectral_diff`.** Before this change, both packages were
run on the same 300 s synthetic recording (the regression tests' clean case,
preprocessed by NEURAL_py: 8 bipolar channels at 64 Hz) with NEURAL_py-like
settings in the reference package (64 s epochs with 50 % overlap; 2 s Hamming
windows with 50 % overlap, no FFT padding; default bands). The summary gap was
-8.4, -3.2, +10.1 and -2.8 % (delta to beta), and up to 25 % on single
channels. The band-bin rule accounts for none of it (the bins are identical
there). Dropping NEURAL_py's final, NaN-padded partial epoch (256-300 s) closes
it exactly; on the 8 complete epochs, the 256 per-channel values agree to
2.2e-15 relative.

**Not changed here (possible later steps).**

- Final partial epoch: `generate_all_features` also computed a final epoch
  padded with NaN (kept if less than 50 % NaN; skipped, like any epoch, if
  its NaN share reached or exceeded 50 %); the reference package uses
  complete epochs only. This affects every per-epoch feature and explains the
  whole `spectral_diff` gap above. Changed in section 4.
- NaN inside epochs: NEURAL_py removes NaN samples before a spectrum
  (`gen_spectrum`; `spectral_power`, flatness, entropy, edge frequency) or
  skips NaN windows (`spectral_diff`); the reference package returns NaN for a
  spectral feature if the epoch contains any NaN.
- Bartlett hop: NEURAL_py's PSD helper uses a hop of
  `ceil((L - 1) * ((100 - overlap) / 100))`, so its Bartlett windows (0 % overlap,
  the default connectivity method until section 11) overlap by one sample; the
  reference package's are disjoint. Changed in section 10.
- Bands with bins but no usable power, which the reference package also
  gives as NaN: a band with a single bin gives `spectral_entropy` -inf with a
  divide-by-zero warning (the reference package needs more than one bin);
  zero power in a band or the total band (e.g. an all-zero signal) gives
  flatness inf, relative power 0, entropy 0 and spectral edge frequency
  0 Hz, with warnings. Changed in section 14 (NaN without warnings, with the
  reference missing-data rule).
- Further band checks of the reference package: it also rejects a lower edge
  of 0 or less and unordered or overlapping bands, and checks the amplitude,
  rEEG and FD bands against Nyquist; NEURAL_py does not (those three use
  filters, not FFT bins). As of this row; changed in section 12 for the
  band-pass filter (the default since step 4): the amplitude, FD, rEEG and
  correlation bands need a lower edge above 0 Hz and an upper edge below
  Nyquist (`utils.check_bandpass`), checked before any epoch since 5a (section
  13). Unordered or overlapping bands are still accepted.
- Warnings that remain with valid bands: coherence of a single 8 s window
  (one segment: the analytic threshold divides by zero; also before this
  change; since section 8, a 16 s epoch that lost samples can be such a segment;
  since section 10 it is then NaN, without the warning),
  and `connectivity_BSI` of an all-zero input (0 / 0 and an empty
  mean); both give the same values as before.
- `connectivity_BSI` with the periodogram method: the band bins use the FFT
  length of the last channel's spectrum, which differs from the others when
  channels lose different numbers of NaN samples (also before this change).

## 4. Complete epochs only

**Rule.** `generate_all_features.overlap_epochs` makes `(N - L_epoch) // L_hop
+ 1` epochs of `L_epoch = floor(EPOCH_LENGTH * Fs)` samples, epoch k holding
samples `k * L_hop` to `k * L_hop + L_epoch - 1`; samples at the end that do not
fill another epoch are not used. `generate_all_features.epoch_count` computes
this count for `overlap_epochs` and `get_max_num_epochs` alike, so the rows
preallocated for `feats_median_ch` always equal the epochs (at even and odd
epoch lengths, e.g. 63.93 Hz). Before, NEURAL made
`ceil((N - (L_epoch - L_hop)) / L_hop)` epochs, at least 1, padding the last one
with NaN; at 50 % overlap the padding alone stayed below the 50 % NaN
threshold, so that epoch was kept unless NaN already in the signal brought
its NaN share to 50 % or more (the rule skipped an epoch whose NaN share
reached or exceeded 50 %). The hop is unchanged; at the tested settings (50 % and
75 % overlap at 64, 100, 250, 256, 63.93 and 127.99 Hz) it equals the
reference package's `size - int(size * overlap // 100)`.

**Basis.** The reference package's `docs/definitions.md`, "Missing data and
recording boundaries": "Ordinary epochs are complete windows only: trailing
incomplete data do not create an additional epoch. A recording shorter than one
ordinary epoch raises `ValueError` when ordinary features are requested." Its
"Version changes and validation limits" lists version 0.1's behaviours that
"are replaced by the processing defaults above", among them "padded ordinary
final epochs". Its README: "Shorter recordings raise `ValueError`; incomplete
trailing windows are discarded."

**Short recordings.** If an epoch-based feature (spectral, amplitude, FD, rEEG
or connectivity) is requested and the recording is shorter than one epoch,
`generate_all_features` raises `ValueError` before computing any feature, e.g.
`Recording is shorter than one analysis epoch: 4032 samples (63 s at 64 Hz); an
epoch is 4096 samples (EPOCH_LENGTH = 64 s)`. Requests with only IBI features
(computed on the whole recording) and an empty feature list return as before,
with no rows in `feats_median_ch`. Before, such a recording gave one padded
epoch: values if more than half of it was data, NaN otherwise. The minimum
recording length was 64 s with the epochs of this commit; since section 8 it is
16 s, as with the reference package's defaults.

**Size of the change.** In the test data the complete epochs are bit-identical
and only the final, padded epoch is dropped. Summary per feature (largest
change over the frequency bands), synthetic recordings from the regression
tests' generator, all 19 non-IBI features:

| Recording | Epochs before / after | Features whose summary changes | Largest change | Median over features of the largest change |
| --- | --- | --- | --- | --- |
| 300 s, clean (test data) | 9 / 8 | 18 of 19 | 15.7 % (`amplitude_skew`) | 4.2 % |
| 300 s, artefacts (test data) | 9 / 8 | 18 of 19 | 42.9 % (`rEEG_asymmetry`) | 4.4 % |
| 30 min, clean | 56 / 55 | 18 of 19 | 3.9 % (`rEEG_asymmetry`) | 0.42 % |
| 30 min, artefacts | 56 / 55 | 18 of 19 | 3.7 % (`rEEG_asymmetry`) | 0.37 % |
| 60 min, clean | 112 / 111 | 18 of 19 | 1.4 % (`amplitude_skew`) | 0.23 % |
| 60 min, artefacts | 112 / 111 | 18 of 19 | 2.1 % (`amplitude_skew`) | 0.24 % |

The 300 s sizes are large because those recordings have only 9 epochs, so one
epoch more or less moves the medians a lot; for longer recordings the change
shrinks (the 30 and 60 min recordings were made with the same generator; their
time-limited artefacts all lie in the first 300 s, while the loose F4 and the
shorted Cz electrodes span the whole recording). `spectral_edge_frequency` did
not change in any of these. The edge-case inputs (120 s: 3 to 2 epochs) change
in all 19 features, the row-index inputs in 18 of 19.

**Comparison with the reference package.** The `spectral_diff` gap measured in
section 3 (clean 300 s test recording, preprocessed by NEURAL_py; the reference
package with NEURAL_py-like settings: 64 s / 50 % epochs, 2 s Hamming windows
with 50 % overlap, `n_fft` 128, default bands) closes: per band the summaries
agree to at most 5.2e-18 absolute and 4.7e-16 relative (theta exactly), per
channel to 1.1e-15 relative, and per channel and epoch to 2.2e-15 relative (256
values). Before: -8.4 % to +10.1 % per band, up to 25 % per channel. The
artefacts recording cannot be compared: every epoch contains NaN, which the
reference package rejects (step 5).

**Before/after.** Exact comparison with the previous code (commit 90543fc) on
all test cases: 80 per-epoch arrays lose exactly their final epoch and keep
every other epoch bit-identical; the window-type outputs, the read-only arrays
and the few-channel connectivity cases (64 s: one epoch under both rules) are
unchanged; the IBI outputs are unchanged (they are NaN on these synthetic
signals, so this shows only that the IBI path does not use the epochs). The
row-index case that fails with a KeyError still fails in `overlap_epochs`, as
the stored reference records.

**Reference values.** `tests/make_reference.py` also runs the original NEURAL
with the count lines of its `overlap_epochs` and `get_max_num_epochs` replaced,
in memory, by `(N - L_epoch) // L_hop + 1`, and with the three fixes above
applied too, and stores all 19 non-IBI features in a new section,
`with_neural_eeg_features_0.6.1_complete_epochs`, of the clean, artefacts, edge
cases and input types references (1,605, 1,285, 52 and 94 added lines). It is
applied last, so it replaces the earlier sections for these features; those
stay, as they document each change. `neural_outputs.with_fixes` now takes all
sections out before applying them, and limits this section to the
`generate_all_features` outputs, as `reference_windows.json` computes its
features on one 64 s array, without epochs (that file is unchanged). The
unchanged script first reproduced the committed files byte for byte; without
the new section, the new "about" entry and the added order text in the three
existing "about" entries, each new file is byte-identical to the committed
one; CI's drift guard passes on them (24,147 floats). A regression test checks
that the section's per-epoch values equal the earlier values on the complete
epochs and that its summaries are their medians; it fails if the padded epoch
is kept.

**Not changed here.**

- Epochs with NaN: the 50 % NaN rule stays; the reference package also
  rejects spectral epochs with any NaN (step 5).
- `preprocessing_EEG.overlap_epochs`: an unused copy that keeps the old rule
  (now marked as such in a comment); its output fingerprint in
  `reference_input_types.json` is unchanged (that file gains only the new
  section and its "about" text).
- rEEG: NEURAL_py still computes rEEG per ordinary epoch; the reference
  package computes it on its own 128 s summary windows (its README: "Selecting
  rEEG with the defaults requires at least 128 seconds of input"). Changed in
  section 7.
- `experiments/sensitivity/results.md` was made with the old rule; its tools
  (`sensitivity_tools.epochs_of`) now follow the new one.

## 5. Settings passed explicitly (`params`)

**Why.** Step 3 adopts the reference package's default settings, which
changes almost every stored value. The regression tests compare this
repository with the original NEURAL on the original's settings (its
defaults); to keep doing so, they must be able to pass those settings
explicitly, and so must anyone who wants the original settings back. Before,
`generate_all_features` took no settings: it and every feature function it
called made their own `NEURAL_parameters()`.

**Interface.** `generate_all_features(data, save_p_l=None, channel_names=None,
feat_set=None, params=None)`; the new argument is last, so positional calls are
unaffected, and `None` uses `NEURAL_parameters()` exactly as before. A given
`params` is first checked by `NEURAL_parameters.check_parameters`: it must have
the keys of `NEURAL_parameters()` at every level, none missing and none
unknown, with values of the same kind (number, text, list, dictionary; a
zero-dimensional numpy array is not a list or a number; FD
`method` may be `None`, as `main_fd` accepts; `REMOVE_ART` and rEEG
`APPLY_LOG_LINEAR_SCALE` may be `True`/`False`). Otherwise `ValueError` names
every problem before anything is computed, e.g. `params does not match the
structure of NEURAL_parameters(): params['spectral']['L_window'] is missing`.
With the check switched off (for comparison), a misspelt key was silently
ignored, and a missing key or a value of the wrong kind failed inside a feature
(`KeyError`, `TypeError`, `IndexError`, or `Feature function not found`). Values themselves (e.g. a
window type's name) are still checked where they are used. `params` is copied
and never changed; each feature function call gets its own copy of its
group's settings (`spectral_power`, for one, changes the dictionary it is
given), as when each call made its own. `size_feature` also takes `params`.
The `main_*` feature functions already took their group's settings and are
unchanged.

**Not read from `params`** (as before, these are not read by
`generate_all_features`): `LP_fc`, `REMOVE_ART` and `ART_*`, which
`preprocessing_EEG` takes from `NEURAL_parameters()`; `Fs_new`, `BI_MONT`,
`EEG_DATA_DIR` and `EEG_DATA_DIR_CSV`, which nothing reads (the rate after
preprocessing is the `Fs_new` argument of `main_preprocessing`, default 64 Hz,
and the montage that of `utils.set_bi_montage`); and the top-level
`FREQ_BANDS` and `FILTER_REPLACE_ARTEFACTS`, which only give the groups their
defaults inside `NEURAL_parameters()` (each group has its own `freq_bands` and
`FILTER_REPLACE_ARTEFACTS`). Assigning new values to them in `params` leaves
the outputs unchanged (checked for `FREQ_BANDS`, `FILTER_REPLACE_ARTEFACTS`,
`LP_fc`, `Fs_new`, `BI_MONT`, `REMOVE_ART`, `ART_HIGH_VOLT` and
`EEG_DATA_DIR`). In `NEURAL_parameters()` the spectral, amplitude and
connectivity `freq_bands` are the very list `FREQ_BANDS` (and rEEG's was,
until section 7 gave rEEG its own band), so editing that list in place changes
those three groups' bands (not rEEG's, FD's or the spectral total band,
separate lists); `FILTER_REPLACE_ARTEFACTS` is text and cannot be edited in
place. No warning is given for either.

**Column names and the feature set.** Three faults of the output code, also on
the previous code when the same settings were made by editing
`NEURAL_parameters()` (checked there for all five band-using groups):

- A single band given as one row, `[[0.5, 4]]` (a list or a numpy array), was
  taken for a flat `[low, high]` pair: `IndexError` in `get_feature_names`,
  although the feature functions accept it. Now each row is a band
  (`feature_band_edges`); a flat pair is still one band.
- Every band edge except a lower edge of 0.5 was cut to its integer part, so
  distinct bands could share a column name: `[0.5, 4.1]` and `[0.5, 4.9]` both
  gave `spectral_power__05_4`, and the summary held the second band's value in
  both columns (per-epoch values 156.5 and 170.1 for the first epoch of one
  channel; summary 181.98 twice). Now an edge that is a whole number or 0.5 is
  written as before (all default column names are unchanged) and any other
  edge in full with `p` for the decimal point (`band_edge_label`: `4p1`,
  `0p25`), so distinct edges get distinct names (`05_4p1`, `05_4p9`). This
  renames the columns of non-default bands with such edges (e.g. `[0.5, 3.5]`
  was `05_3`, now `05_3p5`; an upper edge of 0.5 was `0`, now `05`). Two bands
  with the same edges would still share a name, so that raises `ValueError`
  naming both bands, before any feature is computed.
- The columns came from `params['FEATURE_SET_ALL']` filtered by `feat_set`, so
  a requested feature missing from `FEATURE_SET_ALL` was computed and then
  failed (`ValueError: Feature name spectral_power__05_4 does not exist`; also
  on the previous code with an edited `NEURAL_parameters()`). Now a given
  `feat_set` decides both the features and the columns;
  `FEATURE_SET_ALL` is the feature set when `feat_set` is not given and
  orders the columns, as before (features not in it follow, in `feat_set`
  order). With the default `FEATURE_SET_ALL` the columns are as before, whatever
  the order of `feat_set`.
- Feature names: every requested name (`feat_set`, or `FEATURE_SET_ALL` when
  `feat_set` is not given) must now be one of the 23 supported features
  (`NEURAL_parameters.SUPPORTED_FEATURES`, the default `FEATURE_SET_ALL`;
  `check_requested_features`, which first applies `check_feature_names` and
  its message for the 7 removed names), else `ValueError` names the unknown
  ones, after the input is loaded and its channels screened, before any feature is computed. A supported feature missing from a
  custom `FEATURE_SET_ALL` is accepted. On the previous code a misspelt name
  also raised `ValueError`, but later and with varying messages (`Feature name
  IBI_burst_pct__05_30 does not exist`, `Feature function not found:
  spectral_pwr`); without this check, the column change above would have
  given a misspelt IBI name (no burst detector) or connectivity name (one
  channel) a column of NaN. A valid IBI name without the burst detector still
  gives NaN, as before.

**Not changed here.**

- An empty band list (`freq_bands = []`, which `main_rEEG` and `main_fd`
  accept as one unfiltered band) still fails with `IndexError` when naming
  the columns, as before.
- rEEG `APPLY_LOG_LINEAR_SCALE` has no effect (the inverted condition below);
  it will follow the reference package's scaling, verified against it, in
  the rEEG change of step 3. Done in section 7.
- The three coherence failures described below.

**Tests.** `tests/neural_outputs.py` writes out the original's settings
(`original_settings()`, built as the original's `NEURAL_parameters()` builds
them; its `FEATURE_SET_ALL` less the 7 removed names). They equal the
original's `NEURAL_parameters()`, checked with the original in its own
environment and in the 2020 environment (values, key order and the groups'
shared `FREQ_BANDS` list), and, until section 7, this repository's defaults (the
defaults changed since then are listed in `tests/test_params.py`,
`CHANGED_DEFAULTS`). The
regression tests (`compute_features(..., params)`), the edge cases (each
`*_results(params=...)`), and the unit tests whose expected values were
recorded with these settings (`test_band_bins.py`,
`test_connectivity_crashes.py`, `test_spectral_diff_fix.py`, and the column
counts of `test_removed_features.py`) pass them explicitly. The tests of general
rules stay at the defaults (epoch counts, since section 8 at both settings; FD
bands). `make_reference.py` is
unchanged: it calls the shared helpers without `params`, so the original runs
with its own defaults; run again through the changed helpers, it gives the
committed reference files byte for byte (the four modern ones with pandas
2.3.3, the windows file in the 2020 environment). The sensitivity experiment
also passes the original settings when the NEURAL in use takes `params`.

**Checks** (`tests/test_params.py`): for each setting that
`generate_all_features` or a feature group reads (30 cases over the spectral,
amplitude, rEEG, FD and connectivity groups and the epoch settings, and the
connectivity window type and overlap each on their own against the Welch PSD),
the per-epoch values equal those of the feature function called directly with
the same settings, and differ from the defaults, while an untouched
`NEURAL_parameters()` still gives the defaults; `FEATURE_SET_ALL` is read from
`params`; the IBI features read no settings; `params` is unchanged after a
call; calls with different settings are independent; a feature call does not
change the next one's settings; bad `params` (including zero-dimensional
arrays) raise `ValueError` naming the setting; the default column names (all
74, written out) are unchanged; one band as a list or an array works for every
band-using feature; fractional bands get their own columns and values; the
same band twice raises `ValueError`; `feat_set` decides the columns; the
top-level `FREQ_BANDS` behaves as described above. `APPLY_LOG_LINEAR_SCALE`
reaches `rEEG.gen_rEEG`, but the scaling never changes a value: its condition
is inverted (`if not ihigh:`, as in the original 78c9425), so it runs only
when no range exceeds 50, when there is nothing to scale; not changed here,
and recorded by a strict expected-failure test (fixed in section 7; the test
now checks the scaling). Three coherence settings fail in `connectivity_coh` (unchanged code;
not reached with the defaults), each reported as `Feature function not found`:
the surrogate threshold (`IndexError`: the threshold has shape (1, N), so the
mask `coh[p, :] < threshold` is two-dimensional and `coh[p, mask]` has too many
indices), no threshold (`''` is compared with `.lower` itself, so it is rejected
as an unknown option), and the Welch PSD with the analytic threshold (the
switch to Bartlett warns with a list as its message, which Python's warnings
registry cannot store, from the second warning on). A test records them; the
last went with the switch to Bartlett in section 11.

## 6. Fixtures from the reference package

**What is stored.** `tests/data/reference_neural_eeg_features_0.6.1.json`
holds the reference package's outputs at its default settings
(`FeatureConfig()`, also stored with `to_dict()`) for three synthetic inputs,
built by `tests/neural_eeg_features_inputs.py` from the regression tests'
clean synthetic recording (`synthetic_edf.make_signals('clean')`, seed 2026)
without NEURAL's code: NEURAL's 8 bipolar channels in microvolts, and

| Input | Rate | Length | Features |
| --- | --- | --- | --- |
| `64 Hz` | every 4th sample, no filter | 300 s | all 23 |
| `256 Hz` | as recorded | 128 s (one rEEG window) | 19 (the reference's burst detector needs 64 Hz) |
| `64 Hz with missing samples` | every 4th sample | 192 s, NaN in C3_O1 50-52 s, F4_C4 120-130 s, one sample of C4_T4 | all 23 |

The reference package gets NEURAL's channel names and, explicitly, the three
left/right pairs NEURAL finds (C3_O1/C4_O2, C3_T3/C4_T4, F3_C3/F4_C4; it pairs
only names with `-` itself). Per input and feature: the band names and edges,
the summary, the per-channel values (not for connectivity) and the per-epoch
values with their start times and duration (not for IBI). Provenance: package
version and the SHA-256 of its 15 module files, Python, NumPy, SciPy, pandas,
Numba and OS versions, the input recipe, seed, NaN runs and the SHA-256 of
each input array, and the generator's name and SHA-256.

**How it was made.** `tests/make_reference_neural_eeg_features.py`, run once in
the reference package's own environment (Python 3.14.5, NumPy 2.4.6, SciPy
1.18.1, pandas 2.3.3, Numba 0.65.1) with `-B` and `NUMBA_CACHE_DIR` outside
both repositories, so that nothing is written into the reference package's
folder (checked: no file there added or changed). It stops unless the package
is 0.6.1 with the pinned module files. Two runs gave byte-identical files.
CI does not need the reference package: the test reads the file and imports
the generator only for its pinned values.

**The comparison** (`tests/test_neural_eeg_features_defaults.py`): this
NEURAL at its defaults (`params=None`), one `generate_all_features` call per
feature, against the reference values within the regression tolerance (rtol
1e-9, atol 1e-12, NaN as NaN). Levels: summary (`feats_median_all`); per
channel (the median over epochs of `feats_per_epochs`; not for IBI, as NEURAL
returned no per-channel IBI values; since the wrap-up it does, and they are compared in
`tests/test_burst_detector.py`, section 18); per epoch, matching NEURAL's epoch rows to
the reference's start times (for rEEG, other rows must be NaN). The column of
each reference band follows NEURAL's naming of its edges (IBI: `05_30`).
The test first checks the fixture: its provenance and the generator's hash,
the rebuilt inputs bit for bit, NEURAL's pairs, and that its settings are the
reference defaults.

**Expected failures** (until step 6b. The expected-failure mechanism described here and below,
the strict marks, `KNOWN_FAILURES`, `EXPECTED_MISMATCHES` and the frozen mismatch values, was
removed in the wrap-up, section 18; `check_tables` and the list of the 170 comparisons stay, and
every comparison is a plain test). Each comparison needs some of the changes 3c (rEEG), 3d
(epochs), 3e (spectral windows and FFT), 3f (connectivity), step 4 (filters),
5 (missing data) and 6 (burst detector and IBI); until the last of them is
made, it is a strict expected failure naming it (`DONE` lists the changes
made; each commit adds its own):

| Features | Needs | Passes after |
| --- | --- | --- |
| `spectral_power`, `spectral_relative_power` | 3d | 3d |
| `spectral_flatness`, `_entropy`, `_diff`, `_edge_frequency` | 3d, 3e | 3e |
| `connectivity_BSI`, `connectivity_coh_mean` | 3d, 3f | 3f |
| amplitude (4), `FD`, `connectivity_corr` | 3d, step 4 | step 4 |
| rEEG (5) | 3c, step 4 | step 4 |
| IBI (4), summary only | step 6 | step 6 |
| every non-IBI feature but rEEG, input with NaN | also step 5 | step 5 |

Since step 4 (section 12) every comparison that needs only 3c-3f and step 4 passed: 125 of the 170,
two of them on the input with NaN by coincidence (`STEP_5_HIDDEN`, removed in 5b). 37 waited for
step 5 and 8 for step 6. Since step 5 (5b, section 13) 162 pass and the 8 IBI summaries wait for
step 6.

The markers were checked where that was cheap to emulate. The reference's
whole-recording filter (order-21 SOS, Tukey taper, NaN set to 0 and
restored), applied with NEURAL's own feature code:
- with 16 s / 75 % epochs, `spectral_power` and `spectral_relative_power`
  match on both inputs without NaN (3d alone);
- with those epochs, the amplitude features, FD and `connectivity_corr`
  match on both inputs without NaN (3d and step 4); on the input with NaN
  they do not (step 5);
- with 3c's 128 s / 50 % windows on the 1-20 Hz band, the rEEG features
  match on all three inputs, the one with NaN included. The reference's
  rEEG bypasses the epoch NaN threshold, and the NaN here leave every
  128 s window below NEURAL's 50 %, so rEEG needs 3c and step 4, not
  step 5 (corrected from the first version of this test). Step 4 confirmed all three
  (section 12).

On the input with NaN, the reference gives NaN where NEURAL's 50 % rule keeps the
channel-epoch: 11 channel-epochs for the spectral features and FD (44 values, one per band, for
each four-band spectral feature; 11 for the spectral edge frequency and FD), 2 channel-epochs for
the amplitude features (8 values each), none for rEEG. Connectivity excludes a pair
with NaN in the epoch. So step 5 is needed there. The spectral (3e) and
connectivity (3f) markers were not emulated: NEURAL had no FFT padding at this
commit. (3e confirmed its own, section 9, and one comparison on the input with NaN
turned out not to need step 5, `STEP_5_HIDDEN`.)

**Strictness (at this commit; stricter since the audit, see the next paragraph).** Each
comparison first required NEURAL's columns to be exactly the reference's bands (no extra, no
missing band), then compared the values. An expected failure accepted `AssertionError`, so an
error of another type from `generate_all_features` or from the test itself failed the test; an
`AssertionError` raised inside NEURAL, though, was accepted. The one
exception is listed in `KNOWN_FAILURES`, and it is matched exactly. On the input
with NaN, `connectivity_coh_mean` fails: `ValueError: Feature function not
found: connectivity_coh_mean`, caused in `gen_cross_spectrum` by `ValueError:
operands could not be broadcast together with shapes (7,257) (8,257)`. The
NaN samples are removed separately from the two channels of a pair, which
leaves them different numbers of windows. It is raised as
`KnownExtractorFailure`. Only its own two comparisons (summary, per epoch)
expect it. They expected either it or a mismatch (`AssertionError`) until their
remaining changes (since section 11, step 5) were made (since the audit: only it; since 5b the
crash does not occur at the defaults and `KNOWN_FAILURES` is empty, section 13). Between 3d (section 8) and 3f, with 16 s
epochs and 8 s windows, the crash did not occur (the numbers of windows were 1 and 2, which numpy
broadcasts; since section 10 the pair was NaN) and the values differed: a mismatch, without a
change to the test. With the 4 s windows of section 11 it occurs again (11 and 13 windows). Any
other exception on that input is still an error. Checked by injection: an unrelated `RuntimeError` in
`spectral_flatness` makes its 9 comparisons fail; with 16 s / 75 % epochs
emulated, exactly the 12 `spectral_power` and `spectral_relative_power`
comparisons pass; and with a 2-3 Hz spectral band added as well, those 12
fail.

**Strictness since the audit (3 December 2026, before step 5).** An independent audit showed
that an expected failure accepted an `AssertionError` raised inside NEURAL, that a level lost
from the fixture left one comparison fewer without any test failing, and that extra bands,
columns or rows in NEURAL's outputs went unnoticed. Now (tests only, no output change):
- Each comparison first checks every table returned for the feature (`check_tables`): its
  columns, with the band labels written out in the test (not taken from `band_edge_label`); one
  summary row; one row per ordinary epoch (72, 29 and 45 on the three inputs); the per-epoch
  values of a single-channel feature as channels x epochs x bands (none for connectivity and
  IBI); `feat_st` holding this feature only and equal to `feats_median_all`; `feats_median_ch`
  the median over the channels of the per-epoch values; and each summary the median of the
  values it comes from. A layout error is a plain failure, never an expected one.
- An expected failure accepts only `ReferenceMismatch`, a difference in the values, and only
  the frozen one (`EXPECTED_MISMATCHES`: per comparison, the values compared, those finite here
  and NaN in the reference package, those NaN here and finite there, and those outside the
  tolerance), with NEURAL's own values frozen as well (`MISMATCH_VALUES`, in
  `tests/neural_eeg_features_mismatch_values.json`: each of the 491 values that differ from the
  reference package's, at its place; the others equal the reference package's). They are
  compared within the tolerance (rtol 1e-9, atol 1e-12, NaN in the same places), so that
  another platform does not trip them. Any other mismatch is `ChangedMismatch`, a failure. The
  smallest difference counted is over 30,000 times the tolerance (36,192 times, for
  `spectral_entropy` per channel, in the environment where it was measured; the exact ratio
  depends a little on the environment) and the largest not counted under 1e-5 of it (3.7e-6),
  so the counts do not depend on the platform.
- The known coherence failure is matched with its window counts (`(11,2049) (13,2049)`), and
  its two comparisons accept only it.
- Any other error of `generate_all_features`, an `AssertionError` raised inside it included,
  becomes `ExtractorError`, a failure.
- The 170 comparisons, and which 45 of them are expected failures (37 for step 5, 8 for step
  6; since 5b only the 8), are written out in the test, independently of the fixture.

Checked by planting faults in memory, one at a time, 19 in all: an assertion inside the
spectral or the amplitude code on epochs with NaN; a level lost from the fixture, or one added;
an extra band in the per-epoch values; an extra column or a second summary row; `feat_st` or
`feats_median_ch` replaced; the rEEG per-epoch values padded; extra BSI columns; a changed
column-label function; amplitude values changed by 1e-6 only in epochs with NaN; the known
coherence failure replaced by an assertion, removed, or with other window counts; a value that
already differed replaced by another, with the tables kept consistent and the counts unchanged
(one per-epoch BSI value set to 1e12; `spectral_power` doubled in the channel-epochs with
NaN). Before, 16 of them made no test fail, and the other 3 were noticed only where they reached a comparison
expected to pass (1 of 18, 1 of 12 and 15 of 145 affected comparisons). Now each one fails
every comparison whose values it changes, or the tests of the frozen comparisons.

At this commit 170 comparisons are expected failures and none passes; since 3d
the 12 of `spectral_power` and `spectral_relative_power` pass and 158 are
expected failures; since 3e 37 pass and 133 are (section 9), since 3f 45 and 125 (section 11).
Checked at this commit that they
can pass: with the epochs set to 16 s / 75 % in memory, `spectral_power` and
`spectral_relative_power` agree at all three levels on both inputs without NaN
(the 64 Hz per-epoch comparison covers 2,304 values per feature); the others
still fail, for different windows and FFT length (spectral, BSI), filters (FD),
the missing 1-20 Hz rEEG band (rEEG), and NaN handling (input with NaN). On these
signals the reference's IBI values are 100 % burst, one burst, no inter-burst
interval; without the burst detector NEURAL gives NaN.

## 7. rEEG at the reference package's defaults (3c)

**Band.** One band, 1-20 Hz (`params['rEEG']['freq_bands'] = [1, 20]`, a flat
pair; `main_rEEG` now takes a flat pair as one band, as `main_fd`), as the
reference package's `reeg_bands = (Band("narrow_wide", 1, 20),)` (`config.py`
228). Before: the four common bands (the same list as `FREQ_BANDS`). The
columns are `rEEG_<feature>__1_20`; a default call has 59 columns instead of
74.

**Windows.** rEEG has its own summary windows, independent of the ordinary
epochs: new `params['rEEG']['EPOCH_LENGTH'] = 128` (seconds) and
`['EPOCH_OVERLAP'] = 50` (percent), the reference package's
`RangeConfig.summary_seconds` and `summary_overlap_percent` (`config.py`
142-143). They are made by the reference's rule (`reeg.py` 92-109),
`generate_all_features.reeg_windows`:

- With range windows of L samples and hop H (`params['rEEG']['L_window']`,
  `'overlap'`, `'window_type'`), a window holds
  S = (floor(EPOCH_LENGTH * Fs) - L) // H + 1 range windows.
- Window k starts at range window k * step, where
  step = S - int(S * EPOCH_OVERLAP / 100); that is, at sample k * step * H.
  It spans (S - 1) * H + L samples. At the defaults and 64 Hz: S = 64 and
  step = 32, so windows are 8192 samples and start every 4096 samples (64 s).
  At 63.93 Hz: L = 127, so a window is 8128 samples rather than
  floor(128 * 63.93) = 8183.
- With an overlap above 0 there are (R - S) // step + 1 windows, where
  R = (N - L) // H + 1 is the number of range windows in the recording. At
  0 % overlap there are ceil(R / S), the last holding the remaining range
  windows.

Within a window, rEEG is computed as before: the band filter is applied to
the window, then come the range trace and the statistic. Two differences
from the reference package remained: the filter (step 4; since then, section 12, the window's
samples are cut from the filtered whole recording, as in the reference package), and the epoch NaN
threshold, which NEURAL applies to the rEEG windows too and the reference
package does not (step 5). No window of the comparison fixtures reaches the
threshold, so only the filter matters there. Elsewhere it can matter: a window
with 70 of its 128 s missing (54.7 %) gives NaN here, also with the reference's
filter, and 78.98 in the reference package; with the reference's filter and the
threshold switched off, NEURAL gives the same 78.98.

**Settings.** As in the reference package (`config.py` 85-87 and 145-147),
`EPOCH_LENGTH` must be a finite number above 0 s and `EPOCH_OVERLAP` from 0 to
99 %; both may be None, but not one alone. `check_reeg_window_settings` raises
`ValueError` naming the key, before any window arithmetic, when an rEEG feature
is requested. Since section 8 it also checks `overlap`, of the 2 s range windows.

**Placement.** `feats_median_ch` and `feats_per_epochs` keep one row per
ordinary epoch (`reeg_window_rows`):

- Each rEEG window's value goes in the row of the ordinary epoch that starts
  at the same sample. If none does (a non-integer sampling rate, or other
  settings), it goes in the last ordinary epoch starting before it.
- The other rows of the rEEG columns are NaN.
- With the ordinary epochs of this commit (64 s, 50 %), 300 s at 64 Hz gives
  rows 0, 2 and 4 of 8. At 63.93 Hz the windows at 63.57 s and 127.14 s go to
  rows 1 and 3. Since section 8 (16 s, 75 %): rows 0, 16 and 32 of 72, and at
  63.93 Hz rows 0, 15 and 31 of 71.
- A row holds one rEEG value, so windows that would share a row raise
  `ValueError`, before any feature is computed. This happens when the ordinary
  epochs are coarser than the rEEG windows: their hop is longer than the rEEG
  step, or the last complete ordinary epoch receives several windows because
  the ordinary epochs are longer than the rEEG windows. For example, 192 s
  with 192 s epochs at 75 % overlap has one complete epoch, and the rEEG
  windows at 0 and 64 s both fall in its row although the hop is 48 s. The
  message lists the windows (the first five), the row, and the ordinary and
  rEEG settings.
- `feats_per_epochs` for an rEEG feature therefore has one row per ordinary
  epoch, mostly NaN.
- `feat_st` and `feats_median_all` are medians over the windows (per channel,
  then over the channels), as before over the epochs.

**Minimum length.** As in the reference package (`extraction.py` 169-174;
its README: "Selecting rEEG with the defaults requires at least 128 seconds
of input"), a recording shorter than `int(EPOCH_LENGTH * Fs)` samples raises
`ValueError` when an rEEG feature is requested. At 0 % overlap, one range
window is enough. The check comes after the input is loaded and its channels
screened, before any feature is computed, and before the ordinary-epoch check.
For example, 100 s at 64 Hz gives `Recording is shorter than one rEEG window:
6400 samples (100 s at 64 Hz); the rEEG features need 8192 samples
(params['rEEG']['EPOCH_LENGTH'] = 128 s, ['EPOCH_OVERLAP'] = 50 %)`, also for a
default call. Other requests (spectral, FD, connectivity, IBI only) are
unaffected.

Separately, the rEEG features need one complete ordinary epoch, as every
epoch-based feature does, because their values go in the rows of the ordinary
epochs. With the defaults the rEEG minimum is the longer of the two. With
ordinary epochs longer than the rEEG windows it is not, and the recording must
then have at least one complete ordinary epoch.

**Log-linear scaling.** The reference package's default is no scaling
(`RangeConfig.log_linear = False`, `config.py` 141), and so is NEURAL's
(`APPLY_LOG_LINEAR_SCALE = 0`). When enabled, the reference scales ranges
above 50 to `50 * log(range) / log(50)` (`reeg.py` 36-38). `rEEG.gen_rEEG`
now does the same. Before, its condition was inverted (`if not ihigh:`, also
in the original NEURAL), so the scaling never changed a value. At the
original settings (0) nothing changes.

**Restoring the original rEEG:** `params['rEEG'].update(freq_bands=[[0.5, 4],
[4, 7], [7, 13], [13, 30]], EPOCH_LENGTH=None, EPOCH_OVERLAP=None)`. With
both None, rEEG uses the ordinary epochs, exactly as the original's code path.
`tests/neural_outputs.original_settings()` sets these (the original has no
such keys), so the regression tests are unchanged.

**Verification.**

- (a) Comparison with commit 8dedbb0 on every stored case (52 cases, 48
  `generate_all_features` calls), with the original settings passed. All
  outputs, column names and printed text are identical, and so are the warnings
  (the same warning statements, at shifted line numbers). `tests/data` is
  unchanged.
- (b) The windows were compared with the reference package (in its own
  environment) on 28 lengths at 64, 256 and 63.93 Hz: 127.99 s, 128 s and one
  sample less, + one step - 1 sample, + one step, + two steps + 17 samples,
  300 s, 300.5 s, 1000 s and 3600 s. Starts, lengths, counts and the
  too-short error are all equal. (The reference package has no such rows; the
  rows `generate_all_features` uses were checked against the placement rule
  applied to the reference's starts.) At 0 % overlap, 8 lengths were compared (64 and 63.93 Hz, 100 to
  300 s). Recorded in `tests/test_reeg_windows.py`.
- (c) With each rEEG window's band filter replaced, in memory, by the
  matching part of the reference package's whole-recording filter (written
  out), all 15 rEEG comparisons of each fixture input pass at all three
  levels, the input with NaN included
  (`test_reeg_matches_with_the_reference_filter`). Without it they stay
  expected failures. These fixture comparisons now need only step 4; other
  inputs can also need step 5 (above). Since step 4 they pass without emulation, and the test
  is replaced by a check that the written-out filter equals `utils.bandpass_recording` (section 12).
- (d) The log-linear traces are bit-identical to the reference package's
  `range_trace` on 6 arrays: ranges below 50, at 50, just above, far above,
  mixed, and with a NaN window. Exactly the ranges above 50 change. On the
  test signals, the switch now changes `rEEG_upper_margin`.

## 8. Ordinary epochs of 16 s with 75 % overlap (3d)

**Settings.** `params['EPOCH_LENGTH'] = 16` (seconds) and `['EPOCH_OVERLAP'] =
75` (percent), the reference package's `FeatureConfig.epoch_seconds` and
`overlap_percent` (`config.py` 223-224). Before: 64 and 50. The epochs are made
as before (section 4): L = floor(16 * Fs) samples, a hop of
ceil(L * ((100 - 75) / 100)) samples, complete epochs only. At 75 % this hop is
the reference package's `size - int(size * 75 // 100)` for every L. At custom
overlaps the hop could differ until section 10 (an example with 44 % is there).

**What changes.**

- Rows: `feats_median_ch` and `feats_per_epochs` have one row every 4 s, e.g.
  72 for 300 s (was 8) and 897 for 60 min (was 111).
- Values: every feature computed on the ordinary epochs (the 14 spectral,
  amplitude, FD and connectivity features). rEEG and IBI values are unchanged:
  rEEG has its own windows (section 7), IBI uses the whole recording.
- rEEG rows: each rEEG value moves to the row that now starts with its window.
  300 s at 64 or 256 Hz: rows 0, 16 and 32 of 72 (were 0, 2 and 4 of 8). At
  63.93 Hz the epochs start every 256 samples, and the windows at 4064 and
  8128 samples go to rows 15 and 31 of 71 (were 1 and 3 of 8).
- Minimum recording: 16 s (floor(16 * Fs) samples) without rEEG features, 128 s
  (`int(128 * Fs)` samples) with them and so for a default call. IBI-only
  requests are unaffected.
- A shorter run of missing data now removes rows of its own: an epoch is still
  skipped at 50 % NaN or more, that is from 8 s of 16 s (was 32 s of 64 s). In
  the artefacts test recording 16 of 72 rows are NaN (were 2 of 8).
- Columns are unchanged (59 for a default call).

Summary change (`feats_median_all`), 300 s test recordings, against the previous
commit's defaults. For each feature the band with the largest change:

| Feature | Clean | Artefacts |
| --- | --- | --- |
| `spectral_power` | -13.8 % | -9.8 % |
| `spectral_relative_power` | +1.4 % | +1.1 % |
| `spectral_flatness` | -2.5 % | -2.5 % |
| `spectral_diff` | +163 % | +219 % |
| `spectral_entropy` | -0.7 % | -1.1 % |
| `spectral_edge_frequency` | -1.0 % | -0.5 % |
| `FD` | +0.1 % | -0.1 % |
| `amplitude_skew` | +122 % | +73 % |
| `amplitude_kurtosis` | -8.2 % | -9.2 % |
| `amplitude_env_mean` | -14.9 % | -7.1 % |
| `amplitude_env_SD` | -19.0 % | -15.3 % |
| `connectivity_BSI` | +78.5 % | +77 % |
| `connectivity_corr` | -14.4 % | +9.6 % |
| `connectivity_coh_mean` (two 8 s windows per epoch; section 11) | -76 % | -62 % |
| rEEG (5), IBI (4) | none | none |

**Accepted values.** `EPOCH_LENGTH`, `EPOCH_OVERLAP` and rEEG's `overlap` (of
its 2 s range windows) are checked before any window arithmetic, with the
reference package's limits. Its `config._window` (lines 85-87) checks every
window length and overlap:

```
_number(seconds, "window_seconds", 0)                    # finite, above 0
_number(overlap, "overlap_percent", 0, 99, closed=True)  # 0 to 99
```

for the ordinary epochs (line 246) and the range windows (line 146), and
`extraction._epochs` (lines 204-206) requires an epoch of at least two samples.
NEURAL raises `ValueError` naming the setting, e.g. `params['EPOCH_OVERLAP']
must be from 0 to 99 percent; got -50`. The ordinary epochs are checked for
every request, IBI only and empty ones included, because the rows are these
epochs (`generate_all_features.check_epoch_settings`; `epoch_count`,
`overlap_epochs`, `get_max_num_epochs` and `reeg_window_rows` check them too).
rEEG's `overlap` is checked when an rEEG feature is requested, with rEEG's own
windows or on the ordinary epochs (`check_reeg_window_settings`), and by
`main_rEEG`; the reference package checks it for every request.

The table compares the errors at 64 Hz with commit cf7d939. In grouped rows,
`<value>` stands for the supplied value as printed in the error (`nan` or
`inf` for the non-finite inputs).

| Setting | Before | Now |
| --- | --- | --- |
| `EPOCH_LENGTH` 0 | `ZeroDivisionError` | `ValueError: params['EPOCH_LENGTH'] must be a finite number of seconds above 0; got 0` |
| `EPOCH_LENGTH` 0.01 s (no sample) | `ZeroDivisionError` | `ValueError: params['EPOCH_LENGTH'] must span at least two samples; got 0.01, 0.64 samples at 64 Hz` |
| `EPOCH_LENGTH` 0.02 s (one sample) | **accepted** | `ValueError: params['EPOCH_LENGTH'] must span at least two samples; got 0.02, 1.28 samples at 64 Hz` |
| `EPOCH_LENGTH` -1 | `ValueError: negative dimensions are not allowed` | `ValueError: params['EPOCH_LENGTH'] must be a finite number of seconds above 0; got -1` |
| `EPOCH_LENGTH` NaN, infinite | `ValueError: cannot convert float NaN to integer`, `OverflowError` | `ValueError: params['EPOCH_LENGTH'] must be a finite number of seconds above 0; got <value>` |
| `EPOCH_OVERLAP` -50, -0.1 | **accepted** with gaps between epochs (-50 % gave 3 rows for 300 s) | `ValueError: params['EPOCH_OVERLAP'] must be from 0 to 99 percent; got <value>` |
| `EPOCH_OVERLAP` 99.5 | **accepted** (720 rows for 300 s) | `ValueError: params['EPOCH_OVERLAP'] must be from 0 to 99 percent; got 99.5` |
| `EPOCH_OVERLAP` 100 | `ZeroDivisionError` | `ValueError: params['EPOCH_OVERLAP'] must be from 0 to 99 percent; got 100` |
| `EPOCH_OVERLAP` 150 | `Recording is shorter than one analysis epoch` | `ValueError: params['EPOCH_OVERLAP'] must be from 0 to 99 percent; got 150` |
| `EPOCH_OVERLAP` NaN, infinite | as `EPOCH_LENGTH` | `ValueError: params['EPOCH_OVERLAP'] must be from 0 to 99 percent; got <value>` |
| rEEG `overlap` -50, 99.5 | **accepted** | `ValueError: params['rEEG']['overlap'] must be from 0 to 99 percent; got <value>` |
| rEEG `overlap` 100 | `ZeroDivisionError` | `ValueError: params['rEEG']['overlap'] must be from 0 to 99 percent; got 100` |
| rEEG `overlap` 150 | `... is shorter than one range window` | `ValueError: params['rEEG']['overlap'] must be from 0 to 99 percent; got 150` |
| rEEG `overlap` NaN, infinite | as `EPOCH_LENGTH` | `ValueError: params['rEEG']['overlap'] must be from 0 to 99 percent; got <value>` |

With `params=None` and an edited `NEURAL_parameters()`, values that are not
numbers also raise this error (a given `params` is checked by
`check_parameters` first). Not checked, as before: rEEG's `L_window` (0 gives
`ZeroDivisionError`), the spectral and connectivity `L_window` and `overlap`
(a spectral overlap of -50 % is accepted; most others give `Feature function
not found`; all of these are checked since section 10) and `EPOCH_IGNORE_PRC_NANS`. A length that is within the limits
but absurd (1e12 s) fails with `MemoryError`, as before.

**Gaps before step 5.** The missing-data rules changed in step 5 (section 13). Before that, 16 s
epochs and the windows of section 11 combined badly with existing behaviours, as described below.
Since 5b this holds only with `MISSING_DATA_RULE = 'original'`, whose failures are kept and pinned;
the reference package's rules, the default, leave a pair with a missing sample out of the epoch and
none of these fails. (What 3d also did to coherence on clean data was resolved by sections 10 and
11.)

- Coherence with missing samples in one channel of a pair. NaN samples are removed
  separately from the two channels of a pair, so that they can have different numbers of
  4 s windows, which numpy cannot multiply: coherence, and with it a default call, fails
  (`Feature function not found: connectivity_coh_mean`, from a `ValueError`: "operands could
  not be broadcast together"). At 64 Hz one missing sample in an epoch is enough: 12 and 13
  windows. It also fails on the fixture input with NaN (11 and 13). Where an epoch has samples
  to spare (63.93 and 99.9 Hz: 11, 127.99 Hz: 12, 63.5 Hz: 6, 64.1 Hz: 1), it takes one more than
  that; up to them, and with gaps of the same length at different places of the two channels,
  coherence has a value, from windows that do not line up. Where the smaller number of windows
  is one, or none although samples are left, the pair is NaN. Samples missing in both channels at the same places
  give both the same windows, across the gap: in the artefacts test recording coherence has
  a value in every row but the 16 that the 50 % rule skips. (Between sections 10 and 11, with two 8 s
  windows in an epoch, such a pair was NaN; with the original's 64 s epochs and 8 s windows
  coherence fails from 8 missing samples on.)
- Gaps in one channel. The 50 % rule counts the samples of all channels
  together, so an epoch can be kept when one channel has no data in it: with
  three or more channels that channel is at most a third of the samples. With two
  channels it is half of them, which reaches the 50 % cutoff, and the epoch is
  skipped (a NaN row). In an epoch that is kept, `connectivity_BSI` and `connectivity_corr` then fail
  (`Feature function not found`, from an `IndexError`), and so does a default
  call (coherence already fails earlier, above). The failure is not new, but a gap that fills one epoch is enough: it
  takes 16 s to 20 s (depending on where the gap starts), against 64 s to 96 s
  with 64 s epochs (`connectivity_corr` already fails with one sample left). NEURAL's own preprocessing removes
  artefacts from every retained channel at the same samples (checked on the
  artefacts test recording), and such gaps do not cause it. Data with gaps in
  single channels can. The reference package leaves a pair with NaN out of
  the epoch (step 5).
- BSI with missing samples. `connectivity_BSI` computes each channel's spectrum from the
  samples it has left, where the reference package leaves the pair out: on the fixture
  input with NaN it differs by up to 44 % per epoch and 5.3 % in the summary.
- Staggered gaps in a pair (step 5). At 64 Hz, one channel was missing at
  40–48 s and its partner at 48–56 s. With two other channels clean, only
  25 % of all samples in the epoch starting at 40 s were missing, so the
  epoch passed the aggregate check. Neither channel was empty, but removing
  the union of their missing samples left `connectivity_corr` with no shared
  samples. Its call to `hilbert` raised `ValueError: N must be positive.`,
  reported by the default call as `Feature function not found: connectivity_corr`.
  The full call succeeded on the same data with 64 s epochs and 50 % overlap.
  Keeping 75 % overlap with 64 s epochs instead reached unequal coherence window counts
  (7 and 8 of the 8 s windows of that commit).

`tests/test_params.py` records these, since 5b with the original missing-data rule
(`test_known_..._with_the_original_rule`). With the original settings passed, coherence and the
gaps behave exactly as before.

**Runtime.** Both timings cover the 19 non-IBI features in one call on 8
channels at 64 Hz. The first used Python 3.14.7, NumPy 2.5.4, SciPy 1.18.1
and pandas 3.1.0. The regression tests' generator produced the 60 min
synthetic recording. Each ratio uses the original and 3d times from the
same run. The third timing was made with 3e (section 9, the 3d windows passed as
settings). A further measurement of the 60 min recording gave 3.4×, the lower end of
its range.

| Recording | Rows (original → 3d) | First timing (original → 3d) | Second timing (original → 3d) | Third timing (original → 3d) | Ratio across timings |
| --- | --- | --- | --- | --- | --- |
| 300 s test recording (clean) | 8 → 72 | 3.5 → 13.3 s (median of 5) | 3.6 → 15.1 s | 3.3 → 12.5 s (median of 5) | 3.8–4.2× |
| 60 min synthetic | 111 → 897 | 46.1 → 165.3 s (median of 2) | 36.0 → 165.9 s | 43.7 → 154.5 s (median of 2) | 3.4–4.6× |

On the 300 s recording, computed one by one: the four amplitude features take
8.3 s (were 1.1 s), `connectivity_corr` 1.7 s (0.23 s), FD 0.82 s (0.15 s),
the six spectral features 1.8 s (0.55 s) and the five rEEG features 0.2 s
(1.4 s; rEEG now has 3 windows and one band). The spectral windows (3e) add to this
(section 9), and so do the connectivity windows (3f, section 11).

**Who assumed 64 s epochs.** Checked in `src/`, `tests/`, `experiments/`, the
docs and the demos:

- `src/`: nothing depends on the length; `generate_all_features` and its
  helpers read the settings. A docstring of `rEEG.gen_rEEG` named 64 s
  (corrected). `overlap_epochs` and `epoch_count` keep `overlap=50` as the
  default of their argument (the original's signature);
  `generate_all_features` always passes the setting. `preprocessing_EEG.overlap_epochs`
  (unused) is unchanged.
- `demos.py`: uses 5 and 10 min recordings (and a 2 min one without features);
  all five demos run.
- `experiments/sensitivity`: passes the original settings (section 5); a quick
  run gives byte-identical JSON results to before.
- Tests: those with recorded values pass the original settings; those of the
  epoch rules are now run at both (`test_complete_epochs.py`,
  `test_epoch_count.py`).

**Restoring the original epochs:** `params['EPOCH_LENGTH'],
params['EPOCH_OVERLAP'] = 64, 50`.

**Verification.**

- (a) Comparison with commit cf7d939 on every stored case (52 cases, 48
  `generate_all_features` calls), with the original settings passed: all
  outputs, column names and printed text are identical, and so are the
  warnings (the same statements, some at shifted line numbers). `tests/data`
  is unchanged, and the original NEURAL in its own environments gives the
  committed reference files again.
- (b) The reference package's `_epochs`, in its own environment, on 72
  recording lengths at 64, 100, 256, 63.93, 64.1 and 127.99 Hz (among them L - 1, L,
  L + H - 1, L + H, L + 3H, L + 3H + H // 2, 300 s, 1000 s and 3600 s): the same
  starts, lengths and counts on 54 (7,405 epochs), the same error on the 18
  shorter than one epoch. At 64.1 Hz the epoch has 1025 samples, where a 'hamm'
  hop would differ by one. At the first six of these lengths, at 64, 256, 63.93
  and 64.1 Hz, rows equal epochs in every output
  (`tests/test_complete_epochs.py`).
- (c) The fixtures: the 12 `spectral_power` and `spectral_relative_power`
  comparisons pass; nothing else changed from expected failure to pass.
- (d) The reference package configured with the spectral windows of this commit
  (2 s Hamming, 50 %, FFT length equal to the window): all six spectral features
  agree per epoch, per channel and in the summary, to at most 3e-15 relative on
  the two fixture inputs without NaN (2,304 and 928 epoch values per banded
  feature), and to 4.7e-13 on noise at 63.93 and 64.1 Hz. `spectral_power` at
  the reference's own defaults: at most 1.1e-13 absolute and 5.2e-16 relative.
  The input with NaN differs where the reference gives NaN (step 5).
- (e) The values accepted and rejected for `epoch_seconds`, `overlap_percent`
  and the range windows' `overlap_percent` were recorded from the reference
  package; NEURAL accepts and rejects the same ones, with the same number of
  epochs (`tests/test_epoch_settings.py`; NEURAL also accepts numpy integers).
- (f) Against the previous commit's defaults: the rEEG values and summaries
  are identical (only their rows moved) on both test recordings, and the IBI
  outputs are unchanged (NaN here, without the burst detector).

## 9. Spectral windows: 4 s Blackman-Harris, 75 % overlap, 4096-point FFT (3e)

**Settings.** `params['spectral']`: `L_window = 4` (seconds), `window_type =
'blackmanharris'`, `overlap = 75` (percent) and the new `n_fft = 4096`
(samples), the reference package's `SpectralConfig.window_seconds`, `window`,
`overlap_percent` and `n_fft` (`config.py` 121-124). Before: 2, `'hamm'`, 50, and
an FFT as long as the window. The window is bit-identical to the reference
package's (`signal.get_window('blackmanharris', size, fftbins=False)`,
`_numeric.py` 72) at every tested rate.

**FFT length.** Each window is padded with zeros at its end to `n_fft` samples
(`gen_STFT`, new argument `n_fft`; the reference package's `np.fft.rfft(..., n=n_fft)`,
`spectral.py` 64), so the spectra have `n_fft / Fs` bins per Hz: 64 at 64 Hz, where
a 4 s window alone would give 4. None, or a dictionary without the key (a direct
call), means the window's length: exactly the previous code path.

**Which spectrum each feature uses** is unchanged, and the same in the
reference package:

| Features | Spectrum | Reference `spectral.py` |
| --- | --- | --- |
| `spectral_power`, `spectral_relative_power` | periodogram of the whole epoch: no window, no padding, whatever `method` says | line 130 (`method="periodogram"`), computed in lines 83-86 |
| `spectral_flatness`, `spectral_entropy`, `spectral_edge_frequency` | the spectrum of `method`: by default the Welch PSD of these windows | line 144, computed in lines 87-103 |
| `spectral_diff` | spectrogram of these windows | lines 174-181 |

The comment in `NEURAL_parameters.py` said that the windows apply to the first
two features; corrected.

**What changes.** Only the four features of the last two rows. Summary change
(`feats_median_all`), 300 s test recordings, against the previous commit's
defaults, the band with the largest change:

| Feature | Clean | Artefacts |
| --- | --- | --- |
| `spectral_flatness` | -1.0 % | -1.6 % |
| `spectral_diff` | -27.1 % | -26.1 % |
| `spectral_entropy` | +7.8 % | +7.4 % |
| `spectral_edge_frequency` | +2.2 % | +1.9 % |

Every other output is bit-identical, per epoch and in the summaries, on both
recordings: the two power features, amplitude, FD, connectivity (its own
windows changed in 3f, section 11), rEEG and IBI. Columns and rows are unchanged.

**Accepted values of `n_fft`.** The reference package's `config._fft_size` (lines
92-94) requires an integer of at least 2, and its `spectral.stft` (lines 51-52)
raises `n_fft must be at least the spectral window length in samples` for
features that use windows. NEURAL accepts None (the original's behaviour) or a
whole number (numpy integers too) with the same limits, and raises `ValueError`
naming the setting before any feature is computed
(`spectral_features.check_fft_length`, called by `generate_all_features` and
`main_spectral`), e.g. `params['spectral']['n_fft'] must be at least the window
length in samples (for spectral_flatness); got 255, but a window of
params['spectral']['L_window'] = 4 s has 256 samples at 64 Hz`. As in the
reference package, the power features, and with the periodogram method also
flatness, entropy and the edge frequency, accept a shorter one. A `params` from
before this change lacks the key: `check_parameters` says so.

**NumPy numbers.** A NumPy scalar computes in its own type: `np.int8(4) * 64` is 0
(a window of 0 samples), and 4097 is rounded to 4096 in `np.float16` (a false
"shorter than the window" error at 1024 Hz). All numbers of the settings and
the sampling frequency are therefore converted to Python numbers
(`NEURAL_parameters.plain_number`, `plain_settings`) before any arithmetic, in
`generate_all_features`, the `main_*` functions and the window helpers (also
when these are called directly). Lists, such as the bands, are kept. Results with
Python numbers are unchanged (`tests/test_numpy_numbers.py`).

**High sampling rates.** 4096 samples cover a 4 s window up to 1024 Hz (a window
of 4097 samples needs at least 1024.25 Hz). Above that, the four features, and so a
default call, raise `ValueError` at the defaults, as in the reference package.
Before, they gave values. `n_fft = None` or a longer one (8192 at 2000 Hz) works.

**Hop difference at non-integer rates (removed in section 10).** At this commit
NEURAL's PSD hop is `ceil((L - 1) * 0.25)`, the reference package's `max(1, int(L - L * 0.75))`
(`spectral.py` 37-39). They are equal at every whole-number rate (checked for 1 to
1024 Hz). They differ by one sample when the window has 4k + 2 or 4k + 3 samples,
which needs a non-integer rate. With the previous 2 s / 50 % windows the hops at
63.93 Hz were equal (63).

| Rate | Window | Hop, NEURAL / reference | Windows in a 16 s epoch |
| --- | --- | --- | --- |
| 64, 100, 250, 256, 1000, 1024 Hz | 256 to 4096 | equal | 13 / 13 |
| 64.1 Hz | 256 | 64 / 64 | 13 / 13 |
| 63.93 Hz | 255 | 64 / 63 | 12 / 13 |
| 63.5 Hz | 254 | 64 / 63 | 12 / 13 |
| 99.9 Hz | 399 | 100 / 99 | 12 / 13 |
| 127.99 Hz | 511 | 128 / 127 | 13 / 13 |

Size at 63.93 Hz (the samples of the 64 Hz fixture input taken as 63.93 Hz, 8
channels, 72 epochs), the largest relative difference from the reference package:

| Feature | Summary | Per channel | Per epoch |
| --- | --- | --- | --- |
| `spectral_flatness` | 0.39 % | 0.95 % | 16 % |
| `spectral_diff` | 10 % | 21 % | 630 % |
| `spectral_entropy` | 0.08 % | 0.15 % | 3.2 % |
| `spectral_edge_frequency` | 0.014 % | 0.17 % | 1.7 % |

With only the reference package's hop put in place, in memory, all four agree to
2.9e-15 relative at 63.93 Hz (3.3e-15 at 127.99, 2e-15 at 255.9 Hz): the hop is the
only difference. `spectral_power` and `spectral_relative_power` use no hop and
agree at these rates. Not changed at this commit; section 10 adopts the reference
package's hop. No stored test value uses such a rate.

**Cross-machine tolerance of the 4096-point FFTs.** The comparison with the stored
fixture allows 1e-9 relative. Over the 17,346 values of the six spectral features
on the two inputs without NaN, at all three levels, the largest relative
difference was (always in `spectral_diff` per epoch):

| Variant | Largest relative difference |
| --- | --- |
| as committed (Python 3.14.7, NumPy 2.5.4, pandas 3.1.0) | 3.8e-15 |
| NumPy 2.5.3 with pandas 2.3.3; NumPy 2.4.6 with Python 3.14.5 | 3.8e-15 |
| CPU vector instructions switched off (NumPy's X86_V3 group) | 3.8e-15 |
| the FFT replaced by `rfft`, SciPy's FFT, or a Bluestein FFT | 1.9e-15, 3.2e-15, 3.6e-15 |
| the FFT replaced by the DFT's definition (a matrix product) | 6.7e-15 |
| noise of 1e-15 relative added to every FFT value | 1.6e-14 |
| every input sample moved by up to 1, 4 or 64 units in its last place (5 seeds) | 3.6e-15, 4.8e-15, 5.0e-14 |

So 1e-9 leaves a factor of about 20,000 even to the last one.
`spectral_edge_frequency` is a bin of the frequency axis, so a rounding difference
could move it by a whole bin (0.0156 Hz at 64 Hz): it was exact in every variant,
and in the 808 channel-epochs the chosen bin is better than the next by at least
1.7e-6 in cumulative power (2.6e-6 on the input with NaN), far above rounding.
Other processors and operating systems were not available here; the CI
runs the same comparisons there.

**Expected failures.** Of the 170 comparisons with the reference package, 37 now
pass and 133 are expected failures: the 12 of 3d, the 24 of
these four features on the two inputs without NaN, and one that was not
expected. On the input with NaN, the summary of `spectral_edge_frequency` is
equal although the two packages treated NaN differently before step 5: 11
channel-epochs have a value here and NaN in the reference package, which changes
the median of one channel only (F4_C4, 26.977 and 26.984 Hz), and that channel is not
one of the two middle ones of the eight, whose mean is the summary (27.0547 Hz). It is
listed with this reason in `STEP_5_HIDDEN` (removed in 5b, section 13) and had to pass; its per-channel and
per-epoch comparisons differ and stay expected failures.

**Not changed here.**

- An epoch shorter than a window (custom `EPOCH_LENGTH` below 4 s at the
  defaults; below 2 s before): NEURAL's `gen_STFT` repeats the epoch to fill the
  window, as before, so flatness, entropy and the edge frequency have values and
  `spectral_diff` is NaN with a warning; the reference package gives NaN for all
  six spectral features. The default 16 s epochs, and what the 50 % NaN rule leaves of
  them (more than 8 s), are always longer than a window.
- The spectral `L_window` and `overlap` are not range-checked (section 8; since
  section 10 they are).
- NaN inside epochs (step 5); bands with bins but no usable power, and the Bartlett
  hop (section 3; changed in section 10).
- Connectivity: `gen_cross_spectrum` also reads an `n_fft`, as `gen_spectrum`
  does, but the connectivity settings had none until 3f (section 11), so its FFT stayed as
  long as its 8 s window and its outputs are bit-identical (at this commit).

**Runtime.** Measured with the fork's settings after 3e (3f and step 4 not included),
as in section 8 (19 non-IBI features in one call, 8 channels at
64 Hz, one computer); original, 3d and 3e settings timed in turn in the same runs:

| Recording | Original | 3d | 3e | 3e / original | 3e / 3d |
| --- | --- | --- | --- | --- | --- |
| 300 s test recording (clean), median of 5 | 3.3 s | 12.5 s | 14.6 s | 4.4× (single runs 3.9–5.3×) | 1.16× |
| 60 min synthetic, median of 2 | 43.7 s | 154.5 s | 174.5 s | 4.0× (both runs) | 1.13× |

The 300 s times vary from run to run (2.8–3.5 s for the original settings). The four
windowed features, computed one by one on the 300 s recording, take 2.6 s; 1.2 s
with the 3d windows and 0.5 s at the original settings. 3f adds to this (section 11).

**Who assumed 2 s windows.** Checked in `src/`, `tests/`, `experiments/`, the docs
and the demos:

- `src/`: the docstring of `spectral_diff` said that inputs shorter than 3 s have a
  single window; at the defaults it is now 5 s at whole-number rates (checked at
  64 Hz: 319 samples one window, 320 two). The comment in `NEURAL_parameters.py` (above).
  The examples in the `gen_spectrum` and `gen_STFT` docstrings set their own
  windows. Nothing else depends on the length.
- `demos.py`: all five demos run.
- `experiments/sensitivity`: passes the original settings, now with `n_fft = None`;
  a quick run gives byte-identical JSON results to before.
- Tests: those with recorded values pass `original_settings()`, which now sets
  `n_fft = None`; the settings cases of `test_params.py` whose values became the
  defaults were changed.

**Restoring the original spectral windows:** `params['spectral'].update(L_window=2,
overlap=50, window_type='hamm', n_fft=None)`.

**Verification.**

- (a) Comparison with commit 5e5d4da on every stored case (52 cases, 48
  `generate_all_features` calls), with the original settings passed: all
  outputs, column names and printed text are identical, and so are the warnings
  (the same statements, some at shifted line numbers). `tests/data` is
  unchanged, and the original NEURAL in its own environments gives the committed
  reference files again (the windows file apart from its line endings).
- (b) At the defaults, the outputs of the other 19 features (15 non-IBI) are
  bit-identical to that commit's on both test recordings, warnings included.
- (c) The fixtures, as above.
- (d) The reference package at its defaults, in its own environment, on 13
  identical arrays: the three fixture inputs; their samples taken as 63.93, 64.1,
  127.99 and 255.9 Hz; and random walks at 64, 100, 256, 63.93, 1000 and 1024 Hz. Where
  the hops are equal and there are no NaN, the six features agree per epoch, per channel and in the
  summary to at most 3.8e-15 relative (EEG-like) and 3.4e-14 (random walks); with
  the reference's hop in memory, the random walk at 63.93 Hz agrees to 1.4e-13. On the input
  with NaN every epoch value that both have agrees to 3.8e-15; the reference gives
  NaN for 44 more values per banded feature and 11 of the edge frequency (step 5).
- (e) Values of `n_fft` accepted and rejected, per feature and method, as recorded
  from the reference package (`tests/test_spectral_windows.py`; NEURAL also
  accepts None and numpy integers).

## 10. Hops and window counts of the reference package

**Setting.** New top-level `params['HOP_RULE']`: `'reference'` (default) or
`'original'`, for every kind of window at once. `generate_all_features` gives it
to the groups that compute windows, with their settings
(`NEURAL_parameters.group_settings`), because their feature functions see only
their group. A feature function called directly with a group's dictionary uses
`'reference'` unless the dictionary has a `HOP_RULE`. One setting rather than one
per group, as mixing the rules has no use, and the original is one line:
`params['HOP_RULE'] = 'original'`. Another value, or a complete `params` without
the key, raises `ValueError`.

**Formulas.** `utils.hop_length` has the reference package's expressions as they
are written there, so that the floating-point results are the same too:

| Windows | Reference (`'reference'`) | Where in the reference package | Original NEURAL (`'original'`) |
| --- | --- | --- | --- |
| ordinary epochs | `size - int(size * overlap // 100)` | `extraction.py` 210 | `ceil(size * ((100 - overlap) / 100))` |
| spectral | `max(1, int(size - size * overlap / 100))` | `spectral.py` 37-39 | `ceil((size - 1) * ((100 - overlap) / 100))` |
| connectivity | the same; Bartlett: overlap 0, a hop of `size` | `connectivity.py` 58 and 103-105 | the same as spectral; Bartlett: `size - 1` |
| rEEG's range windows | `max(1, int(np.ceil(base * (1 - overlap / 100))))` | `_numeric.py` 77-83 | `ceil(base * ((100 - overlap) / 100))` |

`base` is `size`, `size - 1` for 'hamm' and `size + 1` for 'hann'. The epoch hop no
longer depends on the type of window (`overlap_epochs`' `window_type`, always 'rect'
in `generate_all_features`). The only place that computes a hop is
`utils.gen_epoch_window`; `epoch_count`, `overlap_epochs`, `get_max_num_epochs`,
`reeg_window_rows` and `range_windows` (in `generate_all_features`), `gen_STFT` and
`rEEG.gen_rEEG` take it from there. `preprocessing_EEG.overlap_epochs`, the unused
copy with stored outputs, keeps the original rule. rEEG's own 128 s windows already
followed the reference package (section 7).

**Coherence threshold.** The analytic threshold 1 - alpha ** (1 / (count - 1)) now
uses the actual number of windows, `count = (n - size) // hop + 1`, and a pair with
fewer than two is NaN, without a warning (`connectivity.py` 103-108;
`connectivity_features.coherence_window_count`). With `MISSING_DATA_RULE = 'original'` (before
step 5, the default) NaN samples are removed from each channel separately, and n is then the
shorter of the two. (With the
first channel's length, one missing sample in the second can give 2 windows in the
threshold and 2 and 1 in the spectra, whose product numpy broadcasts: a wrong value
that depended on the order of the channels.) Before: the nominal
`floor(len(x1) / (Fs * L_window))`, kept with `'original'`.

**What changes at the defaults** (of this commit; its connectivity windows, 8 s Bartlett, changed
in section 11).

| | Whole-number rates | Other rates |
| --- | --- | --- |
| Ordinary epochs, rEEG's windows, their rows | unchanged (hops equal) | unchanged |
| `spectral_flatness`, `_entropy`, `_diff`, `_edge_frequency` | unchanged | changed where the 4 s window has 4k + 2 or 4k + 3 samples |
| `connectivity_BSI` | changed: Bartlett hop of L, was L - 1 | changed |
| `connectivity_coh_mean` | changed: the same, and the count where samples are missing | changed: the same, and the count |
| every other feature | unchanged | unchanged |

Against commit 49b6374, bit for bit: 17 of the 19 non-IBI features are identical at
64, 64.1, 100, 128 and 256 Hz and on the input with NaN, 13 at 63.93, 63.5, 99.9,
127.99 and 255.9 Hz (all but BSI, coherence and those four). Summary changes on the 300 s
test recordings: BSI -0.7 to +1.0 % per band (clean), -0.3 to +1.8 % (artefacts);
coherence -0.7 to +0.3 % (clean), -17 to -8 % (artefacts).

**Agreement with the reference package**, largest relative difference at the
defaults, 64 Hz fixture input taken as 63.93 Hz (72 epochs, 8 channels):

| Feature | Summary, before | Summary, now | Per channel and epoch, now |
| --- | --- | --- | --- |
| `spectral_flatness` | 0.39 % | 2.8e-16 | 1.3e-15 |
| `spectral_diff` | 10 % | 6.6e-16 | 2.9e-15 |
| `spectral_entropy` | 0.079 % | 1.1e-16 | 5.8e-16 |
| `spectral_edge_frequency` | 0.014 % | 0 | 2.6e-16 |

Over ten rates (64, 63.93, 63.5, 64.1, 100, 99.9, 127.99, 128, 255.9, 256 Hz) and all
three levels: at most 3.8e-15 for the six spectral features. With the reference
package set to NEURAL's connectivity windows of this commit (Bartlett PSD, 8 s, FFT as long
as the window), `connectivity_BSI` and `connectivity_coh_mean` agree with it to
1.2e-15 at all ten rates, per epoch and in the summary; before, BSI differed by
0.2-1.1 % in the summary, and coherence by 0.5 % (64 and 256 Hz) to 100 % (it was 0
at 63.93, 64.1, 99.9, 127.99 and 255.9 Hz). On the input with NaN, coherence agrees
too (5.6e-16 per epoch: at 64 Hz a channel with missing samples has one window left, and the
reference package leaves the pair out); BSI did not before step 5 (it does since 5b, section 13).

**Ordinary epochs at custom overlaps.** At 100 Hz with 16 s epochs and 44 %
overlap, 2,496 samples have two epochs, starting at 0 and 896, as in the reference
package. The original's floating-point hop is 897 and gives one. Of the whole-number
overlaps 0 to 99 %, with 16 s and 64 s epochs at 64, 100, 63.93, 99.9 and 127.99 Hz, the
two rules differ only at 100 Hz with 44, 45, 72, 86 and 93 %.

**Limits.** The minimum of one sample in the spectral and range-window formulas
gives a hop of 1 for an overlap of 100 % or more, and for an empty window. (The
ordinary-epoch formula has no such minimum: it gives 0 at 100 %, which validation
already rejects, section 8.) The settings of the windows are therefore checked first, with
the reference package's limits (`config.py` 85-87, `extraction.py` 161-167): `L_window` finite, above 0 s and at least
two samples, `overlap` from 0 to 99 %. `ValueError` names the setting, before any feature
is computed, for the features that use the windows: the four spectral ones,
`connectivity_BSI` and `connectivity_coh_mean`, and rEEG
(`NEURAL_parameters.check_windows`). Before, these settings failed as `Feature
function not found` (rEEG: `ZeroDivisionError`) or, with a negative overlap, were
accepted. With `'original'` they still do. `hop_length` checks the same when it is
called directly.

**At this commit** coherence at the defaults had two 8 s windows and the threshold 0.95
(until section 11), and was NaN for a pair whose missing samples left fewer than two
complete windows in the epoch. At 64 Hz one missing sample was enough; at 64.1 and
127.99 Hz the epoch had a sample to spare, and losing one left two windows.
In the artefacts test recording it was NaN in 35 of 72 rows (the 16 that the 50 % rule
skips and 19 with fewer missing samples). Before, these 19 were not usable either: the
coherence of a single window is 1 in every bin, and the threshold of 1 set to 0 the bins
that rounding had left below it (one row 0, the others 0.34 to 0.80). Gaps could make connectivity
fail before step 5 (section 8).

**Runtime** is unchanged within noise: the 19 non-IBI features on the 300 s test
recording took 16.0 s (median of 10) with commit 49b6374 and 16.3 s now at the defaults,
3.6 and 4.1 s at the original settings (single runs 2.7-5.2 s); on the 60 min synthetic
recording 205.8 and 199.7 s, and 51.6 and 51.5 s (means of 2 runs, in turn).

**Restoring the original:** `params['HOP_RULE'] = 'original'`.

**Verification.**

- (a) `utils.hop_length` against the reference package's own functions (for the epochs,
  which have none, its expression), in its environment, on 2,998 window lengths (2 to
  2,099 samples, and 900 up to 200,000) and 73 overlaps (whole and fractional): 1,094,270
  comparisons, all equal. Epoch starts (its `_epochs`) and, for windows below 1,000 samples,
  numbers of frames (its `stft`) in 2,368 cases at 74 rates. The
  grid in `tests/test_hops.py` (14 rates, among them 63.93, 63.5, 64.1, 99.9, 127.99 and
  255.9 Hz; overlaps 0, 1, 25, 33.3, 44, 50, 75, 90 and 99 %; every kind of window) was
  recorded from it.
- (b) The values above, from the reference package in its own environment.
- (c) With the original settings (`HOP_RULE = 'original'`): every stored case is
  identical to commit 49b6374 (52 cases, 48 `generate_all_features` calls: outputs, names,
  printed text, warnings apart from line numbers). So are 682 further outputs at the ten
  rates above and on the input with NaN: all 19 non-IBI features with the original settings,
  and those that use the changed windows with 44 % overlaps, 75 % overlaps, 'hamm' range
  windows and Welch BSI. `tests/data`
  is unchanged, and the original NEURAL in its own environments gives the committed
  files again (the windows file apart from its line endings).
- (d) At the defaults: the features listed above change and no other, and the only
  warning that changes is the coherence's division by zero, which is gone.
- (e) The demos run, and a quick run of `experiments/sensitivity` (which passes the
  original settings, now with this rule, also to the functions it calls directly) gives
  byte-identical JSON results.

## 11. Connectivity windows: Welch, 4 s Blackman-Harris, 75 % overlap, 4096-point FFT (3f)

**Settings.** The reference package's `ConnectivityConfig` (`config.py` 178-182), for
`connectivity_BSI` and `connectivity_coh_mean`:

| `params['connectivity']` | Reference package | Now | Before (the original NEURAL's) |
| --- | --- | --- | --- |
| `method` | `method: str = "psd"` (178) | `'PSD'` | `'bartlett-PSD'` |
| `L_window` | `window_seconds: float = 4` (179) | 4 s | 8 s |
| `overlap` | `overlap_percent: float = 75` (180) | 75 % | 75 %, unused by Bartlett |
| `window_type` | `window: str = "blackmanharris"` (181) | `'blackmanharris'` | `'hamm'`, unused by Bartlett |
| `n_fft` (new) | `n_fft: int = 4096` (182) | 4096 | none (None): as long as the window |
| `coherence_zero_level`, `coherence_zero_alpha` | `threshold: str = "analytic"`, `alpha: float = 0.05` (183-184) | `'analytic'`, 0.05 | the same |

**Which spectrum each feature uses**, in both packages:

- BSI: the Welch PSD of every channel with these settings, scaled (`connectivity.py`
  160-166 and 176-181, from `spectral.py` 87-106). The scaling cancels in BSI.
- Coherence: the mean over the windows of the cross spectrum and of the two power spectra
  (`connectivity.py` 58-76). The reference package limits the result to the range from 0 to 1
  (line 78), which NEURAL does not: only rounding can exceed 1.
- `connectivity_corr`: no spectrum. Its filters are those of step 4 (section 12).

The windows, hop and padding are those of sections 9 and 10. `n_fft` is read by
`gen_spectrum` and `gen_cross_spectrum` (it was not set before). None, or a dictionary
without the key (a direct call), is the previous code path.

**Analytic threshold.** `connectivity_coh` no longer switches to the Bartlett PSD when
the threshold is analytic: the formula 1 - alpha ** (1 / (L - 1)), L being the number of
complete windows including their overlap (reference `docs/definitions.md`, "Processing
defaults"; `connectivity.py` 102-108), holds for both. A 16 s epoch has 13 windows,
a threshold of 0.2209, at 64, 63.93 and every other rate tested (15 rates from 63.5 to 1024 Hz;
the counts and the frames equal the reference package's). The former switch failed: its
warning was given a list as its message, which Python's warnings registry cannot store,
from the second one on, so the Welch PSD with the analytic threshold gave
`Feature function not found` from the second epoch on. That is gone, and with it the
printed text (`tests/test_connectivity_windows.py`). Of 'periodogram' and 'robust-PSD',
which coherence cannot use, NEURAL still says so and computes the Bartlett PSD, as before;
the reference package rejects them. The spelling of the method (upper or lower case) no longer
matters there either, as elsewhere: without the switch, 'robust-psd' would have given a
coherence of medians, but 'robust-PSD' a Bartlett one.

**NumPy numbers.** `coherence_window_count`, called directly, subtracted the window length
from a count given as a NumPy unsigned integer in that type: with the 8 s Bartlett windows
at 64 Hz (512 samples) `np.uint16(511)` gave 128 instead of 0, because 511 - 512 is 65535.
It now converts to Python ints, as elsewhere (`plain_number`; section 9).

**Accepted values of `n_fft`.** As for the spectral one (section 9): None or a whole
number of at least 2 and, for the features that use windows, at least the window length;
else `ValueError` names the setting before any feature is computed
(`connectivity_features.check_connectivity_fft_length`, called by `generate_all_features`
and `main_connectivity`), e.g. `params['connectivity']['n_fft'] must be at least the window
length in samples (for connectivity_coh_mean); got 255, but a window of
params['connectivity']['L_window'] = 4 s has 256 samples at 64 Hz`. The reference package's
values were recorded (`config._fft_size`, lines 92-94; `spectral.stft`, lines 50-52):
`connectivity_corr`, and BSI with the method 'periodogram', accept a shorter one. A 4 s
window has 4097 samples or more from 1024.25 Hz on: BSI and coherence, and so a default
call, raise at the defaults, as in the reference package. `n_fft = None` or a longer one
works. A `params` from before this change lacks the key: `check_parameters` says so.

**What changes.** Only these two features. Summary change (`feats_median_all`), 300 s test
recordings, against the previous commit's defaults, per band (delta, theta, alpha, beta):

| Feature | Clean, before | Clean, now | Artefacts, before | Artefacts, now |
| --- | --- | --- | --- | --- |
| `connectivity_BSI` | 0.220, 0.228, 0.206, 0.223 | 0.113, 0.100, 0.105, 0.111 | 0.269, 0.275, 0.248, 0.262 | 0.134, 0.123, 0.121, 0.133 |
| `connectivity_coh_mean` | 0.102, 0.078, 0.119, 0.100 | 0.412, 0.380, 0.427, 0.395 | 0.100, 0.097, 0.129, 0.107 | 0.394, 0.381, 0.446, 0.380 |

The change is -49 to -56 % (BSI) and 3.6 to 4.9 times (coherence) on the clean recording, and
-49 to -55 % and 3.4 to 3.9 times on the artefacts recording: the two windows of a 16 s epoch gave very
variable spectra and a threshold of 0.95, which set most of the coherence to 0. Every row but the 16 that
the 50 % rule skips now has coherence in the artefacts recording (35 were NaN). On 300 s of clean
synthetic data (8 channels), coherence at 63.93 Hz is between 0.195 and 0.558 in all 71
rows and bands; no value is 0. (With the hop rule before section 10, all were.)
Every other output is bit-identical, per epoch and in the summaries: the other 17 non-IBI
features and IBI. Columns and rows are unchanged.

**Agreement with the reference package**, in its own environment, at its default settings
and with no missing samples, on 22 arrays: the fixture inputs (and their samples taken as 63.93, 63.5, 64.1, 65, 99.9,
100, 127.99, 128, 200, 250, 255.9 and 256 Hz), partially coherent noise at 64, 63.93, 256, 1000 and 1024 Hz, and random
walks at 64, 63.93 and 256 Hz. The largest relative difference (3,084 per-epoch values per feature):

| | Per epoch | Summary |
| --- | --- | --- |
| `connectivity_BSI`, without the random walks | 1.1e-15 | 5.5e-16 |
| `connectivity_coh_mean`, without the random walks | 7.2e-16 | 3.9e-16 |
| `connectivity_BSI`, random walks | 9.4e-15 | 3.3e-15 |
| `connectivity_coh_mean`, random walks | 1.8e-14 | 4.6e-15 |

NaN are in the same places (none). There are no per-channel values: the spectra of the
eight single channels agree to 1.8e-15 relative (2.7e-13 on random walks), and the
coherence of the three single pairs to 1.4e-15 absolute (9.1e-14), in 22 to 40 epochs each at 64,
63.93, 127.99 and 256 Hz, and the same bins are set to 0 in all of them. Other settings
(4 s Bartlett windows with a 4096-point FFT, 8 s Bartlett windows with an FFT as long as
the window, 2 s Hann windows with 50 % overlap and an 8192-point FFT, alpha 0.5) agree to
4.9e-14 at worst, on the random walks. On the input with NaN, BSI differed and coherence failed
before step 5 (section 8); since 5b both agree (section 13).

**Cross-machine tolerance.** As in section 9, the stored fixture (824 values of these two
features, inputs without NaN) is compared within 1e-9 relative. The largest relative difference
was 5.7e-16 as committed (Python 3.14.7, NumPy 2.5.4; the same with NumPy 2.5.3 and with NumPy 2.4.6 and Python
3.14.5), 6.3e-16 with `rfft`, SciPy's or a Bluestein FFT, 1.2e-15 with noise of 1e-15 relative added to
every FFT value, and 9.2e-15 with every input sample moved by up to 64 units in its last place. Coherence
is thresholded, so a rounding difference could set a bin to 0 or not: of the 449,175
bins (60,595 below the threshold) the nearest is 1.8e-8 from it, far above rounding.

**Expected failures.** The 8 comparisons that waited only for 3f (BSI and coherence on
the 64 and the 256 Hz input, summary and per epoch; there are no per-channel values)
pass. Of the 170 comparisons 45 now pass and 125 are expected failures: 79 wait for
step 4, 21 for step 5, 17 for both, 8 for step 6. Among the 21 are the 4 of these two
features on the input with NaN, BSI as a mismatch and coherence as the known failure
(`KNOWN_FAILURES`).

**`HOP_RULE = 'original'`.** It keeps the nominal number of windows in the threshold,
floor(samples / (Fs * L_window)), also with the Welch PSD (with the defaults and 16 s
epochs: 4 instead of 13). The original never got there, as it switched to Bartlett. With
the original settings, whose method is `'bartlett-PSD'`, it is exactly the original's
(`tests/test_connectivity_windows.py`).

**Not changed here.**

- Missing samples (step 5): section 13; before it, section 8 ("Gaps before step 5").
- A signal shorter than one window, called directly: BSI repeats it to fill the window,
  where the reference package gives NaN (as the spectral features in section 9).
- The surrogate threshold (`IndexError`) and no threshold (`''`) still fail, reported
  as `Feature function not found` (section 5).
- The name of the bands, pairs and the median over the pairs: as before.

**Runtime.** Measured with the settings of this commit, as in sections 8 and 9 (19
non-IBI features in one call, 8 channels at 64 Hz, one computer). The original, 3e (the
previous commit's) and 3f settings were timed in turn in the same runs:

| Recording | Original | 3e (the previous commit's defaults) | 3f | 3f / original | 3f / 3e | 3e / original |
| --- | --- | --- | --- | --- | --- | --- |
| 300 s test recording (clean), median of 7 | 2.61 s | 11.45 s | 12.37 s | 4.7× (single rounds 4.6-4.8) | 1.08× | 4.4× |
| 60 min synthetic, median of 2 | 37.8 s | 144.8 s | 155.6 s | 4.1× (3.9 and 4.4) | 1.07× | 3.8× |

Each round runs the three settings in turn. BSI and coherence, computed one by one
on the 300 s recording (best of 3), take 0.45 and 0.63 s (3e: 0.13 and 0.16 s; the original
settings: 0.02 and 0.03 s). `connectivity_corr` is unchanged.

**Who assumed the 8 s Bartlett windows.** Checked in `src/`, `tests/`, `experiments/`, the docs and
the demos:

- `src/`: nothing else calls `main_connectivity`, `gen_coherence` or `gen_cross_spectrum` with
  settings of its own (`generate_all_features` passes the group). The comment in
  `NEURAL_parameters.py` said that the analytic threshold needs Bartlett; corrected.
- `demos.py`: all five demos run.
- `experiments/sensitivity`: passes the original settings, with `n_fft = None` in the
  connectivity group; a quick run gives byte-identical JSON results to before.
- Tests: those with recorded values pass `original_settings()`, or the Bartlett windows
  explicitly; the settings cases of `tests/test_params.py` whose values became the defaults
  were changed.
- The app that uses the original commit 78c9425 is unaffected.

**Restoring the original connectivity windows:** `params['connectivity'].update(method='bartlett-PSD',
L_window=8, overlap=75, window_type='hamm', n_fft=None)`, with `params['HOP_RULE'] = 'original'`
for its hop and window count.

**Verification.**

- (a) Comparison with commit 93e4228, the code before this change. With the original settings passed: every
  stored case (62 outputs, 59 `generate_all_features` calls: the two recordings, the edge and input-type
  cases, the windows and the read-only arrays; 2, 3 and 8 channels; a direct call), and 205 further
  outputs at ten rates (64, 63.93, 63.5, 64.1, 99.9, 100, 127.99, 128, 255.9 and 256 Hz; Welch and robust BSI, periodogram,
  16 s epochs, the reference hop rule, and the input with NaN, where coherence fails as before). With the former
  connectivity defaults passed explicitly, the other settings at their defaults: 84 outputs on 14 inputs (with both
  hop rules). All outputs, column names, printed text and warnings (message and file) are
  identical. `tests/data` is unchanged.
- (b) The reference package in its own environment, as above.
- (c) At the defaults, the other 17 non-IBI features and IBI on 14 inputs (both recordings, the three
  fixture inputs, and nine other rates): identical to that commit.
- (d) `np.uint16(511)` and 7 NumPy types for 11 lengths give the count of the Python number
  (`tests/test_hops.py`).

## 12. The feature filter of the reference package (step 4: 4b, 4c)

**Settings.** New `params['FILTER_RULE']` (4b), top level beside `HOP_RULE`; default `'reference'`
since 4c. It sets the band-pass filter of the 11 features that filter: the four amplitude features,
`FD`, `connectivity_corr` and the five rEEG features (`NEURAL_parameters.FILTER_GROUPS`:
amplitude, FD, rEEG and connectivity, which `group_settings` gives it). A group's dictionary
without the key means `'reference'`, as for `HOP_RULE`; a complete `params` needs it
(`check_parameters`); any other value raises `ValueError` naming it, for every request, before
anything is computed. The reference package has no setting for the order or the taper; neither
has this one.

| `FILTER_RULE` | Filter | Where | NaN |
| --- | --- | --- | --- |
| `'reference'` (default) | each channel's whole recording, as given to `generate_all_features` after empty channels are dropped: NaN set to 0, a Tukey taper (alpha 0.05) over the whole length, a Butterworth band-pass of design order 21 in second-order sections (`signal.butter(21, (low, high), btype='bandpass', fs=Fs, output='sos')`), forwards and backwards (`signal.sosfiltfilt`, SciPy's default padding), NaN restored (`utils.bandpass_recording`); the epochs and rEEG windows are then cut from it | once per channel and band per call (`generate_all_features.RecordingFilters`), shared by all features of the call | `FILTER_REPLACE_ARTEFACTS` has no effect |
| `'original'` | each epoch (or rEEG window) on its own: order-5 low-pass then high-pass in (b, a) form (`utils.filter_butterworth_withnans`), as before | in each feature function, per epoch | as `FILTER_REPLACE_ARTEFACTS` says (default `'nans'`) |

Reference package: `_numeric.py` 124-138 (`_bandpass_sos`, `bandpass`, copied expression for
expression), `extraction.py` 50-64 (`_RecordingFilters`), 241-256 (amplitude, FD), 290-304
(`connectivity_corr`) and 329-331 (rEEG); `docs/definitions.md` 58 ("Feature filters"), 106-109
(NaN set to 0, the taper and the SOS filter on the whole recording, NaN restored; the burst
detector does not use them), 274 and 569-571 (version 0.1's per-epoch fifth-order filters
replaced), 768.

**Whole recording first, then epochs.** `RecordingFilters.get` filters a channel in row order and
returns the result as a Series with the channel's row index. The filtered epochs are cut from it by
the same code as the raw ones: `overlap_epochs` for the ordinary epochs, and
`reeg_window_samples` (factored out of `generate_all_features`) for rEEG's own windows. So a
datetime or text index picks by position and an integer index by label, as pandas < 3 did, for the
filtered samples exactly as for the raw ones. Each feature function gets the filtered samples of
its epoch (new keyword `filtered`, one array per band; `connectivity_corr`: [band][channel]). Which
epochs are used is still decided on the raw samples (`EPOCH_IGNORE_PRC_NANS`, then 50 %; since 5b by the reference package's rule, section 13);
the NaN are in the same places in both. Called directly without `filtered`, `main_amplitude`,
`main_fd`, `main_rEEG`, `main_connectivity` and `connectivity_corr` take the array they are given
for the whole recording and filter it themselves. `connectivity_corr` takes each channel's NaN
places from its filtered samples (`np.flatnonzero`, 1-D, also when empty) and leaves out those of
either channel of a pair, as before.

**An epoch depends on the whole recording.** The same 16 s give other values when the recording
is cut differently, or has a gap elsewhere: the taper scales the first and last 2.5 % of the
recording (7.5 s of 300 s; 90 s of 60 min), and a gap is a step to 0 in the filter's input, so the
samples near it change, also in epochs that hold no NaN. This is the reference package's
definition. Whoever processes a recording in pieces (the app, streaming) gets other values than for
the whole recording. Per epoch, with the taper against the same filter without it (clean test
recording, the new defaults). The first and last rows: the median over channels of the relative
change, per band, with its sign (FD's last row at 300 s: the median of the absolute change, as
the channels change both ways). The last column counts the rows in which the largest change, over
channels and bands, is above 1 %:

| Recording (taper at each end) | Feature | First row (median over channels) | Last row (median over channels) | Rows with a change above 1 % in some channel |
| --- | --- | --- | --- | --- |
| 300 s (7.5 s) | `amplitude_env_mean` | -33.3, -29.1, -28.7, -31.5 % | -19.9, -25.1, -23.8, -24.3 % | 4 of 72 (the first two, the last two) |
| | `connectivity_corr` | +42.9, +50.1, +20.2, +15.5 % | +10.8, +57.2, +56.1, +35.3 % | 4 of 72 |
| | `FD` | -0.5 % | 0.4 % (absolute) | 0 of 72 (3 above 0.1 %) |
| | `rEEG_median` | -2.6 % (window at 0 s) | | 1 of 3 windows |
| 60 min (90 s) | `amplitude_env_mean` | -99.9, -99.9, -99.9, -99.9 % | -99.8, -99.9, -99.9, -99.9 % | 42 of 897 |
| | `connectivity_corr` | +40.4, +103.3, +83.6, +75.3 % | +32.7, +122.5, +74.2, +60.0 % | 43 of 897 |
| | `FD` | -1.0 % | +1.1 % | 4 of 897 (35 above 0.1 %) |
| | `rEEG_median` | -39.7 % | -17.8 % (window at 3456 s) | 3 of 55 windows |

The amplitude envelopes and rEEG shrink at the ends (the taper scales the samples down); 90 s
of taper covers the first 21 and the last 21 or so 16 s epochs of a 60 min recording almost
entirely, hence the -99.9 %. The skewness and the correlation move both ways. A filter's
response reaches a little further than the taper itself: at 300 s, the median over channels of
`amplitude_env_mean` changes by more than 1e-6 relative in 25 of 72 rows.

**Limits** (with `'reference'`, for the features that filter, after the epoch and rEEG length
checks and before anything is computed; outside the `try` blocks that report "Feature function not
found"):

- each band: finite edges, the upper above the lower and below the Nyquist frequency
  (`spectral_features.check_band`), and the lower above 0 Hz (the reference's `config.Band`).
  `'original'` keeps accepting a lower edge of 0 (a low-pass);
- the recording longer than the filter's padding: more than 129 samples
  (`utils.bandpass_pad_length`, computed from the design as SciPy does: 3 * (2 * 21 + 1); 129
  samples raise in SciPy, 130 work). The default 16 s epochs are long enough from 8.125 Hz;
- every channel finite: an infinite sample raises `ValueError` naming the channel (the reference
  rejects infinity in any input: `extraction.py` 104-107); the filter would spread it over the
  whole channel. The features that do not filter are
  computed as before; with `'original'`, the original filter fails on it with `IndexError`, as
  before.

`ValueError` names the band (`params['amplitude']['freq_bands'][0] [0, 4] Hz: ...`) or the channel
(`Channel 'C3_T3': infinity is not a valid EEG sample; use NaN for missing values ...`). The
feature functions called directly check the same, for the array they are given
(`utils.check_bandpass`, `utils.check_finite_samples`).

**What changes.** The 11 features that filter. The other 8 non-IBI features and IBI are
bit-identical to 4b at the defaults. Summary change (`feats_median_all`) on the two 300 s test
recordings, the original filter against the reference filter, the other settings at the new
defaults; per band (delta, theta, alpha, beta), or the one band:

| Feature | Clean | Artefacts |
| --- | --- | --- |
| `amplitude_skew` | -11.6, -57.6, -78.6, +1.6 % | -2.4, -53.9, -75.5, +7.7 % |
| `amplitude_kurtosis` | -2.5, -1.5, -0.4, -0.0 % | -2.5, -1.2, +0.2, +0.5 % |
| `amplitude_env_mean` | +4.4, +45.9, +26.4, +4.8 % | +0.4, +44.2, +30.4, +5.4 % |
| `amplitude_env_SD` | -1.5, +49.2, +28.1, +5.5 % | +1.9, +44.8, +35.5, +6.0 % |
| `FD` (0.5-30 Hz) | +0.1 % | +0.1 % |
| `connectivity_corr` | -3.4, -2.6, +7.7, +0.3 % | -4.9, -8.3, +1.6, +1.5 % |
| `rEEG_median` (1-20 Hz) | -1.3 % | +1.3 % |
| `rEEG_lower_margin` | +1.5 % | -0.1 % |
| `rEEG_upper_margin` | +3.5 % | +3.6 % |
| `rEEG_CV` | +5.5 % | +3.2 % |
| `rEEG_asymmetry` | +46.7 % | +61.0 % |

Such changes are expected: they are a change of definition, from a fifth-order filter of each
16 s epoch (whose start-up transients and NaN filling enter every epoch) to an order-21 filter of
the whole recording. The skewness of the theta and alpha bands is close to 0 (0.002 to 0.009), so
its relative change is large.

**Agreement with the reference package.** In its own environment, at its default settings, on
identical arrays (8 channels, 150 s; EEG-like signals, random walks and white noise) at 64, 63.93,
63.5, 64.1, 100, 127.99, 255.9 and 256 Hz, with `generate_all_features` at the new defaults
(`params=None`): all 120,048 values of the 11 features (summary, per channel, per epoch) within the
regression tolerance; the four amplitude features, `rEEG_median`, `rEEG_upper_margin` and
`rEEG_CV` bit-identical, the others within 1.6e-16 (`rEEG_lower_margin`), 7.1e-15 (FD), 4.9e-13
(`rEEG_asymmetry`) and 2.2e-12
(`connectivity_corr`, per epoch) relative. At 63.93 Hz the rEEG windows (64 range windows of 127
samples, 8128 samples) and their rows are the reference's. The filtered samples are bit-identical
to the reference's `bandpass` on this machine (`tests/test_feature_filter.py`).

**Cross-machine tolerance.** The poles of the order-21 design are close to the unit circle
(7.1e-4 for 0.5-4 Hz at 256 Hz), so rounding matters more than for the order-5 filters. Measured
when step 4 was planned, with the reference filter emulated, against the stored fixture: with SciPy 1.3.1 / NumPy 1.17.1 (the 2020 environment) at most 4.5e-12
(correlation) and 2.2e-11 (asymmetry) relative, the skewness 1.4e-9 where it is nearly 0; with
every SOS coefficient, pole or input sample moved by one unit in the last place at most 4.3e-11
(skewness 2.5e-9); none outside the tolerance (relative 1e-9, absolute 1e-12), which is kept.
To tell a design difference from a filtering one in CI (Windows and Ubuntu, pandas 2 and 3, with
no reference package), `tests/test_feature_filter.py` compares the SOS of the six default bands at
64, 63.93 and 256 Hz with the reference's, each row within 1e-12 of its largest coefficient, and
filtered samples of the fixture inputs and of short arrays with NaN at the start, middle and end
with the reference's, within 1e-9 of the channel's largest value
(`tests/feature_filter_reference_0.6.1.json`, made by `tests/make_feature_filter_reference.py` in the
reference package's environment, like the fixture). The test summary prints the largest fraction
of the tolerance used per feature.

**Expected failures.** `DONE` now holds step 4. The 79 comparisons that waited only for it pass: the
four amplitude features, FD and `connectivity_corr` on the 64 and 256 Hz inputs (34), and the five
rEEG features on all three inputs, the one with NaN included (45). Of the 17 that waited for steps 4
and 5 (the amplitude features, FD and `connectivity_corr` on the input with NaN), one passes by
coincidence and gets an entry in `STEP_5_HIDDEN`: the summary of `amplitude_kurtosis`. Every value
that both packages have is equal; two epochs of F4_C4 (starting at 108 and 124 s) have a value here
and NaN in the reference package (its 20 % rule), which changes F4_C4's per-channel median in the
delta band only (2.882629 here, 2.826561 there); F4_C4 ranks 2nd of 8 in both, so it is not one of
the two middle channels whose mean is the summary (2.923501). Its per-channel and per-epoch
comparisons stay expected failures. Of the 170 comparisons 125 now pass and 45 are expected
failures: 37 wait for step 5 (the 21 of section 11 and these 16; they pass since 5b, section 13)
and 8 for step 6; none passes unexpectedly. 19 of the 23 features match at the defaults on the inputs without NaN (all but the
four IBI features); since 5b, 19 of 23 on the tested recordings, the input with missing samples included.

One pinned failure of step 5 changes its cause (`tests/test_params.py`,
`test_known_failure_with_a_channel_without_data_in_an_epoch`, since 5b
`test_a_channel_without_data_in_an_epoch`): at the defaults, a channel with no
sample left in an epoch still makes `connectivity_corr` fail, but in `signal.hilbert` (`ValueError:
N must be positive.`, as the pair has no sample left) instead of in the original filter
(`IndexError`, which it still is with the original settings). Since 5b the default leaves that
pair out of the epoch, and the failure is pinned with the original missing-data rule only.

**Not changed.** The preprocessing filters (`preprocessing_EEG` 164, 316, 373 and 466: artefact
detection, the referential and coupling checks, the low-pass before downsampling), which the
reference excludes (`docs/definitions.md` 106); `utils.filter_butterworth_withnans`,
`utils.filter_zerophase` and `mfiltfilt`; the six spectral features, BSI and coherence (no filter);
IBI (its own detector, step 6). `remove_artefacts` and `main_preprocessing` give the same with
either rule as the default.

**Runtime.** The 19 non-IBI features in one call, 8 channels at 64 Hz, the three settings in turn
in each round, nothing else running:

| Recording | Original | 3f-equivalent (the new defaults with `FILTER_RULE = 'original'`) | 4c | 4c / original | 3f-equivalent / original |
| --- | --- | --- | --- | --- | --- |
| 300 s test recording (clean), median of 7 | 2.45 s | 11.45 s | 6.89 s | 2.81× | 4.67× |
| 60 min synthetic (the clean recording repeated), median of 2 | 32.27 s | 140.82 s | 84.16 s | 2.61× | 4.36× |

The reference filter is faster: each channel and band is filtered once per call instead of once
per epoch (16 s epochs overlap by 75 %, so every sample was filtered four times per band), and
the filtered recordings are shared by the features of a call. Memory is larger:
`connectivity_corr` alone had a peak of 35 MB of traced memory at 300 s (7 MB with the original
filter) and 434 MB at 60 min (88 MB): it holds the filtered epochs of every channel and band of
the recording at once, four times the samples because of the overlap, besides the filtered
recordings. Cutting them epoch by epoch would bring this down; not done here.

**Who assumed the per-epoch filter.** Checked in `src/`, `tests/`, `experiments/`, the docs and the
demos:

- `src/`: only the four feature groups called `utils.filter_butterworth_withnans` for features;
  `main_amplitude` and `main_fd` without settings now use `group_settings`, as the others, so an
  edited `NEURAL_parameters()` reaches them with its rule.
- `demos.py`: all five demos run; with fixed seeds their printed text is identical to 4b, and
  only the values of the 11 features change.
- `experiments/sensitivity`: passes the original settings (`FILTER_RULE = 'original'`) and calls
  the original filter itself; a quick run gives byte-identical JSON results to 4b.
- Tests: those with recorded values pass `original_settings()`; tests of the original filter
  pass `FILTER_RULE = 'original'` (`tests/test_fd_bands.py`, the `FILTER_REPLACE_ARTEFACTS`
  cases of `tests/test_params.py`, whose direct computations now filter whole channels); a stand-in
  for `main_rEEG` takes the filtered samples (`tests/test_reeg_windows.py`); a test that blocks
  the filters blocks the new one too (`tests/test_epoch_settings.py`). The emulation of the filter
  for rEEG in `tests/test_neural_eeg_features_defaults.py` is replaced by a check that the
  written-out filter equals `utils.bandpass_recording` bit for bit on every channel of the three
  inputs and the six bands.
- The app that uses the original commit 78c9425 is unaffected.

**Restoring the original filters:** `params['FILTER_RULE'] = 'original'` (with the group's
`FILTER_REPLACE_ARTEFACTS`, default `'nans'`).

**Verification.**

- (a) 4b (commit 5ba4bbd) against 4c, 742 calls recorded with outputs, printed text and warnings:
  with the original settings passed, all 246 calls (both test recordings feature by feature and
  together, the edge and input-type cases, the windows and the read-only arrays, the three fixture
  inputs, and ten other rates: 63.93, 63.5, 64.1, 99.9, 100, 127.99, 128, 250, 255.9 and
  256 Hz with gaps) identical, and so are the 4 calls that take no settings (the preprocessing
  of the two recordings, the EDF export and the failure on +/-inf input). At the defaults the 11
  filtered features change, as intended; (d) below. `tests/data` is unchanged.
  `make_reference.py main edge inputs` with the original NEURAL and `windows` in the 2020
  environment gave byte-identical files with the test helpers of 4b, which 4c does not change.
- (b) 4b's defaults passed explicitly (`FILTER_RULE = 'original'`): identical to 4b
  (`tests/test_feature_filter.py`, `tests/test_params.py`).
- (c) The reference package, as above; and, recorded from it, the summary, per-channel and
  per-epoch values of the 11 features at 63.93, 127.99 and 100 Hz, rEEG rows at 63.93 Hz included
  (`tests/test_feature_filter.py`).
- (d) At the defaults, the other 8 non-IBI features and IBI on the same 492 calls: identical to 4b,
  printed text and warnings included.
- (e) Runtime, above.
- (f) The five demos and the sensitivity experiment, above. The README's restore lines give
  exactly `original_settings()`.
- (g) Planted faults, each failing tests in `tests/test_feature_filter.py` (4b): no taper; alpha
  0.1; order 20; `filtfilt` instead of SOS; the taper and filter per epoch; the filter per rEEG
  window; NaN not restored; NaN interpolated; no zero fill; a cache key without the channel or
  without the band; the filtered epochs by position instead of by label; the original filter for
  FD; and (4b review) a corrupted filtered epoch and direct calls without the checks.
- New in 4b: `tests/test_feature_filter.py` (235 tests), `tests/make_feature_filter_reference.py`,
  `tests/feature_filter_reference_0.6.1.json` (170,466 bytes).

## 13. Missing data (step 5: 5a, 5b)

**Settings.** New `params['MISSING_DATA_RULE']` (5a), top level beside `HOP_RULE` and `FILTER_RULE`:
`'reference'`, the reference package's handling of missing samples (NaN), or `'original'`, the
original NEURAL's. Since 5b the default is `'reference'`, with `EPOCH_IGNORE_PRC_NANS = 20` (5a:
`'original'` and 50, so 5a changed no output unless `'reference'` was passed). The original
settings (`tests/neural_outputs.original_settings()`) pass `'original'` and 50. The groups computed per epoch (`NEURAL_parameters.MISSING_DATA_GROUPS`:
spectral, FD, amplitude, rEEG, connectivity) get it from `group_settings`. A group's dictionary
without the key means `'reference'`, as for `HOP_RULE` and `FILTER_RULE`: a feature function
called directly with a group of `NEURAL_parameters()` uses the reference package's rule. A
complete `params` needs the key (`check_parameters`); any other value raises `ValueError` naming
it, also in the feature functions. With `'reference'`, `EPOCH_IGNORE_PRC_NANS` must be a number
from 0 to 100 (the reference package's `max_nan_percent`), else `ValueError` naming it before
anything is computed; with `'original'` it is not checked, as before. The threshold stays a number
(20 by default since 5b, as the reference package's; 50 before and in the original settings),
without an "unspecified" value.

| | `'reference'` (default since 5b) | `'original'` (default until 5b) |
| --- | --- | --- |
| Epochs used | spectral, FD and amplitude: an ordinary epoch with m of its n raw samples missing if m < n and (m = 0 or m < int(n × threshold // 100)) (`generate_all_features.epoch_is_used`); rEEG and connectivity: every epoch | every feature, rEEG windows and connectivity (all its channels together) included: if 100 × m / n < threshold |
| Spectral (6), FD | NaN in every band for an epoch with any non-finite sample | the features leave the NaN out (FD: filtered around them) |
| Amplitude (4) | the finite filtered samples; the envelope SD of a single one 0; none: NaN, without warnings | the NaN left out; the SD of a single sample NaN, with numpy's warning; none: the envelope features fail |
| Connectivity (3) | each pair with a non-finite sample in the raw epoch left out, both channels; NaN if no pair is left, without warnings; BSI's spectra of the kept pairs' channels only; the median over the kept pairs | each channel's NaN removed on its own: coherence fails when the two channels of a pair keep different numbers of windows, BSI when a channel has no sample in the epoch |
| rEEG (5) | no threshold; summaries of the finite ranges: none gives NaN, the CV of one range 0, the CV and asymmetry NaN for a zero denominator, without warnings | the window's threshold, as the ordinary epochs |
| Medians | of the finite values only, at every level: each channel's over its epochs, over the channels (`feat_st`), `feats_median_ch` per epoch over the channels, `feats_median_all` (`utils.finite_median`); `feat_st` equals `feats_median_all`'s row | `np.nanmedian` per channel and for `feat_st`; `np.median` for the two tables, so a NaN channel or epoch makes them NaN |
| Channels without any sample | kept, their values NaN (not filtered: each filter rule) and their pairs left out; a recording without any sample gives NaN for every feature | dropped before anything is computed; a recording without any sample fails |

Reference package: `extraction.py` 197-200 (`_usable`), 230 (the gate), 292-296 (the pairs), 387
and 405 (`median` per channel and over the channels); `spectral.py` 124; `fractal.py` 34 and 53;
`reeg.py` 43 (`range_statistics`); `_numeric.py` 42-67 (`median`, `sample_sd`, `divide`);
`config.py` 225 and 247; `docs/definitions.md` 104-125 ("Missing data and recording boundaries").

**Where it is implemented.** `generate_all_features`: the threshold check, the gate
(`epoch_is_used`), no gate for rEEG and connectivity, the channel drop by rule, and the medians
(`median_over`). The feature functions read the rule from their group, so direct calls follow it:
`main_spectral` and `main_fd` (any non-finite sample: NaN), `main_amplitude` (`_band_value`; no
finite sample: NaN, before any filter), `main_rEEG` (no finite sample: NaN, before any filter;
`_summary`: the median
and the margins as before, the CV `sample SD / mean` with `utils.safe_divide`, the asymmetry
`(B - A) / (A + B)` with it), `main_connectivity` (`kept_pairs`: the channels of the pairs left,
renumbered, with their filtered samples). The expressions of the defined cases are those of the
original rule, so without any missing sample both rules give bit-identical outputs (all 19
non-IBI features, `tests/test_missing_data.py`; since the review of step c `connectivity_corr` to
rounding only, section 14).

**Empty epochs, rEEG windows and channels (review of 5a).** With `'reference'` an epoch or rEEG
window without any finite sample is NaN for every band before anything is filtered, with either
filter rule: `main_amplitude` and `main_rEEG` return NaN of their output's shape, and
`generate_all_features` does not compute such an rEEG window nor filter such a channel
(`utils.no_finite_sample`). Before, with `FILTER_RULE = 'original'`, a 128 s recording with one
channel without data and one clean failed in rEEG's filter (`IndexError`, `'nans'` fill), or, with
the `'zeros'` fill, gave that channel a range of 0 that halved every rEEG summary. Now the
summaries are the clean channel's alone (each fill and filter rule).

**Settings are checked once, up front, and before every shortcut (review of 5a).** With
`'reference'` an epoch that missing samples keep from being computed gives NaN without computing,
so it would skip the checks that a computed epoch makes. As the reference package validates its
settings once (its config dataclasses and `extraction._validate_recording_settings`), never per
epoch, the checks are in one pure function, `utils.check_feature_settings(feat_name, settings,
Fs)`: plain comparisons, no state, nothing computed, no random number. With `'reference'`,
`generate_all_features` calls it for every requested feature once, after the existing entry
checks and before any epoch is cut (`check_reference_settings`), and each feature function before
it returns NaN without computing: `main_spectral` and `main_fd` (a non-finite sample),
`main_amplitude` and `main_rEEG` (no finite sample), `main_connectivity` (fewer than 2 channels, no
labels, no pair, no pair without a missing sample). Each feature checks only the settings its
calculation uses, and a setting is rejected only if the calculation rejects it on a complete
recording (since step d with one exception, `coherence_zero_level = 'surr'`, rejected whatever
the recording: section 15):

- the bands: spectral `freq_bands` and `total_freq_bands` and connectivity `freq_bands` as their
  feature functions (finite edges, the upper above the lower and below `Fs / 2`: the reference
  package's `band.high < rate / 2`); the bands that are filtered (amplitude, FD, rEEG,
  `connectivity_corr`) with `FILTER_RULE = 'original'` as the original filter designs them (a lower
  edge of 0 gives a low-pass filter, so `[0, 20]` Hz works; each edge used must give
  `0 < edge / (Fs / 2) < 1`). With `'reference'` the band-pass filter checks its bands itself where
  it filters (`utils.check_bandpass`, a lower edge above 0 Hz included, the reference package's
  `band.low`): in `generate_all_features` before any epoch, in a direct call before any shortcut,
  and not when filtered samples are given (nothing is filtered then, with or without missing
  samples);
- `window_type` only where the calculation uses it (rEEG's range windows and `spectral_diff`
  always; the Welch spectra, `'psd'` or `'robust-psd'`, of the other windowed spectral features and
  BSI; coherence's): a name `get_window` knows (`utils.WINDOW_NAMES`). Bartlett's PSD uses a
  rectangular window and the periodogram none, so their `window_type` is not checked;
- `HOP_RULE` for the spectra that read it, and the edge frequency's `SEF` a number;
- rEEG's `APPLY_LOG_LINEAR_SCALE` true or false (an array of several values is neither).

The window lengths (at least two samples), overlaps and `n_fft` stay checked where they were, with
either rule. Every settings key that a feature's calculation reads (`params[group]` and the
top-level epoch settings and rules) is in the parity matrix of `tests/test_missing_data.py`
(`PARITY_KEYS`, checked by a test). Not checked in 5a (step d1, checked since step d with either
rule: section 15): the spectral, FD and connectivity `method`, FD `qmax`, `coherence_zero_level`
(only `'analytic'` completed; `'surr'` and `''` failed in the calculation wherever a pair had a
band with an FFT bin, and gave NaN elsewhere), `coherence_surr_iter` (read only with `'surr'`),
`coherence_zero_alpha` (negative values: the analytic threshold `1 - alpha ** (1 / (n - 1))` is
complex, and fails, unless the n windows are 2, as two 8 s windows in a 16 s epoch; and, in a direct
call, a non-number: `generate_all_features` rejects one with either rule, as before),
`FILTER_REPLACE_ARTEFACTS` (`generate_all_features` rejects a non-string with either rule, as
before), a flat `[low, high]` amplitude band with the original filter (with the band-pass filter
it is checked like any band), and, with `HOP_RULE = 'original'`, the window lengths and overlaps of
the spectral, connectivity and rEEG windows (nothing checks them with that rule, as before; a
window of fewer than two samples can then fail in the calculation, in ways that depend on the
window, the method and the recording length). With
`'original'` nothing is added: no pair still returns NaN at once, without surrogates, numpy's global
random state untouched. The fork's coherence surrogates (`coherence_zero_level = 'surr'`,
`rand_phase`) draw from numpy's global random state with either rule, where the reference package
uses a local `np.random.default_rng(seed)`: a follow-up, not changed in 5a.

**Not missing data.** An infinite sample: with `'reference'` the spectral features and FD are NaN
for its epoch, and a requested feature that filters raises, as since step 4 (`ValueError` naming
the channel); not changed in step d (an open item: "Open items", near the end). An epoch shorter than the spectral
window is not changed here.

**The original rule's failures are kept.** With `'original'` coherence still fails when missing
samples leave the two channels of a pair different numbers of windows, also with the new windows
and either hop rule; BSI when a channel, paired or not, has no sample in an epoch; every feature
but IBI for a recording without any sample (`tests/test_hops.py`, `tests/test_params.py`,
`tests/test_missing_data.py`). With `'reference'` none of these fails.

**Verification (5a).**

- (a) No output change unless `'reference'` is passed: HEAD (extracted with `git archive`) and 5a
  on 1,120 `generate_all_features` calls (six synthetic inputs: the clean 300 s, the 256 Hz and
  the stored input with missing samples; staggered gaps with a channel without any sample;
  synchronized gaps; gaps near the thresholds. Settings: none, the defaults, the original
  settings, `HOP_RULE` or `FILTER_RULE` `'original'`, thresholds 0, 20, 19.62 and 100. Every
  feature alone and all together): identical outputs, errors, warnings and printed text (900,612
  values; 70 calls fail, identically). 114 direct calls of the `main_*` functions (no settings,
  `group_settings`, the original groups; epochs with and without gaps): identical. The regression
  tests pass unchanged.
- (b) The reference package, recorded as literals in `tests/test_missing_data.py`: 4,061 summary,
  per-channel and per-epoch values on three inputs (staggered gaps, a channel without any sample
  and whole epochs without data in a channel that is in no pair; a single rEEG range; one channel
  mostly missing) and its gate on 13 cases: 0 differ beyond 1e-9 relative + 1e-12, the largest
  difference 9.0e-15 relative; 2,255 bit for bit; NaN in the same 773 places.
- (c) The stored fixtures (section 6) with `'reference'` and threshold 20 passed: the 54 non-IBI
  comparisons of the input with missing samples pass, among them the 37 that were expected
  failures at the default and the 2 that a median hid (`STEP_5_HIDDEN`, removed in 5b).
- (d) Without missing samples both rules are bit-identical (all five outputs).
- (e) 17 planted faults, each failing named tests in `tests/test_missing_data.py` (and
  `tests/test_hops.py`, `tests/test_connectivity_windows.py`): the gate with `<=`, with
  `round()` or without the exception for complete epochs; the spectral or the FD rule removed;
  the pair checked on its left channel only; BSI's spectra of every channel; `np.nanmedian`
  (keeping +inf) at the summary levels; `np.median` in `feats_median_ch`; an empty channel
  dropped; rEEG gated; the rEEG CV with `nanstd(ddof=1)`; the asymmetry without its guard; the
  envelope SD of one sample NaN; `group_settings` without the rule; the original gate made a
  whole-number limit; the test helpers without the rule.
- (e') After the review: with `'reference'`, parity on every setting of the settings probe (bands
  above, at and just below Nyquist, from 0 Hz, negative, reversed, infinite and NaN edges; the total
  band; `SEF`; every method with three window names and, for coherence, the zero level; the
  window lengths, overlap, `n_fft` and rules; both filter rules; the step-d1 settings): rejected
  before any epoch exactly when `generate_all_features`, with the up-front check bypassed, raises on
  a complete recording (the step-d1 settings never by the new check, in 5a; since step d they are
  checked too, section 15), and a feature function
  called directly raises on missing samples (or without a pair) exactly when it raises on complete
  samples. `np.array([1, 32])` Hz at 64 Hz is rejected after `np.array([1, 31.9999999999])` Hz (the
  same repr) was accepted, through `generate_all_features` and a direct `main_fd` call with a gap,
  and as the first call of a new interpreter; `[0, 20]` Hz with the original filter and an unused
  window name with Bartlett's PSD or the periodogram are accepted. After the second review the
  matrix covers every key each feature's calculation reads (214 settings, 1,110 cases): rEEG's
  window name, range-window length and overlap and log-scale switch, each on rEEG's own windows and
  on the ordinary epochs; rEEG's own window settings; coherence's `coherence_zero_alpha` and
  `coherence_surr_iter`; the top-level epoch length, overlap and missing-data threshold; each
  rule, the original hop rule included; the flat amplitude band left to step d1 with the original
  filter only.
  Without a pair, with `coherence_zero_level = 'surr'` and either rule: NaN, no surrogate, numpy's
  global random state unchanged (since step d `generate_all_features` rejects `'surr'` up front,
  section 15). A channel without any sample, each fill (`'nans'`,
  `'zeros'`) and filter rule, for the five rEEG and four amplitude features: the other channel's
  summaries exactly, and no filter called on samples without a finite value. 13 more planted faults
  fail named tests: an empty rEEG window computed; the amplitude guard removed; an empty channel
  filtered; the up-front check not called, or with the original rule too; the Nyquist edge
  allowed; window names unchecked; the reference filter's bands checked when filtered samples are
  given; a surrogate drawn without a pair; a cache of
  the check keyed on the settings' repr; FD's gap shortcut before the check; the lower edge checked
  with the original filter; the window name checked with Bartlett's PSD. 3 more: rEEG's window
  name unchecked; rEEG's log-scale switch unchecked; a negative coherence alpha rejected. The comparison with HEAD (a) was rerun: identical.
- (f) `tests/neural_outputs.py` and `tests/edge_cases.py` import with Python 3.7, and
  `tests/make_reference.py main edge inputs` wrote byte-identical files with the original code's
  environment.
- New: `tests/test_missing_data.py`. Changed because a group's dictionary without the key now
  means `'reference'`: `tests/test_hops.py` (the coherence pins on gaps pass the original rule and
  are named for it; new: a pair with missing samples is left out), `tests/test_connectivity_windows.py`
  (BSI's spectra: 6 with `'reference'`, 8 with `'original'`), `tests/test_fd_bands.py`
  (`fd_params` passes the original rule). Also: `tests/test_params.py` (the written-out `direct()`
  follows the rule; new settings and invalid-settings cases),
  `tests/test_neural_eeg_features_defaults.py` (`check_tables` and `check` take the rule).

**5b: the reference rule by default.**

- `NEURAL_parameters()`: `MISSING_DATA_RULE = 'reference'` (was `'original'`) and
  `EPOCH_IGNORE_PRC_NANS = 20` (was 50; the reference package's `FeatureConfig.max_nan_percent`).
  Nothing else in `src/` changed but the docstring of `generate_all_features` and the comment of
  the two settings. `original_settings()` passes `'original'` and 50 (since 5a), so the regression
  tests compare with the old outputs unchanged. The original settings restore the old settings,
  not the old outputs exactly: the corrections of definition (step 1, the 7 removed features; 2a,
  bias-corrected skewness and kurtosis; 2b, independent band bins; 2c, complete epochs only) still
  apply.
- The comparisons with the stored fixtures (`tests/test_neural_eeg_features_defaults.py`): the 35
  step-5 entries of `EXPECTED_MISMATCHES` and of `tests/neural_eeg_features_mismatch_values.json`
  (8 comparisons left in it: the IBI summaries), the coherence entry of `KNOWN_FAILURES` (the input
  with missing samples: 2 comparisons, per epoch and summary) and `STEP_5_HIDDEN` are removed. All 37 pass against
  `tests/data/reference_neural_eeg_features_0.6.1.json`, which is unchanged: 162 of the 170
  comparisons pass, and 8 are strict expected failures for step 6. `KNOWN_FAILURES` is empty; its
  mechanism stays, tested with a planted entry. The tests of a changed frozen mismatch plant a
  frozen entry on a passing comparison with a scaled output, so they no longer depend on any
  step's entries.
- The tests that pinned the old default (the 50 % rule, the per-channel removal of missing
  samples) now pass the original rule explicitly (`original_rule()` in `tests/test_params.py`,
  `'original'` and 50, or `original_settings()`) and check the default's behaviour on the same
  input, in the same test, with the same number of test cases per file as before (one new test:
  `test_the_threshold_does_not_reach_rEEG_or_connectivity_with_the_reference_rule`, below). Renamed in
  `tests/test_params.py`: `test_known_coherence_failure_with_missing_samples_with_the_original_rule`
  (was `..._until_step_5`; the legacy coherence failure, pinned with `'original'` only: with the
  new windows one missing sample in one channel of a pair is enough; at the defaults the epochs
  that hold a part of the gap are NaN and every other epoch is bit-identical to the input without
  the gap), `test_known_failure_with_staggered_pair_gaps_with_the_original_rule` (was
  `test_known_default_call_fails_with_staggered_pair_gaps_until_step_5`; at the defaults the
  epochs that hold a part of either gap have the other pair's values),
  `test_a_channel_without_data_in_an_epoch` and `test_an_epoch_with_one_of_two_channels_missing`
  (at the defaults the pair is left out, without an error); in `tests/test_reeg_windows.py`
  `test_a_mostly_missing_window` (was `test_mostly_missing_window_is_nan_until_step_5`: at the
  defaults 78.98313015747644, the reference package's value; NaN with `'original'`); in
  `tests/test_feature_filter.py` `test_connectivity_corr_with_missing_samples_in_one_channel_of_a_pair`;
  in `tests/test_missing_data.py` `test_the_default_is_the_reference_rule`. Both rules are checked
  in `test_nan_gaps_inside_at_the_ends_and_across_epochs` (every NaN epoch per channel written out),
  `test_filter_replace_artefacts_only_with_the_original_rule`, `test_the_nan_threshold_is_not_rounded`
  (at the defaults a limit of 204 for every kind of number that holds 20, and 203 for 19.9),
  `test_generate_all_features_reports_the_band`, `test_default_settings_unchanged` (FD) and
  `test_coherence_of_16_s_epochs`. In `SETTINGS_CASES` (`tests/test_params.py`) the threshold
  is now varied under the original rule, and the two cases for `FILTER_REPLACE_ARTEFACTS` on FD
  and correlation pass the original rule (below). That the threshold does not reach rEEG (on the
  ordinary epochs) and `connectivity_BSI` under the reference rule is checked by
  `test_the_threshold_does_not_reach_rEEG_or_connectivity_with_the_reference_rule`: identical
  outputs at 1 % and 20 % on the input with a 1.6 s gap (after the review of 5b; with either gate
  planted in memory it fails).

**Effects at the new defaults** (5a defaults, `'original'` and 50, against 5b; synthetic data):

| Recording | Epochs with NaN | Summaries |
| --- | --- | --- |
| Artefacts test recording, 300 s (the same 23.5 % of each of the 6 retained channels missing; 2 channels emptied by artefact removal) | spectral features and FD: 16 → 35 of 72 (96 → 210 of 432 channel-epochs); amplitude: 16 → 21 (96 → 126); connectivity: 16 → 35 of 72; rEEG: none | BSI up to -8.4 %, `spectral_diff` -8.2 %, power +6.9 %, amplitude skewness ±5.0 %, coherence +3.9 %, correlation +3.0 %; rEEG unchanged |
| The stored input with missing samples (staggered gaps) | spectral features and FD: 3 → 14 of 360 channel-epochs; amplitude: 3 → 5; connectivity and rEEG: none | coherence failed before (`operands could not be broadcast together`, (11,2049) and (13,2049)); now computed |

The two channels that artefact removal empties are now kept as NaN rows of `feats_per_epochs` (8
rows instead of 6 on that recording), in the order of the channel labels; the tables
`feat_st`, `feats_median_ch` and `feats_median_all` keep their columns. Without missing samples
nothing changes.

**Other visible effects.**

- At the defaults the settings are checked up front (5a, with `'reference'`), so a band that the
  feature function rejects is rejected first, with the key in the message: a spectral band [40,
  50] Hz at 64 Hz now raises `ValueError: params['spectral']['freq_bands'][1] [40, 50] Hz: the
  upper edge must be below the Nyquist frequency (32 Hz)` (before, and still with `'original'`:
  `spectral freq_bands[1] [40, 50] Hz ...`, from the feature function).
- `FILTER_REPLACE_ARTEFACTS` acts only with `FILTER_RULE = 'original'` (step 4), and at the default
  missing-data rule only for the amplitude and rEEG features: FD and `connectivity_corr` then never
  filter an epoch or a pair with a missing sample.
- The feature functions called directly without settings use the defaults: `main_fd(x, Fs)` and
  `main_spectral` give NaN for an array with any missing sample.
- Public defaults that changed: `NEURAL_parameters()['MISSING_DATA_RULE']` (`'original'` →
  `'reference'`) and `['EPOCH_IGNORE_PRC_NANS']` (50 → 20). No other default, column name or
  table shape changed, apart from the kept empty channels above.

**Runtime.** The 19 non-IBI features in one call, 8 channels at 64 Hz, the three settings in turn
in each round, nothing else running:

| Recording | Original | 5a defaults (`'original'`, 50) | 5b defaults | 5b / original | 5a / original | 5b / 5a |
| --- | --- | --- | --- | --- | --- | --- |
| 300 s test recording (clean), median of 7 | 2.57 s | 7.11 s | 6.98 s | 2.71× | 2.77× | 0.98 |
| 60 min synthetic (the clean recording repeated), median of 2 | 33.90 s | 87.95 s | 87.50 s | 2.58× | 2.59× | 0.995 |

Without missing samples the rule changes nothing measurable (step 4 measured 2.81× and 2.61×).

**Verification (5b).**

- (a) Default parity: `generate_all_features` without `params` against `'reference'` and 20
  passed explicitly, and the `main_*` functions called without settings against their
  `group_settings` with those two, on 8 synthetic recordings of 192 s at 64 Hz (clean; one
  channel each with 203, 204 and 205 missing samples, below, at and above the limit of a 16 s
  epoch; all channels at once with 19.9, 20, 20.1 and 50 % of an epoch missing; one missing
  sample; a channel without any sample; gaps of 1 and 16 s in one channel of a pair; staggered
  gaps in a pair with an empty channel; the stored input with missing samples), every feature
  alone and a default call, and direct calls on 16 s and 64 s epochs with and without gaps: 160
  calls and 4,648 direct calls each way, 182,296 values, outputs, warnings and printed text
  identical.
- (b) Original settings: HEAD (5a) against 5b with `original_settings()` and with the 5a defaults
  (HEAD without `params`; 5b with `'original'` and 50 passed), on the same recordings and feature
  sets, and direct calls with `original_group()` and with the 5a defaults' groups: 320
  `generate_all_features` calls and 9,296 direct calls, 205,527 values, identical outputs,
  errors (324 on each side, all the original rule's failures on missing samples: coherence's
  unequal window counts, epochs and channels without data), warnings and printed text.
  The regression tests pass unchanged.
- (c) Suite: 4,717 passed and 8 strict expected failures (the IBI summaries, step 6), 552 s. 4,725
  tests, two more than at 5a (`test_a_known_failure_is_matched_exactly`,
  `test_the_threshold_does_not_reach_rEEG_or_connectivity_with_the_reference_rule`), the same
  number per file otherwise (`tests/test_missing_data.py`: 2,473). Of the 170 comparisons with the reference
  fixtures 162 pass; `tests/neural_eeg_features_mismatch_values.json` holds the 8 IBI comparisons.
- (d) Planted faults (in memory, not committed), each in a full run:
  - the default rule back to `'original'`: 66 failures; in `test_matches_the_reference_package`
    all 39 comparisons of the input with missing samples but rEEG's and IBI's; also
    `test_the_missing_data_rule_is_the_default`, `test_the_default_is_the_reference_rule`,
    `test_original_settings_differ_from_the_defaults_only_as_listed`, three `SETTINGS_CASES` of
    the original rule, and the default's half of the pins (`test_a_channel_without_data_in_an_epoch`,
    `test_known_coherence_failure_with_missing_samples_with_the_original_rule`,
    `test_a_mostly_missing_window`, `test_nan_gaps_inside_at_the_ends_and_across_epochs`, FD's
    `test_default_settings_unchanged` and others);
  - the default threshold 50: 14 failures: the 11 amplitude comparisons of the input with missing
    samples (`test_matches_the_reference_package`), `test_the_default_is_the_reference_rule`,
    `test_original_settings_differ_from_the_defaults_only_as_listed` and
    `test_nan_gaps_inside_at_the_ends_and_across_epochs`;
  - `original_settings()` without its line for the rule: with the key missing, 152 failures
    (every test that passes the original settings, as a complete `params` needs the key: the
    regression tests `test_feature_group_matches` and `test_all_features_in_one_call_match`, the
    edge cases, the original-settings tests of every step); with the key taken from the defaults
    (`'reference'`), 25: the regression tests on the artefacts recording
    (`test_feature_group_matches`, all five groups, and `test_all_features_in_one_call_match`),
    `test_preexisting_nan_matches_original`, `test_inf_line_matches_original`,
    `test_window_types_match_2020_original`, `test_every_group_computed_per_epoch_gets_the_rule`,
    `test_the_default_is_the_reference_rule`,
    `test_original_settings_differ_from_the_defaults_only_as_listed`, and the original-settings
    part of 12 pinned cases in `tests/test_params.py`.
- (e) `tests/data`, the fixture generators, `tests/neural_outputs.py`, `tests/edge_cases.py` and
  every feature calculation unchanged.

## 14. Flat channels, channel selection and pair labels (step c)

Three edge cases from the independent audit of the branch (its items 6 and 7): values that are
undefined on a flat channel or with zero power (c1), `channel_names` (c2), and the left/right
channel pairs of the connectivity features (c3). c1 and c3 follow `params['MISSING_DATA_RULE']`
(section 13): with `'reference'`, the default, as the reference package; with `'original'` (the
original settings) every output exactly as before. c2 is a crash fix and applies with either rule.

**c1. Undefined values.** Where a denominator of the reference package is 0 (zero power, a flat
channel), its value is NaN (`_numeric.py` 62-65, `divide`: NaN if either value is not finite or
the denominator is 0; the same conditions written out in `spectral.py`, `fractal.py` and
`connectivity.py`). With `'reference'` the fork now gives NaN in the same cases, without numpy's or
scipy's warnings. Per epoch, for an all-zero epoch of 16 s at 64 Hz at the defaults unless stated:

| Feature | Reference package | Before (the default at 5b) | Now (`'reference'`) |
| --- | --- | --- | --- |
| `spectral_power` | 0 | 0 | 0 |
| `spectral_relative_power` | NaN when the total power is 0 or not finite (`spectral.py` 141, `divide`); a constant channel too (no power above 0.5 Hz) | 0, with 4 warnings; a constant channel 0 | NaN, no warning |
| `spectral_flatness` | NaN when a band's power sums to 0 or less (147) | infinity, with warnings | NaN |
| `spectral_entropy` | NaN when a band's power sums to 0 or less (147), and for a band of one bin (153) | -0; a band of one bin -infinity | NaN |
| `spectral_edge_frequency` | NaN when the total band's power sums to 0 or less (165) | 0 Hz (the first bin), with a warning | NaN |
| `spectral_diff` | NaN when a band's largest finite power is not above 0 (190-191) | NaN, with 8 warnings | NaN, no warning |
| `FD`, Higuchi (default) | NaN when a mean curve length is not finite or not above 0 (`fractal.py` 46) | NaN, with log2's warning | NaN, no warning |
| `FD`, Katz | `divide` (59): NaN for a zero denominator, e.g. `[0, 5, 0]` | infinity, with a warning | NaN, no warning |
| `amplitude_env_mean`, `amplitude_env_SD` | from the envelope: 0 for a flat signal (`amplitude.py` 28-32) | 0 | 0 (unchanged) |
| `amplitude_skew`, `amplitude_kurtosis` | NaN without variation (36) | NaN | NaN (unchanged, section 2) |
| `rEEG_median`, `rEEG_lower_margin`, `rEEG_upper_margin` | 0 | 0 | 0 (unchanged) |
| `rEEG_CV`, `rEEG_asymmetry` | `divide` (`reeg.py` 72, 75): NaN when the mean or the upper-lower range is 0 | NaN (since 5a, section 13) | NaN (unchanged) |
| `connectivity_BSI` | NaN where left + right is 0 (`connectivity.py` 204-209); 1 for a pair with one flat channel | a flat pair NaN, with warnings; one flat channel 1 | a flat pair NaN, no warning; one flat channel 1 |
| `connectivity_corr` | NaN when the product of the norms of the two centred envelopes is 0 (48-50); otherwise their dot product over that product, clipped to [-1, 1] (52) | NaN, with scipy's `ConstantInputWarning`, and "All-NaN slice encountered" when every pair is flat; a nearly constant envelope (a constant channel after the filter) `NearConstantInputWarning` | NaN, no warning; the reference package's formula for every value, no warning |
| `connectivity_coh_mean` | NaN where the product of the two spectra is 0 (71-76) | NaN with a flat channel; infinity where the product underflows to 0 (one channel at 1e-170, the other at 1e150) | NaN |

**Where it is implemented.** `NEURAL_parameters.undefined_as_nan(settings)`: True with
`'reference'`. `spectral_features`: `spectral_power` (relative power), `spectral_flatness`,
`spectral_entropy`, `spectral_diff` and `spectral_edge_frequency` give NaN under the reference
package's conditions above. `fd_features.main_fd` computes each band through `_band_fd`: Higuchi's
mean curve lengths are checked between `_higuchi_curve_lengths` and `_higuchi_slope`, and Katz
divides its two `_katz_terms` with `utils.safe_divide`; `fd_higuchi` and `fd_katz` called directly
are unchanged (NaN or infinity, with numpy's warnings). `connectivity_features`: `_coherence` (NaN
where `pxx * pyy` is not above 0), `connectivity_BSI` (the ratio in each bin where left + right is
above 0, their mean, NaN if no bin is left), and for `connectivity_corr` `envelope_correlation` (the
reference package's formula: the dot product of the two centred envelopes over the product of their
norms, clipped to [-1, 1], NaN when that product is 0; `scipy.stats.pearsonr` with `'original'`)
and `median_over_pairs` (the median of the finite values, `utils.finite_median`, NaN without a
warning when every pair is flat). Elsewhere, where a value is defined, the expressions are those of
before, so recordings without a flat channel or zero power give bit-identical outputs except
`connectivity_corr`, whose formula differs from `pearsonr` by rounding (at most 5.6e-16, see
"Review"). The amplitude features and rEEG already matched (sections 2 and 13).

**c2. `channel_names`.** `generate_all_features(data, channel_names=[...])` is meant to select
channels by label. It never worked: any list failed with a pandas `KeyError`, and a NumPy array
with "The truth value of an array with more than one element is ambiguous". Now
`generate_all_features.select_channels` checks the names as the reference package checks its
channel names (`extraction.py` 109-116: not one string; nonempty strings; unique when case is
ignored) and selects the named channels; their labels become `ch_labels`. The outputs keep the
recording's channel order, whatever the order of the names: each selected channel's values are its
rows of the call with all channels (only `feats_per_epochs` has a channel axis; `feat_st` and the
two tables are medians over the channels). Connectivity uses the pairs among the selected channels.
`None` and `[]` still mean all channels. Errors, `ValueError` before anything is computed:

| `channel_names` | Message |
| --- | --- |
| `'C3_O1'` | channel_names must be a list of channel labels, not one string; got 'C3_O1' (use ['C3_O1']) |
| `5` | channel_names must be a list of channel labels; got 5 |
| `['C3_O1', '']`, `['C3_O1', '  ']`, `['C3_O1', 3]`, `[None]` | channel_names must be nonempty strings; got '' at position 1 (the name and its position) |
| `['C3_O1', 'c3_o1']`, `['C3_O1', ' C3_O1 ']` | channel_names must be unique (case-insensitive); got 'C3_O1' and 'c3_o1' |
| `['C3_O1', 'XX', 'c4_o2']` | channel_names 'XX', 'c4_o2': not a channel of the recording; its channels are 'C3_O1', 'C4_O2', ... |
| `['C3_O1']`, two channels labelled `C3_O1` | channel_names 'C3_O1': more than one channel of the recording has this label; each name must select one channel |

The reference package's `channel_names` names every column ("Provide one channel name per EEG
column"); here it selects some of the recording's channels. So the last two checks are the fork's
own: a name must be the label of exactly one channel, matched as written (case and surrounding
spaces included), while uniqueness ignores case, as in the reference package.

**c3. Pair labels.** With `'reference'`, `main_connectivity` pairs the channels with
`connectivity_features.infer_channel_pairs`: the reference package's `infer_channel_pairs`
(`connectivity.py` 13-38), which also reads `_` as a separator. With `'original'`,
`channel_hemisphere_pairs` and `channel_hemispheres`, as before. The rules, as the reference
package's:

- labels are compared without case and surrounding spaces;
- a label is bipolar if one separator splits it into exactly two electrodes: `-` (the reference
  package's), else `_` (`utils.set_bi_montage` writes `C3_O1`);
- a left channel has numbers that are all odd; its partner has each number one higher (C3 -> C4,
  F9 -> F10, Fp1 -> Fp2, X11 -> X12), the same separator, and the same or the reversed order
  (C3-O1 -> C4-O2 or O2-C4), the first of the two that is present;
- labels that share an electrode (Cz-C3 and C4-Cz) are not paired, and each channel is in at most
  one pair;
- other labels (referential C3, midline Fz-Cz, an even or no number, another separator) are not
  left channels; nothing raises or warns.

Pairs on 26 sets of labels, before (`channel_hemisphere_pairs`), now and in the reference package:

| Labels | Before | Now | Reference package |
| --- | --- | --- | --- |
| C3_O1, C4_O2, Cz_C3, C4_Cz, C3_T3, C4_T4, F3_C3, F4_C4 (the fork's montage) | C3_O1/C4_O2, C3_T3/C4_T4, F3_C3/F4_C4 | the same | none |
| the same with `-` | C3-O1/C4-O2, C3-T3/C4-T4, F3-C3/F4-C4 | the same | the same |
| C3-O1, O2-C4, F3-C3, C4-F4 (reversed) | C3-O1/O2-C4, F3-C3/C4-F4 | the same | the same |
| C3_O1, O2_C4, F3_C3, C4_F4 (reversed, `_`) | none | C3_O1/O2_C4, F3_C3/C4_F4 | none |
| c3-o1, c4-o2 | none | c3-o1/c4-o2 | the same |
| Fp1-T3, Fp2-T4, fp1-f3, FP2-F4 | fp1-f3/FP2-F4 | Fp1-T3/Fp2-T4, fp1-f3/FP2-F4 | the same |
| c3_o1, c4_o2 | none | c3_o1/c4_o2 | none |
| c3_o1, C4_O2 | c3_o1/C4_O2 | the same | none |
| C3_O1, c4_o2 | none | C3_O1/c4_o2 | none |
| Fz-Cz, Cz-Pz, Fz_Cz, Cz_Pz (midline) | none | none | none |
| C3-Cz, Cz-C4, Cz-C3, C4-Cz (shared electrode) | none | none | none |
| C3_Cz, Cz_C4 (shared electrode) | none | none | none |
| C3, C4, O1, O2, Fp1, Fp2 (referential) | none | none | none |
| C3-O1, F4-C4, T3-O1 (unpaired) | none | none | none |
| C4-P4, C5-P5 (an even number first) | none | none | none |
| F9-T9, F10-T10 | `ValueError` (odd and even) | F9-T9/F10-T10 | the same |
| T9_P9, T10_P10 | `ValueError` (odd and even) | T9_P9/T10_P10 | none |
| C3-C4, F3-F4 (transverse) | `ValueError` (odd and even) | none | none |
| C3-O1, O2-C4, C4-O2 (both orders) | C3-O1/C4-O2 | the same | the same |
| C3-O1, c3-o1, C4-O2 (one label twice, in other case) | C3-O1/C4-O2, c3-o1/C4-O2 | C3-O1/C4-O2 | the same |
| C3-O1, C4_O2, F3_C3, F4-C4 (mixed separators) | none | none | none |
| " C3-O1 ", C4-O2, EEG F3-C3, EEG F4-C4 | EEG F3-C3/EEG F4-C4 | " C3-O1 "/C4-O2, EEG F3-C3/EEG F4-C4 | the same |
| C3/O1, C4/O2, C3O1, C4O2 (other separators) | C3/O1/C4/O2, C3O1/C4O2 | none | none |
| X11-Y13, X12-Y14 | `ValueError` (odd and even) | X11-Y13/X12-Y14 | the same |
| X11-Y13, X22-Y24 (digits one by one) | X11-Y13/X22-Y24 | none | none |
| X11_Y13, X12_Y14 | `ValueError` (odd and even) | X11_Y13/X12_Y14 | none |

**Deliberate difference: `_` labels.** The pairs differ from the reference package's only for the 7
sets with `_`, which it does not read: there it finds no pair. This NEURAL's bipolar montage
writes `_` (`C3_O1`), so with `-` alone the default montage would have no pairs, and the three
connectivity features would be NaN at the defaults. A `_` label pairs exactly as its `-` version
does in the reference package (tested); a partner must use the same separator (C3-O1 does not pair
with C4_O2). The other differences from before follow the reference package: labels in lower or
mixed case, with surrounding spaces, 9/10 and two-digit numbers now pair; other separators (`/`,
none) and digits read one by one (11 -> 22) no longer do; one label written twice in other case no
longer pairs its partner twice; labels with odd and even numbers no longer raise `ValueError`; and
the warning "left or right channel: ... ?" for a label `channel_hemispheres` cannot place is no
longer given. With the fork's montage labels the pairs are unchanged.

**Not changed.** `channel_hemisphere_pairs` and `channel_hemispheres` (used with `'original'`),
`fd_higuchi` and `fd_katz` called directly, and the other audit items: the validation of the input
and settings at the entry points, and the parity of rEEG's Hamming window (a nondefault window):
step d (section 15) checks the settings and fixes the Hamming window; the input stays an open item.

**Verification.**

- (a) c1 against the reference package (in its own environment, numba's cache outside both
  repositories), with the fork's pairs given to it: five synthetic recordings of 160 s at 64 Hz
  (one channel all zero; one channel constant at 12.5; the left channel of a pair all zero; a pair
  of zero channels; every channel zero), the 19 non-IBI features at the defaults, 270 comparisons
  of the summaries, per-channel and per-epoch values. Before, 42 differed (relative power on all
  five, entropy and the edge frequency on four, flatness per epoch on four) and 8 features warned;
  now all 270 agree within the tests' tolerance (1e-9 relative plus 1e-12 absolute), without
  warnings.
- (b) c3: the 26 sets of labels above through the reference package's `infer_channel_pairs`: the
  same pairs except the 7 `_` sets, which give the pairs of their `-` versions.
- (c) HEAD (5b) against step c, on 18 synthetic recordings of 192 s at 64 Hz (clean; the five with
  missing samples of 5b; six with flat channels: one zero channel, one constant channel, a zero
  channel in a pair, a flat stretch of 32 s in both channels of a pair, a zero pair, all zero; six
  relabelled montages: `-`, lower case `-`, reversed `_`, one side in lower case `_`, 9/10, other
  separators), each non-IBI feature alone and a default call, `channel_names` None and `[]`, and
  direct calls of every feature on 16 s and 64 s epochs: 362 `generate_all_features` calls and
  4,510 direct calls per setting. With `original_settings()` (and `original_group()` for the direct
  calls) every output, error, warning and printed text is identical (74,816 values; 57 errors on
  each side, the original rule's failures on missing samples and its `ValueError` for 9/10 labels).
  At the defaults 389 of the 4,872 records changed before the review, all on the flat and relabelled recordings
  (outputs, or only warnings that are gone), the 19 errors of the 9/10 labels included; the clean
  recording, those with missing samples and the `-` montage are unchanged.
- (d) At HEAD (5b) 9 of the 10 new tests fail; `test_the_original_pairs_are_unchanged`, which
  pins the original rule's pairs, passes. 35 planted faults (in a scratch copy, not committed),
  each failing named tests:
  - c1: each guard removed (relative power, flatness, entropy's zero sum, `spectral_diff`, the edge
    frequency, Higuchi): `test_a_flat_channel_matches_the_reference_package` and
    `test_a_flat_epoch_called_directly`; entropy's one-bin guard: `test_entropy_of_a_single_bin`;
    Katz without `safe_divide`: `test_katz_with_a_zero_denominator`; the correlation guard:
    `test_a_flat_channel_matches_the_reference_package` and `test_connectivity_of_flat_channels`;
    `np.nanmedian` over the pairs, the coherence guard, BSI's old expression, BSI keeping zero
    denominators: `test_connectivity_of_flat_channels`; `undefined_as_nan` always False: all 5
    tests of `tests/test_flat_channels.py`; always True: the 4 that check the original rule too.
  - c2: each check removed (one string, not a list, non-strings, blank names, uniqueness without
    case, unknown names, a label of several channels): `test_unusable_channel_names_raise`; `[]`
    not all channels, the labels not in the order given (before the review; since then the
    recording's order, see "Review"): the selection test.
  - c3: `-` only: `test_inferred_pairs`, `test_connectivity_pairs_by_rule` and
    `test_a_flat_channel_matches_the_reference_package` (the montage loses its pairs); `_` only:
    `test_inferred_pairs`, `test_connectivity_pairs_by_rule` and
    `test_connectivity_of_flat_channels`; no reversed order: `test_inferred_pairs` and
    `test_connectivity_pairs_by_rule`; case or surrounding spaces kept, shared electrodes paired, a
    channel in several pairs, even numbers as left channels, digits one by one:
    `test_inferred_pairs`; partners two higher: 4 tests; `main_connectivity` with the original
    pairs: `test_connectivity_pairs_by_rule`.
- (e) Suite: 4,727 passed and 8 strict expected failures (the IBI summaries, step 6), 715 s (with
  another job running; 552 s at 5b). 10 tests more than at 5b, the 10 new ones; every other file
  unchanged. Of the 170 comparisons with the reference fixtures 162 pass, as at 5b.
- (f) `tests/data`, the fixture generators, `tests/neural_outputs.py` and `tests/edge_cases.py`
  unchanged. New `tests/test_flat_channels.py` (6 tests since the review: the 19 features on a 128 s recording with
  one zero channel against values recorded from the reference package, at every level and the
  zero channel's epochs; an all-zero and a constant epoch called directly, with both rules;
  single-bin entropy; Katz with a zero denominator; the connectivity features on flat pairs and an
  underflowing pair; since the review a constant channel paired with noise) and
  `tests/test_channel_labels.py` (5 tests: `channel_names` selections and errors with both rules; the 26 label sets; the original pairs unchanged; the pairs by rule
  through `main_connectivity` and `generate_all_features`).

**Review (two fixes and a warning sweep).**

- Channel order: a selection keeps the recording's order (before: the order of `channel_names`).
  `tests/test_channel_labels.py` checks that a selection in any order gives exactly the five
  outputs of a recording of those channels in the recording's order, with both rules, and that each
  selected channel's per-epoch values of `spectral_flatness`, `amplitude_env_mean`, `FD` and
  `rEEG_median` are its rows of the call with all channels.
- `connectivity_corr` with a constant channel in a pair (192 s at 64 Hz, C3-O1 at 12.5, C4-O2
  seeded noise): `scipy.stats.pearsonr` gave 17 `NearConstantInputWarning` (all in the 7-13 Hz
  band); with the reference package's formula, none, and all 180 per-epoch values and the summary
  equal the reference package's bit for bit on this machine (before: within 1.2e-14). On 1,000
  seeded random epoch pairs at the defaults (4,000 band values from -0.27 to 1.00) the two formulas
  differ by at most 5.6e-16 (relative 2.7e-15 where the correlation is above 0.01). The feature
  filter's comparison with the reference package now uses 0 of the tolerance for
  `connectivity_corr` (1.07e-6 before); 162 of the 170 fixture comparisons pass, as before.
- That case is ill-conditioned in both packages: after the filter the constant channel is at
  rounding level in most epochs (RMS 1e-18 at 4-7 Hz, 1e-37 at 13-30 Hz), and one-ulp changes of the
  input move the correlation by up to 350 times (the summary by up to 10 times). The new test
  (`test_a_constant_channel_paired_with_noise`) therefore checks no warning (warnings as errors),
  every value in [-1, 1], and the reference package's values only in the first epoch of the two
  lowest bands (the taper's transient; at most 6.2e-12 relative under such changes).
- Warning sweep, the 19 non-IBI features one at a time at the defaults, with warnings recorded and
  again as errors, in both packages: the six flat recordings of the verification above, the
  constant channel paired with noise, a recording with a channel without any sample, one with gaps
  below, at and above 20 % of an epoch (single channels, and three channels at once), and one of
  exactly 16 s. Before the review only `connectivity_corr` warned (the 17 above,
  `connectivity_features.py`, the `pearsonr` line); now nothing warns, as in the reference package.
  The only errors are the same in both: the five rEEG features on 16 s (shorter than one rEEG
  window).
- Divisions and statistics calls in the feature code (116 lines: every `/`, `pearsonr`, `skew`,
  `kurtosis`, `nanmean`, `nanstd` and `log`): every one with a data-dependent denominator that the
  sweep reached (63 lines) is guarded as in the reference package or cannot be 0; `pearsonr` is used
  with `'original'` only; there is no `np.corrcoef`. Reachable with `'reference'` but not at the
  defaults: `spectral_diff` with a single spectral window in an epoch (e.g. a 16 s window) is NaN
  in both, with numpy's "Mean of empty slice" here and no warning in the reference package (listed,
  not changed in step c; since step d without the warning, section 15); Katz FD (`safe_divide`),
  the `'robust-psd'` spectrum and rEEG's log-linear scaling cannot divide by 0; the percentile
  helper of the surrogate coherence threshold, a known failure (step d1; since step d `'surr'` is
  rejected before computing, section 15).
- `tests/test_missing_data.py`: without missing samples both rules still give bit-identical outputs
  for 18 of the 19 features; `connectivity_corr` now differs between them by rounding (the reference
  package's formula against `pearsonr`, 1.1e-16 on its test recording) and is compared to 1e-15.
- Planted faults: the request order back fails the selection test; `pearsonr` back with
  `'reference'` fails `test_a_constant_channel_paired_with_noise`; the zero-denominator guard of the
  new formula removed fails `test_a_flat_channel_matches_the_reference_package` and
  `test_connectivity_of_flat_channels`.
- The 18 recordings of (c) again: with `original_settings()` every output, error, warning and
  printed text still identical to HEAD (4,872 calls). At the defaults, against step c before the
  review, only `connectivity_corr` changes (86 calls with it alone, 15 default calls), by at most
  3.3e-16 (9.1e-16 relative), no NaN and no warning changed.
- Suite: 4,728 passed and 8 strict expected failures (the IBI summaries), 518 s; one test more than
  before the review (`test_a_constant_channel_paired_with_noise`). 162 of the 170 fixture
  comparisons pass.

## 15. Settings checks, error messages and two small fixes (step d)

Five items from the audit and from step c, none of which changes an output at the defaults or with
the original settings: settings that fail in the calculation are rejected before computing, with
either missing-data rule (d1); the feature functions' errors say what failed (d2); a guard that
`scipy.stats.pearsonr` is never called with the reference rule (d3); and two parity fixes for
nondefault windows, `spectral_diff` with a single window (d4) and rEEG's Hamming end weights (d5).

**d1. Settings checked before computing, with either rule.** `utils.check_calculation_settings`
checks the settings that 5a left to step d1 (section 13). `generate_all_features` calls it for each
requested feature before any epoch is cut: with `MISSING_DATA_RULE = 'reference'` as part of
`utils.check_feature_settings` (the 5a check, which the feature functions also call before a NaN
shortcut), with `'original'` on its own (`check_original_rule_settings`). The rule (the parity
rule): a setting is rejected up front exactly when the calculation raises on a recording that
exercises it (a valid hemisphere pair and non-flat signal), and the message names the setting and
the values it accepts. Such a setting is rejected whatever the data, as the reference package
validates its settings regardless of the data: also on a recording that never reaches the
calculation that reads it, where that calculation gave NaN (two channels on the same side with
`coherence_zero_level = 'nope'`; a pair of zero channels with `qmax = 1` and the reference rule).
Values that compute stay accepted, also where the reference package's configuration rejects them.
The one deliberate exception is `coherence_zero_level = 'surr'` (below).

| Setting (where the calculation reads it) | Rejected | Accepted |
| --- | --- | --- |
| spectral and connectivity `method` (flatness, entropy, edge frequency, BSI, coherence) | anything but `'PSD'`, `'robust-PSD'`, `'bartlett-PSD'`, `'periodogram'` in any case | these, in any case |
| FD `method` | anything but `'higuchi'`, `'katz'` and None (in that case) | these |
| FD `qmax` (Higuchi) | fewer than two scales (below 2, NaN, not a number), infinity, a largest scale above half the epoch (on a 16 s epoch at 64 Hz: 608 and above, whose largest scale 608 is above 512) | 2 up to that limit, 6.5 included |
| `coherence_zero_level` (coherence) | `'surr'`, always (the one exception to the parity rule, below); where a band has an FFT bin, anything else but `'analytic'` and `''` (e.g. `'ANALYTIC'`) | `'analytic'`; `''`, no threshold (fixed: it failed wherever a coherence was computed; it gave NaN where none was, with no band with an FFT bin or no pair) |
| `coherence_surr_iter` | (read only with `'surr'`, which is rejected) | anything |
| `coherence_zero_alpha` (with `'analytic'`) | with either hop rule, whatever the bands and windows, anything but a single real number: an array (before step d, two values failed on a pair, as the threshold did not broadcast), a list, True or False, a complex number, a string, None (`generate_all_features`' structure check rejects these first; a feature function gets a NumPy scalar or an array of no dimension as its number); with `HOP_RULE = 'reference'` (the default), a finite negative alpha when an epoch has 3 or more windows (13 at the defaults): the threshold `1 - alpha ** (1 / (windows - 1))` is then complex (verified with -0.05 and -1) | a Python or NumPy real scalar: 0, above 1, NaN; with `HOP_RULE = 'reference'` a negative alpha when an epoch has two windows (the threshold is 1 - alpha) or fewer (no threshold: NaN, as in the reference package); with `HOP_RULE = 'original'` any number, as before. Verified with -0.05 and -1, with either hop rule: with two windows per epoch (8 s Bartlett windows) the threshold is 1 - alpha, so every coherence is 0 (four zeros, one per band) without a warning; with the original hop rule and four windows (the four nominal ones of the defaults, or 4 s Bartlett windows) numpy's power gives NaN, so the coherence is finite (no value set to 0), with numpy's `RuntimeWarning` "invalid value encountered in scalar power" |
| `FILTER_REPLACE_ARTEFACTS` (`FILTER_RULE = 'original'`, a band to filter) | not a string (a direct call; the structure check rejects it first) | any string, an unknown one included |
| amplitude `freq_bands` (`FILTER_RULE = 'original'`) | a flat `[low, high]` (each band's `[0]` and `[1]` are read) | a list of bands (the band-pass filter checks the edges, section 12) |
| `L_window`, `overlap` (`HOP_RULE = 'original'`; the windows a feature uses: `spectral_diff`, coherence, a spectrum other than the periodogram, rEEG's range windows) | a hop of 0 samples (e.g. one sample, or an overlap of 100 %), a negative window, a window of 0 samples without `n_fft`, an rEEG range window of no sample | the rest, e.g. an overlap of 150 % (a negative hop), as before |

With the reference hop rule the windows are checked as before (`NEURAL_parameters.check_windows`).
The surrogate threshold (`'surr'`) is rejected, not fixed, and it is the one deliberate exception to
the parity rule: it failed whenever a surrogate threshold was computed (a threshold of shape (1, N)
used as an index: `IndexError`), and otherwise returned NaN (no pair; no band with an FFT bin);
rejected up front because it never produced a value. So it is rejected whatever the bands and
channels, also where the calculation gave NaN. A working one would draw from numpy's global random
state where the reference package uses `np.random.default_rng(seed)` ("Open items", near the end).
`''` now means no threshold, as the reference package's `'none'`: with the reference hop rule a
pair with fewer than two windows is NaN, as with `'analytic'` and as there; before, `.lower` was
compared without being called, so `''` failed wherever a coherence was computed (a pair with a
band with an FFT bin), and returned NaN where none was: when no band had an FFT bin, or with no
pair.

Changes for settings that failed before (none for settings that computed, except `'surr'`):

- Each rejected value above: through `generate_all_features`, a `ValueError` naming the setting
  before any epoch, with either rule. Before: a failure at the first epoch computed, mostly reported
  as "Feature function not found", or NaN without an error where no epoch reached the calculation
  (with the reference rule, every epoch missing samples; no pair; flat channels).
- A direct call of a feature function with `'reference'` that returns NaN without computing
  (missing samples, no pair): the same `ValueError` (before: NaN). With `'original'` direct calls
  are not checked, as before.
- `'surr'` where no surrogate threshold was computed and the result was NaN (no pair; no band with
  an FFT bin): `generate_all_features` raises with either rule (before: NaN). A direct call is
  checked only before a shortcut with `'reference'` (no pair: it raises); otherwise it gives the
  calculation's NaN, as before.
- `HOP_RULE = 'original'`: an rEEG range window with a hop of 0 or no sample (one `'hamm'`
  sample; 0.01 s at 64 Hz) raised `ZeroDivisionError`, not wrapped: on rEEG's own windows in
  `generate_all_features`' window arithmetic, before any epoch; on the ordinary epochs in
  `gen_rEEG`, at the first epoch. Now the `ValueError` naming `L_window`
  (`check_reeg_window_settings` calls `utils.check_original_hop_windows`).
- `coherence_zero_level = ''` computes (before: an error wherever a coherence was computed; NaN
  with no band with an FFT bin).
- `coherence_zero_alpha` that is not a single real number, in a direct call of
  `connectivity_coh_mean`: the `ValueError`, before any calculation, with either rule, with or
  without a pair (before: NaN without a pair; on a pair an array of two values failed with a
  broadcast error, wrapped by d2). Through `generate_all_features` the structure check rejected it
  already.

**d2. Error messages.** Each `main_*` function (`main_spectral`, `main_fd` twice, `main_amplitude`
twice, `main_rEEG` twice, `main_connectivity`) wrapped its calculation in a bare `except:` that
raised `ValueError("Feature function not found: <name>")` whatever had failed. Now `except
Exception` raises `ValueError("Feature <name> failed: <error type>: <message>")` from the error
(`utils.feature_error`; `__cause__` and `__context__` are the error). The type is the same, so a
caller that catches `ValueError` is unchanged; `KeyboardInterrupt` and `SystemExit` are no longer
turned into it. An error without a message keeps the template: `RuntimeError()` gives
`Feature spectral_flatness failed: RuntimeError: ` (before the third review the `: ` was left out).
The name is the function's: `FD` reports `fd_higuchi` or `fd_katz`. The misspelt
"Featqre" is not in this branch's source or history. Before and after, direct calls on 16 s of
synthetic EEG:

| Call | Before | After |
| --- | --- | --- |
| `spectral_flatness`, `method = 'nope'` | `Feature function not found: spectral_flatness` | `Feature spectral_flatness failed: ValueError: Unknown spectral method - check spelling of: nope` |
| `FD`, `qmax = 1` | `Feature function not found: fd_higuchi` | `Feature fd_higuchi failed: LinAlgError: SVD did not converge in Linear Least Squares` |
| `amplitude_nope` | `Feature function not found: amplitude_nope` | `Feature amplitude_nope failed: NameError: name 'amplitude_nope' is not defined` |
| `rEEG_nope` | `Feature function not found: rEEG_nope` | `Feature rEEG_nope failed: NameError: name 'rEEG_nope' is not defined` |
| `connectivity_coh_mean`, `'surr'` | `Feature function not found: connectivity_coh_mean` | `Feature connectivity_coh_mean failed: IndexError: too many indices for array: array is 2-dimensional, but 3 were indexed` |

**d3. `pearsonr` guard.** `tests/test_flat_channels.py` makes `scipy.stats.pearsonr` raise. With
the reference rule it is never reached: not by `envelope_correlation` called directly on envelopes
of each length from 2 to 64 samples, of 128, 256, 512, 1000, 1024, 2048 and 4096 samples and of 20
seeded random lengths up to 8192 (squared noise, whose correlation is numpy's `corrcoef` to 1e-12; a
constant envelope, NaN; a nearly constant one, a number), nor by `connectivity_corr` through
`generate_all_features` at 64, 128 and 256 Hz, all without warnings; with `'original'` it is, and
the call fails. The constant-channel test caught `pearsonr` only on its own input, and the first
version of this test only on epochs of 1024 samples (a `pearsonr` used for 512 samples only passed
it; second review).

**d4. `spectral_diff` with one window.** With nondefault windows that leave a single spectral
window in an epoch (e.g. 16 s windows), `spectral_diff` was NaN with numpy's "Mean of empty slice".
With the reference rule it is now NaN for every band without a warning, as the reference package
(`spectral.py`: no value for fewer than two windows); with `'original'` as before. The bands are
checked before that shortcut, so `spectral_diff` called directly with an invalid band (`[[4, 1]]`)
raises with one window too, as before (before the third review it returned NaN there).

**d5. rEEG's Hamming end weights.** With `'hamm'` range windows the reference package halves the two
end weights for an odd number of samples (`reeg.py`, `range_trace`, its only such weighting); the
fork's reference hop branch (`utils.gen_epoch_window`) halved them for 2 and 3 samples
(`L // 2 == 1`, the original NEURAL's condition). With `HOP_RULE = 'reference'` rEEG's range
windows (`hop_of = 'range'`) now follow the reference package; every other window, the ordinary
epochs included, keeps the original condition with either hop rule, as before step d. The default
rectangular window is not affected. At 63.93 Hz a 2 s window has 127 samples: a single sample of
100 at its start gave a range of 8, the reference package 4, and now 4. Before the third review
d5 applied the odd-size rule to every window of the reference hop branch,
so ordinary `'hamm'` epochs of an
odd size changed (`overlap_epochs([100, 0, 0, 0, 100], 64, 5 / 64, 0, 'hamm')`: both ends 4
instead of 8; third review); now they are identical to step c's.

**Verification.**

- Tests: 1,006 test cases more than step c (4,736 to 5,742 collected). The parity matrix of
  `tests/test_missing_data.py`: 262 settings (step c: 214), 84 of them with both rules; 1,746 cases
  (1,110), 1,340 with `'reference'` and 406 with `'original'`; 1,340 direct-call cases (992). Both
  parity tests run on a recording that exercises every setting, a valid hemisphere pair of
  non-flat channels, checked outside any `except` (so a recording without a pair, or a flat one,
  fails the tests); they bypass every settings check of 5a and step d (the two entry points,
  `check_feature_settings`, `check_calculation_settings` and `check_original_hop_windows`, each
  where it is defined), with a guard that fails if one of them or of their helpers runs anyway.
  `test_rejected_regardless_of_the_data` pins the settings rejected where the recording never
  reaches the calculation (two channels on the same side with `'nope'`, each rule; a pair of zero
  channels with `qmax = 1`, the reference rule): rejected up front, NaN with the checks bypassed,
  an error on a recording that exercises them. `test_coherence_alpha_must_be_a_single_real_number`:
  8 values that are not (an array of two values and of one, a list, True, NumPy's True, a complex
  number, a string, None) rejected on both shortcuts, also with a band without an FFT bin, and by
  `generate_all_features` with each rule; 6 that are (0.05, 1, NumPy float32, float16 and int64,
  NaN) accepted on the shortcuts, on a pair and through `generate_all_features` with each rule.
  `'surr'` is their one listed exception; a test pins it as rejected with two channels on the same
  side and with a band without an FFT bin, with each rule (4 cases, in place of the test of no pair
  with surrogates). The (group, key) coverage test now also requires each of the 18 settings of the
  step-d1 list to be varied with both rules: the d1 list is empty. `tests/test_params.py`: one real
  failure per group with each rule (10 cases, each with both filter rules), `''` with each rule (2)
  and the surrogate failure (1), in place of the test that pinned the coherence failures;
  `tests/test_flat_channels.py`: d3 (1: `envelope_correlation` at every length from 2 to 64
  samples, at 128, 256, 512, 1,000, 1,024, 2,048 and 4,096, and at 20 random lengths up to 8,192;
  `connectivity_corr` at 64, 128 and 256 Hz); `tests/test_reeg_windows.py`: d5 with each hop rule
  (2), and ordinary `'hamm'` epochs unchanged with each hop rule (1: the review's
  `overlap_epochs` call through both `overlap_epochs`, and windows of 2, 3, 5, 127 and 128
  samples); `tests/test_spectral_windows.py`: d4 with each rule, in place, with an invalid band
  raising in `spectral_diff` with any number of windows, and with 8 s windows (2);
  `tests/test_params.py`: an error without a message keeps the template, each group with each rule
  and filter (1).
- With the reference package, directly: `''` and its `'none'` on 15 epochs (PSD and Bartlett, 1 to
  13 windows) at most 3.3e-16 apart, NaN in the same places (the 6 with one window); `'analytic'`
  on the same epochs at most 1.7e-16. `spectral_diff` (5 epochs): with one window (3 epochs) or
  none (an epoch shorter than the window) NaN for every band in both, without a warning; with two
  windows equal to 1.1e-16. rEEG's range traces (`'hamm'`, `'hann'`, `'rect'`, `'bart'`; 2 to 128
  samples; noise and an impulse): 18 traces agree to 1e-12 relative (before, with `'hamm'`: the
  127-sample impulse gave 8 where the reference package gives 4, and two-sample windows on noise
  differed by up to 5.3).
- With step c, the battery of section 14 (18 recordings, 362 `generate_all_features` calls and
  4,510 direct calls for each): at the defaults every output, error, warning and printed text
  identical (385,791 values); with the original settings every output identical (74,816 values),
  the same 57 errors, 38 of them with the new message and the same type and cause (the original
  rule's coherence failure on missing samples; BSI, correlation and coherence with an all-NaN
  channel). Re-run after the third review: the same.
- The windows, against step c, as bytes (`gen_epoch_window` at 1, 64, 63.93 and 256 Hz, 1 to 65
  samples and 127 to 129, 255 to 257 and 1,023 to 1,025, every window name, overlaps 0 to 99 %,
  both hop rules, spectrum or not, each `hop_of`; both `overlap_epochs` on noise; 501,960 calls):
  every ordinary and spectral window and every epoch identical (377,640 calls); of rEEG's range
  windows only the `'hamm'` ones of the reference hop rule differ, those of an odd size above 3
  (1,480) and of 2 samples (40), as the reference package. Before the third review d5 changed
  4,816 more (ordinary `'hamm'` windows and epochs).
- The settings checked since step d (the 84 settings with both rules, their features, both filter
  rules, both missing-data rules, on a complete recording and on one with a missing sample every
  2 s): 1,624 runs, 1,144 unchanged (the 24 of an alpha array of two values among them: the
  structure check rejected it before step d too). Of the 480 changes, 400 errors of the calculation are now the
  `ValueError` naming the setting, before any epoch; 40 results that were NaN only are now that
  `ValueError`: 34 of connectivity with the reference rule on missing samples, and 6 of `'surr'`
  with a band without an FFT bin (no surrogate threshold computed: both rules on the complete
  recording, the reference rule on missing samples); 24 errors on missing samples with the
  original rule (accepted settings) read the new message; 8 runs with `''` compute (before: an
  error); 8 `spectral_diff` results with one window are NaN in both, now without the warning.
- Warnings as errors, the 10 recordings of section 14's sweep (flat channels, zero power, gaps) with
  the 19 features at the defaults: no warning; the only errors are the rEEG features on the 16 s
  recording (shorter than one rEEG window), as before. With 16 s spectral windows `spectral_diff` is
  NaN without a warning on all 10.
- Planted faults: 62, in a copy of the source (57) or of the tests (5), each failing named tests.
  36 for d1: each check left out or loosened; `check_original_rule_settings` not called;
  `HOP_RULE` read by every connectivity feature; rEEG's windows not checked before its window
  arithmetic; the check using the default epoch length, or the window's length for the FFT; the
  fill checked with no band to filter, or with the reference filter; `'surr'` rejected only where a
  band has a bin, or the parity tests' exception removed; a one-sample rectangular rEEG window
  rejected with `HOP_RULE = 'original'` (the parity test fails with both missing-data rules); a
  check called through another name (the guard fails); a shortcut of a direct call not checked, or
  complete samples checked; the surrogate threshold made to compute; `''` failing again, or
  computed with one window; the `qmax` cases removed from the parity matrix, or run with one
  missing-data rule (the coverage test fails); an alpha that is not a single real number accepted
  (as before the third review), accepted where no band has an FFT bin, True accepted, or only arrays
  rejected; the parity recording without a pair, or flat (the parity test fails). 8 for d2: the
  old message, the error not chained, another exception type, the cause's message left out, the
  old message for each group's original-filter failure, and the `: ` left out for an empty
  message (as before the third review).
  6 for d3: `pearsonr` with the reference rule, or only for 512-sample
  envelopes, for 64 samples or fewer, for lengths not a power of two, or for a nearly constant
  envelope; the reference formula with the original rule too. 6 for d4: the shortcut off, with the
  original rule too, for no window only, for two windows too, from the default windows, or before
  the band check (as before the third review).
  6 for d5: the old condition, the odd rule in the original
  branch too, only the first end weight halved, the odd rule for every window (the second
  version), the old condition for range windows too, and ordinary windows of 2 and 3 samples not
  halved. Two more faults change no result, so no test can fail on them: the original hop rule's
  threshold converted to a NumPy float as with the reference rule (it is one already; 3,255
  combinations of alpha, window, epoch and method compared), and NumPy scalars rejected by the
  alpha check (the check only gets Python numbers: `plain_settings` converts them first, in
  `generate_all_features` and in each feature function).
- Suite: 5,734 passed and 8 strict expected failures (the IBI summaries), 592 s. 162 of the 170
  fixture comparisons pass.

The items deferred in step d are in "Open items", near the end, with those of the later steps.

## 16. The burst detector bundled (step 6a)

The burst detector and the IBI summaries of neural_eeg_features 0.6.1 are bundled with the author's
permission (25 Nov), under the BSD 3-Clause licence of `licenses/burst-detector.txt`, in a private
subpackage, `src/NEURAL_py_EEG/_burst_detector/`. At this step nothing called it:
`generate_all_features` still called `IBI_features.main_IBI`, which looks for the separate
py_burst_detector package below a placeholder path and, without it, prints that the detector is
missing and returns NaN for each IBI feature, as before. Step 6b switched the IBI features to the
bundled detector (section 17). No output changes.

**What is bundled.** The reference package's detector, `detect_bursts` (one bipolar channel in
microvolts at exactly 64 Hz, its training rate; annotations 1 for a burst, 0 for an inter-burst
interval and NaN where undefined: missing input samples, the trimmed first and last second, and a
whole recording shorter than 2 s or without any sample; the scores; the filters' metadata), its
stored filters, and its IBI summaries, `compute_ibi_features` (runs counted in full, NaN left out,
intervals of at least a quarter second, Hazen percentiles; any sampling rate). The numerical code is
unchanged. Each module is the 0.6.1 file (the file pinned in
`tests/make_reference_neural_eeg_features.py`) with the changes below, each applied exactly once,
and a header that lists them; a diff against the 0.6.1 file shows nothing else.

| Bundled file | Bytes | From 0.6.1 | Changes |
| --- | ---: | --- | --- |
| `ibi.py` | 6,455 | `ibi.py` | the four IBI names (`IBI_FEATURES`) written out, as in its `config.py`, instead of imported from it |
| `_detector.py` | 8,444 | `_detector.py` | `higuchi_fd` imported from `_higuchi` |
| `_detector_filters.py` | 5,774 | `_detector_filters.py` | both resources read from this package (`importlib.resources.files(__package__)`) instead of `files("neural_eeg_features")` |
| `_detector_parameters.py` | 5,991 | `_detector_parameters.py` | none (its original author line kept) |
| `_numeric.py` | 5,609 | `_numeric.py` | only the functions the detector and the summaries use: `median`, `sample_sd`, `divide`, `_bandpass_sos` and `bandpass` left out |
| `_higuchi.py` | 3,756 | `fractal.py` | only `_curve_lengths` and `higuchi_fd` (`katz_fd` left out); Numba optional (below) |
| `_resources/detector_filters.json` | 23,323 | the same | none: byte for byte, SHA-256 `0c9a4537d8a925fac699af1c7abd1a4926117433acb1b4a30e5ad27be34c9ab2` |
| `_resources/ellip_filters.npz` | 8,974 | the same | none: byte for byte, SHA-256 `72a697355c0db789e0229bfd57a3daa7434f7552401ec3c1cc0ab51c82acdc3c` |
| `__init__.py` | 2,364 | new | exports `detect_bursts`, `compute_ibi_features`, `BurstResult`, `validate_detector_rate` and `IBI_FEATURES`; the provenance |

Sizes with `\n` line endings, as in the wheel. Each module's header (the list of changes and the
notice) is 1,880 to 2,084 bytes of it; the 0.6.1 files are 4,340 (`ibi.py`), 6,495, 3,811, 4,110,
4,816 and 1,835 (`fractal.py`) bytes.

**Permission.** The package author gave full permission (25 Nov meeting) to redistribute under
BSD-3, credited to him: the burst detector from neural_eeg_features 0.6.1, including his 0.6.1
adaptations, the IBI wrapper, the filter, numeric and Higuchi helpers, and the generated
filter-coefficient files (`detector_filters.json`, `ellip_filters.npz`). The same wording is in
`NOTICE`.

**Licence.** Bundled with the author's permission (25 Nov), under BSD 3-Clause, credited as in the
notice the reference package ships for the detector (its `licenses/burst-detector.txt`), with the
line `Copyright (c) 2019, John M. O'Toole, University College Cork`. The credit is attribution only:
nothing in this repository says or implies that the author endorses this fork (the notice's third
clause). That notice is:

- in the header of each of the six bundled modules: the whole notice as comments, then
  `SPDX-License-Identifier: BSD-3-Clause` and a pointer to `licenses/burst-detector.txt`; the new
  `__init__.py` has the copyright line, the SPDX line and the pointer;
- in `licenses/burst-detector.txt` (new; the reference package's file, byte for byte) and in
  `NOTICE` (new: what is bundled, from where, the permission, under which notice; it covers the
  two resource files, which cannot carry a header and stay byte for byte);
- in the README: the credit next to the original's mention of py_burst_detector, and the Licence
  section.

`pyproject.toml` lists `NOTICE` and `licenses/burst-detector.txt` with `LICENSE.md` as licence
files, so the wheel and the sdist carry all three; the project's licence expression stays
`BSD-3-Clause`, and the fork's own notice (`LICENSE.md`) is unchanged. Please confirm the copyright
line for the 0.6.1 additions (point 4).

**Python versions.** The repository requires Python 3.14 (`requires-python = ">=3.14"`; only 3.14 is
tested), as the reference package does, so its newer syntax stays as it is (`X | None`, built-in
generics, `dataclass(slots=True)`, `zip(strict=True)`, the walrus operator), and so do
`importlib.resources.files` and NumPy's `method="hazen"`. No syntax was replaced; the closure has no
`match` statement. `tests/edge_cases.py`, which must also run on Python 3.7 (the 2020 window
reference), is unchanged and does not use the detector; Python 3.7.9 still compiles it, as it does
`tests/neural_outputs.py`, `tests/synthetic_edf.py` and `tests/make_reference.py`.

**Numba.** Optional, and not a dependency. The reference package compiles the curve-length loop of
the detector's Higuchi dimension with `numba.njit(cache=True)`. The bundled `_higuchi.py` does the
same when Numba can be imported, and otherwise runs the same loop as plain Python. The results are
the same bit for bit (below). This repository's environments have no Numba (Numba 0.65 declares
NumPy below 2.5; the lock has 2.5.4).

**Packaging.** The two resources are package data (`[tool.setuptools.package-data]`), read with
`importlib.resources`: the JSON as bytes (`filter_metadata()["stored_filters_sha256"]` is their
SHA-256), the NPZ from a binary stream with `allow_pickle=False`. A new `.gitattributes` marks the
JSON `-text` and the NPZ `binary`: with `core.autocrlf` (the default of Git for Windows) a checkout
would otherwise give the JSON `\r\n` line endings and another SHA-256.

**Verification.**

- With the reference package, once, in its own environment (Python 3.14.5, NumPy 2.4.6, SciPy
  1.18.1, Numba 0.65.1; `python -B`, Numba's cache outside both folders), on ten synthetic 64 Hz
  recordings: 3 s bursts alternating with 3 s of low amplitude (24 s); the same with a 16-sample gap
  (the step-6 plan's waveform); 120 s of filtered noise with bursts of 0.6 to 9 s and gaps at the
  start, at the end, of 1 s, of 5 s and of one sample; zeros and a constant (20 s); all NaN (20 s);
  127, 128 and 1 samples; 16-bit integers. The bundled detector, with Numba and without it, gives the
  reference package's annotations, scores, metadata and summaries bit for bit; also the summaries of
  9 hand-made annotations at 64 and 128 Hz with 5 requested subsets (90), the outcome of 52 calls
  (type and message of 46 errors: the 64 Hz requirement at 9 rates and 7 invalid rates, each for a
  long and a too-short input, 6 invalid signals, 8 invalid annotations or requests; and 3 accepted
  forms of 64, each for both inputs) and the 12 stored filters of the 64 Hz detector. In this
  repository's environment (NumPy 2.5.4, SciPy 1.18.1, no Numba): the same annotations, summaries
  and errors; the scores within 1.4e-14 (1.5e-12 relative), from the NumPy version.
- The step-6 plan's waveform gives 651 zeros, 741 ones and 144 NaN, and (3.140625, 2.5703125,
  53.23275862068966, 4), as in the plan.
- The scoreboard's two 64 Hz inputs: called directly, the bundled detector gives your frozen
  per-channel IBI values (8 channels, 4 features, 2 inputs: 64 values, 0, 0, 100 and 1 on every
  channel). Through `generate_all_features` the IBI features stay NaN until 6b: 162 of the 170
  comparisons pass, and the 8 IBI summaries are strict expected failures, as before.
- `tests/test_burst_detector.py`, 7 tests, loops inside (about 8 s; the reference package is
  imported from its folder without writing bytecode there, the folder checked unchanged afterwards):
  `test_bundled_files_are_the_reference_package_files` (SHA-256 of the six modules and both
  resources; every filter of the four stored rates present, read-only float64, the unit-step state
  equation; the 12 filters and the metadata of the 64 Hz detector written out; the NPZ's 28 arrays
  and the 200 Hz fallback that reads them; the notice in every module, `licenses/`, `NOTICE`, and
  the licence files and package data in `pyproject.toml`; the four IBI names as `FEATURE_SET_ALL`'s
  last four); `test_detector_uses_the_stored_filters_with_matlab_padding` (odd padding and both
  state scalings against SciPy on unequal nonzero ends; detection with SciPy's filter design,
  initial states and `filtfilt` made to fail); `test_bundled_detector_gives_the_frozen_reference_values`
  (two recordings' annotations run by run, exactly, their summaries to 1e-15 relative, and 15
  sampled scores within 1e-7 relative plus 1e-9 since 6b (1e-9 plus 1e-12 before; "Scores across
  platforms", below), frozen from the reference package with Numba; the input unchanged; flat, all-NaN and
  short inputs all NaN; the 9 hand-made annotations with each requested subset; the scoreboard's
  per-channel values); `test_detector_post_processing_on_chosen_scores` (the duration minimums at
  71 and 58 samples and one below; on scores of +5 and -5 set through the feature traces: the
  trimmed edges, short IBIs flipped before short bursts, and a gap splitting an interval);
  `test_the_64_hz_requirement_and_input_checks_raise_the_reference_errors` (39 errors, word for
  word: the 64 Hz requirement at 9 rates for a long and a too-short input, 7 invalid rates, 6
  invalid signals, 8 invalid annotations or requests; 64.0 and NumPy's float32, float64, int64 and
  uint8 64 accepted with the same result);
  `test_bundled_detector_matches_the_reference_package` (skipped without it: the ten recordings bit
  for bit, the summaries of the hand-made and detected annotations, the errors, the filters and the
  notice); `test_numba_is_optional` (the module imported without Numba gives the same curve lengths
  and dimensions; compiled exactly when Numba is there).
- Packaging: a wheel, and an sdist with a wheel built from it (the same files, byte for byte), from
  a copy of the working tree outside the repository; installed into a new virtual environment
  outside it (Python 3.14.7, with the declared dependencies) and run with `python -I` from another
  folder: imported from that environment's site-packages, without the reference package or Numba;
  both resources' SHA-256; the NPZ loaded directly and through the 200 Hz fallback; the plan's
  waveform bit for bit as in the repository; the 64 Hz error; `LICENSE.md`, `NOTICE` and
  `licenses/burst-detector.txt` among the wheel's licence files; the notice in all six module
  headers; `generate_all_features` imports. A wheel built without the package-data table, or without
  either resource in it, fails that check (`FileNotFoundError`). Done by hand at this step; a CI
  step since the wrap-up (section 18).
- Planted faults, one at a time in a copy of the working tree, each run against the seven tests: 32
  of 32 fail at least one named test. Then the module pins were updated to the faulty file, as a
  deliberate edit would update them, and 29 still fail, as follows.
  - The stored filters. A changed coefficient or initial state in the JSON (last digit) fails the
    files, padding, frozen-values and reference tests. A dropped 64 Hz key also fails the error
    test.
  - The IBI summaries:
    - the off-by-one restored;
    - the quarter-second bound made exclusive;
    - NaN kept in the burst-percentage denominator;
    - NumPy's default percentile instead of Hazen's;
    - the feature order changed.

    Each fails the frozen-values and reference tests.
  - The detector:
    - the Higuchi sign flipped;
    - an extra frame;
    - periodic windows;
    - input NaN not restored in the traces;
    - the short-input limit at 1 s;
    - the edge trim removed;
    - NaN joining runs in the duration passes;
    - every finite score a burst;
    - either filter-state scaling removed;
    - padding of 3 × order + 3.

    Each fails the frozen-values and reference tests. The last five also fail the post-processing
    or the padding test.
  - The duration minimum rounded down, and the two duration passes swapped (bursts first). Each
    fails the post-processing test, and the pins.
  - The 64 Hz check loosened to a rounded rate, or its message changed. Each fails the error and
    reference tests.
  - A changed metadata wording fails four tests. Numba made a hard import fails collection.
  - The notice cut from one module header, or the package-data table dropped from `pyproject.toml`,
    fails the files test.
  - Two changes far below the frozen tolerance fail only the reference test once the pins are
    updated: a z-score shift changed by 4e-14, and an SVM coefficient changed by 1e-14.
  - Three fail only the pins, since they change nothing on any input tried:
    - an SVM coefficient's last printed digit, which gives the same double;
    - the threshold `> 0` instead of `>= 0`, as no score is exactly 0;
    - the Hamming hop computed from N instead of N - 1, which gives the same hop at 64 Hz.
- Nothing else changes. Of the tracked files only `pyproject.toml` and the docs change; every module
  of `src/NEURAL_py_EEG/` is identical to HEAD, and `tests/data`, the fixture generators and
  `tests/edge_cases.py` are unchanged. `NEURAL_parameters()` and `original_settings()` pickle to the
  same bytes as at HEAD. `generate_all_features` with the four IBI features, two IBI features with
  `spectral_power`, one IBI feature and the full default set, at the defaults and with the original
  settings, on a complete synthetic 64 Hz recording and on one with a gap and an empty channel (16
  calls): outputs, printed text (the detector-missing message), warnings and the one error (the
  original rule's coherence failure on missing samples, section 13) identical to HEAD.
- Runtime of `detect_bursts` and `compute_ibi_features` together, on the development machine, for
  the scoreboard's two 64 Hz inputs (8 channels; median of five runs after a first call):

  | Path | 300 s × 8 channels | 192 s × 8 channels, with gaps |
  | --- | ---: | ---: |
  | This repository's environment, plain Python | 3.1 s | 2.0 s |
  | Reference environment, plain Python | 3.1 s | 2.0 s |
  | Reference environment, with Numba | 0.8 s | 0.5 s |

  - The plain path takes about 4.7 s per channel-hour; with Numba it takes about 1.2 s.
  - The first call with Numba takes 1.3 s on an empty Numba cache and 1.0 s on a filled one.
  - Importing takes 0.9 to 1.1 s on both paths.
- Suite: 5,741 passed and 8 strict expected failures (the IBI summaries) in 559 s, none skipped:
  the 5,734 of step d and the 7 new tests. The scoreboard is 162 of 170, as before. The reference
  package's folder was unchanged afterwards.

**Scores across platforms (fixed in 6b).** After the 6a push, CI on ubuntu-latest (NumPy 2.5.3,
SciPy 1.18.1) failed `test_bundled_detector_gives_the_frozen_reference_values`: 5 of the 15 frozen
scores of the recording with bursts and a gap differed by up to 3.7e-9 relative (2.7e-8 absolute;
for example -18.972505643889733 against -18.972505618757555), above the 1e-9 the test allowed. The
annotations, runs and summaries matched; both Windows jobs passed. The scores were frozen on
Windows, and Linux's maths libraries round the last digits differently; the detector's filters and
features amplify that. Since 6b the raw scores, and only they, are compared within 1e-7 relative plus
1e-9 (`SCORE_RTOL`, `SCORE_ATOL` in the test), and the test first checks that every frozen score is
farther from 0 than that tolerance (the smallest is 1.84), so no difference it allows could turn a
burst into an interval or back (a burst is a score of at least 0). The annotations and runs are
still compared exactly and the summaries to 1e-15 relative; nothing was frozen again, and the
bundled code is unchanged. Checked in memory: the Linux value passes (the old tolerance rejects
it); every score scaled by 1 ± 3.7e-9 or 1 + 9e-8 passes; scaled by 1 + 2e-7 or 1 + 1e-6, or one
score's sign flipped, fails; a frozen score of 1e-10 fails the check against 0. No other test
compares a detector score with a value frozen on another machine: the other float comparisons are
between values computed in the same run (the state equation, `filtfilt` against SciPy, scores set
through the feature traces, repeated calls, the reference package bit for bit), or of summaries of
integer run lengths, which are the same on every platform.

## 17. The IBI features through the bundled detector (step 6b)

With `MISSING_DATA_RULE = 'reference'`, the default, `generate_all_features` computes the four IBI
features with the burst detector and IBI summaries bundled in step 6a (section 16), as the reference
package's `extract_features` does (`extraction.py` 389-405). Each channel's whole recording is
classified once (`detect_bursts`), every requested IBI feature is summarised from its annotations
(`compute_ibi_features`), and the summary is the median over the channels of the finite values.
With `'original'` (`original_settings()`), `IBI_features.main_IBI` is called as before. **Default
IBI values change**: at 64 Hz they are numbers (before: NaN and a printed message, as the separate
detector is never at its placeholder path). At any other rate, a request with an IBI feature, a
default call included, raises `ValueError` before anything is computed. All 170 comparisons with
the reference package pass, none an expected failure.

**The switch.** No new setting: `MISSING_DATA_RULE` selects the IBI path, as the step-6 plan
recommends (its section 6). The setting is read where the IBI features are computed and already
chooses their median (`median_over`). `original_settings()` passes `'original'`, so the old path
stays without a change there. A new required key would make every complete `params` dictionary
written before it fail `check_parameters`. The cost is a coupling: the original missing-data rule
also selects the old IBI path, and the reference rule the bundled detector. It is documented next
to the setting (`NEURAL_parameters.py`), in the docstrings of `generate_all_features` and
`IBI_features`, and in the README. The settings, their checks and their coverage test are
unchanged.

**The reference conventions.** `IBI_features.bundled_IBI(x, Fs, feat_names)` calls the bundled
code, unchanged. `main_IBI` never reached its own arithmetic at the defaults (no detector at the
placeholder path). Given annotations, the two differ as follows (the step-6 plan's section 3; the
tests use the same cases):

| | `main_IBI` (`'original'`) | Bundled (`'reference'`) |
| --- | --- | --- |
| Run lengths | one sample short (`utils.len_cont_zeros`): a run of N samples is (N - 1) / Fs s | N / Fs s |
| Missing annotations (NaN; the bundled detector also gives NaN for the first and last second) | end a run; in the burst percentage's denominator, as not burst | left out before runs are counted, so a gap joins the runs on either side; not in the denominator |
| Shortest inter-burst interval | Fs / 4 samples, on the one-short length (16 samples at 64 Hz are dropped) | a quarter second (16 samples at 64 Hz are kept) |
| No annotation (a channel all missing, flat or shorter than 2 s) | 0 for all four | NaN for all four |
| Annotations, no eligible interval | 0 for both lengths | the same |
| Percentiles (95th, 50th) | midpoint positions (`mat_percentile`) | Hazen: the same positions |
| Detector calls | one per channel and feature | one per channel and call, whatever IBI features are requested |

The per-channel values stayed inside the call at this step, as before (returned since the wrap-up,
section 18): the summary (`feat_st`, `feats_median_all`) is the median over the channels of the
finite values (`median_over`, as for the other features with the reference rule), so an
all-missing or flat channel is left out of it.

**64 Hz.** The bundled detector was trained at 64 Hz and accepts no other rate (its
`validate_detector_rate`). `generate_all_features` does not resample, and never has. The fork's
preprocessing does (`preprocessing_EEG.main_preprocessing`, `Fs_new=64` by default, low-pass
filtered first), and the app's EDF upload calls it with 64 Hz. So, with the reference rule and an IBI
feature requested (a default call requests all four), `IBI_features.check_detector_rate` checks the
rate after the settings, the channel selection and the feature names, and before the epoch settings
and anything computed, as the reference package checks the rate first. The message begins with the
reference package's and says what to do:

```text
ValueError: IBI burst detection requires EEG sampled at exactly 64 Hz (got 256 Hz): the IBI
features (IBI_length_max, IBI_length_median, IBI_burst_prc, IBI_burst_number) use the bundled burst
detector of neural_eeg_features 0.6.1 (params['MISSING_DATA_RULE'] = 'reference'), which was
trained at 64 Hz. Resample the recording to 64 Hz first (preprocessing_EEG.main_preprocessing,
Fs_new=64), or leave the IBI features out
```

- The rate is checked as given: 64 as a Python or NumPy number, or a zero-dimensional array, is
  accepted (an array is read as its number, as elsewhere), and the next double above 64 is not
  rounded to 64. An invalid rate (0, negative, NaN, infinite, `True`) raises the reference
  package's "sampling_rate must be a positive finite number".
- An infinite sample in any selected channel raises `ValueError` naming it, with the same timing
  (`IBI_features.check_detector_samples`): "Channel 'Cz_C3': infinity is not a valid EEG sample;
  use NaN for missing values (the burst detector of the IBI features)". The bundled detector
  rejects infinity too, but only when the IBI features are reached, after the features requested
  before them (all 19 others in a default call).
- Requests without an IBI feature, and every request with the original rule, keep the old path at
  any rate, as before.

**Outputs.** The IBI columns keep their names (`IBI_length_max__05_30`, ...) and their places in
`feats_median_ch` and `feats_median_all`, and `feat_st` its keys. As before, the IBI features use
the whole recording: their summary is in `feat_st` and `feats_median_all`, their columns of
`feats_median_ch` stay NaN, and they add nothing to `feats_per_epochs` (an IBI-only call returns no
epoch rows). The per-channel IBI values were not returned at this step (the step-6 plan's open
question for the app); since the wrap-up they are, in `feats_per_epochs` (section 18).

**What a caller sees.** For direct use of the library:

- At 64 Hz, at the defaults: the four IBI summaries are numbers, and the detector-missing message
  is no longer printed. Every other output is unchanged.
- At any other rate, at the defaults: a default call, or any request with an IBI feature, raises the
  `ValueError` above (before: the other features were computed, IBI was NaN, and the message was
  printed). Resample to 64 Hz, leave IBI out (`feat_set`), or pass the original rule.
- With an IBI feature requested at a rate other than 64 Hz, the rate error now comes before the
  errors of the epoch settings, of rEEG's minimum length and of the spectral `n_fft` (15 tests pin
  this, below).

The committed app sees no change. It never requests IBI (unavailable in its catalogue), it calls
`generate_all_features` once per feature with an explicit `feat_set`, and its EDF upload resamples
to 64 Hz. When it enables IBI, it should request the IBI features together in one call: each call
classifies every channel once, so four separate calls take four times as long. A rate error is a
`ValueError` (400 in the app).

**Tests.**

- `tests/test_neural_eeg_features_defaults.py`: `"6"` in `DONE`; `EXPECTED_MISMATCHES` and
  `EXPECTED_FAILURES_PER_CHANGE` empty; `tests/neural_eeg_features_mismatch_values.json` without
  comparison lines (`"comparisons": []`; its description and tolerance kept). The mechanisms
  stayed at this step, tested as in 5b: mismatches planted in memory, and
  `test_expected_failures_are_the_frozen_ones`, which took `"6"` out of `DONE` in memory and
  checked that exactly the 8 IBI summaries would then be strict expected failures, naming step 6.
  190 tests (170 comparisons, 20 of the harness), all passing. The mechanisms were removed in the
  wrap-up (the plan's 6c; section 18).
- `tests/test_burst_detector.py`, 4 new tests (11 in all):
  - `test_generate_all_features_summarises_each_channel_then_takes_the_median`: a stand-in for
    `detect_bursts` gives each of 5 channels a chosen annotation (a run of 17 zeros, NaN inside an
    interval, the Hazen run lengths, all missing, all burst). It checks one detection per channel
    for all four features, one summary per channel with the requested set, the median of the
    finite values (computed by hand), the columns and tables, subsets of the features,
    `channel_names` (2 of 5 channels: only those detected, in the recording's order), and no
    detection without an IBI feature.
  - `test_generate_all_features_gives_the_reference_values`: through `generate_all_features`, the
    reference package's frozen summaries (section 16) of two synthetic channels, each beside
    channels without annotations, which the median leaves out: bursts with a gap, with a zero and
    an all-NaN channel; noise with bursts and gaps, with two all-NaN channels.
  - `test_ibi_needs_64_hz_and_finite_samples_checked_before_any_work`: the message word for word
    at 256, 63.93 and 128.0 Hz, the next double above 64, NumPy's float32 64.5 and a
    zero-dimensional 32, for three requests (one IBI feature; two among two other features; a
    default call); the invalid
    rates; an infinite sample, named by its channel; nothing computed before any of them (spies);
    requests without IBI at 256 and 63.93 Hz, and the empty request, unaffected; the original rule
    at 256 Hz as before; 64 as 64.0, `int16`, `uint8`, `float16`, `float32`, `float64` and two
    zero-dimensional arrays, all with the same outputs bit for bit.
  - `test_the_original_rule_keeps_main_ibi`: with `original_settings()`, at 64 and 256 Hz, NaN, the
    columns and the detector-missing message (20 times: once per channel and feature); with a
    stand-in external detector at the placeholder path, `main_IBI` called once per feature and
    channel, with the old arithmetic's values (lengths `(16/64 + 0) / 2`, burst percentage
    `100 * 2/19`, 2 bursts).
- 15 tests in 5 files requested IBI at the defaults at a rate other than 64 Hz, expecting another
  result or error (`test_complete_epochs.py` 7, `test_epoch_count.py` 2, `test_epoch_settings.py` 3,
  `test_reeg_windows.py` 1, `test_spectral_windows.py` 2). Each now checks the 64 Hz error at the
  defaults and its old expectation with the original rule; the number of test cases is unchanged.

**Verification.**

- Scoreboard: `tests/test_neural_eeg_features_defaults.py`, 190 passed (170 comparisons, 20 of the
  harness), no expected failure.
- Against HEAD (d1cd9fd), on 14 synthetic recordings: the two 64 Hz scoreboard inputs, the step-c
  sweep's recordings with flat channels, gaps and 16 s, 192 s of noise with bursts and gaps, all at
  64 Hz, and the 256 Hz input. At 64 Hz each with every IBI request (a default call, each feature
  alone, all four, two, all four with `spectral_power`, all four with `channel_names`) and every
  other feature alone; at 256 Hz a default call, `spectral_power`, one IBI feature, all four, and
  all four with `spectral_power`.
  - At the defaults 120 of 369 calls change, and only in three ways: the IBI summaries in `feat_st`
    and `feats_median_all` (at 64 Hz), the detector-missing message (no longer printed), and the 4
    IBI requests at 256 Hz (now the rate error). `feats_per_epochs`, `feats_median_ch`, the names,
    every other column and the warnings are identical. The one call with IBI that does not change
    is the default call on the 16 s recording: it fails as before (shorter than one rEEG window).
  - With `original_settings()` all 369 calls are identical (outputs, printed text, warnings,
    errors); so are 40 calls with a stand-in for the external detector at the placeholder path,
    which reach `main_IBI`'s arithmetic. `NEURAL_parameters()` and `original_settings()` pickle to
    the same bytes as at HEAD.
- Warnings as errors, on the 13 recordings of the step-c sweep at 64 Hz, each with a default call,
  the four IBI features and each alone (78 calls): no warning and nothing printed; the one error is
  the default call on the 16 s recording, as before. The IBI summaries are (0, 0, 100, 1) on all but
  two: NaN on the all-zero recording (every channel flat), and (7.55 s, 4.53 s, 64.2 %, 16.5) on the
  noise with bursts.
- Planted faults, each in memory (the module's source run again with one change), against the
  scoreboard, `tests/test_burst_detector.py` and the five files of the 15 changed tests: 11 of 11
  fail named tests.
  - The old path (`main_IBI`) with the reference rule: 26 tests, the 8 IBI comparisons, 3 of the 4
    new tests and the 15 changed tests.
  - The median over the channels replaced by one summary of all channels' annotations pooled:
    `test_generate_all_features_summarises_each_channel_then_takes_the_median`. The scoreboard
    cannot see it: every channel of its two inputs gives (0, 0, 100, 1).
  - The off-by-one restored in the bundled summaries (`stops - starts - 1`, in memory only): 4
    tests, the frozen values, the reference package bit for bit (skipped without it), the
    per-channel median test and the reference values through `generate_all_features`. The scoreboard
    cannot see this one either.
  - The bundled path with `original_settings()` too (the rule ignored): 17 tests,
    `test_the_original_rule_keeps_main_ibi`, the 64 Hz test (the original rule at 256 Hz) and the
    original-rule halves of the 15 changed tests. `test_regression.py`, `test_params.py` and
    `test_edge_cases.py`, run with it, do not fail: the stored outputs of the original have no IBI
    (`tests/neural_outputs.py`), which is why the new test pins the original path directly.
  - Each channel classified again for every IBI feature: the per-channel test (one detection per
    channel and call).
  - All four IBI features summarised whatever is requested: the per-channel test.
  - No rate check, or the rate checked at the first IBI feature instead of up front: 7 tests each,
    the 64 Hz test and the 6 changed tests in which an error of the epochs, rEEG or `n_fft` would
    then come first (where IBI is reached first, the detector's own error has the same beginning).
  - No infinity check, or a zero-dimensional rate not read as its number: the 64 Hz test.
  - A strict expected-failure mark restored (`"6"` taken out of `DONE`): the 8 IBI comparisons fail
    as strict unexpected passes ("[XPASS(strict)] until step 6 (burst detector and IBI features);
    needs 6"), and so does the harness test that `DONE` holds every change.
- Runtime of the four IBI features at the defaults, plain Python (no Numba), 8 channels at 64 Hz,
  on the development machine (5 and 3 runs after a first call; the 19 other features in the same
  runs, for comparison):

  | Recording | IBI, 4 features | IBI, 1 feature | 19 other features |
  | --- | ---: | ---: | ---: |
  | 5 min | 3.1 s | 3.1 s | 7.2 s |
  | 60 min | 38.6 s | 38.5 s | 88 s |

  - About 4.8 s per channel-hour, as the detector alone in step 6a (4.7 s). One feature takes as
    long as four: the classification is the cost, and it is done once per call.
  - A default call takes about 1.44 times as long as the 19 other features alone, at both lengths.
  - With Numba installed, the detector is about 4 times as fast (section 16); this repository's
    environments have no Numba.
- Suite: 5,753 passed in 656 s, no expected failure and none skipped: the 5,749 tests of 6a (5,741
  passed and 8 strict expected failures) and the 4 new ones. The reference package's folder was
  unchanged afterwards.
- Nothing else changes: `tests/data`, the fixture generators, `tests/edge_cases.py` and the bundled
  numerical code are unchanged (in `_burst_detector/` only the docstring of `__init__.py`, which is
  not pinned).

## 18. Wrap-up: per-channel IBI values, tests and packaging

Four items before review: each channel's IBI values returned (W1), the tests' unused
expected-failure mechanism removed (W2), the tests run in parallel (W3) and the built package
checked in CI (W4). Only W1 changes an output, and only `feats_per_epochs`.

**W1. Each channel's IBI values.** With `MISSING_DATA_RULE = 'reference'`, `generate_all_features`
returns each channel's value of every IBI feature of the call in `feats_per_epochs`: channels x 1 x
the IBI columns, in the order of `feat_pd_names`, the whole recording as the one epoch. These are
the values the reference package's `extract_features` returns in its per-channel rows (one per
channel and IBI feature), in the recording's channel order, NaN for a flat or empty channel; the
summary is their median over the channels of the finite values, as before.

- Where: the fork's tables have one row per ordinary epoch, and `feats_per_epochs` holds the last
  per-channel feature of the call (channels x epochs x bands; connectivity has none). The IBI
  features have no epochs, so their block has one; like every per-channel feature it replaces the
  block before it, so it is the call's `feats_per_epochs` when an IBI feature is the last
  per-channel feature requested (a default call, an IBI-only call). `feats_median_ch` keeps one row
  per epoch, and its IBI columns stay NaN. The median over the epochs (axis 1), as for the other
  features, gives each channel's values.
- Before: computed for the summary and not returned. An IBI-only call returned an empty
  `feats_per_epochs`, and a default call that of `rEEG_asymmetry` (the last feature before IBI).
- With `'original'`: unchanged (`main_IBI` adds nothing to `feats_per_epochs`).
- The app: the committed app never requests IBI and calls one feature per call, so it sees no
  change. When it enables IBI, its per-channel table (the median over the epochs of
  `feats_per_epochs`) gets each channel's IBI values; before, that median of an empty array failed.

Tests (`tests/test_burst_detector.py`, 13 tests):

- Three synthetic 64 Hz recordings whose channels give different values, so that a value of the
  wrong channel, or one pooled over the channels, shows: 60 s of 4 channels of bursts at four
  rates, one with a 1 s gap; 60 s of noise with bursts (a 0.5 s gap), a flat channel, an empty
  channel and bursts; 90 s of noise with bursts in 3 channels. The reference package's per-channel
  values of the four IBI features were frozen from it (with Numba, in its environment).
- `test_generate_all_features_returns_the_reference_per_channel_values`: those values through
  `generate_all_features`, with the shapes, the summaries as their medians, `feats_median_ch` all
  NaN, subsets of the features (with a non-IBI feature after IBI, and before it), single features
  and `channel_names`.
- `test_per_channel_values_match_extract_features`: when the reference package is present
  (skipped otherwise), its `extract_features` on the same recordings, per-channel and summary rows
  bit for bit, for the four features, two and one; and its values equal the frozen ones.
- `test_generate_all_features_summarises_each_channel_then_takes_the_median` also checks the
  returned values of its 5 stand-in channels.
- The scoreboard's `check_tables`: for IBI with the reference rule, `feats_per_epochs` is
  channels x 1 x the columns and the summary their median; with `'original'`, empty. Each channel
  of the two 64 Hz scoreboard inputs gives (0, 0, 100, 1), so their per-channel IBI values are not
  among the 170 comparisons; they are compared with the fixture in `tests/test_burst_detector.py`
  since 6a.

**W2. The expected-failure mechanism removed.** Since 6b no comparison was an expected failure, and
the mechanism stayed, tested with entries planted in memory. Removed from
`tests/test_neural_eeg_features_defaults.py`: the change registry (`CHANGES`, `ORDER`, `DONE`,
`needs`), the expected failures (`EXPECTED_MISMATCHES`, `EXPECTED_FAILURES_PER_CHANGE`,
`KNOWN_FAILURES`, the strict marks), their exceptions (`ReferenceMismatch`, `ChangedMismatch`,
`KnownExtractorFailure`, `ExtractorError`), the frozen mismatch values
(`tests/neural_eeg_features_mismatch_values.json`, deleted, with its loader and writer), and the
8 tests of the mechanism. Kept: the list of the 170 comparisons (`MANIFEST`), the fixture's
provenance checks, `check_tables` and the comparisons, now plain tests: a difference or an error
fails. New: `test_the_scoreboard_is_the_170_comparisons`: the items pytest actually collects of the
comparison test (recorded in `tests/conftest.py` before `-k`, `-m` or `--deselect` leave any out,
in each pytest-xdist worker too) are exactly the 170 listed, by id and by value, each once, none
marked skip, skipif or xfail; and all 170 are in the run's final selection (after `-k`, `-m` and
`--deselect`; else it fails, naming the deselected comparisons). Run alone by node id, it skips. 182 tests in the file (190 before): 170 comparisons and
12 others. `tests/test_missing_data.py` read the empty registry; it now checks that the input with
missing samples has 54 comparisons, 39 of them outside rEEG, all listed. Sections 6, 12, 13 and
17 describe the mechanism as it was at their commits.

**W3. The tests in parallel.** pytest-xdist is a dev dependency (`pyproject.toml`,
`requirements-dev.txt`, `uv.lock`, the CI install), and `pytest` runs the suite in parallel by
default (`addopts = ["-n", "auto", "--dist", "worksteal"]`: one worker per CPU core, an idle worker
taking tests queued for a busy one). `pytest -n 0` runs it in one process, in order. Checked for
parallel runs:

- Every test that writes a file uses pytest's temporary folders (one per worker, below
  `--basetemp`), the EDF tests included; session fixtures are made once per worker.
- The test that starts a fresh Python process passes it the worker's `sys.path`.
- The reference package's fixture restores `sys.modules` after its module.
- The regression table and the feature-filter tolerance report printed at the end come from every
  worker (`tests/conftest.py`, through pytest-xdist's worker output); their rows are now sorted,
  also in one process.
- The (group, key) coverage test reads the parity matrix only, and passes in parallel.

One test was shortened, keeping every key, value and case: `test_boundary_settings_with_numpy_numbers`
(`tests/test_numpy_numbers.py`) runs its overlap-99 cases outside rEEG on the first 20 s of its
input instead of all 130 s (each NumPy number type is still compared with the Python number's result;
its 16 cases took 128 s, now 32 s, in one process). The test of the rule combinations is unchanged:
its 128 s are the default rEEG minimum, and a shorter input would need other rEEG windows.

**W4. The built package checked in CI.** A new last step in each of the 4 jobs, "Check the built
package (sdist and wheel)", run unless the job is cancelled: it builds the sdist and the wheel from
it (`build` 1.6.1, in an environment of its own), installs the wheel into a new virtual environment
with the versions just tested as constraints, and runs `tests/check_installed_package.py` with
`python -I` from a folder outside the checkout. The script checks one sdist and one wheel, each with
the detector's two resources and the three licence files; NEURAL_py_EEG imported from the new
environment's site-packages; both resources read as package data, with their SHA-256 (the stored
filters through the detector, the elliptic coefficients through its 200 Hz fallback);
`detect_bursts` and `compute_ibi_features` on the step-6 plan's synthetic waveform (651, 741 and 144
annotations of each kind; (3.140625, 2.5703125, 53.23275862068966, 4)), and the 64 Hz error at
256 Hz; the licence files in the metadata and the notice in the 6 bundled modules;
`generate_all_features` importing.

**Verification.**

- The bundled detector's per-channel values equal the reference package's bit for bit on the three
  recordings (its `extract_features`, with Numba; plain Python here).
- Against HEAD (a57f8e2): 358 `generate_all_features` calls on 7 synthetic recordings (the three
  scoreboard inputs; the 64 Hz one with an empty channel, a flat channel and a gap; the three
  recordings above), at the defaults and with `original_settings()`: a default call, each feature
  alone, IBI subsets with and without `spectral_power` before and after them, and
  `channel_names`; at 256 Hz a default call, `spectral_power` and three IBI requests.
  - At the defaults 51 of 179 calls change, only in `feats_per_epochs`: exactly the 64 Hz calls
    whose last per-channel feature is an IBI feature. Names, `feat_st`, `feats_median_ch`,
    `feats_median_all`, errors (the 256 Hz rate error included), printed text and warnings are
    identical.
  - With `original_settings()` all 179 calls are identical (outputs, errors, printed text,
    warnings). `NEURAL_parameters()` and `original_settings()` pickle to the same bytes.
- Planted faults, each in a copy of the working tree:
  - W1: the summary put in every channel, the channels in reverse order, the IBI columns in the
    order requested, and the values not returned: each fails the three per-channel tests (two
    without the reference package), and the last also the 8 IBI summary comparisons (through
    `check_tables`).
  - W2: `spectral_power` scaled by 1 + 1e-6: its 9 comparisons fail; one comparison left out at the
    parametrize decorator, one left out in `cases()`, one marked skip, all 170 left out by `-k` or
    by `-m`, or one by `--deselect`: `test_the_scoreboard_is_the_170_comparisons` fails, in one
    process and in parallel.
  - W3: the FD `qmax` cases left out of the parity matrix: the (group, key) coverage test fails,
    in parallel and in one process; the W2 fault fails its 9 comparisons in parallel too.
  - W4: the package-data table left out of `pyproject.toml` (in a clean copy): the CI step fails
    (the sdist has no stored filters; the installed package raises `FileNotFoundError`).
- The CI step, run locally as CI runs it (a workspace and runner folder of its own, Git Bash):
  passes.
- Suite: 5,747 tests (5,753 after 6b, 8 tests of the mechanism removed, 2 added), all passing, none
  skipped: 916 s in one process and 127 s in parallel (24 workers), on the development machine.
  HEAD's 5,753 tests took 994 s in one process in the same conditions (656 s in the step-6b run,
  at another time: the machine's speed varies between sessions). The regression table and the
  filter tolerance report printed at the end are the same in both modes.
- Nothing else changes: `tests/data`, the fixture generators and the bundled numerical code are
  unchanged.

## Open items

Everything deferred, in one list. Three items of the step-d list were done in the wrap-up
(section 18): the test duration; the unused expected-failure mechanism, with a package check in
CI; and each channel's IBI values.

1. The surrogate coherence threshold (`coherence_zero_level = 'surr'`): rejected since step d. Making
   it work needs two indexing fixes and a decision on its random numbers: the fork draws its
   surrogates from numpy's global random state, the reference package from
   `np.random.default_rng(seed)` (its `ConnectivityConfig.seed`).
2. The correlation of a constant channel with noise ("Summary for review", "Please confirm";
   section 14, "Review"): with the reference package's exact-zero check it is rounding noise rather than NaN in
   most epochs, in both packages. A relative threshold would be the reference package's decision.
3. `connectivity_corr`'s memory: 434 MB at its peak on 60 min (with the measuring harness's copy of
   the input; 419 MB without; 88 MB with the old filter, section 12). Optional step 4d: filter each
   pair's bands when needed rather than all channels at once.
4. Input validation at the entry points: an infinite sample (with the reference rule the spectral
   features and FD are NaN for its epoch, and a feature that filters raises `ValueError` naming the
   channel). The audit's point 6 covers the input and the settings; step d did the settings.
   Input without any channel (zero columns) is not rejected either, where the reference package
   rejects it: with 16 s at 64 Hz and `['IBI_burst_number', 'spectral_edge_frequency']`, HEAD of the
   wrap-up (a57f8e2) raised `IndexError`; now the call succeeds, with an empty IBI block (0 x 1 x 1)
   in `feats_per_epochs` and NaN summaries. Found in the review of the wrap-up; not changed.
5. With `MISSING_DATA_RULE = 'original'` the settings of the 5a checks (bands, window names, `SEF`,
   rEEG's log-scale switch) are not checked before computing: they still fail where the calculation
   uses them (since d2 with a message that names the feature and the error). A feature function
   called directly with `'original'` is not checked before computing, as before.
6. The original filter (`FILTER_RULE = 'original'`) fails for a very low band: at 64 Hz,
   0.001-0.002 Hz gives an all-NaN filtered epoch, and on a complete recording the amplitude
   features, FD and rEEG then raise `IndexError` (`replace_start_ends_NaNs_with_zeros`), and
   `connectivity_corr` a `ValueError` chained from that `IndexError` (its filter runs inside its
   calculation: "Feature connectivity_corr failed: IndexError: ..."), as before step d; no check rejects it up front (the design of the filter
   would have to be computed). Found in the second review of step d; not changed.
7. Referential check ("The summary in detail", point 4): the option to skip it, both as a NEURAL_py parameter and as an
   app setting, is not implemented yet.
8. Runtime ("The summary in detail", point 4): at the defaults the fork takes about 2.5 to 2.9 times as long as at the
   original settings, depending on recording length and machine: here, after step d, 2.7 times for
   5 min (median of 7) and 2.5 times for 60 min (median of 4), the 19 features without IBI (after
   step 5: 2.7 and 2.6; section 13). Is that acceptable? The IBI features add 3.1 s for 5 min and
   38.6 s for 60 min of 8 channels (plain Python), so a default call takes about 1.44 times as long
   as the 19 others alone (section 17).
9. An empty connectivity band list (`params['connectivity']['freq_bands'] = []`):
   `generate_all_features` raises `IndexError`, and a direct call of `main_connectivity` on a pair
   raises `ValueError`, but a direct call with one channel returns NaN with the reference rule
   (that shortcut returns before the bands are read, and its check has no band to reject). As
   before step d (5a's shortcut checks). Found in a later review of step d; not changed.

## Assumptions for review

Decided with the reference package's author (25 Nov):

- neural_eeg_features 0.6.1 is the reference.
- Its default settings are adopted (step 3, done): rEEG (section 7), the ordinary
  epochs of 16 s with 75 % overlap (section 8), the spectral windows and FFT length
  (section 9), the hops (section 10) and the connectivity windows and FFT length (section 11).
- The order-21 filter with the Tukey taper is adopted (step 4, done: section 12). It is
  the default (`params['FILTER_RULE'] = 'reference'`) for the amplitude features, FD,
  `connectivity_corr` and rEEG.
- The burst detector is bundled (step 6). Done in 6a (section 16): bundled with the author's
  permission (25 Nov), under BSD 3-Clause with the detector's notice; the licence line is to be
  confirmed (below). Used for the IBI features at the defaults since 6b (section 17).

Open, to be confirmed:

- Missing data: the handling of NaN follows neural_eeg_features 0.6.1 by default since
  step 5 (5b, section 13), rEEG included, which the reference package computes without a
  missing-data threshold. The original NEURAL's rule stays selectable
  (`params['MISSING_DATA_RULE'] = 'original'`, with `EPOCH_IGNORE_PRC_NANS = 50`).
- Referential check: the option to skip the referential check will be both a
  NEURAL_py parameter and an app setting.
- IBI: the bundled burst detector follows the 0.6.1 code bit for bit (6a, section 16), and the IBI
  features use it at the defaults since 6b (section 17), selected by
  `MISSING_DATA_RULE = 'reference'` without a setting of their own (`'original'` keeps `main_IBI`).
  They need exactly 64 Hz: at any other rate a request with an IBI feature, a default call
  included, raises `ValueError` before anything is computed, where the fork before 6b computed the
  other features and gave NaN for IBI. Each channel's IBI values are returned in `feats_per_epochs`
  (channels x 1 x the IBI columns), as the reference package's per-channel rows (wrap-up, section
  18).
- Licence of the bundled detector (6a, section 16): the line `Copyright (c) 2019, John M. O'Toole,
  University College Cork` of the notice the reference package ships for the detector, in each
  bundled module's header, `licenses/burst-detector.txt`, `NOTICE` and the README. Please confirm
  the copyright line for the 0.6.1 additions.
- Hops: every hop follows the reference package's formula, and the analytic
  coherence threshold the actual number of windows, as agreed with the reviewer
  (section 10). At 63.93 Hz the four windowed spectral features now agree with it.
  The original hops and count stay selectable with one setting
  (`params['HOP_RULE'] = 'original'`). Where NaN leave the two channels of a pair
  different lengths, the shorter one counts: since step 5 only with
  `MISSING_DATA_RULE = 'original'`; this case does not exist in the reference package.
- Whole-recording filter: an epoch's values depend on the whole recording (the taper scales the
  first and last 2.5 %, and a gap changes the samples near it), as in the reference package. A
  recording processed in pieces (the app, streaming) gives other values than the whole (section 12).
- Connectivity with gaps in single channels (the fork's own plan): resolved in step 5. The
  default leaves a pair with a missing sample out of the epoch, as the reference package, BSI
  included. The original rule's failures (coherence when missing samples leave the two channels
  of a pair different numbers of windows, BSI and correlation when a gap fills an epoch in one
  channel or a pair has no shared samples; section 8) stay with `MISSING_DATA_RULE = 'original'`,
  pinned by the tests (section 13).
- Release gate (the fork's own plan): the app may switch to this branch only after step 5 is
  committed and reviewed and an end-to-end test (synthetic EDF -> app -> feature CSV) passes in
  the app's CI. Direct use of the library stays documented with its remaining caveat (input
  validation) until it is fixed; flat channels and zero power, channel selection and pair labels
  are fixed in step c (section 14).
- rEEG placement: rEEG values are placed in `feats_median_ch` and
  `feats_per_epochs` by start time. Each rEEG window goes in the row of the
  ordinary epoch that starts with it (else the last complete one starting
  before it, at non-integer rates or other settings), and the other rows are
  NaN. Windows that would share a row raise `ValueError` (section 7).
- Original settings stay reproducible: the old filter is selectable
  (`params['FILTER_RULE'] = 'original'`, section 12) and so is the old missing-data rule
  (`params['MISSING_DATA_RULE'] = 'original'` with `EPOCH_IGNORE_PRC_NANS = 50`, section 13), so
  that results at the original settings (passed as `params`, section 5) can still be reproduced
  and the regression tests can keep comparing them with the original NEURAL. These restore the
  original settings, not the original's exact outputs: the corrections of definition (the 7
  removed features, bias-corrected skewness and kurtosis, independent band bins, complete epochs
  only; sections 1-4) still apply, and the regression tests compare with the original plus
  these corrections.
- Flat channels and pair labels (step c, section 14): NaN for the reference package's zero
  denominators and its pair rules come with `MISSING_DATA_RULE = 'reference'`, without a setting of
  their own; `'original'` keeps the old values and pairs. The fork also reads `_` labels (its own
  montage's), with the reference package's rules. `channel_names` selects channels: checked as the
  reference package's channel names, and each the label of exactly one channel, matched as written;
  the outputs keep the recording's channel order. Entropy of a band with one bin is NaN, as in the
  reference package. The correlation is the reference package's formula, also where a constant
  channel leaves it at rounding level (rounding noise rather than NaN, as there).
- Runtime: with the settings adopted so far the fork takes about 2.5 to 2.9 times as long as at
  the original settings, depending on recording length and machine (4.4 to 4.7 times before
  step 4). Is that acceptable? With 3d the 19
  non-IBI features took 3.8–4.2 times as long as at the original settings on
  the 300 s test recording (8 channels, 64 Hz), and 3.4–4.6 times as long on
  the 60 min synthetic recording (section 8). With the fork's settings after 3e they took 4.4 times
  (single runs 3.9–5.3) and 4.0 times as long (section 9). The hop change adds
  nothing measurable (section 10). With the settings after 3f it is 4.7 and 4.1 times (section 11),
  measured in the same runs as 3e (4.4 and 3.8 times). With step 4 it is 2.8 and 2.6 times, in
  runs where the settings of 3f took 4.7 and 4.4 times (section 12): the whole-recording filter
  is faster than the per-epoch one. It needs more memory for `connectivity_corr` (434 MB for
  60 min of 8 channels, 88 MB before); cutting its filtered epochs one at a time would reduce it.
  With step 5 it is 2.7 and 2.6 times, the defaults of 5a 2.8 and 2.6 in the same runs (section
  13). With step d it is 2.7 and 2.5 times (section 15). These ratios are for the 19 features
  without IBI. The IBI features (step 6b) add 3.1 s for 5 min and 38.6 s for 60 min of 8 channels
  (plain Python), about 1.44 times the time of the 19 others (section 17).

## Proposal: remove the 'original' switches

This proposes dropping a supported compatibility option: the documented `'original'` settings.

**Why.** Adopting your package as the reference (agreed 25 Nov) set the defaults; it did not
establish that nobody uses the documented `'original'` options. They are three switches
(`FILTER_RULE`, `HOP_RULE`, and `MISSING_DATA_RULE` with `EPOCH_IGNORE_PRC_NANS = 50`), passed
together by `original_settings()`. In this repository they serve the regression tests that compare
with the original NEURAL's stored outputs, and some tests that exercise the original paths directly
(for example `test_the_original_rule_keeps_main_ibi` in `tests/test_burst_detector.py`, for
`main_IBI`). Even in the regression tests they restore the original's settings, not its exact
outputs, because the corrections of rows 1-4 always apply.

**What removing them involves.**

- Delete the three switches and the original code paths: the filter, the hops, the missing-data
  handling, the flat-channel values, the pairs and the IBI path (`main_IBI`).
- Record the regression tests' expected outputs again at the reference defaults, so that their
  broad coverage (artefacts, edge cases, EDF export, all features in one call) is kept.
- The scoreboard (170 of 170) stays the check against your package.

The outputs recorded again would come from this fork itself: they would guard against future
changes, not be an independent check, as the original NEURAL's outputs are now.

The tests and CI would change as follows:

- CI regenerates the regression fixtures on each runner with the original NEURAL and runs a
  separate drift check against the committed ones (`.github/workflows/tests.yml`): both would be
  replaced or removed.
- Some regression cases need other inputs or settings: the 120 s edge-case recordings
  (`tests/edge_cases.py`) are shorter than the 128 s rEEG window of the reference defaults.
- The all-features regression test (`test_all_features_in_one_call_match` in
  `tests/test_regression.py`) covers the 19 non-IBI features; that is the coverage kept. IBI stays
  covered by the scoreboard and the burst detector's tests.
- Tests that exercise the original paths directly would be removed with those paths.

This is one separate step of its own, touching the library, the tests and CI.

**What it gains.** One code path, simpler settings, fewer and faster tests, and no combinations of
mixed rules.

**When.** After your review, as one separate step, so that the code does not change while you
review it.

**The question.** OK to remove them? If you would rather keep them for comparison, they stay as
they are.

## Artefact settings

This section belongs to the branch `artefact-settings`, which starts from the end of the matching
work above (744ba99) and does not change it. It carries out two decisions of the 18 Nov meeting:
a separate setting to skip the first (referential) artefact check, independent of `REMOVE_ART`,
for recordings with a C3/C4-average reference, where that check can remove every channel; and the
settings shown in groups (artefact, spectral, ...), with the groups marked in the parameters file.
It starts with a fix in the same check (A1); A2 (settings per call) and A3 (the new setting) carry
out the first decision. Default results do not change.

### A1. A flagged electrode in no bipolar channel

**Before.** The referential check flags electrodes whose mean correlation with the others is low,
and sets to NaN every bipolar channel that contains one. An electrode can be in none: without C3,
the channels C3_O1, C3_T3 and F3_C3 cannot be formed, so F3, O1 and T3 are in no channel. When
such an electrode was flagged, its empty list of channels turned the channel indices into floats
(`np.append`), and `remove_artefacts` stopped at `np.delete` with `IndexError: arrays used as
indices must be of integer (or boolean) type`, also when another flagged electrode had channels.
A recording with all 9 electrodes cannot reach this: each one is in at least one channel.

**After.** The indices stay integers (`preprocessing_EEG.remove_artefacts`, one line). Such an
electrode removes nothing, as in MATLAB `remove_artefacts.m` (line 84, which appends the empty
index and goes on); other flagged electrodes remove their channels as before.

**Tests.** `tests/test_flagged_electrode_without_channel.py`, 5 tests, synthetic (120 s at
256 Hz, the clean recording without C3, a flagged electrode replaced by independent noise): T3
flagged; O1 and T3 flagged; T3 and F4 flagged, in both orders of checking (F4_C4 removed); and the
control with nothing flagged. The expected values do not come from the code under test: this
recording has no artefact the other checks find, so each kept channel must come out exactly as
it went in. Before the fix, the four tests with a flagged electrode in no channel fail with that
`IndexError`; the control passes.

**Verification.** The full suite passes (5,752 tests, the 5 above included); all 170 comparisons
with your fixtures pass. A comparison with 744ba99 on synthetic inputs (227 calls) gave
matching outcomes in 209 calls (the same outputs and printed messages, byte for byte, or the same
error): every `main_preprocessing` call
(20: two 300 s recordings at 256 Hz and eight 120 s recordings at 200 and 256 Hz, with spikes
and with a C3/C4-average reference, artefact removal on and off), every `generate_all_features`
call at the defaults and at the original settings (6), and 183 direct `remove_artefacts` calls
(with and without referential data, missing samples, 5 or 8 channels, any one electrode missing,
any one electrode replaced by noise). The other 18 are the calls that stopped with this
`IndexError` before (a recording without C3 or C4 in which an electrode of no channel is
flagged; one of them without added noise, the loose F4 of the artefact recording without C4);
they now complete. Two calls fail in both versions, with the same error, for reasons unrelated to
this fix: an infinite input (the original's failure, which the edge-case tests check is kept) and
a 120 s recording, shorter than one rEEG window at the defaults.

### A2. Preprocessing settings per call

**Before.** `preprocessing_EEG.main_preprocessing` took one setting per call, `remove_art`.
`remove_artefacts`, `art_per_channel` and `LPF_zero_phase` read the artefact thresholds and the
low-pass cut-off from `NEURAL_parameters()` themselves, so a program (the web app, for example)
could change them only by editing `NEURAL_parameters.py`.

**After.** `main_preprocessing(..., params=None)` takes the settings as `generate_all_features`
does, so one dictionary can be passed to both. `params` is checked with
`NEURAL_parameters.check_parameters` before the file is read (`ValueError` naming the setting),
copied (the caller's dictionary is never changed), and its NumPy numbers are used as plain
numbers (`plain_settings`). It gives `REMOVE_ART`, `ART_REF_CHECK` (A3), the `ART_*` thresholds
and `LP_fc`; `remove_art`, if given, still overrides `REMOVE_ART`. `remove_artefacts`,
`art_per_channel` and `LPF_zero_phase` take the same `params` (`None`: `NEURAL_parameters()`, as
before; not checked there). Not read, as before: `Fs_new` (the rate is the `Fs_new` argument) and
`BI_MONT` (the montage is `utils.set_bi_montage`'s). In the tests, the stand-in for
`art_per_channel` (`tests/edge_cases.py`, the +inf line) passes the new argument on.

**Tests.** `tests/test_preprocessing_params.py`, 15 tests, on the first 120 s of the synthetic
artefact recording (256 Hz): `params=None` and `params=NEURAL_parameters()` give the same; a
setting given per call (`ART_HIGH_VOLT`, `LP_fc`, `REMOVE_ART`) gives exactly what the same
setting in `NEURAL_parameters.py` gives, and differs from the default. Its effect, against values
that do not come from the code under test: `ART_HIGH_VOLT = 3000` leaves the 2000 uV burst to the
sudden-jump check, which removes it with its collars (2 s of 120 s); `LP_fc = 10` removes more
than 99 % of the 15-30 Hz power and keeps the 1-8 Hz power within 1 %. Also: `remove_art`
overrides `REMOVE_ART` both ways; the caller's dictionary is unchanged (NumPy numbers stay NumPy
numbers, with the same result as plain ones), and `remove_artefacts` and `LPF_zero_phase` receive
a copy, groups and lists included, with plain numbers (nothing below writes to `params` today, so
outputs alone cannot show this); a missing setting, an unknown one, text for a number
and text for a switch are rejected before the file is read; the three functions called directly
read `params`.

### A3. `ART_REF_CHECK`: skipping the first artefact check alone

**Before.** The first artefact check (low correlation between referential channels) could be
skipped only with all the others (`REMOVE_ART = 0`), or by calling `remove_artefacts` directly
without referential data, as MATLAB allows (A1 and the earlier crash fix made that work). On a
recording referenced to the average of C3 and C4 the check removes all 8 bipolar channels
(`tests/test_remove_art_switch.py`, synthetic, 200 Hz).

**After.** New setting `ART_REF_CHECK`, default 1, in the artefact section of
`NEURAL_parameters()` and among the 0/1 switches (`SWITCHES`). With 0, and artefact removal on,
`main_preprocessing` passes no referential data to `remove_artefacts`, which then skips the first
check, as MATLAB `remove_artefacts.m` (line 65) does without them; the other five checks still run.
`REMOVE_ART = 0` (or `remove_art=False`) takes precedence. It is read from `params` (A2) or,
without `params`, from `NEURAL_parameters.py`. It must be exactly 0 or 1: True or False (Python's
or NumPy's), or an integer (Python's or NumPy's) equal to 0 or 1; not a float (not even 0.0 or
1.0), NaN, text, None, an array, or NumPy's timedelta64 (an integer type for NumPy, so a
`timedelta64(0)` would otherwise count as 0) and datetime64. The four entry points
(`check_parameters`, `generate_all_features`, `main_preprocessing`, before the file is read, and
`remove_artefacts`) accept the same values and reject the others with the same `ValueError`
message (`NEURAL_parameters.switch_problem`, for the settings in `STRICT_SWITCHES`; the older
switches keep their behaviour). This holds for a value given in `params` and for the value in
`NEURAL_parameters.py` when no `params` is given: that value is checked as it is, before
`plain_settings` converts any NumPy number (`np.array(0)` would otherwise become 0 and skip the
check), and `generate_all_features`, which does not read the switch, checks it too. A key missing
from a given `params` counts as 1 (below). `remove_artefacts` called directly reads it from its
`params` too: with 0 it skips the check whatever referential data it is given (they are then not
used, and not changed); with 1 it is as before, and empty referential data still skip the check.

A `params` dictionary written for an earlier version, without the new key, is still accepted by
`generate_all_features`, `main_preprocessing` and `remove_artefacts`: the missing key counts as 1,
the default (`NEURAL_parameters.MAY_BE_MISSING`, which `check_parameters` consults; the caller's
dictionary is not changed). An explicit value other than those above is rejected. The
tests' `original_settings()` includes the key (1, as the original always ran the check); the
original NEURAL does not read it.

**Tests.** 39 new tests in `tests/test_remove_art_switch.py` (43 in the file), synthetic
recordings written by `utils.gen_test_EEGdata` (120 s) and, for the direct calls, the first 120 s
of the synthetic artefact recording (256 Hz):

- default on: the referential data reach `remove_artefacts`; 1, True and NumPy True pass them,
  0, False and NumPy 0 pass none;
- the C3/C4-average recording at 200 Hz with spikes in F4: with the check, all 8 channels are
  NaN; without it, all 8 are kept and the sudden-jump check still removes the spikes. Expected
  values that do not come from the code under test: re-referencing does not change the bipolar
  channels, so the result equals that of the same EEG with its ordinary reference, where the
  check removes nothing: the same NaN and amounts removed, values within 1 uV (each EDF file
  stores its samples in 0.17 uV steps);
- where the check removes nothing (a clean recording, and one with spikes), off gives exactly the
  same as on;
- `REMOVE_ART = 0` and `remove_art=False` take precedence (`remove_artefacts` is not called);
- off in `params` and off in `NEURAL_parameters.py` give exactly the same;
- 2, -1, 0.5, NaN, 1.0, 0.0, NumPy 1.0, `timedelta64(0, "s")`, a datetime64, text, None, a
  zero-dimensional array and a list are each rejected by `check_parameters`,
  `generate_all_features`, `main_preprocessing` (before the file is read) and `remove_artefacts`
  called directly, with the same message;
- without `params`, `np.array(0)`, `np.array(1)`, 2, NumPy 0.0 and `timedelta64(0, "s")` in
  `NEURAL_parameters.py` are each rejected by the same four, with the same message;
- 0, 1, True, False, NumPy 0 and NumPy True are accepted by all four (the features the same as at
  the defaults; `remove_artefacts` runs the check or not);
- `remove_artefacts` called directly: 0 skips the check although referential data are given (the
  same result as giving none, the coupling check still removes C4_Cz, the data unchanged); 1 gives
  the same as before (F4_C4 and C4_Cz removed);
- a full `params` without the key is accepted by `check_parameters`, and gives the same as the
  defaults in `main_preprocessing` (on the C3/C4-average recording: the check runs),
  `remove_artefacts` and `generate_all_features`, without the key being added to it.

`tests/test_numpy_numbers.py` converts every number of the settings to each NumPy type it holds
exactly; `ART_REF_CHECK` is now left out of the float types (as `n_fft` already was), since 1.0 is
rejected. It is still converted to the integer types.

**Verification (A2 and A3).** The full suite passes (5,806 tests: the 5,752 of A1, the 15 and 39
above); all 170 comparisons with your fixtures pass. A comparison with A1 (d511306) on synthetic
inputs (261 calls) gave matching outcomes in all of them (the same outputs and printed messages,
byte for byte, or the same error in the two calls that fail in both, as for A1): the 227 calls of
A1's comparison, among them every `generate_all_features` call at the defaults and at the
original settings, and 34 more with the defaults passed explicitly (`main_preprocessing` with
`params=NEURAL_parameters()` and with `ART_REF_CHECK` given as 1 and as True, on the ten
recordings; `remove_artefacts` and `LPF_zero_phase` with `params`, with missing samples; features
of the two 300 s recordings through that path), each compared with the call without `params`
before. 23 planted faults in the new code (the switch ignored, inverted or not checked, also in a
direct call of `remove_artefacts`; only its type checked in `check_parameters`; any integer, whole
floats, zero-dimensional arrays or a timedelta64 accepted; the file's value checked only after
`plain_settings`, or not at all in `generate_all_features`; removal forced when it is off; a
missing key rejected; no structure check; no copy; no plain numbers; `remove_art` not overriding; `params` not passed on,
or ignored, at each of the three functions; and others) each fail at least one of the tests
above.
