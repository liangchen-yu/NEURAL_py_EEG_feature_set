"""Checks NEURAL_py_EEG as users install it: the wheel built from the sdist,
installed into a new virtual environment. CI runs it after the tests
(.github/workflows/tests.yml, "Check the built package"):

    python -m build --outdir DIST .          # the sdist, then the wheel from it
    python -m venv ENV
    ENV/python -m pip install DIST/*.whl     # with the versions just tested
    cd OUTSIDE && ENV/python -I CHECKOUT/tests/check_installed_package.py CHECKOUT DIST

python -I keeps the checkout off the path (no script folder, no current
folder, no PYTHONPATH). It checks:
- DIST holds one sdist and one wheel, each with the burst detector's two
  resources and the three licence files;
- NEURAL_py_EEG is imported from ENV's site-packages, not from CHECKOUT;
- both resources of the bundled burst detector are read as package data
  (importlib.resources), with their SHA-256; the stored filters through the
  detector, the elliptic coefficients (NPZ) through its fallback for a rate
  without stored filters (200 Hz);
- detect_bursts and compute_ibi_features on the step-6 plan's synthetic 64 Hz
  waveform: 651 zeros, 741 ones, 144 NaN, and (3.140625, 2.5703125,
  53.23275862068966, 4); another rate raises the 64 Hz error;
- LICENSE.md, NOTICE and licenses/burst-detector.txt are the distribution's
  licence files, and the notice is in every bundled module;
- generate_all_features imports.
Raises AssertionError at the first failure; prints what it checked.
"""
import hashlib
import sys
import sysconfig
import tarfile
import zipfile
from importlib import metadata
from importlib.resources import files
from pathlib import Path

import numpy as np

RESOURCES_SHA256 = {
    "detector_filters.json": "0c9a4537d8a925fac699af1c7abd1a4926117433acb1b4a30e5ad27be34c9ab2",
    "ellip_filters.npz": "72a697355c0db789e0229bfd57a3daa7434f7552401ec3c1cc0ab51c82acdc3c",
}
LICENCE_FILES = ["LICENSE.md", "NOTICE", "licenses/burst-detector.txt"]
MODULES = ["ibi.py", "_detector.py", "_detector_filters.py", "_detector_parameters.py", "_numeric.py", "_higuchi.py"]
COPYRIGHT = "Copyright (c) 2019, John M. O'Toole, University College Cork"


def check_dist(dist):
    """One sdist and one wheel, each with the resources and licence files."""
    (sdist,) = sorted(dist.glob("*.tar.gz"))
    (wheel,) = sorted(dist.glob("*.whl"))
    with tarfile.open(sdist) as archive:
        names = {name.split("/", 1)[1] for name in archive.getnames() if "/" in name}
    for name in ["src/NEURAL_py_EEG/_burst_detector/_resources/" + r for r in RESOURCES_SHA256] + LICENCE_FILES:
        assert name in names, "%s: no %s" % (sdist.name, name)
    with zipfile.ZipFile(wheel) as archive:
        names = archive.namelist()
    for resource in RESOURCES_SHA256:
        assert "NEURAL_py_EEG/_burst_detector/_resources/" + resource in names, "%s: no %s" % (wheel.name, resource)
    for licence in LICENCE_FILES:
        assert any(name.endswith(".dist-info/licenses/" + licence) for name in names), "%s: no %s" % (
            wheel.name, licence)
    print("sdist and wheel:", sdist.name, wheel.name)


def check_installed(checkout):
    import NEURAL_py_EEG
    from NEURAL_py_EEG import _burst_detector as detector
    from NEURAL_py_EEG._burst_detector import _detector_filters

    used = Path(NEURAL_py_EEG.__file__).resolve()
    site = Path(sysconfig.get_paths()["purelib"]).resolve()
    assert used.is_relative_to(site), "NEURAL_py_EEG from %s, not from %s" % (used, site)
    assert not used.is_relative_to(checkout), "NEURAL_py_EEG from the checkout: %s" % used
    print("imported from", used.parent)

    resources = files(detector).joinpath("_resources")
    for name, expected in RESOURCES_SHA256.items():
        assert hashlib.sha256(resources.joinpath(name).read_bytes()).hexdigest() == expected, name
    _detector_filters.filter_parameters.cache_clear()
    stored, digest = _detector_filters._stored_filters()
    assert digest == RESOURCES_SHA256["detector_filters.json"] and stored["sampling_rates"] == [64, 100, 128, 256]
    assert _detector_filters.filter_metadata(64)["initialization"] == "stored"
    with resources.joinpath("ellip_filters.npz").open("rb") as stream, np.load(stream, allow_pickle=False) as npz:
        expected_b, expected_a = npz["b_Fs200Hz_fc30Hz"], npz["a_Fs200Hz_fc30Hz"]
    b, a, _ = _detector_filters.filter_parameters(200, 30, "lowpass", 6, "ellip")  # the fallback reads the NPZ
    assert b.tobytes() == expected_b.tobytes() and a.tobytes() == expected_a.tobytes()
    assert _detector_filters.filter_metadata(200)["initialization"] == "runtime"
    print("resources: both read, SHA-256 as pinned; the NPZ through the 200 Hz fallback")

    # The step-6 plan's waveform: 3 s bursts and 3 s of low amplitude, 24 s, a 16-sample gap.
    t = np.arange(64 * 24) / 64
    x = np.where(t % 6 < 3, 25.0, 0.02) * (np.sin(2 * np.pi * 2 * t) + 0.25 * np.sin(2 * np.pi * 11 * t))
    x[640:656] = np.nan
    annotations = detector.detect_bursts(x, 64).annotations
    counts = (int((annotations == 0).sum()), int((annotations == 1).sum()), int(np.isnan(annotations).sum()))
    assert counts == (651, 741, 144), counts
    summary = tuple(detector.compute_ibi_features(annotations, 64).values())
    np.testing.assert_allclose(summary, (3.140625, 2.5703125, 53.23275862068966, 4), rtol=1e-15, atol=0)
    try:
        detector.detect_bursts(x, 256)
    except ValueError as error:
        assert str(error) == "IBI burst detection requires EEG sampled at exactly 64 Hz (got 256 Hz)", error
    else:
        raise AssertionError("detect_bursts accepted 256 Hz")
    print("detect_bursts: annotations", counts, "summary", summary, "; 256 Hz rejected")

    distribution = metadata.distribution("NEURAL_py_EEG")
    assert distribution.metadata.get_all("License-File") == LICENCE_FILES, distribution.metadata.get_all(
        "License-File")
    present = {str(f).split(".dist-info/licenses/", 1)[1] for f in distribution.files if ".dist-info/licenses/" in str(f)}
    assert present == set(LICENCE_FILES), present
    package = Path(detector.__file__).parent
    for name in MODULES:
        text = (package / name).read_text(encoding="utf-8")
        assert COPYRIGHT in text and "SPDX-License-Identifier: BSD-3-Clause" in text, name
    print("licence files:", ", ".join(LICENCE_FILES), "; the notice in the", len(MODULES), "bundled modules")

    from NEURAL_py_EEG import generate_all_features  # noqa: F401
    print("generate_all_features imports")


def main(arguments):
    if len(arguments) != 2:
        sys.exit("usage: python -I tests/check_installed_package.py CHECKOUT DIST")
    checkout, dist = Path(arguments[0]).resolve(), Path(arguments[1]).resolve()
    assert sys.flags.isolated, "run with python -I"
    check_dist(dist)
    check_installed(checkout)
    print("the installed package passed")


if __name__ == "__main__":
    main(sys.argv[1:])
