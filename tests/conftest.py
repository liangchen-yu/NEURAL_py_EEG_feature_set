"""Shared set-up for the tests. pytest reads this file automatically.

- First, it stops unless Python imports this repository's NEURAL (src/).

- `reference`: the saved reference values (tests/data/reference_<case>.json);
  spectral_diff from their MATLAB-fix section, amplitude_skew and
  amplitude_kurtosis from their neural_eeg_features 0.6.1 section
  (neural_outputs.with_fixes);
  without the 7 features removed to match neural_eeg_features 0.6.1
  (neural_outputs.without_removed_features). `raw_reference`: the files as saved.
- `run_preprocessing`: writes a synthetic EDF file to pytest's temporary
  folder and runs NEURAL's preprocessing on it, once per case (the slow part),
  shared by all tests.
- At the start, pytest shows which NEURAL and library versions are used; at
  the end, a table of the largest differences from the reference.
- In parallel (pytest-xdist, the default: pyproject.toml's addopts), each
  worker has its own temporary folder and session fixtures, and sends its rows
  of the two tables at the end to the controller, which prints them
  (pytest_sessionfinish, pytest_testnodedown).
- `collected_items`: every test item collected, before -k, -m or --deselect
  leave any out (pytest_collection_modifyitems), for the scoreboard's check
  of what pytest actually collected.
"""
import json
import os
import sys
from importlib import metadata
from pathlib import Path

import pytest

import neural_outputs
import synthetic_edf

DATA = Path(__file__).parent / "data"
THIS_REPOSITORY_PACKAGE = Path(__file__).resolve().parents[1] / "src" / "NEURAL_py_EEG"


def check_tests_use_this_repository():
    """Stop at once if Python imported another copy of NEURAL (for example an
    older installed version): the tests must check this repository's code."""
    import NEURAL_py_EEG

    used = Path(NEURAL_py_EEG.__file__).resolve().parent
    if not os.path.samefile(str(used), str(THIS_REPOSITORY_PACKAGE)):
        pytest.exit("The tests must run this repository's NEURAL (%s), but Python imported %s. Run "
                    "pytest from the repository's top folder: pyproject.toml puts src/ first on the "
                    "path." % (THIS_REPOSITORY_PACKAGE, used), returncode=4)


check_tests_use_this_repository()


@pytest.fixture(scope="session")
def raw_reference():
    """The reference files as saved (all 26 non-IBI features of the original)."""
    return {case: json.loads((DATA / f"reference_{case}.json").read_text(encoding="utf-8"))
            for case in synthetic_edf.CASES}


@pytest.fixture(scope="session")
def reference(raw_reference):
    """The reference as the tests use it: with the fix sections, and without
    the 7 features removed to match neural_eeg_features 0.6.1."""
    return {case: neural_outputs.without_removed_features(neural_outputs.with_fixes(value))
            for case, value in raw_reference.items()}


@pytest.fixture(scope="session")
def run_preprocessing(tmp_path_factory):
    results = {}

    def run(case):
        if case not in results:
            path = tmp_path_factory.mktemp("edf") / f"synthetic_{case}.edf"
            path.write_bytes(synthetic_edf.make_edf(case))
            results[case] = neural_outputs.preprocess(path)
        return results[case]

    return run


# The rows of the two tables that pytest-xdist's workers sent (pytest_testnodedown).
FROM_WORKERS = {"results": [], "tolerance_used": {}}


def tolerance_used():
    """tests/test_feature_filter.py's TOLERANCE_USED in this process ({} if it
    was not imported here)."""
    return dict(getattr(sys.modules.get("test_feature_filter"), "TOLERANCE_USED", None) or {})


def merge_tolerance_used(into, used):
    for feature, fraction in used.items():
        into[feature] = max(into.get(feature, 0.0), fraction)


def pytest_sessionfinish(session):
    """In a pytest-xdist worker: its rows of both tables, for the controller."""
    output = getattr(session.config, "workeroutput", None)
    if output is not None:
        output["neural_results"] = list(neural_outputs.RESULTS)
        output["tolerance_used"] = tolerance_used()


@pytest.hookimpl(optionalhook=True)
def pytest_testnodedown(node, error):
    """In the pytest-xdist controller: a worker's rows of both tables."""
    output = getattr(node, "workeroutput", {})
    FROM_WORKERS["results"].extend(output.get("neural_results", []))
    merge_tolerance_used(FROM_WORKERS["tolerance_used"], output.get("tolerance_used", {}))


# Every test item pytest collected in this process (collected_items).
COLLECTED_ITEMS = pytest.StashKey[list]()


@pytest.hookimpl(tryfirst=True)
def pytest_collection_modifyitems(config, items):
    """Records every collected item before -k, -m or --deselect leave any out
    (in each pytest-xdist worker too: each collects every test), so that
    tests/test_neural_eeg_features_defaults.py can check the comparisons
    pytest actually collected."""
    config.stash[COLLECTED_ITEMS] = list(items)


@pytest.fixture
def collected_items(request):
    """The test items collected in this process, before any was deselected."""
    return request.config.stash.get(COLLECTED_ITEMS, [])


def feature_filter_summary(terminalreporter):
    """tests/test_feature_filter.py: the largest fraction of the tolerance used
    per feature against the reference package's recorded values (and by the
    filtered samples, 'bandpass'), so that a drift shows before it fails."""
    used = tolerance_used()
    merge_tolerance_used(used, FROM_WORKERS["tolerance_used"])
    if not used:
        return
    terminalreporter.section("Feature filter: largest fraction of the tolerance used, against the reference package")
    for feature in sorted(used):
        terminalreporter.write_line(f"{feature:<22} {used[feature]:.2e}")


def pytest_report_header(config):
    import NEURAL_py_EEG

    versions = ", ".join(f"{name} {metadata.version(name)}"
                         for name in ("numpy", "scipy", "pandas", "mne", "matplotlib", "pyedflib"))
    return [f"NEURAL_py_EEG used: {Path(NEURAL_py_EEG.__file__).parent}", f"versions: {versions}"]


def pytest_terminal_summary(terminalreporter):
    feature_filter_summary(terminalreporter)
    results = neural_outputs.RESULTS + FROM_WORKERS["results"]
    if not results:
        return
    write = terminalreporter.write_line
    terminalreporter.section("NEURAL regression check: largest differences from the reference")
    write(f"tolerance: |new - reference| <= {neural_outputs.ATOL:g} + {neural_outputs.RTOL:g} * |reference|;"
          " NaN must be NaN in both")
    write(f"{'case':<10} {'what':<22} {'values':>7} {'NaN':>5} {'largest abs diff':>17} "
          f"{'largest rel diff':>17} {'outside tolerance':>18}")

    rows = {}
    for result in results:
        row = rows.setdefault((result["case"], result["group"]), {
            "values": 0, "nan_places": 0, "largest_abs": 0.0, "largest_rel": 0.0, "outside_tolerance": 0})
        for key in ("values", "nan_places", "outside_tolerance"):
            row[key] += result[key]
        for key in ("largest_abs", "largest_rel"):
            row[key] = max(row[key], result[key])

    def number(x):
        return "0" if x == 0 else f"{x:.2e}"

    for (case, group), row in sorted(rows.items()):  # the same order in parallel
        write(f"{case:<10} {group:<22} {row['values']:>7} {row['nan_places']:>5} "
              f"{number(row['largest_abs']):>17} {number(row['largest_rel']):>17} {row['outside_tolerance']:>18}")
