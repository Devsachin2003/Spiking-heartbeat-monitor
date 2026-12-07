"""Reproduce report statistics using only the submitted numerical evidence."""

import csv
import json
import math
import os
from pathlib import Path
import subprocess
import sys

import pytest

from src.verification import verify_evidence

ROOT = Path(__file__).resolve().parents[1]
EVIDENCE = ROOT / "results/study/statistics"


def test_reported_development_metrics_and_paired_intervals():
    verified = verify_evidence()
    comparison = json.loads((EVIDENCE.parent / "comparison.json").read_text(encoding="utf-8"))
    report = {
        "original_ann": (78.58, 69.69, 69.53),
        "original_snn": (67.24, 56.88, 52.87),
        "optimized_ann": (79.70, 72.04, 70.91),
        "accuracy_snn": (81.71, 79.00, 73.04),
        "efficiency_snn": (80.49, 79.43, 71.19),
    }
    for name, expected in report.items():
        result = comparison[name]["mean"]
        assert result["balanced_accuracy"] == verified["balanced_accuracy"][name]
        assert tuple(round(100 * result[key], 2) for key in
                     ("balanced_accuracy", "abnormal_recall", "abnormal_f1")) == expected

    intervals = verified["development_efficiency_vs_accuracy_intervals"]
    for seed, expected in (("42", [-3.92, .82]), ("43", [-2.43, .37])):
        bounds = intervals[seed]["balanced_accuracy"]["interval_95"]
        assert [round(100 * bound, 2) for bound in bounds] == expected


@pytest.fixture(scope="module")
def report_tables(tmp_path_factory):
    output = tmp_path_factory.mktemp("report") / "statistics"
    env = {**os.environ, "OPENBLAS_NUM_THREADS": "1", "OMP_NUM_THREADS": "1"}
    subprocess.run(
        [sys.executable, "-B", "-m", "src.statistics", "--output", str(output)],
        cwd=ROOT, env=env, check=True,
    )
    return output


@pytest.mark.parametrize("filename", [
    "locked_metrics.csv",
    "patient_metrics.csv",
    "subtype_metrics.csv",
    "patient_macro_metrics.csv",
    "patient_cluster_intervals.csv",
    "paired_cluster_intervals.csv",
    "subtype_standardization.csv",
    "concentration_summary.csv",
    "distribution_shift.csv",
    "probability_summary.csv",
    "calibration.csv",
])
def test_saved_prediction_report_tables(report_tables, filename):
    with (EVIDENCE / filename).open(encoding="utf-8", newline="") as handle:
        expected = list(csv.DictReader(handle))
    with (report_tables / filename).open(encoding="utf-8", newline="") as handle:
        reproduced = list(csv.DictReader(handle))
    assert len(reproduced) == len(expected)
    for actual, archived in zip(reproduced, expected):
        assert list(actual) == list(archived)
        for field, value in archived.items():
            try:
                numeric = float(value)
            except ValueError:
                assert actual[field] == value
            else:
                assert math.isclose(float(actual[field]), numeric, rel_tol=0, abs_tol=1e-12), field


def test_reserved_cohort_and_bootstrap_parameters(report_tables):
    evidence = json.loads((report_tables / "verification.json").read_text(encoding="utf-8"))
    bootstrap = evidence["patient_bootstrap"]
    assert not evidence["inference_or_training_performed"]
    assert (bootstrap["seed"], bootstrap["replicates"], bootstrap["observed_independent_patients"]) == (
        20261207, 10000, 9,
    )
    checks = evidence["saved_prediction_checks"]
    assert set(checks) == {"original_ann", "original_snn", "optimized_ann", "accuracy_snn", "efficiency_snn"}
    assert all(row["aligned_beats"] == 20224 for row in checks.values())
