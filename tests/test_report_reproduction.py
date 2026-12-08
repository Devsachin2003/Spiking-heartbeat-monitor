"""Reproduce report statistics using only the submitted numerical evidence."""

from collections import Counter
import csv
import gzip
import json
import math
import os
from pathlib import Path
import subprocess
import sys

import numpy as np
import pytest

from src import statistical_figures as plots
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
    """Rebuild the report tables once in a fresh directory for comparison."""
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


@pytest.fixture(scope="module")
def reserved_abnormal_beats():
    with gzip.open(EVIDENCE / "locked_predictions.csv.gz", "rt", encoding="utf-8", newline="") as handle:
        return [row for row in csv.DictReader(handle) if row["y_true"] == "1"]


def test_beat_type_plot_values(report_tables, reserved_abnormal_beats):
    """Check figure inputs against metrics computed directly from beat-level decisions."""
    named = ("A", "L", "R", "V", "a")
    labels = (*named, "Other")
    assert plots.BEAT_TYPES == labels

    def category(symbol):
        return symbol if symbol in named else "Other"

    development = Counter()
    with (EVIDENCE / "development_patient_subtypes.csv").open(encoding="utf-8", newline="") as handle:
        for row in csv.DictReader(handle):
            if row["symbol"] != "N":
                development[category(row["symbol"])] += int(row["n"])
    reserved = Counter(category(row["symbol"]) for row in reserved_abnormal_beats)
    assert (sum(development.values()), sum(reserved.values())) == (23626, 2537)
    assert (development["A"], development["a"], reserved["A"], reserved["a"]) == (1054, 6, 1492, 144)
    assert (development["Other"], reserved["Other"]) == (1211, 27)

    shares, recall = plots.beat_type_plot_data(report_tables)
    np.testing.assert_allclose(shares.sum(axis=0), [1, 1], rtol=0, atol=1e-15)
    for i, label in enumerate(labels):
        assert shares[i].tolist() == [development[label] / 23626, reserved[label] / 2537]
        for j, model in enumerate(plots.PRINCIPAL):
            hits = sum(int(row[f"{model}_y_pred"]) for row in reserved_abnormal_beats
                       if category(row["symbol"]) == label)
            if reserved[label]:
                assert recall[i, j] == hits / reserved[label]
            else:
                assert np.isnan(recall[i, j])
    assert np.isnan(recall[labels.index("L")]).all()
    assert recall[labels.index("R"), 1:].tolist() == [0, 0]


def test_patient_plot_values(report_tables, reserved_abnormal_beats):
    support, hits = Counter(), Counter()
    for row in reserved_abnormal_beats:
        record = row["record_id"]
        patient = "201+202" if record in {"201", "202"} else record
        assert row["patient_id"] == patient
        support[patient] += 1
        for model in plots.PRINCIPAL:
            hits[patient, model] += int(row[f"{model}_y_pred"])
    patients, displayed_counts, recall = plots.patient_plot_data(report_tables)
    assert patients == ["232", "201+202", "210", "219", "100", "113", "103", "121", "117"]
    assert displayed_counts == [support[patient] for patient in patients]
    assert displayed_counts == sorted(displayed_counts, reverse=True)
    assert sum(displayed_counts) == 2537 and support["201+202"] == 413
    for i, patient in enumerate(patients):
        for j, model in enumerate(plots.PRINCIPAL):
            assert recall[i, j] == hits[patient, model] / support[patient]


def test_compact_figure_exports(report_tables, tmp_path, monkeypatch):
    export = plots.export

    def verify_plot(fig, output, name, svg=False):
        assert fig.get_figwidth() == 6.4
        if len(fig.axes) == 2:
            composition, recall_axis = fig.axes
            shares, recall = plots.beat_type_plot_data(report_tables)
            for bars, values in zip(composition.containers, shares.T):
                np.testing.assert_array_equal([bar.get_width() for bar in bars], values)
            assert [label.get_text() for label in composition.get_yticklabels()] == list(plots.BEAT_TYPES)
            assert [label.get_text() for label in recall_axis.texts] == ["No test beats"]
        else:
            (recall_axis,) = fig.axes
            patients, support, recall = plots.patient_plot_data(report_tables)
            assert [label.get_text() for label in recall_axis.get_yticklabels()] == [
                f"{patient}  (n={count:,})" for patient, count in zip(patients, support)
            ]
        assert len(recall_axis.lines) == len(plots.PRINCIPAL)
        for line, values in zip(recall_axis.lines, recall.T):
            np.testing.assert_array_equal(line.get_xdata(), values)
        assert len({line.get_marker() for line in recall_axis.lines}) == 3
        assert len({tuple(line.get_ydata()) for line in recall_axis.lines}) == 3

        export(fig, output, name, svg)
        for suffix in ("pdf", "png", "svg"):
            assert (output / f"{name}.{suffix}").stat().st_size > 0

    monkeypatch.setattr(plots, "export", verify_plot)
    plots.beat_type_shift_and_recall(report_tables, tmp_path)
    plots.patient_recall_by_support(report_tables, tmp_path)
