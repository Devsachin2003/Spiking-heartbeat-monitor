"""Analyze saved MIT-BIH predictions without loading model checkpoints."""

import argparse
import csv
import gzip
import hashlib
import json
import math
from itertools import combinations
from pathlib import Path
from collections import Counter, defaultdict

import numpy as np

MODELS = ("original_ann", "original_snn", "optimized_ann", "accuracy_snn", "efficiency_snn")
ROOT = Path(__file__).resolve().parents[1]
STUDY = ROOT / "results/study"
EVIDENCE = STUDY / "statistics"
PROTOCOL = ROOT / "configs/experimental_development_v1.json"


def read_csv(path):
    with path.open(newline="", encoding="utf-8-sig") as handle:
        return list(csv.DictReader(handle))


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def write_csv(path, records):
    with path.open("x", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(records[0]))
        writer.writeheader()
        writer.writerows(records)


def rate(numerator, denominator):
    return numerator / denominator if denominator else None


def group(rows, key):
    buckets = defaultdict(list)
    for row in rows:
        buckets[row[key]].append(row)
    return dict(sorted(buckets.items()))


def metrics(rows, model):
    confusion = Counter((int(row["y_true"]), row[model][0]) for row in rows)
    tn, fp, fn, tp = [confusion[pair] for pair in ((0, 0), (0, 1), (1, 0), (1, 1))]
    n0, n1 = tn + fp, fn + tp
    specificity, recall = rate(tn, n0), rate(tp, n1)
    return {
        "n": len(rows), "true_normal": n0, "true_abnormal": n1,
        "predicted_normal": tn + fn, "predicted_abnormal": tp + fp,
        "predicted_abnormal_rate": rate(tp + fp, len(rows)),
        "tn": tn, "fp": fp, "fn": fn, "tp": tp,
        "accuracy": rate(tn + tp, len(rows)), "specificity": specificity,
        "abnormal_recall": recall, "abnormal_precision": rate(tp, tp + fp),
        "abnormal_f1": rate(2 * tp, 2 * tp + fp + fn) if n1 else None,
        "balanced_accuracy": (specificity + recall) / 2 if n0 and n1 else None,
    }


def load_aligned(reference):
    """Check beat identities and recover the saved decisions and scores per model."""
    protocol = read_json(PROTOCOL)
    with gzip.open(EVIDENCE / "locked_predictions.csv.gz", "rt", encoding="utf-8", newline="") as handle:
        cohort = list(csv.DictReader(handle))
    if (len(cohort) != 20224 or len({row["beat_id"] for row in cohort}) != 20224
            or Counter(row["y_true"] for row in cohort) != {"0": 17687, "1": 2537}
            or sorted({int(row["record_id"]) for row in cohort}) != protocol["locked_test_records"]
            or len({row["patient_id"] for row in cohort}) != 9):
        raise ValueError("The cohort census differs from the frozen locked split.")

    for row in cohort:
        record = row["record_id"]
        expected_patient = "201+202" if record in {"201", "202"} else record
        if (row["beat_id"] != f"{record}:{row['sample_index']}"
                or row["symbol"] not in protocol["subtype_order"]
                or row["y_true"] != str(int(row["symbol"] != "N"))
                or row["patient_id"] != expected_patient):
            raise ValueError("A saved beat has inconsistent identity, annotation or patient grouping.")
        for model in MODELS:
            label = int(row.pop(f"{model}_y_pred"))
            probability = float(row.pop(f"{model}_p_abnormal"))
            # A serialized score of 0.5 can conceal the original logit ordering.
            if (label not in (0, 1) or not math.isfinite(probability) or not 0 <= probability <= 1
                    or (probability != .5 and label != int(probability > .5))):
                raise ValueError(f"Invalid saved prediction for {model}/{row['beat_id']}")
            row[model] = label, probability

    checks = {}
    for model in MODELS:
        observed = metrics(cohort, model)
        archived = reference[model]
        confusion_keys = ("tn", "fp", "fn", "tp")
        if any(observed[key] != int(archived[key]) for key in confusion_keys):
            raise ValueError(f"Recomputed confusion differs from the submitted evidence for {model}.")
        fields = ("accuracy", "balanced_accuracy", "abnormal_recall", "specificity",
                  "abnormal_f1", "abnormal_precision")
        for key in fields:
            verify_close(observed[key], float(archived[key]), f"{model}/{key}")
        checks[model] = {
            "aligned_beats": len(cohort), "predictions_valid": True,
            "confusion": [[observed["tn"], observed["fp"]], [observed["fn"], observed["tp"]]],
            "recomputed_fields_checked_against_metrics": list(fields),
        }
    return cohort, protocol["subtype_order"], checks


PRINCIPAL = ("optimized_ann", "accuracy_snn", "efficiency_snn")
REFERENCE = "always_normal"
BOOT_SEED = 20261207
REPLICATES = 10000
POOLED = ("balanced_accuracy", "abnormal_recall", "specificity", "abnormal_f1",
          "abnormal_precision", "accuracy", "brier")
MACRO = ("abnormal_recall", "specificity", "balanced_accuracy")


def checked_inputs():
    fingerprints = read_json(EVIDENCE / "evidence.json")["sha256"]
    for relative, expected in fingerprints.items():
        path = ROOT / relative
        content = path.read_bytes()
        if path.suffix in {".csv", ".json"}:
            content = content.replace(b"\r\n", b"\n")
        if hashlib.sha256(content).hexdigest() != expected:
            raise ValueError(f"Evidence hash mismatch: {relative}")
    return len(fingerprints)


def roc_pr(y, score):
    """Group tied cutoffs and compute trapezoidal ROC-AUC and stepwise AP."""
    order = np.argsort(-score, kind="stable")
    sorted_scores, sorted_y = score[order], y[order]
    ends = np.r_[np.flatnonzero(np.diff(sorted_scores)), len(y) - 1]
    tp = np.r_[0, np.cumsum(sorted_y)[ends]]
    fp = np.r_[0, ends + 1 - tp[1:]]
    tpr, fpr = tp / tp[-1], fp / fp[-1]
    precision = np.r_[1., tp[1:] / (tp + fp)[1:]]
    auc = float((np.diff(fpr) * (tpr[1:] + tpr[:-1]) / 2).sum())
    ap = float((np.diff(tpr) * precision[1:]).sum())
    # Check trapezoidal ROC area using the equivalent tie-aware pair count.
    concordant = np.sum(np.diff(fp) * (tp[:-1] + tp[1:]) / 2)
    verify_close(auc, concordant / (tp[-1] * fp[-1]), "ROC pair count")
    points = [{"point": i, "score_cutoff": None if i == 0 else float(sorted_scores[ends[i-1]]),
               "fpr": float(x), "tpr": float(r), "recall": float(r), "precision": float(p)}
              for i, (x, r, p) in enumerate(zip(fpr, tpr, precision))]
    return auc, ap, points


def verify_close(a, b, label):
    if not math.isclose(a, b, rel_tol=0, abs_tol=1e-12):
        raise ValueError(f"{label}: {a} != {b}")


def evaluate_probabilities(cohort, reference, out):
    y = np.asarray([int(row["y_true"]) for row in cohort])
    prevalence = float(y.mean())
    scores, output, curves, summaries, calibration, histograms = {}, [], [], [], [], []
    for model in (*MODELS, REFERENCE):
        score = (np.asarray([row[model][1] for row in cohort])
                 if model != REFERENCE else np.zeros(len(cohort)))
        scores[model] = score
        stats = (metrics(cohort, model) if model != REFERENCE else {
            "n": len(y), "true_normal": int((y == 0).sum()), "true_abnormal": int(y.sum()),
            "predicted_normal": len(y), "predicted_abnormal": 0, "predicted_abnormal_rate": 0.,
            "tn": int((y == 0).sum()), "fp": 0, "fn": int(y.sum()), "tp": 0,
            "accuracy": 1. - prevalence, "specificity": 1., "abnormal_recall": 0.,
            "abnormal_precision": None, "abnormal_f1": 0., "balanced_accuracy": .5,
        })
        auc, ap, points = roc_pr(y, score)
        for key, value in (("roc_auc", auc), ("average_precision", ap)):
            verify_close(value, float(reference[model][key]), f"{model}/{key}")
        curves.extend({"model": model, **pt} for pt in points)
        # Interior edges belong to the upper bin. The last bin includes 1.0.
        bins = np.minimum(np.searchsorted(np.linspace(0, 1, 11), score, side="right") - 1, 9)
        ece = 0.
        for index in range(10):
            keep = bins == index
            n = int(keep.sum())
            mean, observed = ((float(score[keep].mean()), float(y[keep].mean())) if n else (None, None))
            if n:
                ece += n / len(y) * abs(mean - observed)
            calibration.append({"model": model, "bin": index, "lower": index / 10,
                                "upper": (index + 1) / 10, "n": n, "mean_score": mean,
                                "observed_abnormal_fraction": observed})
        for label, label_name in enumerate(("normal", "abnormal")):
            subset = score[y == label]
            p05, p25, med, p75, p95 = map(float, np.quantile(subset, [.05, .25, .5, .75, .95]))
            summaries.append({"model": model, "true_class": label_name, "n": len(subset),
                              "mean": float(subset.mean()), "std": float(subset.std()),
                              "minimum": float(subset.min()), "p05": p05, "p25": p25, "p50": med,
                              "p75": p75, "p95": p95, "maximum": float(subset.max())})
            edges = np.linspace(0, 1, 26)
            counts, _ = np.histogram(subset, edges)
            for i, n in enumerate(counts):
                histograms.append({"model": model, "true_class": label_name, "bin": i,
                                   "lower": float(edges[i]), "upper": float(edges[i+1]),
                                   "count": int(n), "fraction_of_class": float(n / len(subset))})
        brier = float(np.mean((score - y) ** 2))
        verify_close(brier, float(reference[model]["brier"]), f"{model}/brier")
        verify_close(ece, float(reference[model]["ece_10_equal_width"]), f"{model}/ece")
        output.append({"model": model, **stats, "roc_auc": auc, "average_precision": ap,
                       "brier": brier, "ece_10_equal_width": ece,
                       "operating_fpr": 1 - stats["specificity"], "operating_tpr": stats["abnormal_recall"]})
    write_csv(out / "locked_metrics.csv", output)
    write_csv(out / "roc_pr_curves.csv", curves)
    write_csv(out / "calibration.csv", calibration)
    write_csv(out / "probability_summary.csv", summaries)
    write_csv(out / "probability_histogram.csv", histograms)
    return y, scores, output


def safe_divide(numerator, denominator):
    numerator, denominator = np.broadcast_arrays(numerator, denominator)
    return np.divide(numerator, denominator, out=np.full(numerator.shape, np.nan),
                     where=denominator != 0)


def pooled_stats(sums):
    """Compute beat-pooled metrics from confusion counts and summed squared errors."""
    tn, fp, fn, tp, squared_error = np.moveaxis(np.asarray(sums), -1, 0)
    recall, specificity = safe_divide(tp, fn + tp), safe_divide(tn, tn + fp)
    n = tn + fp + fn + tp
    return {"balanced_accuracy": (recall + specificity) / 2,
            "abnormal_recall": recall, "specificity": specificity,
            "abnormal_f1": safe_divide(2 * tp, 2 * tp + fp + fn),
            "abnormal_precision": safe_divide(tp, tp + fp),
            "accuracy": safe_divide(tp + tn, n), "brier": safe_divide(squared_error, n)}


def named_finite(value):
    return float(value) if np.isfinite(value) else None


def interval(samples):
    """Take the 95% percentile interval over draws with a defined statistic."""
    values = samples[np.isfinite(samples)]
    if not len(values):
        return {"lower_95": None, "upper_95": None, "valid_replicates": 0, "undefined_replicates": len(samples)}
    lower, upper = map(float, np.quantile(values, [.025, .975], method="linear"))
    return {"lower_95": lower, "upper_95": upper, "valid_replicates": len(values),
            "undefined_replicates": len(samples) - len(values)}



def cluster_rank_metrics(y, score, patients, weights):
    """Recompute pooled ranking metrics for each set of patient multiplicities.

    Patient and tied-score counts let each draw reuse a single score ordering.
    Only groups with positives contribute AP increments or ROC pair credit.
    """
    order = np.argsort(-score, kind="stable")
    sorted_y, sorted_p = y[order], patients[order]
    groups = np.cumsum(np.r_[0, np.diff(score[order]) != 0])
    n_groups, n_patients = int(groups[-1])+1, weights.shape[1]
    counts = np.zeros((2, n_groups, n_patients))
    np.add.at(counts, (sorted_y, groups, sorted_p), 1)
    negatives, positives = counts
    keep = positives.sum(axis=1) > 0
    cumulative_positive = positives.cumsum(axis=0)[keep]
    cumulative_negative = negatives.cumsum(axis=0)[keep]
    positive_group, negative_ties = positives[keep], negatives[keep]
    result = {metric: [] for metric in ("roc_auc", "average_precision")}
    for start in range(0, len(weights), 256):
        block = weights[start:start+256].astype(float, copy=False)
        n_positive = block @ positives.sum(0)
        n_negative = block @ negatives.sum(0)
        tp, fp = block @ cumulative_positive.T, block @ cumulative_negative.T
        group_positive = block @ positive_group.T
        ties = block @ negative_ties.T
        # Each positive beats lower-scoring negatives and receives half credit for ties.
        pair_credit = n_negative[:,None] - fp + .5 * ties
        auc = safe_divide(np.sum(group_positive*pair_credit,axis=1),n_positive*n_negative)
        precision = np.divide(tp, tp+fp, out=np.zeros_like(tp), where=tp+fp!=0)
        ap = safe_divide(np.sum(group_positive*precision,axis=1),n_positive)
        result["roc_auc"].append(auc)
        result["average_precision"].append(ap)
    return {metric:np.concatenate(values) for metric,values in result.items()}


def patient_statistics(cohort, scores, y, locked, symbols, out):
    """Report patient and beat-pooled metrics conditional on the saved fits."""
    by_patient = group(cohort, "patient_id")
    patients = list(by_patient)
    indices = {p: np.flatnonzero([r["patient_id"] == p for r in cohort]) for p in patients}
    n = len(patients)
    rng = np.random.default_rng(BOOT_SEED)
    # Reuse each whole-patient draw for every model to preserve pairing.
    draws = rng.multinomial(n, np.full(n, 1 / n), size=REPLICATES)
    full = np.ones((1, n))
    omit = np.ones((n, n)) - np.eye(n)
    rank_weights = np.vstack((full, omit, draws))
    patient_codes = np.empty(len(cohort), dtype=int)
    for index, patient in enumerate(patients):
        patient_codes[indices[patient]] = index
    patient_rows, subtype_rows, macro_rows, loo, intervals, paired = [], [], [], [], [], []
    point, bootstrap, effective = {}, {}, {}
    by_subtype = group(cohort, "symbol")
    total_by_class = np.asarray([[sum(r["y_true"] == "0" for r in by_patient[p]),
                                  sum(r["y_true"] == "1" for r in by_patient[p])] for p in patients])
    for name, weights in (("all_beats", total_by_class.sum(1)), ("normal_beats", total_by_class[:, 0]),
                          ("abnormal_beats", total_by_class[:, 1])):
        effective[name] = {"patients_with_support":int(np.count_nonzero(weights)),
                           "kish_effective_patients": float(weights.sum()**2 / (weights**2).sum())}
    for model in MODELS:
        sufficient = []
        for p in patients:
            row = metrics(by_patient[p], model)
            patient_rows.append({"model":model,"patient_id":p,**row})
            idx = indices[p]
            sufficient.append([row[k] for k in ("tn","fp","fn","tp")] + [np.square(scores[model][idx]-y[idx]).sum()])
        for symbol in symbols:
            subtype_rows.append({"model":model,"symbol":symbol,**metrics(by_subtype.get(symbol, []), model)})
        sufficient = np.asarray(sufficient)
        individual = pooled_stats(sufficient)
        point[model], bootstrap[model] = {}, {}
        # Apply patient multiplicities to counts before forming beat-pooled rates.
        pooled_full = pooled_stats(full @ sufficient)
        pooled_drawn = pooled_stats(draws @ sufficient)
        pooled_loo = pooled_stats(omit @ sufficient)
        archived = next(r for r in locked if r["model"] == model)
        for key in POOLED:
            verify_close(float(pooled_full[key][0]), archived[key], f"pooled aggregation/{model}/{key}")
            point[model]["pooled",key] = float(pooled_full[key][0])
            bootstrap[model]["pooled",key] = pooled_drawn[key]
        loo_by_metric = {("pooled",k):v for k,v in pooled_loo.items()}
        rank = cluster_rank_metrics(y, scores[model], patient_codes, rank_weights)
        for key, values in rank.items():
            verify_close(float(values[0]), archived[key], f"cluster score aggregation/{model}/{key}")
            point[model]["pooled",key] = float(values[0])
            bootstrap[model]["pooled",key] = values[n+1:]
            loo_by_metric["pooled",key] = values[1:n+1]
        for key in MACRO:
            values = individual[key]
            valid = np.isfinite(values)
            # A macro mean gives equal weight to supported patients before resampling.
            contributions = [p for p, valid_p in zip(patients,valid) if valid_p]
            macro_point = safe_divide(full @ np.nan_to_num(values), full @ valid)[0]
            point[model]["patient_macro",key] = named_finite(macro_point)
            bootstrap[model]["patient_macro",key] = safe_divide(draws @ np.nan_to_num(values),draws @ valid)
            loo_by_metric["patient_macro",key] = safe_divide(omit @ np.nan_to_num(values),omit @ valid)
            macro_rows.append({"model":model,"metric":key,"estimate":named_finite(macro_point),
                               "patients_contributing":len(contributions),"patient_ids":";".join(contributions)})
        for (scope, metric), values in loo_by_metric.items():
            reference = point[model][scope, metric]
            for i,p in enumerate(patients):
                value = named_finite(values[i])
                loo.append({"model":model,"omitted_patient":p,"scope":scope,"metric":metric,
                            "estimate":value,"full_cohort_estimate":reference,
                            "change":value-reference if value is not None and reference is not None else None,
                            "retained_beats":len(cohort)-len(by_patient[p]),
                            "retained_abnormal":int(y.sum()-y[indices[p]].sum())})
        for (scope,metric), values in bootstrap[model].items():
            intervals.append({"model":model,"scope":scope,"metric":metric,"estimate":point[model][scope,metric],
                              **interval(values)})

    for baseline,candidate in combinations(MODELS,2):
        for (scope,metric), values in bootstrap[candidate].items():
            a,b = point[candidate][scope,metric], point[baseline][scope,metric]
            paired.append({"reference_model":baseline,"candidate_model":candidate,
                           "scope":scope,"metric":metric,"difference":None if a is None or b is None else a-b,
                           **interval(values-bootstrap[baseline][scope,metric])})
    for filename, rows in (
        ("patient_metrics.csv",patient_rows),("subtype_metrics.csv",subtype_rows),
        ("patient_macro_metrics.csv",macro_rows),("leave_one_patient_out.csv",loo),
        ("patient_cluster_intervals.csv",intervals),("paired_cluster_intervals.csv",paired),
    ):
        write_csv(out/filename, rows)
    return effective, float(np.count_nonzero(draws, axis=1).mean())


def tv_jsd(count_a, count_b):
    p, q = np.asarray(count_a, dtype=float), np.asarray(count_b, dtype=float)
    p, q = p/p.sum(), q/q.sum()
    mid = (p+q)/2
    def kl_first(x):
        active = x>0
        return float(np.sum(x[active]*np.log2(x[active]/mid[active])))
    return float(np.abs(p-q).sum()/2), (kl_first(p)+kl_first(q))/2


def distribution_statistics(cohort, symbols, out):
    locked_counts = Counter(row["symbol"] for row in cohort)
    dev_rows = read_csv(EVIDENCE / "development_patient_subtypes.csv")
    dev_counts = Counter()
    dev_patients = defaultdict(Counter)
    for row in dev_rows:
        dev_patients[row["patient_id"]][row["symbol"]] += int(row["n"])
        dev_counts[row["symbol"]] += int(row["n"])
    protocol = read_json(PROTOCOL)
    expected = Counter()
    for fold in protocol["folds"]:
        expected.update(fold["val"]["subtypes"])
    if dev_counts != expected:
        raise ValueError("Development counts disagree with the frozen validation partition.")
    locked_patients = {p: Counter(r["symbol"] for r in rows) for p,rows in group(cohort,"patient_id").items()}
    abnormal = [s for s in symbols if s!="N"]
    rank_counts, concentration, patient_counts = {}, [], []
    for partition, groups in (("development", dev_patients),("locked", locked_patients)):
        totals = {p:sum(counts.values()) for p,counts in groups.items()}
        abns = {p:totals[p]-counts["N"] for p,counts in groups.items()}
        abn_total = sum(abns.values())
        ordered = sorted(abns.items(), key=lambda x: (-x[1],x[0]))
        rank_counts[partition] = [n for _,n in ordered]
        hhi = sum((n/abn_total)**2 for n in abns.values())
        concentration.append({"partition":partition,"patients":len(groups),"abnormal_beats":abn_total,
                              "top_patient":ordered[0][0],"top_patient_abnormal":ordered[0][1],
                              "top_patient_share":ordered[0][1]/abn_total,
                              "top_three_share":sum(n for _,n in ordered[:3])/abn_total,
                              "hhi":hhi,"kish_effective_patients":1/hhi})
        for rank,(p,n) in enumerate(ordered, start=1):
            patient_counts.append({"partition":partition,"rank":rank,"patient_id":p,"n":totals[p],
                                   "n_abnormal":n,"abnormal_share_of_patient":n/totals[p],
                                   "share_of_cohort_abnormal":n/abn_total})
    # Compare patient concentration by rank because the cohorts use different patients.
    k = max(map(len,rank_counts.values()))
    layouts = (
        ("binary_class",["normal","abnormal"],[dev_counts["N"],sum(dev_counts[s] for s in abnormal)],
         [locked_counts["N"],sum(locked_counts[s] for s in abnormal)]),
        ("all_subtypes",symbols,[dev_counts[s] for s in symbols],[locked_counts[s] for s in symbols]),
        ("abnormal_subtypes",abnormal,[dev_counts[s] for s in abnormal],[locked_counts[s] for s in abnormal]),
        ("abnormal_patient_rank_shape",list(range(1,k+1)),
         rank_counts["development"]+[0]*(k-len(rank_counts["development"])),
         rank_counts["locked"]+[0]*(k-len(rank_counts["locked"]))),
    )
    categories, distances = [], []
    for kind, labels, a, b in layouts:
        tv,js = tv_jsd(a,b)
        distances.append({"distribution":kind,"n_categories":len(labels),"development_n":sum(a),"locked_n":sum(b),
                          "total_variation":tv,"jensen_shannon_bits":js})
        categories.extend({"distribution":kind,"category":key,"development_n":na,"locked_n":nb,
                           "development_share":na/sum(a),"locked_share":nb/sum(b)}
                          for key,na,nb in zip(labels,a,b))
    write_csv(out/"distribution_categories.csv",categories)
    write_csv(out/"distribution_shift.csv",distances)
    write_csv(out/"abnormal_patient_concentration.csv",patient_counts)
    write_csv(out/"concentration_summary.csv",concentration)
    return dev_counts,locked_counts,abnormal


def standardized(cohort, dev, dc, tc, abnormal, out):
    """Reweight subtype recall on the shared abnormal support of both cohorts."""
    support = [s for s in abnormal if dc[s] and tc[s]]
    dev_support, test_support = sum(dc[s] for s in support),sum(tc[s] for s in support)
    groups = group(cohort,"symbol")
    results, details = [], []
    for model in MODELS:
        published = dev[model]["per_seed"]
        per_symbol = []
        for symbol in support:
            pooled = [seed["subtypes"][symbol] for seed in published.values()]
            nd = sum(v["n"] for v in pooled)
            if nd != dc[symbol]*len(published):
                raise ValueError(f"Unsupported development subtype substitution: {model}/{symbol}")
            rd = sum(v["correct"] for v in pooled)/nd
            rt = sum(r[model][0] == 1 for r in groups[symbol])/tc[symbol]
            wd,wt=dc[symbol]/dev_support,tc[symbol]/test_support
            # Average the two orders of changing subtype weights and recalls.
            row={"model":model,"symbol":symbol,"development_n":dc[symbol],"locked_n":tc[symbol],
                 "development_weight_common_support":wd,"locked_weight_common_support":wt,
                 "development_recall":rd,"locked_recall":rt,
                 "composition_component":(wt-wd)*(rd+rt)/2,
                 "within_subtype_component":(wt+wd)*(rt-rd)/2}
            per_symbol.append(row)
            details.append(row)
        def weighted(w,r):
            return sum(row[w+"_weight_common_support"]*row[r+"_recall"] for row in per_symbol)
        a,b=weighted("development","development"),weighted("locked","locked")
        composition=sum(r["composition_component"] for r in per_symbol)
        within=sum(r["within_subtype_component"] for r in per_symbol)
        verify_close(b-a,composition+within,"standardization decomposition")
        results.append({"model":model,"development_abnormal_n":sum(dc[s] for s in abnormal),
                        "locked_abnormal_n":sum(tc[s] for s in abnormal),"development_common_support":dev_support,
                        "locked_common_support":test_support,"excluded_subtypes":";".join(s for s in abnormal if s not in support),
                        "development_recall_common":a,"locked_recall_common":b,
                        "development_recall_weighted_to_locked":weighted("locked","development"),
                        "locked_recall_weighted_to_development":weighted("development","locked"),
                        "locked_minus_development":b-a,"composition_component":composition,
                        "within_subtype_component":within})
    write_csv(out/"subtype_standardization.csv",results)
    write_csv(out/"subtype_standardization_detail.csv",details)


def comparisons(locked, out):
    """Summarize cohort gaps and differences between fitted pipelines."""
    test = {row["model"]:row for row in locked}
    dev = read_json(STUDY / "comparison.json")
    profiles = read_json(STUDY / "efficiency.json")
    names = ("Optimized ANN","Accuracy-focused SNN","intermediate")
    matched = []
    for model in PRINCIPAL:
        for key in ("balanced_accuracy","abnormal_recall","abnormal_f1"):
            a,b = dev[model]["mean"][key],test[model][key]
            matched.append({"model":model,"metric":key,"development":a,"locked":b,"development_minus_locked":a-b})
    gains = []
    for original,current in (("original_ann","optimized_ann"),("original_snn","accuracy_snn"),
                             ("original_snn","efficiency_snn")):
        for key in ("balanced_accuracy","abnormal_recall","specificity","abnormal_f1","accuracy",
                    "abnormal_precision","predicted_abnormal_rate","roc_auc","average_precision","brier"):
            a,b=test[original][key],test[current][key]
            gains.append({"reference_model":original,"candidate_model":current,"metric":key,
                          "reference":a,"candidate":b,"change":b-a})
    cost_rows = []
    for model, profile_name in zip(PRINCIPAL,names):
        row=profiles["profiles"][profile_name]
        a=row["activity"]["analytical_cost"]
        b1=row["timings"]["1"]["end_to_end"]
        b128=row["timings"]["128"]["end_to_end"]
        active=row["activity"].get("class_activity",{}).get("all")
        zero=row["activity"].get("zero")
        cost_rows.append({"model":model,"parameters":row["parameter_count"],"dense_macs_per_beat":a["dense_macs"],
                          "lif_updates_per_beat":a["neuron_updates"],
                          "e2e_batch1_median_ms":b1["median_ms"],"e2e_batch128_median_ms":b128["median_ms"],
                          "e2e_batch128_beats_per_second":b128["beats_per_second"],
                          "e2e_batch128_peak_incremental_bytes":b128["peak_incremental_bytes"],
                          "analytical_binary_event_synaptic_acs_per_beat":
                              a.get("binary_input_synaptic_acs",0)+a.get("binary_hidden1_synaptic_acs",0) if active else None,
                          "hidden_spikes_per_beat":active["hidden1"]["mean_spikes_per_beat"]+
                              active["hidden2"]["mean_spikes_per_beat"] if active else None,
                          "hidden_spikes_on_zero_input":zero["hidden1_spikes"]+zero["hidden2_spikes"] if zero else None})
    write_csv(out/"development_vs_locked.csv",matched)
    write_csv(out/"historical_optimization_gains.csv",gains)
    write_csv(out/"computational_efficiency.csv",cost_rows)



def write_tables(out):
    labels = dict(zip((*MODELS, REFERENCE), ("Original ANN", "Original SNN", "Optimized ANN",
                     "Accuracy SNN", "Efficiency SNN", "Always normal")))
    metric_names = {"balanced_accuracy":"Balanced accuracy", "abnormal_recall":"Abnormal recall",
                    "specificity":"Specificity", "abnormal_f1":"Abnormal F1"}
    number = lambda value: f"{float(value):,.0f}" if value else "NA"
    ratio = lambda value: f"{float(value):.2%}" if value != "" else "NA"
    dec = lambda value: f"{float(value):.4f}" if value != "" else "NA"
    pp = lambda value: f"{100 * float(value):+.2f}" if value != "" else "NA"
    def data(name):
        return read_csv(out/name)
    def table(header,rows):
        return ["| "+" | ".join(header)+" |","| "+" | ".join("---" for _ in header)+" |",
                *["| "+" | ".join(map(str,row))+" |" for row in rows],""]
    locked=data("locked_metrics.csv")
    lines=["# Phase 10.5 statistical tables","",
           "Percentages and intervals are rounded for display. Companion CSV files preserve full numeric precision.","",
           "## Locked fit performance at the saved operating point",""]
    lines+=table(["Model","Balanced accuracy","Abnormal recall","Specificity","Abnormal precision",
                  "Abnormal F1","Accuracy","TN / FP / FN / TP"],
                 [[labels[r["model"]],*[ratio(r[k]) for k in (
                     "balanced_accuracy","abnormal_recall","specificity","abnormal_precision","abnormal_f1","accuracy")],
                   " / ".join(number(r[k]) for k in ("tn","fp","fn","tp"))] for r in locked])
    lines+=["## Development versus locked test","",
            "Development scores are six fold-seed averages. Locked scores are from full-development fits on the reserved cohort.",""]
    lines+=table(["Model","Metric","Development","Locked","Gap (dev minus test, pp)"],
                 [[labels[r["model"]],metric_names[r["metric"]],ratio(r["development"]),ratio(r["locked"]),
                   pp(r["development_minus_locked"])] for r in data("development_vs_locked.csv")])
    lines+=["## Matched historical optimization gains and losses","",
            "All deltas use the same locked cohort. These are differences in fitted pipelines.",""]
    gains={(r["candidate_model"],r["metric"]):r for r in data("historical_optimization_gains.csv")}
    comparisons=(("original_ann","optimized_ann"),("original_snn","accuracy_snn"),("original_snn","efficiency_snn"))
    lines+=table(["Reference","Candidate","Balanced accuracy (pp)","Abnormal recall (pp)",
                  "Specificity (pp)","Abnormal F1 (pp)"],
                 [[labels[a],labels[b],*[pp(gains[b,key]["change"]) for key in
                     ("balanced_accuracy","abnormal_recall","specificity","abnormal_f1")]] for a,b in comparisons])
    lines+=["## Discrimination and calibration","",
            "ECE uses ten equal-width bins. The always-normal reference assigns an abnormal score of zero to every beat.",""]
    probabilities={(r["model"],r["true_class"]):r for r in data("probability_summary.csv")}
    lines+=table(["Model","ROC-AUC","AP","Brier","ECE","Mean score on normal","Mean score on abnormal"],
                 [[labels[r["model"]],*[dec(r[key]) for key in ("roc_auc","average_precision","brier","ece_10_equal_width")],
                   dec(probabilities[r["model"],"normal"]["mean"]),dec(probabilities[r["model"],"abnormal"]["mean"])]
                  for r in locked])
    lines+=["## Patient-macro performance and uncertainty","",
            "Cells are point estimate [95% patient-cluster percentile interval]. Abnormal recall uses all nine patients. Specificity and per-patient balanced accuracy each use eight because patient 232 has zero normal beats. Records 201 and 202 form one cluster.",""]
    ci={(r["model"],r["scope"],r["metric"]):r for r in data("patient_cluster_intervals.csv")}
    def ci_cell(r):
        return f"{ratio(r['estimate'])} [{ratio(r['lower_95'])}, {ratio(r['upper_95'])}]"
    lines+=table(["Model","Macro recall","Macro specificity","Macro balanced accuracy"],
                 [[labels[m],*[ci_cell(ci[m,"patient_macro",metric]) for metric in MACRO]] for m in MODELS])
    lines+=table(["Model","Pooled balanced accuracy","Pooled abnormal recall","Pooled specificity"],
                 [[labels[m],*[ci_cell(ci[m,"pooled",k]) for k in ("balanced_accuracy","abnormal_recall","specificity")]] for m in MODELS])
    lines+=table(["Model","ROC-AUC [95% interval]","AP [95% interval]"],
                 [[labels[m],*[f"{dec(ci[m,'pooled',k]['estimate'])} "
                                f"[{dec(ci[m,'pooled',k]['lower_95'])}, {dec(ci[m,'pooled',k]['upper_95'])}]"
                               for k in ("roc_auc","average_precision")]] for m in MODELS])
    lines+=["Selected paired pooled intervals below. The paired CSV contains all ten model pairs and all bootstrapped metrics.",""]
    paired={(r["reference_model"],r["candidate_model"],r["metric"]):r
            for r in data("paired_cluster_intervals.csv") if r["scope"]=="pooled"}
    lines+=table(["Reference","Candidate","Balanced accuracy delta (pp), 95% interval",
                 "Abnormal recall delta (pp), 95% interval"],
                 [[labels[a],labels[b],*[
                       f"{pp(row['difference'])} [{pp(row['lower_95'])}, {pp(row['upper_95'])}]"
                       for row in (paired[a,b,k] for k in ("balanced_accuracy","abnormal_recall"))]]
                  for a,b in (*comparisons,("accuracy_snn","efficiency_snn"))])
    lines+=["## Distribution shift and standardization",""]
    lines+=table(["Distribution","Development beats","Locked beats","Total variation","JSD (bits)"],
                 [[r["distribution"].replace("_"," "),number(r["development_n"]),number(r["locked_n"]),
                   dec(r["total_variation"]),dec(r["jensen_shannon_bits"])] for r in data("distribution_shift.csv")])
    lines+=table(["Partition","Patients","Top patient","Top share of abnormalities","Top three share","HHI","Kish count"],
                 [[r["partition"],r["patients"],r["top_patient"],ratio(r["top_patient_share"]),ratio(r["top_three_share"]),
                   dec(r["hhi"]),f"{float(r['kish_effective_patients']):.2f}"] for r in data("concentration_summary.csv")])
    lines+=["Subtype standardization uses 15,536 of 23,626 development abnormalities and all 2,537 locked abnormalities. The shared support excludes L, S and e. The effects are descriptive and apply to common support.",""]
    lines+=table(["Model","Dev recall, shared support","Locked recall weighted to dev","Locked recall",
                  "Composition (pp)","Within subtype (pp)"],
                 [[labels[r["model"]],ratio(r["development_recall_common"]),ratio(r["locked_recall_weighted_to_development"]),
                   ratio(r["locked_recall_common"]),pp(r["composition_component"]),pp(r["within_subtype_component"])]
                  for r in data("subtype_standardization.csv")])
    for filename,key,target,support,heading in (
        ("patient_metrics.csv","patient_id","abnormal_recall","true_abnormal","Patient abnormal recall"),
        ("subtype_metrics.csv","symbol","accuracy","n","Subtype conditional correct-class rate"),
    ):
        measures=data(filename)
        order=list(dict.fromkeys(r[key] for r in measures))
        by_key={(r[key],r["model"]):r for r in measures}
        lines+=["## "+heading,""]
        lines+=table(["Patient" if key=="patient_id" else "Subtype","Support",*[labels[m] for m in MODELS]],
                     [[token,number(by_key[token,MODELS[0]][support]),*[ratio(by_key[token,m][target]) for m in MODELS]]
                      for token in order])
    lines+=["## Analytical costs and measured GPU latency","",
            "End-to-end timings are published development reference measurements. Event work is estimated for the binary-input SNN layers. NA applies to ANN spike measures.",""]
    lines+=table(["Model","Parameters","Dense MACs per beat","LIF updates per beat","Analytical event additions per beat",
                  "Hidden spikes per beat","Median batch-1 latency (ms)","Median batch-128 latency (ms)"],
                 [[labels[r["model"]],*[number(r[k]) for k in ("parameters","dense_macs_per_beat","lif_updates_per_beat",
                        "analytical_binary_event_synaptic_acs_per_beat","hidden_spikes_per_beat")],
                   f"{float(r['e2e_batch1_median_ms']):.2f}",f"{float(r['e2e_batch128_median_ms']):.2f}"]
                  for r in data("computational_efficiency.csv")])
    with (out/"TABLES.md").open("x", encoding="utf-8") as handle:
        handle.write("\n".join(lines))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=ROOT / "runs/statistics")
    out = parser.parse_args().output
    checks = checked_inputs()
    reference = {row["model"]: row for row in read_csv(EVIDENCE / "locked_metrics.csv")}
    cohort, symbols, audit = load_aligned(reference)
    out.mkdir(parents=True)
    y, scores, locked = evaluate_probabilities(cohort, reference, out)
    effective, unique = patient_statistics(cohort, scores, y, locked, symbols, out)
    dc, tc, abnormal = distribution_statistics(cohort, symbols, out)
    standardized(cohort, read_json(STUDY / "comparison.json"), dc, tc, abnormal, out)
    comparisons(locked, out)
    report={"input_files_hash_verified":checks,"saved_prediction_checks":audit,
            "threshold_rule":"Saved argmax predictions. Probability cutoffs appear only in curves.",
            "reference":{"always_normal_probability":0.0,"precision_recall_no_skill":float(y.mean())},
            "patient_bootstrap":{"seed":BOOT_SEED,"replicates":REPLICATES,"sampling":"Nine patient clusters with replacement, common draws for all models, every selected patient's beats retained with multiplicity.",
                        "interval":"2.5th and 97.5th percentiles, linear interpolation, finite replicates only.",
                        "observed_independent_patients":len(group(cohort,"patient_id")),
                        "mean_distinct_patients_per_replicate":unique,"support_and_kish":effective},
            "distribution_method":{"probability_normalization":"Count divided by total within partition and distribution",
                                   "total_variation":"Half L1 distance", "jsd":"Base-2 Jensen?Shannon divergence, in bits",
                                   "zeros":"Zeros retained where either partition lacks support. Zero-mass KL terms contribute zero."},
            "calibration":{"bins":10,"edges":"Equal-width bins over [0,1], left-closed, right-open except final bin",
                           "ece":"Mean absolute bin gap weighted by count; empty bins excluded"},
            "inference_or_training_performed":False}
    with (out/"verification.json").open("x",encoding="utf-8") as handle:
        json.dump(report,handle,indent=2,allow_nan=False)
        handle.write("\n")
    write_tables(out)
    print(f"Verified and analyzed {len(cohort)} beats for {len(MODELS)} saved classifiers.")


if __name__ == "__main__":
    main()
