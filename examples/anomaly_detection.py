"""Example: 12-hop anomaly detection pipeline."""

import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from cjson_context import CJSONPipeline, PipelineContract, PipelineHop


def build_contract():
    c = PipelineContract(name="anomaly_12hop")
    hops = [
        (
            1,
            "DataIngestion",
            {"raw_count": (950, 1050), "null_rate": (0.0, 0.05), "schema_version": "str"},
            ["load raw data", "validate schema", "compute null rate"],
            ["s3_bucket", "schema_registry"],
        ),
        (
            2,
            "DataCleaning",
            {"clean_count": (900, 1000), "outliers_removed": (0, 100)},
            ["remove outliers", "impute nulls"],
            ["clean_dataset"],
        ),
        (3, "TrainSplit", {"train_size": (700, 800), "val_size": (100, 200)}, ["stratified split"], ["train_set"]),
        (
            4,
            "ModelTrain",
            {"model_type": "str", "training_loss": (0.1, 0.5)},
            ["initialize model", "train on train set"],
            ["model_config"],
        ),
        (5, "ModelEval", {"val_accuracy": (0.85, 0.99), "overfit_flag": "bool"}, ["evaluate on val set"], ["val_set"]),
        (
            6,
            "FeatureAnalysis",
            {"feature_importance": "dict", "drift_detected": "bool"},
            ["compute SHAP values", "rank features"],
            ["shap_values", "macro_signals"],
        ),
        (
            7,
            "ThresholdOpt",
            {"threshold": (0.3, 0.7), "f1_score": (0.75, 0.95)},
            ["optimize threshold"],
            ["threshold_grid"],
        ),
        (
            8,
            "AnomalyDetect",
            {"anomaly_count": (5, 50), "anomaly_rate": (0.01, 0.1)},
            ["apply model to test set"],
            ["test_set"],
        ),
        (
            9,
            "RootCauseAnalysis",
            {"explained_anomalies": (3, 45), "root_causes": "list"},
            ["correlate anomalies with features"],
            ["anomaly_features"],
        ),
        (
            10,
            "ReportGen",
            {"report_generated": "bool", "confidence_score": (0.7, 0.99)},
            ["compile results"],
            ["pipeline_results"],
        ),
        (11, "QualityReview", {"validated": "bool", "issues_found": (0, 5)}, ["review report"], ["full_report"]),
        (
            12,
            "FinalDelivery",
            {"final_status": "str", "action_items": "list"},
            ["finalize report"],
            ["approved_report"],
        ),
    ]
    for hop, name, fields, steps, sources in hops:
        c.add_hop(hop, name)
        dc, rc = c.get_hop(hop)
        for fn, spec in fields.items():
            if isinstance(spec, tuple):
                dc.add_field(fn, expected_range=spec)
            else:
                dc.add_field(fn, expected_type=spec)
        for s in steps:
            rc.add_step(s)
        for src in sources:
            rc.add_source(src)
    return c


def build_hops():
    data = [
        (
            1,
            "DataIngestion",
            {"raw_count": 1000, "null_rate": 0.03, "schema_version": "v2.1"},
            ["loaded raw data from S3 bucket", "validated schema against v2.1 spec", "null rate computed"],
            0.95,
            ["s3_bucket", "schema_registry"],
        ),
        (
            2,
            "DataCleaning",
            {"clean_count": 960, "outliers_removed": 40, "null_rate": 0.0},
            ["detected 40 outliers via IQR", "imputed remaining nulls with median"],
            0.88,
            ["clean_dataset", "iqr_stats"],
        ),
        (
            3,
            "TrainSplit",
            {"train_size": 672, "val_size": 144, "test_size": 144, "split_ratio": 0.7},
            ["stratified split on target label", "verified distribution balance"],
            0.92,
            ["train_set", "val_set", "test_set"],
        ),
        (
            4,
            "ModelTrain",
            {"model_type": "IsolationForest", "params": {"n_estimators": 100}, "training_loss": 0.32},
            ["initialized IsolationForest with 100 trees", "trained on train set", "loss converged at 0.32"],
            0.85,
            ["model_config", "train_data"],
        ),
        (
            5,
            "ModelEval",
            {"val_loss": 0.28, "val_accuracy": 0.92, "overfit_flag": False},
            ["evaluated on validation set", "accuracy 92 percent", "no overfitting detected"],
            0.91,
            ["val_set", "train_metrics"],
        ),
        (
            6,
            "FeatureAnalysis",
            {"feature_importance": {"f1": 0.35}, "top_features": ["f1"], "drift_detected": False},
            ["computed SHAP values for all features", "ranked features by importance"],
            0.79,
            ["shap_values", "feature_stats"],
        ),
        (
            7,
            "ThresholdOpt",
            {"threshold": 0.45, "precision": 0.91, "recall": 0.84, "f1_score": 0.87},
            ["optimized threshold to 0.45", "precision 91 percent"],
            0.83,
            ["val_predictions", "threshold_grid"],
        ),
        (
            8,
            "AnomalyDetect",
            {"anomaly_count": 23, "anomaly_rate": 0.023, "severity_scores": {"high": 5}},
            ["applied model to test set", "found 23 anomalies"],
            0.87,
            ["test_set", "model_predictions"],
        ),
        (
            9,
            "RootCauseAnalysis",
            {"explained_anomalies": 19, "unexplained": 4, "root_causes": ["sensor_drift"]},
            ["correlated anomalies with features", "identified 3 root causes"],
            0.72,
            ["anomaly_features", "root_cause_db"],
        ),
        (
            10,
            "ReportGen",
            {"report_generated": True, "sections": 5, "confidence_score": 0.88},
            ["compiled all results", "generated executive summary"],
            0.84,
            ["pipeline_results", "anomaly_report"],
        ),
        (
            11,
            "QualityReview",
            {"validated": True, "issues_found": 1, "approval": "conditional"},
            ["reviewed report sections", "found 1 issue"],
            0.76,
            ["full_report", "quality_checklist"],
        ),
        (
            12,
            "FinalDelivery",
            {"final_status": "approved", "action_items": ["retrain_weekly"], "stakeholders": ["ml_team"]},
            ["finalized report for delivery", "assigned action items"],
            0.90,
            ["approved_report", "team_contacts"],
        ),
    ]
    return [PipelineHop(h, n, d, s, c, src) for h, n, d, s, c, src in data]


def main():
    p = CJSONPipeline("demo-001", build_contract(), measure_baseline=True)
    print("=" * 120)
    print(
        f"{'Hop':<5} {'Agent':<22} {'JSON B':<9} {'CJSON B':<9} {'Byte save':<10} {'D-Eval':<8} {'R-Eval':<12} {'Self':<6} {'XChk':<8} {'Adapt'}"
    )
    print("=" * 120)
    for hi in build_hops():
        r = p.process_hop(hi)
        e = r.eval_result
        rc = e.reasoning_eval_gt.get("coverage", 0)
        rp = "PASS" if e.reasoning_eval_gt.get("pass") else "FAIL"
        print(
            f"{r.hop:<5} {r.agent_name:<22} {r.json_baseline_bytes:<9} {r.cjson_bytes:<9} "
            f"{r.total_savings_pct:>5.1f}%  {'PASS' if e.data_eval_gt.get('pass') else 'FAIL':<8} "
            f"{rp}({rc:.0%}){'':<4} {e.eval_self.get('status', ''):<6} "
            f"{'PASS' if e.cross_check.get('passed') else 'FAIL':<8} {', '.join(e.co_adapt_signals)}"
        )
    print("=" * 120)
    s = p.summary()
    print(
        f"\nHops: {s['hops']} | JSON: {s['total_json_bytes']} B | CJSON frames: {s['frame_cjson_bytes']} B + handshake: {s['handshake_bytes']} B = {s['total_cjson_bytes']} B | Byte savings: {s['byte_savings_pct']}%"
    )


if __name__ == "__main__":
    main()
