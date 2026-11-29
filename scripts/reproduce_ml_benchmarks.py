import os
import sys
import json

# Thread limiting for reproducibility
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from backend.data_engineering.real_world_ml import RealWorldMLEvaluator

stations = ["Clark/Lake", "Lake/State", "Chicago/State", "Fullerton"]
results = {}

print("=" * 80)
print("TransitPulse AI — Real-World Machine Learning Benchmark Reproduction Audit")
print("=" * 80)

for stn in stations:
    evaluator = RealWorldMLEvaluator(station_name=stn)
    res = evaluator.run_evaluation_experiment()
    results[stn] = res
    print(f"\nStation: {stn}")
    print(f"Data Splits: Train={res['train_observations']} | Val={res['val_observations']} | Test={res['test_observations']}")
    print(f"Train Range: {res['train_date_range']} | Test Range: {res['test_date_range']}")
    print("-" * 80)
    print(f"{'Model Name':35s} | {'MAE':>8s} | {'RMSE':>8s} | {'R2':>8s} | {'90% Conformal':>14s}")
    print("-" * 80)
    for m in res["model_comparisons"]:
        print(f"{m['model_name']:35s} | {m['mae']:8.1f} | {m['rmse']:8.1f} | {m['r2']:8.3f} | {m['conformal_coverage_pct']:>14s}")

out_path = os.path.join("verification", "final_audit", "ml_benchmarks", "cta_ml_reproduction.json")
with open(out_path, "w", encoding="utf-8") as f:
    json.dump(results, f, indent=2)

print(f"\nSaved reproduction results to: {out_path}")
