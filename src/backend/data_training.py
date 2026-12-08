import json
import os

from model.linear_regression.linear_regression_model import main as train_linear_regression
from model.svr.svr_model import main as train_svr
from model.mlp.mlp_model import main as train_mlp
from model.xgboost.xgboost_model import main as train_xgboost
from model.random_forest.random_forest_model import main as train_random_forest

LINE = "─" * 45
ROOT_DIR = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
MODEL_KEYS = ["svr", "random_forest", "xgboost", "mlp"]      # names accepted by --skip-models (also the model folder names)


def _load_saved(key):
    """Results a model script saved earlier, in the same shape its main() returns, or None if they are not there."""
    out = os.path.join(ROOT_DIR, "model", key, "outputs")
    try:
        with open(os.path.join(out, f"{key}_base_results.json"), encoding="utf-8") as f:
            base = json.load(f)
        with open(os.path.join(out, f"{key}_tuned_results.json"), encoding="utf-8") as f:
            tuned = json.load(f)
    except (OSError, ValueError):
        return None
    return base, tuned

# ─────────────────────────────────────────────
# 5. MODEL TRAINING, TUNING AND EVALUATION
# ─────────────────────────────────────────────
def train_models(skip=()):
    """Train every model. Models named in `skip` are not trained: their saved results are reused, so the comparison still includes them."""
    all_results = {}
    failed = []

    def run(title, train_fn, key):
        print(LINE)
        print(title)
        print(LINE)
        if key in skip:
            saved = _load_saved(key)
            if saved is None:
                print(f"Skipped, but no saved results were found for {key}: it is left out of the comparison.")
            else:
                for name in saved[1]:
                    all_results[name] = {"default": saved[0][name], "tuned": saved[1][name]}
                print(f"Skipped: reusing the results saved earlier in model/{key}/outputs.")
            print(LINE + "\n")
            return
        # If one model crashes, the others still run and the failure is listed at the end
        try:
            base_results, tuned_results = train_fn()
        except Exception as e:
            print(f"[ERROR] {title} failed: {type(e).__name__}: {e}")
            failed.append(title)
        else:
            for name in tuned_results:
                all_results[name] = {"default": base_results[name], "tuned": tuned_results[name]}
        print(LINE + "\n")

    # Baseline: one plain Linear Regression (no tuning). The four models below are compared against it.
    print(LINE)
    print("Baseline: Linear Regression")
    try:
        baseline_results = train_linear_regression()
    except Exception as e:
        print(f"[ERROR] Linear Regression baseline failed: {type(e).__name__}: {e}")
        failed.append("Linear Regression (baseline)")
    else:
        all_results["linear_regression"] = {"baseline": baseline_results["linear_regression"]}
    run("1. SVR (RBF kernel)", train_svr, "svr")
    run("2. Random Forest", train_random_forest, "random_forest")
    run("3. XGBoost", train_xgboost, "xgboost")
    run("4. MLP", train_mlp, "mlp")

    if failed:
        print("Models that failed (not in the comparison): " + ", ".join(failed) + "\n")

    return all_results