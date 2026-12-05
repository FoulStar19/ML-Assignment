from model.linear_regression.linear_regression_model import main as train_linear_regression
from model.svr.svr_model import main as train_svr
from model.mlp.mlp_model import main as train_mlp
from model.xgboost.xgboost_model import main as train_xgboost
from model.random_forest.random_forest_model import main as train_random_forest

LINE = "─" * 45

# ─────────────────────────────────────────────
# 5. MODEL TRAINING, TUNING AND EVALUATION
# ─────────────────────────────────────────────
def train_models():
    all_results = {}
    failed = []

    def run(title, train_fn):
        print(LINE)
        print(title)
        print(LINE)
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
    run("1. SVR (RBF kernel)", train_svr)
    run("2. Random Forest", train_random_forest)
    run("3. XGBoost", train_xgboost)
    run("4. MLP", train_mlp)

    if failed:
        print("Models that failed (not in the comparison): " + ", ".join(failed) + "\n")

    return all_results