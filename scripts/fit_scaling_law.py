import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from scipy.optimize import curve_fit

BASE_DIR = Path("outputs/checkpoints/scaling_study")
RESULTS_PATH = BASE_DIR / "scaling_results.json"
PLOTS_DIR = Path("outputs/plots")
PLOTS_DIR.mkdir(parents=True, exist_ok=True)
REPORTS_DIR = Path("outputs/reports")
REPORTS_DIR.mkdir(parents=True, exist_ok=True)


def scaling_law(n, a, alpha, c):
    return a * (n ** (-alpha)) + c


def load_results():
    with RESULTS_PATH.open("r", encoding="utf-8") as f:
        results = json.load(f)
    return sorted(results, key=lambda x: x["num_params"])


def main():
    results = load_results()

    params = np.array([x["num_params"] for x in results], dtype=np.float64)
    val_losses = np.array([x["final_val_loss"] for x in results], dtype=np.float64)
    labels = [x["model_name"] for x in results]

    initial_guess = [10.0, 0.1, float(val_losses.min()) * 0.9]
    popt, _ = curve_fit(
        scaling_law,
        params,
        val_losses,
        p0=initial_guess,
        maxfev=100000,
    )

    a, alpha, c = popt
    fitted = scaling_law(params, a, alpha, c)

    fit_summary = {
        "a": float(a),
        "alpha": float(alpha),
        "c": float(c),
        "params": params.tolist(),
        "val_losses": val_losses.tolist(),
        "fitted_losses": fitted.tolist(),
        "labels": labels,
    }

    summary_path = REPORTS_DIR / "scaling_law_fit.json"
    with summary_path.open("w", encoding="utf-8") as f:
        json.dump(fit_summary, f, indent=2)

    plt.figure(figsize=(8, 5))
    plt.plot(params, val_losses, marker="o", label="Observed")
    plt.plot(params, fitted, marker="o", label="Power-law fit")
    plt.xscale("log")
    plt.xlabel("Number of Parameters (log scale)")
    plt.ylabel("Final Validation Loss")
    plt.title("Power-law Fit to Scaling Results")

    for x, y, label in zip(params, val_losses, labels):
        plt.annotate(label, (x, y), textcoords="offset points", xytext=(5, 5))

    plt.legend()
    plt.tight_layout()
    out_path = PLOTS_DIR / "scaling_law_fit.png"
    plt.savefig(out_path, dpi=200)
    plt.close()

    print("=== Power-law fit ===")
    print(f"a = {a:.6f}")
    print(f"alpha = {alpha:.6f}")
    print(f"c = {c:.6f}")
    print(f"Saved fit summary to {summary_path}")
    print(f"Saved fit plot to {out_path}")


if __name__ == "__main__":
    main()