import json
from pathlib import Path

import matplotlib.pyplot as plt

BASE_DIR = Path("outputs/checkpoints/scaling_study")
RESULTS_PATH = BASE_DIR / "scaling_results.json"
PLOTS_DIR = Path("outputs/plots")
PLOTS_DIR.mkdir(parents=True, exist_ok=True)


def load_json(path: Path):
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def plot_training_curves():
    results = load_json(RESULTS_PATH)

    plt.figure(figsize=(8, 5))
    for item in results:
        summary_path = Path(item["out_dir"]) / "summary.json"
        summary = load_json(summary_path)
        train_losses = summary["train_losses"]
        plt.plot(range(len(train_losses)), train_losses, label=item["model_name"])

    plt.xlabel("Training Step")
    plt.ylabel("Train Loss")
    plt.title("Training Loss Curves")
    plt.legend()
    plt.tight_layout()
    out_path = PLOTS_DIR / "training_loss_curves.png"
    plt.savefig(out_path, dpi=200)
    plt.close()
    print(f"Saved training curves to {out_path}")


def plot_validation_curves():
    results = load_json(RESULTS_PATH)

    plt.figure(figsize=(8, 5))
    for item in results:
        summary_path = Path(item["out_dir"]) / "summary.json"
        summary = load_json(summary_path)
        val_losses = summary["val_losses"]
        steps = [x["step"] for x in val_losses]
        losses = [x["val_loss"] for x in val_losses]
        plt.plot(steps, losses, marker="o", label=item["model_name"])

    plt.xlabel("Training Step")
    plt.ylabel("Validation Loss")
    plt.title("Validation Loss Curves")
    plt.legend()
    plt.tight_layout()
    out_path = PLOTS_DIR / "validation_loss_curves.png"
    plt.savefig(out_path, dpi=200)
    plt.close()
    print(f"Saved validation curves to {out_path}")


def plot_scaling_curve():
    results = load_json(RESULTS_PATH)
    results = sorted(results, key=lambda x: x["num_params"])

    params = [x["num_params"] for x in results]
    val_losses = [x["final_val_loss"] for x in results]
    labels = [x["model_name"] for x in results]

    plt.figure(figsize=(8, 5))
    plt.plot(params, val_losses, marker="o")

    for x, y, label in zip(params, val_losses, labels):
        plt.annotate(label, (x, y), textcoords="offset points", xytext=(5, 5))

    plt.xscale("log")
    plt.xlabel("Number of Parameters (log scale)")
    plt.ylabel("Final Validation Loss")
    plt.title("Scaling Plot: Validation Loss vs Model Size")
    plt.tight_layout()
    out_path = PLOTS_DIR / "scaling_plot.png"
    plt.savefig(out_path, dpi=200)
    plt.close()
    print(f"Saved scaling plot to {out_path}")


def main():
    plot_training_curves()
    plot_validation_curves()
    plot_scaling_curve()


if __name__ == "__main__":
    main()