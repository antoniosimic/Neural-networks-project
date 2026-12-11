"""Generate E2/E3 figures, measured results, and the team handoff."""

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from run_E2_E3 import JOURNAL, OUT, read_json, write_json


CLASSES = ("No DR", "Mild", "Moderate", "Severe", "Proliferative")
METHODS = {"weighted": "Weighted loss", "none": "Unweighted loss", "oversampling": "Oversampling"}
FIGURES = OUT / "figures_E2_E3"
SCORES = ("qwk", "f1_macro", "referral_sens")


def save(fig, filename):
    fig.savefig(FIGURES / filename, dpi=160, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def learning_curves(key, record):
    history = record["history"]
    epochs = np.arange(1, record["epochs_run"] + 1)
    fig, (loss, val) = plt.subplots(1, 2, figsize=(9, 3.2), layout="constrained")
    fig.suptitle(key)
    loss.plot(epochs, history["train_loss"], color="#2469a0", label="Training")
    loss.plot(epochs, history["val_loss"], color="#ae4e2f", label="Validation")
    loss.set(xlabel="Epoch", ylabel="Cross-entropy")
    loss.legend(frameon=False)
    val.plot(epochs, history["val_qwk"], color="#256b54", marker="o", markersize=3)
    best = record["best_epoch"]
    val.axvline(best, color="#626971", linestyle="--", linewidth=1)
    val.scatter(best, record["best_val_qwk"], color="#ae4e2f", zorder=3,
                label=f"Best {record['best_val_qwk']:.4f}")
    val.set(xlabel="Epoch", ylabel="Validation QWK")
    val.legend(frameon=False)
    for ax in (loss, val):
        ax.grid(axis="y", alpha=0.25)
    save(fig, f"{key}_learning_curves.png")


def confusion_figure(key, record):
    counts = np.asarray(record["test"]["confusion_matrix"])
    shares = counts / counts.sum(axis=1, keepdims=True)
    fig, ax = plt.subplots(figsize=(6.1, 4.7), layout="constrained")
    heatmap = ax.imshow(shares, vmin=0, vmax=1, cmap="Blues")
    for i, j in np.ndindex(counts.shape):
        ax.text(j, i, f"{counts[i, j]}\n{shares[i, j]:.0%}", ha="center", va="center",
                fontsize=8, color="white" if shares[i, j] > 0.55 else "#192e42")
    ax.set(title=f"Held-out test · {key}", xlabel="Predicted grade", ylabel="True grade",
           xticks=range(5), yticks=range(5), xticklabels=CLASSES, yticklabels=CLASSES)
    ax.tick_params(axis="x", labelrotation=25)
    fig.colorbar(heatmap, ax=ax, label="Fraction of true grade", shrink=0.82)
    save(fig, f"{key}_confusion_matrix.png")


def comparison_figure(label, rows, selected, title):
    if label == "E2":
        labels = [f"{r['img_size']} px" for r in rows]
    else:
        labels = [METHODS[r["balancing"]] for r in rows]
    x = np.arange(len(rows))
    val = [r["best_val_qwk"] for r in rows]
    test = [r["test"]["qwk"] for r in rows]
    fig, (quality, runtime) = plt.subplots(1, 2, figsize=(10, 4), layout="constrained")
    fig.suptitle(title, fontweight="bold")
    quality.plot(x - 0.08, val, "o", color="#256b54", label="Best validation QWK")
    quality.plot(x + 0.08, test, "s", color="#2469a0", label="Held-out test QWK")
    quality.set(ylim=(min(val + test) - 0.025, min(1.02, max(val + test) + 0.035)), ylabel="QWK")
    for i, (v, t) in enumerate(zip(val, test)):
        quality.annotate(f"{v:.4f}", (i - 0.08, v), xytext=(0, 7), textcoords="offset points",
                         ha="center", fontsize=9, color="#205b48")
        quality.annotate(f"{t:.4f}", (i + 0.08, t), xytext=(0, -13), textcoords="offset points",
                         ha="center", fontsize=9, color="#205c8a")
    quality.legend(frameon=False, loc="lower center", bbox_to_anchor=(0.5, -0.29), ncol=2, fontsize=8)
    minutes = [r["seconds"] / 60 for r in rows]
    bars = runtime.bar(x, minutes, width=0.55,
                       color=["#256b54" if r["run"] == selected else "#8aadc5" for r in rows])
    runtime.bar_label(bars, fmt="%.1f", padding=4)
    runtime.set(ylim=(0, max(minutes) * 1.17), ylabel="Training minutes")
    for ax in (quality, runtime):
        ax.set_xticks(x, labels)
        ax.set_xlim(-0.45, len(x) - 0.55)
        ax.grid(axis="y", alpha=0.22)
        ax.set_axisbelow(True)
        for tick, record in zip(ax.get_xticklabels(), rows):
            if record["run"] == selected:
                tick.set_fontweight("bold")
    save(fig, f"{label}_{'resolution' if label == 'E2' else 'balancing'}_comparison.png")


def tables(journal, resolution, balancing):
    rows = resolution + balancing[1:]
    table = [{"run": r["run"], "experiment": r["experiment"], "img_size": r["img_size"],
              "balancing": r["balancing"], "best_val_qwk": r["best_val_qwk"],
              **{f"test_{score}": r["test"][score] for score in (*SCORES, "referral_specificity")},
              "epochs_run": r["epochs_run"], "best_epoch": r["best_epoch"], "batch_size": r["batch_size"],
              "training_minutes": round(r["seconds"] / 60, 2), "peak_cuda_mib": r["peak_cuda_mib"]}
             for r in rows]
    pd.DataFrame(table).to_csv(OUT / "E2_E3_summary.csv", index=False)

    resolution_winner = journal["selection"]["resolution"]["selected_run"]
    balancing_winner = journal["selection"]["balancing"]["selected_run"]
    picked = next(r for r in balancing if r["run"] == balancing_winner)
    winner = next(r for r in resolution if r["run"] == resolution_winner)

    def markdown_table(records):
        head = ("| Run | Best val QWK | Test QWK | Test macro-F1 | Referral sensitivity | Epochs (best) | Minutes |",
                "|---|---:|---:|---:|---:|---:|---:|")
        body = [f"| `{r['run']}` | {r['best_val_qwk']:.4f} | {r['test']['qwk']:.4f} | "
                f"{r['test']['f1_macro']:.4f} | {r['test']['referral_sens']:.4f} | "
                f"{r['epochs_run']} ({r['best_epoch']}) | {r['seconds'] / 60:.1f} |" for r in records]
        return "\n".join((*head, *body))

    def selection_note(records, winning):
        alternatives = [r for r in records if r["run"] != winning["run"]]
        runner_up = max(alternatives, key=lambda r: r["best_val_qwk"])
        gap = winning["best_val_qwk"] - runner_up["best_val_qwk"]
        if gap == 0:
            return f"The validation tie-break selected `{winning['run']}`."
        return f"`{winning['run']}` led the next highest validation QWK by {gap:.4f}."

    risk_table = ["| Run | 0 → 1 / 1 → 0 | 2 → 3 / 3 → 2 | Grade 3 recall | Missed / false referrals |",
                  "|---|---:|---:|---:|---:|"]
    for r in rows:
        cm = np.asarray(r["test"]["confusion_matrix"])
        counts = r["test"]["referral_counts"]
        risk_table.append(f"| `{r['run']}` | {cm[0, 1]} / {cm[1, 0]} | {cm[2, 3]} / {cm[3, 2]} | "
                          f"{r['test']['per_class']['3']['recall']:.1%} | "
                          f"{counts['false_negative']} / {counts['false_positive']} |")

    sampler = "inverse-frequency sampling with replacement (2,615 draws per epoch)" if (
        picked["balancing"] == "oversampling") else "shuffle without replacement"
    weights = journal["protocol"]["class_weights"] if picked["balancing"] == "weighted" else [1] * 5
    baseline_note = "The 224 px E2 run is the matching control for these comparisons."
    if picked["batch_size"] != 32:
        baseline_note += f" Historical E0 used batch size 32. These runs used {picked['batch_size']}."
    lines = [
        "# E2 and E3 · Resolution and class balance", "",
        f"Five ResNet-18 runs used original APTOS 2019 PNGs, the tracked duplicate-grouped split, "
        f"seed 42, FP32, and a common batch size of {picked['batch_size']}. Models were selected by "
        "validation QWK. The 524-image test partition was evaluated after both decisions were recorded.", "",
        "All 3,662 input IDs and 3,510 perceptual-hash groups matched the tracked split. Original image "
        "dimensions and file-size statistics matched the saved dataset analysis.", "",
        "## E2 · Input resolution", "", markdown_table(resolution), "",
        selection_note(resolution, winner),
        f"Its training duration was {winner['seconds'] / resolution[0]['seconds']:.2f}× the 224 px control "
        "under the same batch size and hardware. Reported run durations include early stopping.", "",
        baseline_note, "",
        "![Resolution comparison](figures_E2_E3/E2_resolution_comparison.png)", "",
        "## E3 · Class balancing", "", markdown_table(balancing), "",
        selection_note(balancing, picked), "The weighted comparison reuses the selected E2 run.", "",
        "![Balancing comparison](figures_E2_E3/E3_balancing_comparison.png)", "",
        "## Held-out errors", "", "\n".join(risk_table), "",
        "An image is classified as a referral at predicted grade 2 or above. Confusion plots give both "
        "counts and row percentages. Per-class metrics and prediction files accompany the report.", "",
        "## Handoff for Andrej", "",
        f"Use **{picked['img_size']} × {picked['img_size']}**, **{METHODS[picked['balancing']].lower()}**, "
        f"original APTOS training PNGs, seed **42**, and batch size **{picked['batch_size']}**. "
        f"The training sampler used {sampler} and loss weights `{weights}`. "
        f"The selected checkpoint was `{picked['checkpoint']}` (epoch {picked['best_epoch']}, "
        f"validation QWK **{picked['best_val_qwk']:.4f}**, SHA-256 `{picked['checkpoint_sha256']}`). "
        "The checkpoint stays local and can be regenerated with the runner.", "",
        "## Scope", "",
        "These are single-seed comparisons. E3 measures balance only at the selected resolution, "
        "and small score differences have unknown run-to-run uncertainty. E0 and E1 test results were "
        "already visible to the team. The split separates the recorded duplicate groups. Patient "
        "identifiers are unavailable.", "",
    ]
    (OUT / "E2_E3_summary.md").write_text("\n".join(lines), encoding="utf-8")


def merge_results(records):
    path = OUT / "results.json"
    shared = read_json(path)
    for record in records:
        key = record["run"]
        entry = {k: record[k] for k in ("arch", "img_size", "preprocessing", "best_val_qwk", "experiment",
                                       "seed", "balancing", "batch_size", "epochs_run", "best_epoch")}
        entry.update({score: record["test"][score] for score in SCORES})
        entry["minutes"] = round(record["seconds"] / 60, 2)
        if key in shared and shared[key] != entry:
            raise ValueError(f"Shared result key already holds different data: {key}")
        shared[key] = entry
    write_json(path, shared)


def generate_report(journal):
    decisions = journal["selection"]
    runs = journal["runs"]
    resolution = [{"run": key, **runs[key]} for key in decisions["resolution"]["scores"]]
    balancing = [{"run": key, **runs[key]} for key in decisions["balancing"]["scores"]]
    all_runs = resolution + balancing[1:]
    if len({r["run"] for r in all_runs}) != 5 or any(r["status"] != "complete" for r in all_runs):
        raise ValueError("Five complete unique E2/E3 runs are required to publish final results.")

    FIGURES.mkdir(parents=True, exist_ok=True)
    for record in all_runs:
        learning_curves(record["run"], record)
        confusion_figure(record["run"], record)
    comparison_figure("E2", resolution, decisions["resolution"]["selected_run"], "E2 · Input resolution")
    size = balancing[0]["img_size"]
    comparison_figure("E3", balancing, decisions["balancing"]["selected_run"], f"E3 · Class balance at {size} px")
    tables(journal, resolution, balancing)
    merge_results(all_runs)


if __name__ == "__main__":
    generate_report(read_json(JOURNAL))
