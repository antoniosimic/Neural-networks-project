"""Compare black-border cropping with the existing weighted 512 px run on validation."""

import argparse
import os
from pathlib import Path
import platform
from time import perf_counter

import cv2
import matplotlib
import numpy as np
import pandas as pd
from PIL import Image
import torch
import torchvision
from torch import nn
from torchvision import transforms

from e2_e3_shared import DEVICE, build_model, evaluate, train_model
from preprocess import crop_black
from run_E2_E3 import (JOURNAL, OUT, ROOT, file_hash, loss_weights, make_loader, model_hash,
                       now, read_json, read_predictions, seed_run, verify_split, write_json)


matplotlib.use("Agg")
import matplotlib.pyplot as plt


BASELINE = "E2_512_weighted_s42"
CROPPED = "E2_512_weighted_crop_s42"
DEST = OUT / "E2_E3_crop"
CHECKPOINT = DEST / f"{CROPPED}_best.pt"
PREDICTIONS = DEST / f"{CROPPED}_val.csv"
JOURNAL_CROP = DEST / "results.json"

# Keep OpenCV from starting its own thread pool inside each DataLoader worker.
cv2.setNumThreads(1)


def crop_image(image):
    return Image.fromarray(crop_black(np.asarray(image), tol=10))


def make_crop_loader(df, folder, protocol, part):
    workers = protocol["train_workers"] if part == "train" else protocol["eval_workers"]
    loader = make_loader(df, folder, 512, protocol["batch_size"], workers, part, "weighted")
    loader.dataset.transform = transforms.Compose([crop_image, loader.dataset.transform])
    return loader


def train(record, protocol, reference, df, folder):
    seed_run()
    model = build_model()
    record["initial_weights_sha256"] = model_hash(model)
    if record["initial_weights_sha256"] != reference["initial_weights_sha256"]:
        raise ValueError("The cropped run does not match the baseline's initial weights.")
    loaders = {part: make_crop_loader(df, folder, protocol, part) for part in ("train", "val")}

    def log_epoch(history, best_qwk):
        record.update(history=history, best_val_qwk=best_qwk)
        write_json(JOURNAL_CROP, record)
        print(f"Epoch {len(history['val_qwk']):02d}/{protocol['max_epochs']} | "
              f"val QWK {history['val_qwk'][-1]:.4f} | best {best_qwk:.4f} | "
              f"{history['epoch_seconds'][-1]:.1f} s", flush=True)

    print(f"Training {CROPPED} on {torch.cuda.get_device_name(0)}", flush=True)
    torch.cuda.reset_peak_memory_stats()
    torch.cuda.synchronize()
    start = perf_counter()
    history, best_qwk = train_model(
        model, loaders, class_weights=loss_weights("weighted"), checkpoint=CHECKPOINT,
        log_epoch=log_epoch, epochs=protocol["max_epochs"], lr=protocol["learning_rate"],
        patience=protocol["early_stopping_patience"],
    )
    torch.cuda.synchronize()
    record.update(status="checkpoint_ready", best_epoch=history["val_qwk"].index(best_qwk) + 1,
                  epochs_run=len(history["val_qwk"]), seconds=round(perf_counter() - start, 2),
                  peak_cuda_mib=round(torch.cuda.max_memory_allocated() / 2**20, 1),
                  checkpoint_sha256=file_hash(CHECKPOINT))
    write_json(JOURNAL_CROP, record)


def validate(record, protocol, df, folder):
    if file_hash(CHECKPOINT) != record["checkpoint_sha256"]:
        raise ValueError("The best cropped checkpoint failed its integrity check.")
    if not PREDICTIONS.exists():
        model = build_model(pretrained=False)
        model.load_state_dict(torch.load(CHECKPOINT, map_location=DEVICE, weights_only=True))
        loader = make_crop_loader(df, folder, protocol, "val")
        _, true, pred = evaluate(model, loader, nn.CrossEntropyLoss(weight=loss_weights("weighted")))
        temp = PREDICTIONS.with_suffix(".tmp")
        pd.DataFrame({"id_code": loader.dataset.df.id_code, "y_true": true, "y_pred": pred}).to_csv(temp, index=False)
        temp.replace(PREDICTIONS)
    metrics = read_predictions(PREDICTIONS, df, "val")
    if metrics["qwk"] != record["best_val_qwk"]:
        raise ValueError("Validation predictions do not match the best recorded QWK.")
    record.update(status="validated", validation=metrics)
    write_json(JOURNAL_CROP, record)


def plot_results(table, reference, cropped):
    # Keep E3's balancing comparison unchanged and extend the E2 resolution plot.
    weighted = table[table.experiment.isin(["E2", "Crop follow-up"])]
    names = ["224 px\nOriginal", "384 px\nOriginal", "512 px\nOriginal", "512 px\nCrop"]
    x = np.arange(len(names))
    fig, (quality, time) = plt.subplots(1, 2, figsize=(10, 4.1), layout="constrained")
    fig.suptitle("Weighted runs · Resolution and black-border crop", fontweight="bold")
    quality.plot(x - .08, weighted.best_val_qwk, "o", color="#256b54", label="Validation QWK")
    quality.plot(x + .08, weighted.test_qwk, "s", color="#2469a0", label="Historical test QWK")
    quality.set_ylabel("QWK")
    quality.legend(frameon=False, loc="upper center", bbox_to_anchor=(.5, -.18))
    for i, score in enumerate(weighted.best_val_qwk):
        quality.annotate(f"{score:.4f}", (i - .08, score), xytext=(0, 7), textcoords="offset points",
                         ha="center", fontsize=9)
    quality.margins(x=.16, y=.22)
    bars = time.bar(x, weighted.training_minutes, color=["#8aadc5"] * 3 + ["#256b54"])
    time.bar_label(bars, fmt="%.1f", padding=4)
    time.set(ylabel="Training minutes", ylim=(0, weighted.training_minutes.max() * 1.18))
    for ax in (quality, time):
        ax.set_xticks(x, names)
        ax.grid(axis="y", alpha=.22)
        ax.set_axisbelow(True)
    fig.savefig(DEST / "E2_resolution_with_crop.png", dpi=160, facecolor="white")
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(7.5, 4.3), layout="constrained")
    fig.suptitle("Validation learning curves · 512 px with class weights", fontweight="bold")
    for label, run, color in [("Original PNGs", reference, "#2469a0"),
                              ("Black-border crop", cropped, "#256b54")]:
        scores = run["history"]["val_qwk"]
        peak = run["best_val_qwk"]
        ax.plot(range(1, len(scores) + 1), scores, marker="o", markersize=4,
                color=color, label=f"{label} (best {peak:.4f})")
        ax.scatter(run["best_epoch"], peak, color=color, marker="D", s=55, zorder=3)
    ax.set(xlabel="Epoch", ylabel="Validation QWK")
    ax.set_xticks(range(1, max(reference["epochs_run"], cropped["epochs_run"]) + 1))
    ax.grid(axis="y", alpha=.23)
    ax.legend(frameon=False, loc="lower right")
    fig.savefig(DEST / "weighted_512_validation_curves.png", dpi=160, facecolor="white")
    plt.close(fig)


def report(reference, cropped):
    prior = pd.read_csv(OUT / "E2_E3_summary.csv")
    prior.insert(4, "preprocessing", "original")
    new = pd.DataFrame([{
        "run": CROPPED, "experiment": "Crop follow-up", "img_size": 512, "balancing": "weighted",
        "preprocessing": "black-border crop", "best_val_qwk": cropped["best_val_qwk"],
        "epochs_run": cropped["epochs_run"], "best_epoch": cropped["best_epoch"],
        "batch_size": cropped["protocol"]["batch_size"], "training_minutes": round(cropped["seconds"] / 60, 2),
        "peak_cuda_mib": cropped["peak_cuda_mib"],
    }])
    table = pd.concat([prior, new], ignore_index=True)
    table.to_csv(DEST / "summary_with_crop.csv", index=False)
    plot_results(table, reference, cropped)

    delta = round(cropped["best_val_qwk"] - reference["best_val_qwk"], 4)
    verdict = "higher" if delta > 0 else "lower" if delta < 0 else "equal"
    lines = ["# Black-border crop at 512 px", "",
             f"The crop had **{verdict} validation QWK** ({delta:+.4f}) in this seed-42 comparison.", "",
             "| Weighted 512 px input | Best val QWK | Val macro-F1 | Val referral sensitivity | Best epoch |",
             "|---|---:|---:|---:|---:|"]
    for label, run in [("Original PNGs", reference), ("Black-border crop", cropped)]:
        m = run["validation"]
        lines.append(f"| {label} | {m['qwk']:.4f} | {m['f1_macro']:.4f} | "
                     f"{m['referral_sens']:.1%} | {run['best_epoch']} |")
    lines += ["", "Both runs used the same starting weights, split, resolution, class weights, batch size, "
              "and training schedule. The follow-up applied the E1 crop (grayscale cutoff 10) to the "
              "original RGB images before the shared torchvision resize. The new evaluation used the "
              "523 validation images. Differences reflect a single seed.", "",
              "## Expanded experiment table", "",
              "| Run | Preprocessing | Best val QWK | Historical test QWK | Training minutes |",
              "|---|---|---:|---:|---:|"]
    for row in table.itertuples(index=False):
        test = "—" if pd.isna(row.test_qwk) else f"{row.test_qwk:.4f}"
        lines.append(f"| `{row.run}` | {row.preprocessing} | {row.best_val_qwk:.4f} | "
                     f"{test} | {row.training_minutes:.1f} |")
    lines += ["", "![Expanded resolution comparison](E2_resolution_with_crop.png)", "",
              "![Original and cropped validation curves](weighted_512_validation_curves.png)", ""]
    (DEST / "summary_with_crop.md").write_text("\n".join(lines), encoding="utf-8")
    return {"verdict": verdict, "delta_val_qwk": delta, "original_val_qwk": reference["best_val_qwk"],
            "cropped_val_qwk": cropped["best_val_qwk"]}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--image-dir", type=Path)
    args = parser.parse_args()
    previous = read_json(JOURNAL)
    protocol = previous["protocol"]
    environment = previous["preflight"]["environment"]
    reference = previous["runs"][BASELINE]
    folder = args.image_dir or ROOT / protocol["image_dir"]
    df = verify_split(folder)
    if read_predictions(ROOT / reference["validation_predictions"], df, "val") != reference["validation"]:
        raise ValueError("The saved baseline validation predictions failed verification.")
    if (not torch.cuda.is_available() or torch.cuda.get_device_name(0) != environment["gpu"]
            or torch.__version__ != environment["torch"] or torchvision.__version__ != environment["torchvision"]
            or platform.python_version() != environment["python"]):
        raise RuntimeError("The cropped run requires the baseline CUDA environment.")
    os.environ.setdefault("TORCH_HOME", str(ROOT / "data" / "torch"))
    torch.set_num_threads(1)
    DEST.mkdir(parents=True, exist_ok=True)
    record = read_json(JOURNAL_CROP) if JOURNAL_CROP.exists() else {}
    if record and (record["protocol"] != protocol or record["baseline"] != BASELINE):
        raise ValueError("The saved crop run uses a different training protocol or baseline.")
    if record.get("status") not in {"checkpoint_ready", "validated", "complete"}:
        if CHECKPOINT.exists():
            raise RuntimeError("A partial crop checkpoint exists. Archive it before restarting the run.")
        record = {"run": CROPPED, "baseline": BASELINE, "preprocessing": "black-border crop, cutoff 10",
                  "protocol": protocol, "status": "running", "started_at": now(),
                  "opencv": cv2.__version__}
        write_json(JOURNAL_CROP, record)
        train(record, protocol, reference, df, folder)
    validate(record, protocol, df, folder)
    result = report(reference, record)
    record.update(status="complete", finished_at=now(), comparison=result)
    write_json(JOURNAL_CROP, record)
    print(f"Crop validation QWK {result['cropped_val_qwk']:.4f}. "
          f"Original {result['original_val_qwk']:.4f}. Difference {result['delta_val_qwk']:+.4f}.", flush=True)


if __name__ == "__main__":
    main()
