"""Run Josip's five APTOS experiments and resume at completed run boundaries."""

import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
import gc
import hashlib
import json
import os
from pathlib import Path
import platform
import random
import subprocess
import sys
from time import perf_counter
import traceback

import numpy as np
import pandas as pd
from PIL import Image
from sklearn.metrics import classification_report, confusion_matrix
import torch
from torch import nn
from torch.utils.data import DataLoader, RandomSampler, WeightedRandomSampler
import torchvision

from e2_e3_shared import (
    APTOSDataset, CLASS_WEIGHTS, DEVICE, build_model, compute_metrics, evaluate,
    get_transforms, train_model, train_one_epoch,
)


ROOT = Path(__file__).resolve().parent
OUT = ROOT / "outputs"
SPLIT = OUT / "split.csv"
JOURNAL = OUT / "results_E2_E3.json"
PREFLIGHT = OUT / "E2_E3_preflight.json"
CHECKPOINTS = OUT / "checkpoints_E2_E3"
PREDICTIONS = OUT / "predictions_E2_E3"
SPLIT_HASH = "673057bd8ac54396db599abf1768956f521d6b29fa0d297f968f430b17ab581e"
SOURCE_COMMIT = "ffd744debd5df3913a7893274e6e64addf155fe9"
SEED = 42
EPOCHS, PATIENCE, LR = 15, 4, 1e-4
RESOLUTIONS = (224, 384, 512)
BALANCING = ("weighted", "none", "oversampling")
LABELS = list(range(5))
COUNTS = {"train": [1289, 264, 714, 138, 210], "val": [258, 53, 142, 28, 42],
          "test": [258, 53, 143, 27, 43]}
EDA_RESOLUTIONS = {(1050, 1050): 974, (2416, 1736): 638, (2588, 1958): 533,
                   (3216, 2136): 410, (2048, 1536): 351, (819, 614): 287,
                   (3388, 2588): 141, (1504, 1000): 92, (1844, 1226): 61,
                   (4288, 2848): 52}


def now():
    return datetime.now().astimezone().isoformat(timespec="seconds")


def file_hash(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def write_json(path, data):
    temp = path.with_suffix(path.suffix + ".tmp")
    temp.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    temp.replace(path)


def verify_split(folder):
    df = pd.read_csv(SPLIT, dtype={"id_code": str})
    if file_hash(SPLIT) != SPLIT_HASH or len(df) != 3662 or df["id_code"].nunique() != 3662:
        raise ValueError("The tracked APTOS split does not match the reviewed split.")
    if set(df.split) != set(COUNTS) or set(df.diagnosis) != set(LABELS):
        raise ValueError("Unexpected split names or labels.")
    for part, counts in COUNTS.items():
        if df[df.split == part].diagnosis.value_counts().reindex(LABELS).tolist() != counts:
            raise ValueError(f"Unexpected class counts for {part}.")
    if df.dup_group.nunique() != 3510 or df.groupby("dup_group").split.nunique().max() != 1:
        raise ValueError("Unexpected duplicate groups or overlap across partitions.")
    expected_names = {f"{case}.png" for case in df.id_code}
    actual_names = {path.name for path in folder.glob("*.png")}
    if actual_names != expected_names:
        raise ValueError(f"Image IDs differ from the split ({len(expected_names - actual_names)} "
                         f"missing, {len(actual_names - expected_names)} unexpected).")
    return df


def verify_images(df, folder):
    # The EDA used imagehash.phash with a 32 px sample and the top 8×8 of the DCT.
    dct_basis = 2 * np.cos(np.pi * np.arange(8)[:, None] * (np.arange(32) + 0.5) / 32)

    def inspect_image(case):
        path = folder / f"{case}.png"
        with Image.open(path) as image:
            if image.format != "PNG":
                raise ValueError(f"Expected a PNG: {case}")
            image.convert("RGB").load()
            pixels = np.asarray(image.convert("L").resize((32, 32), Image.Resampling.LANCZOS))
            frequencies = dct_basis @ pixels @ dct_basis.T
            phash = np.packbits(frequencies > np.median(frequencies)).tobytes()
            return image.size, path.stat().st_size, phash

    with ThreadPoolExecutor(max_workers=4) as pool:
        sizes, byte_counts, hashes = zip(*pool.map(inspect_image, df.id_code))
    groups = df.assign(phash=hashes).groupby("dup_group").phash.nunique()
    if len(set(hashes)) != len(groups) or not groups.eq(1).all():
        raise ValueError("Perceptual hash groups differ from the original split.")
    counts = Counter(sizes)
    if len(counts) != 17 or any(counts[size] != count for size, count in EDA_RESOLUTIONS.items()):
        raise ValueError("Dataset dimensions differ from the saved 06_kod_1.ipynb analysis.")
    kib = np.asarray(byte_counts) / 1024
    size_statistics = np.r_[kib.mean(), kib.std(ddof=1), np.quantile(kib, [0, .25, .5, .75, 1])]
    if size_statistics.round(2).tolist() != [2294.22, 1721.14, 216.54, 980.46, 1889.60, 2780.13, 7494.43]:
        raise ValueError("PNG file size statistics differ from the saved dataset analysis.")
    return {
        "rgb_decoded_count": len(sizes), "uncompressed_bytes": sum(byte_counts),
        "matched_perceptual_hash_groups": len(groups),
        "dimensions": {f"{w}x{h}": count for (w, h), count in counts.most_common()},
        "file_size_kib": dict(zip(("mean", "std", "min", "q1", "median", "q3", "max"),
                                  size_statistics.round(2).tolist())),
        "matched_original_eda": True,
    }


def seed_run():
    random.seed(SEED)
    np.random.seed(SEED)
    torch.manual_seed(SEED)
    torch.cuda.manual_seed_all(SEED)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.matmul.allow_tf32 = False


def seed_worker(worker_id):
    seed = torch.initial_seed() % (2 ** 32)
    random.seed(seed)
    np.random.seed(seed)


def make_loader(df, folder, size, batch, workers, part, balancing):
    rows = df[df.split == part].reset_index(drop=True)
    dataset = APTOSDataset(rows, folder, get_transforms(part, size))
    sampler = None
    if part == "train":
        rng = torch.Generator().manual_seed(SEED)
        if balancing == "oversampling":
            counts = rows.diagnosis.value_counts().reindex(LABELS)
            weights = rows.diagnosis.map(1.0 / counts).to_numpy(copy=True)
            if len(weights) != len(dataset) or not np.isfinite(weights).all() or not (weights > 0).all():
                raise ValueError("Invalid oversampling weights.")
            sampler = WeightedRandomSampler(torch.as_tensor(weights, dtype=torch.double),
                                            len(dataset), replacement=True, generator=rng)
        else:
            sampler = RandomSampler(dataset, generator=rng)
    return DataLoader(dataset, batch_size=batch, sampler=sampler, num_workers=workers,
                      pin_memory=True, worker_init_fn=seed_worker, persistent_workers=workers > 0,
                      generator=torch.Generator().manual_seed(SEED))


def loss_weights(balancing):
    values = CLASS_WEIGHTS if balancing == "weighted" else [1.0] * len(LABELS)
    return torch.tensor(values, dtype=torch.float32, device=DEVICE)


class MeasuredBatches:
    def __init__(self, loader, iterator, steps):
        self.dataset = loader.dataset
        self.iterator = iterator
        self.steps = steps
        self.loading_seconds = 0.0

    def __iter__(self):
        for _ in range(self.steps):
            start = perf_counter()
            batch = next(self.iterator)
            self.loading_seconds += perf_counter() - start
            yield batch


def benchmark(df, folder, size, batch, workers):
    seed_run()
    torch.cuda.reset_peak_memory_stats()
    model = build_model()
    criterion = nn.CrossEntropyLoss(weight=loss_weights("weighted"))
    optimizer = torch.optim.Adam(model.parameters(), lr=LR)
    measurements = {}
    for part in ("train", "val"):
        loader = make_loader(df, folder, size, batch, workers if part == "train" else 0,
                             part, "weighted")
        iterator = iter(loader)
        images, labels = next(iterator)
        if (images.shape != (batch, 3, size, size) or images.dtype != torch.float32
                or labels.dtype != torch.int64 or not torch.all((labels >= 0) & (labels < 5))):
            raise ValueError(f"Unexpected {part} batch shape, dtype, or labels.")
        step = train_one_epoch if part == "train" else evaluate
        args = (criterion, optimizer) if part == "train" else (criterion,)
        del images, labels
        step(model, MeasuredBatches(loader, iterator, 2), *args)  # Warm up CUDA and workers.
        measured = MeasuredBatches(loader, iterator, 8)
        torch.cuda.synchronize()
        start = perf_counter()
        step(model, measured, *args)
        torch.cuda.synchronize()
        step_seconds = (perf_counter() - start) / measured.steps
        measurements[part] = {
            "batches_per_epoch": len(loader), "seconds_per_batch": step_seconds,
            "load_wait_seconds_per_batch": measured.loading_seconds / measured.steps,
        }
        del measured, iterator, loader
    measurements["epoch_seconds"] = sum(m["seconds_per_batch"] * m["batches_per_epoch"]
                                         for m in measurements.values())
    measurements["peak_cuda_mib"] = round(torch.cuda.max_memory_reserved() / 2**20, 1)
    measurements["free_cuda_mib"] = round(torch.cuda.mem_get_info()[0] / 2**20, 1)
    return measurements


def preflight(df, folder, workers):
    if not torch.cuda.is_available():
        raise RuntimeError("The E2/E3 protocol requires a working CUDA device.")
    torch.set_num_threads(1)
    print(f"Verifying all images on {folder}", flush=True)
    images = verify_images(df, folder)
    print(f"Decoded {images['rgb_decoded_count']} RGB images. Original EDA statistics match.", flush=True)
    trials = {}
    for batch in (32, 16, 8, 4):
        try:
            trials[512] = benchmark(df, folder, 512, batch, workers)
            if trials[512]["free_cuda_mib"] >= 512:
                break
            print(f"Batch {batch}: insufficient free VRAM after the smoke test.", flush=True)
        except torch.OutOfMemoryError:
            print(f"Batch {batch}: CUDA out of memory.", flush=True)
        gc.collect()
        torch.cuda.empty_cache()
    else:
        raise RuntimeError("No stable FP32 batch size at 512 pixels.")
    gc.collect()
    torch.cuda.empty_cache()
    for size in (224, 384):
        trials[size] = benchmark(df, folder, size, batch, workers)
        gc.collect()
        torch.cuda.empty_cache()

    loader = make_loader(df, folder, 224, batch, 0, "train", "oversampling")
    sampler = loader.sampler
    labels = loader.dataset.df.diagnosis.to_numpy()
    expected = 1.0 / np.array(COUNTS["train"])[labels]
    if not np.allclose(sampler.weights.numpy(), expected) or not sampler.replacement or len(sampler) != 2615:
        raise ValueError("The oversampling preflight failed.")
    histogram = np.bincount(labels[list(sampler)], minlength=5).tolist()
    test_loader = make_loader(df, folder, 224, 2, 0, "test", "weighted")
    test_imgs, test_labels = next(iter(test_loader))
    if (test_imgs.shape != (2, 3, 224, 224) or test_imgs.dtype != torch.float32
            or test_labels.tolist() != df[df.split == "test"].diagnosis.iloc[:2].tolist()):
        raise ValueError("Unexpected test loader shape, dtype, or label ordering.")
    seed_run()
    with torch.no_grad():
        logits = torch.randn(10, 5, device=DEVICE)
        targets = torch.tensor(LABELS * 2, device=DEVICE)
        ordinary = nn.functional.cross_entropy(logits, targets)
        for balancing in ("none", "oversampling"):
            measured = nn.functional.cross_entropy(logits, targets, weight=loss_weights(balancing))
            torch.testing.assert_close(ordinary, measured, msg=f"Unexpected {balancing} loss")

    freeze = subprocess.check_output([sys.executable, "-m", "pip", "list", "--format=freeze"], text=True)
    gpu_info = subprocess.check_output(["nvidia-smi", "--query-gpu=name,driver_version,memory.total",
                                        "--format=csv"], text=True)
    environment = {
        "os": platform.platform(), "python": platform.python_version(), "torch": torch.__version__,
        "torchvision": torchvision.__version__, "cuda_runtime": torch.version.cuda,
        "cudnn": torch.backends.cudnn.version(), "gpu": torch.cuda.get_device_name(0),
        "compute_capability": list(torch.cuda.get_device_capability(0)),
        "compiled_cuda_architectures": torch.cuda.get_arch_list(), "nvidia_smi": gpu_info.strip(),
        "pip_freeze": freeze.splitlines(),
    }
    hours_by_size = {size: round(EPOCHS * (sum(t["epoch_seconds"] for t in trials.values())
                     + 2 * trials[size]["epoch_seconds"]) / 3600, 2) for size in RESOLUTIONS}
    info = {"checked_at": now(), "batch_size": batch, "train_workers": workers, "eval_workers": 0,
            "environment": environment, "image_verification": images, "benchmarks": trials,
            "upper_bound_training_hours_by_selected_resolution": hours_by_size,
            "oversampling_diagnostic_class_counts": histogram}
    write_json(PREFLIGHT, info)
    summary = {k: v for k, v in environment.items() if k != "pip_freeze"}
    (OUT / "E2_E3_environment.txt").write_text(json.dumps(summary, indent=2) + "\n\n" + freeze,
                                             encoding="utf-8")
    epoch_seconds = {size: round(trials[size]["epoch_seconds"]) for size in RESOLUTIONS}
    print(f"Common batch {batch}. Measured epoch seconds {epoch_seconds}. "
          f"Estimated training hours at 15 epochs per run {hours_by_size}.", flush=True)
    return info


def run_key(size, balancing):
    if balancing == "weighted":
        return f"E2_{size}_weighted_s{SEED}"
    method = "no_weights" if balancing == "none" else balancing
    return f"E3_{size}_{method}_s{SEED}"


def config_for(size, balancing, protocol):
    return {"experiment": "E2" if balancing == "weighted" else "E3", "arch": "resnet18",
            "img_size": size, "preprocessing": "none", "seed": SEED, "balancing": balancing,
            "batch_size": protocol["batch_size"], "split_sha256": SPLIT_HASH}


def model_hash(model):
    digest = hashlib.sha256()
    for name, tensor in model.state_dict().items():
        digest.update(name.encode("utf-8"))
        digest.update(tensor.detach().cpu().contiguous().numpy().tobytes())
    return digest.hexdigest()


def prediction_metrics(true, pred):
    matrix = confusion_matrix(true, pred, labels=LABELS)
    report = classification_report(true, pred, labels=LABELS, output_dict=True, zero_division=0)
    tn, fp = int(matrix[:2, :2].sum()), int(matrix[:2, 2:].sum())
    fn, tp = int(matrix[2:, :2].sum()), int(matrix[2:, 2:].sum())
    per_class = {str(label): {k: int(v) if k == "support" else float(v)
                              for k, v in report[str(label)].items()} for label in LABELS}
    return {**compute_metrics(true, pred), "referral_specificity": round(tn / (tn + fp), 4),
            "referral_counts": {"true_positive": tp, "false_negative": fn,
                                "false_positive": fp, "true_negative": tn},
            "per_class": per_class, "confusion_matrix": matrix.tolist()}


def read_predictions(path, df, part):
    expected = df[df.split == part]
    pred = pd.read_csv(path, dtype={"id_code": str})
    if (list(pred.columns) != ["id_code", "y_true", "y_pred"]
            or pred.id_code.tolist() != expected.id_code.tolist()
            or pred.y_true.tolist() != expected.diagnosis.tolist()
            or not pred.y_pred.isin(LABELS).all()):
        raise ValueError(f"Invalid prediction file: {path}")
    return prediction_metrics(pred.y_true, pred.y_pred)


def evaluate_checkpoint(record, checkpoint, df, folder, part, destination):
    model = build_model(pretrained=False)
    model.load_state_dict(torch.load(checkpoint, map_location=DEVICE, weights_only=True))
    loader = make_loader(df, folder, record["img_size"], record["batch_size"], 0,
                         part, record["balancing"])
    criterion = nn.CrossEntropyLoss(weight=loss_weights(record["balancing"]))
    _, true, pred = evaluate(model, loader, criterion)
    rows = df[df.split == part]
    if rows.diagnosis.tolist() != list(true):
        raise ValueError(f"{part} predictions do not match split order.")
    temp = destination.with_suffix(".tmp")
    pd.DataFrame({"id_code": rows.id_code.tolist(), "y_true": true, "y_pred": pred}).to_csv(temp, index=False)
    temp.replace(destination)
    return read_predictions(destination, df, part)


def require_valid_record(record, config, checkpoint, val_path, df):
    if any(record.get(k) != v for k, v in config.items()):
        raise ValueError(f"Run settings changed for {checkpoint.stem}.")
    history = record["history"]
    lengths = {len(history[k]) for k in ("train_loss", "val_loss", "val_qwk", "epoch_seconds")}
    if (lengths != {record["epochs_run"]} or not 1 <= record["epochs_run"] <= EPOCHS
            or max(history["val_qwk"]) != record["best_val_qwk"]
            or history["val_qwk"].index(record["best_val_qwk"]) + 1 != record["best_epoch"]
            or file_hash(checkpoint) != record["checkpoint_sha256"]):
        raise ValueError(f"Saved artifacts failed verification for {checkpoint.stem}.")
    if record["status"] != "checkpoint_ready" and read_predictions(val_path, df, "val") != record["validation"]:
        raise ValueError(f"Saved validation predictions failed verification for {checkpoint.stem}.")


def finish_validation(journal, record, checkpoint, df, folder, val_path):
    if val_path.exists():
        metrics = read_predictions(val_path, df, "val")
    else:
        metrics = evaluate_checkpoint(record, checkpoint, df, folder, "val", val_path)
    if metrics["qwk"] != record["best_val_qwk"]:
        raise ValueError("Reloaded checkpoint does not reproduce the selected validation QWK.")
    record.update(status="trained", validated_at=now(), validation=metrics,
                  validation_predictions=val_path.relative_to(ROOT).as_posix())
    write_json(JOURNAL, journal)


def train_run(journal, df, folder, size, balancing):
    key = run_key(size, balancing)
    config = config_for(size, balancing, journal["protocol"])
    checkpoint = CHECKPOINTS / f"{key}_best.pt"
    val_path = PREDICTIONS / f"{key}_val.csv"
    prior = journal["runs"].get(key)
    if prior and prior["status"] in {"checkpoint_ready", "trained", "complete"}:
        require_valid_record(prior, config, checkpoint, val_path, df)
        if prior["status"] == "checkpoint_ready":
            finish_validation(journal, prior, checkpoint, df, folder, val_path)
        print(f"Reusing verified training: {key}", flush=True)
        return key

    record = {**config, "status": "running", "started_at": now(), "test": None}
    if prior:
        record["previous_attempts"] = [*prior.get("previous_attempts", []),
                                       {k: v for k, v in prior.items() if k != "previous_attempts"}]
    stale = [p for p in (checkpoint, val_path, checkpoint.with_suffix(".tmp"), val_path.with_suffix(".tmp"))
             if p.exists()]
    if stale:
        archive = OUT / "interrupted_E2_E3" / datetime.now().strftime("%Y%m%d_%H%M%S_%f")
        archive.mkdir(parents=True)
        for path in stale:
            path.replace(archive / path.name)
        record["archived_partial_artifacts"] = archive.relative_to(ROOT).as_posix()

    journal["runs"][key] = record
    write_json(JOURNAL, journal)
    print(f"Starting {key} at {record['started_at']}", flush=True)

    def log_epoch(history, best_qwk):
        record.update(history=history, best_val_qwk=best_qwk)
        write_json(JOURNAL, journal)
        print(f"{key} epoch {len(history['val_qwk']):02d}/{EPOCHS} | "
              f"val QWK {history['val_qwk'][-1]:.4f} | best {best_qwk:.4f} | "
              f"{history['epoch_seconds'][-1]:.1f} s", flush=True)

    try:
        seed_run()
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
        model = build_model()
        starting_hash = model_hash(model)
        if journal.setdefault("initial_weights_sha256", starting_hash) != starting_hash:
            raise ValueError("Seeded initialization differs from the other configurations.")
        record["initial_weights_sha256"] = starting_hash
        loaders = {part: make_loader(df, folder, size, config["batch_size"],
                                     journal["protocol"]["train_workers"] if part == "train" else 0,
                                     part, balancing) for part in ("train", "val")}
        torch.cuda.synchronize()
        start = perf_counter()
        history, best_qwk = train_model(model, loaders, class_weights=loss_weights(balancing),
                                        checkpoint=checkpoint, log_epoch=log_epoch,
                                        epochs=EPOCHS, lr=LR, patience=PATIENCE)
        torch.cuda.synchronize()
        seconds = perf_counter() - start
        peak_memory = torch.cuda.max_memory_allocated() / 2**20
        del model, loaders
        record.update(status="checkpoint_ready", trained_at=now(), epochs_run=len(history["val_qwk"]),
                      best_epoch=history["val_qwk"].index(best_qwk) + 1, seconds=round(seconds, 2),
                      peak_cuda_mib=round(peak_memory, 1),
                      checkpoint=checkpoint.relative_to(ROOT).as_posix(),
                      checkpoint_sha256=file_hash(checkpoint))
        write_json(JOURNAL, journal)
        finish_validation(journal, record, checkpoint, df, folder, val_path)
    except BaseException:
        if record["status"] == "running":
            record["status"] = "failed"
        record.update(failed_at=now(), failure=traceback.format_exc())
        write_json(JOURNAL, journal)
        raise
    return key


def freeze_selection(journal, name, keys, rule):
    scores = {key: journal["runs"][key]["best_val_qwk"] for key in keys}
    winner = max(keys, key=scores.get)  # Candidate order is the specified tie-break.
    decision = {"selected_run": winner, "scores": scores, "rule": rule}
    if name in journal["selection"]:
        if any(journal["selection"][name][k] != v for k, v in decision.items()):
            raise ValueError(f"Stored {name} decision differs from the current validation scores.")
    else:
        journal["selection"][name] = {**decision, "decided_at": now()}
        write_json(JOURNAL, journal)
    print(f"Frozen {name}: {winner} (validation QWK {scores[winner]:.4f})", flush=True)
    return winner


def final_test(journal, df, folder, keys):
    for key in keys:
        record = journal["runs"][key]
        test_path = PREDICTIONS / f"{key}_test.csv"
        if record["status"] == "complete":
            if read_predictions(test_path, df, "test") != record["test"]:
                raise ValueError(f"Saved test predictions differ from the journal for {key}.")
            continue
        if test_path.exists():  # Recover predictions saved before a journal write was interrupted.
            metrics = read_predictions(test_path, df, "test")
        else:
            metrics = evaluate_checkpoint(record, ROOT / record["checkpoint"], df, folder,
                                          "test", test_path)
        record.update(status="complete", completed_at=now(), test=metrics,
                      test_predictions=test_path.relative_to(ROOT).as_posix())
        write_json(JOURNAL, journal)
        print(f"Completed {key} (test QWK {metrics['qwk']:.4f})", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    default_dir = ROOT / "aptos2019-blindness-detection" / "train_images"
    if not default_dir.is_dir():
        default_dir = ROOT / "data" / "train_images"
    parser.add_argument("--image-dir", type=Path, default=default_dir)
    parser.add_argument("--workers", type=int, default=4, help="Training DataLoader workers")
    parser.add_argument("--preflight-only", action="store_true")
    args = parser.parse_args()
    if args.workers < 0:
        parser.error("--workers must be nonnegative")
    folder = args.image_dir.resolve()
    os.environ.setdefault("TORCH_HOME", str(ROOT / "data" / "torch"))
    torch.set_num_threads(1)
    df = verify_split(folder)
    for directory in (CHECKPOINTS, PREDICTIONS):
        directory.mkdir(parents=True, exist_ok=True)

    journal = read_json(JOURNAL) if JOURNAL.exists() else None
    info = preflight(df, folder, args.workers) if journal is None else journal["preflight"]
    if args.preflight_only:
        return

    source = os.path.relpath(folder, ROOT) if folder.is_relative_to(ROOT) else str(folder)
    protocol = {"source_commit": SOURCE_COMMIT, "split_sha256": SPLIT_HASH,
                "dataset": "APTOS 2019 original training PNGs", "image_dir": source,
                "seed": SEED, "precision": "FP32", "batch_size": info["batch_size"],
                "train_workers": args.workers, "eval_workers": 0, "pin_memory": True,
                "loader_seeding": "Separate worker and sampler generators, each seeded with 42",
                "initialization": "IMAGENET1K_V1, new five-class head", "class_weights": list(CLASS_WEIGHTS),
                "max_epochs": EPOCHS, "early_stopping_patience": PATIENCE, "learning_rate": LR,
                "optimizer": "Adam", "scheduler": "CosineAnnealingLR", "oversampling_draws": 2615,
                "cuda_deterministic": True, "cuda_benchmark": False}
    if journal is None:
        journal = {"schema_version": 1, "protocol": protocol, "preflight": info,
                   "runs": {}, "selection": {}}
        write_json(JOURNAL, journal)
    elif (journal["protocol"] != protocol or not torch.cuda.is_available()
          or info["environment"]["gpu"] != torch.cuda.get_device_name(0)
          or info["environment"]["torch"] != torch.__version__
          or info["environment"]["torchvision"] != torchvision.__version__
          or info["environment"]["python"] != platform.python_version()):
        raise ValueError("Training protocol or environment differs from the existing E2/E3 journal.")

    resolution_keys = [train_run(journal, df, folder, size, "weighted") for size in RESOLUTIONS]
    weighted = freeze_selection(journal, "resolution", resolution_keys,
                                "Highest best validation QWK. Lower resolution breaks ties.")
    size = journal["runs"][weighted]["img_size"]
    balancing_keys = [weighted, *(train_run(journal, df, folder, size, method) for method in BALANCING[1:])]
    freeze_selection(journal, "balancing", balancing_keys,
                     "Highest best validation QWK. Tie order is weighted, unweighted, then oversampling.")
    final_test(journal, df, folder, resolution_keys + balancing_keys[1:])
    from report_E2_E3 import generate_report

    generate_report(journal)


if __name__ == "__main__":
    main()
