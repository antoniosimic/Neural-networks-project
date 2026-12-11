# Josip's E2/E3 experiment plan and Codex handoff

## 1. Purpose and agreed scope

This document is the complete handoff for continuing Josip Gregorić's experiments on the computer with the **GTX 1070 and 16 GB system RAM**. Read it before implementing or running anything. Repository: <https://github.com/antoniosimic/Neural-networks-project>.

The decisions below were agreed with Josip on **11 December 2026**, with a target of finishing by the end of that day in **Europe/Zagreb**. On the next computer, check the actual remaining time and measure GPU throughput before estimating completion. The laptop CPU measurements do not predict GTX 1070 performance.

| Item | Agreed decision |
|---|---|
| Owner | Josip Gregorić |
| E2 assignment | Input resolution: 224×224 / 384×384 / 512×512 |
| E3 assignment | Class imbalance: no weighting / class weights / oversampling |
| Architecture | ResNet-18 with ImageNet initialization and a fresh five-class head |
| Input images | Original, unprocessed APTOS training images |
| Random seed | **42 only** for this submission |
| Training budget | Existing maximum of 15 epochs, early stopping patience 4 |
| Experiment design | Three E2 runs; two additional E3 runs; reuse the matching weighted E2 run |
| Selection metric | Best validation QWK; never choose settings using test results |
| Output format | Preserve the English keys and naming conventions of `outputs/results.json` |
| Existing work | Preserve existing source code, notebooks, saved cell outputs, split, and other contributors' results |

Josip accepted Antonio's practical guidance: use the infrastructure in `06_kod_2.ipynb` and change the parameter under study. **Do not revisit the raw-versus-crop decision or add three seeds by default.** Earlier discussion of using the E1 winner was superseded by this agreed raw-image plan.

Oversampling is still part of the assigned E3. Antonio's shorthand about disabling class weights covers only the unweighted comparison; oversampling needs a small addition to the training loader in Josip's new experiment files.

The task that created this handoff was to write, commit, and push this plan only. No E2/E3 implementation or real training has been performed yet. When Josip continues the task on the GPU computer, use this plan to implement and run the experiments without repeating settled design questions. Dataset access and the target computer's environment remain to be checked.

## 2. Repository state and what has already been inspected

The repository was cloned and reviewed at commit `ffd744debd5df3913a7893274e6e64addf155fe9` (`ffd744d`, E1 experiment). The checkout was clean before this plan was added. If newer commits exist, inspect their relevant changes and preserve them; do not reset the repository to this reference commit.

| File | Role |
|---|---|
| `06_kod_1.ipynb` | Dataset analysis, duplicate grouping, saved split generation, preprocessing exploration, original experiment protocol |
| `06_kod_2.ipynb` | Antonio's E0 and the shared dataset, transforms, model builder, metrics, and training loop |
| `06_kod_2_E1.ipynb` | Jakov's preprocessing experiment and saved output; useful organization example |
| `preprocess.py` | Offline E1 preprocessing; **not needed for the agreed raw-image E2/E3** |
| `outputs/split.csv` | The fixed, tracked train/validation/test assignment; reuse it exactly |
| `outputs/results.json` | Committed E0 summary and destination for compatible E2/E3 result entries |
| `outputs/E0_learning_curves.png` | Saved baseline learning curves; preserve |
| `outputs/E0_confusion_matrix.png` | Saved baseline confusion matrix; preserve |
| `izvjestaji/06_izvjestaj_1.pdf` | Existing dataset analysis and literature report; preserve |

At handoff creation, the clone contains **no dataset images and no `.pt` checkpoints**. Those files may already exist on the target computer; inspect before downloading or training. The saved E1 notebook contains results for seed 42, but its standalone detailed results JSON is absent from this clone.

The older allocation of experiments in the EDA notebook is stale. Josip's current responsibility is **E2 + E3**, as described here. E1 belongs to Jakov; E4/E5 belong to Andrej.

### E0 reference: preserve this existing entry

```json
{
  "E0": {
    "arch": "resnet18",
    "img_size": 224,
    "preprocessing": "none",
    "qwk": 0.8706,
    "f1_macro": 0.6725,
    "referral_sens": 0.8732,
    "best_val_qwk": 0.8866
  }
}
```

These are historical single-run reference results, not guaranteed reproduction targets. In particular, the E0 saved device output says `mps`, whereas the current source selects only CUDA or CPU. Its interactive execution also creates an example model before the actual E0 model. A fresh seed-42 run on the GTX 1070 can therefore differ because of execution order, hardware, and library versions. Report Josip's own 224 weighted run as the controlled reference for Josip's other runs. Do not overwrite or relabel E0 if its exact score is not reproduced.

### Preservation checks

The following SHA-256 values were recorded before any experiments. Use them as reference checks for this exact repository revision; legitimate newer upstream versions must be handled separately.

| File | SHA-256 |
|---|---|
| `06_kod_1.ipynb` | `dfcd5eb9e38b3bc8ac3d36d5048234d61938be1274c9b3cf98d9a27b2807e843` |
| `06_kod_2.ipynb` | `6a9c9a46e593e27ef380be18731393f9bd33e7abf28e86963d7184050b1c3c1c` |
| `06_kod_2_E1.ipynb` | `411084af55cb785f258b69c4a010b32f7fa8f734f677b81848008234c3d0f227` |
| `outputs/split.csv` | `673057bd8ac54396db599abf1768956f521d6b29fa0d297f968f430b17ab581e` |
| `outputs/results.json`, before adding Josip's results | `e322da9b951b0ff91458bceb6be1077ab3e11a24f9546913ddaf273c88aee964` |

The split and original notebooks must remain unchanged. The results file will intentionally change only when actual completed experiment results are merged; preserve every existing unrelated entry.

## 3. Preservation rules and implementation boundary

1. **Do not edit, execute, clear, re-save, or run "Restart and Run All" on the three existing notebooks.** Their stored outputs are valuable project evidence.
2. Do not execute the EDA notebook to regenerate the split. Do not repartition data or change labels.
3. Do not execute E0's training or export cells to obtain infrastructure. Its export cell initializes `results = {"E0": ...}` and would replace additional results.
4. Put Josip's implementation in new files. Suggested main notebook: **`06_kod_2_E2_E3.ipynb`**. A new small Python helper/runner is acceptable if needed for reliable Windows execution, imports, or unattended runs. Do not refactor other contributors' code as part of this task.
5. Reuse the shared algorithms from `06_kod_2.ipynb`. Either copy the required definitions into the new files, identifying the source commit, or extract only explicitly selected definitions without executing notebook top-level code. Never `exec` the whole notebook or an exported script that includes E0 cells.
6. Preserve `get_transforms`, `build_model`, `compute_metrics`, `train_one_epoch`, `evaluate`, and the numerical training behavior of `train_model`. Add experiment orchestration and loader configuration around them.
7. Allowed loader differences in the new files: configurable worker count/generators, GPU-safe batch sizing, and E3's training sampler. Log them and keep them constant across comparable runs.
8. Use unique Josip run names and paths. Never write `E0_resnet18_best.pt` or replace E0/E1 figures.
9. Keep datasets, credentials, virtual environments, checkpoints, and temporary files out of commits. Never print Kaggle tokens or put them in the notebook.

For the inspected baseline revision, the useful **zero-based JSON cell indices** are: cell 2 for imports/configuration, cell 4 for transforms/dataset/loader definitions, cell 6 for `build_model`, cell 8 for metrics, and cell 10 for weights/training/evaluation definitions. Cells 4 and 6 also contain top-level loader/model demonstrations: omit those side effects when copying/extracting definitions. Cells 12 and 14 run/export E0 and must not be executed. Confirm these indices if upstream has changed the notebook.

**Shared-loop detail that must not be silently "fixed":** `train_one_epoch` does a second forward pass in training mode after `optimizer.step()` to obtain training predictions. This adds computation and also updates BatchNorm running statistics. Preserve that behavior for this experiment series; optimizing it away would change the common procedure. Any later team-wide correction needs new matching controls and is outside this handoff.

## 4. First actions on the GTX 1070 computer

Work from that computer's repository root; the laptop's absolute Windows path is not portable.

1. Inspect local instructions and `git status`. Preserve local modifications and saved outputs. If the checkout is clean, update normally with `git pull --ff-only`; if it has diverged or has local changes, resolve carefully without destructive resets.
2. Read this plan and the relevant shared definitions in `06_kod_2.ipynb` as JSON/text, without running that notebook.
3. Check OS, Python version, NVIDIA driver, GPU identity/VRAM, available disk space, and dataset locations.
4. Check for existing complete Josip runs before starting anything expensive. Resume the experiment queue by skipping verified completed configurations, not by overwriting them.
5. Verify CUDA with a real forward/backward pass, not just `torch.cuda.is_available()`.
6. Verify all images and the fixed split, then choose a common batch size before the first full run.
7. Implement the new notebook/runner, perform small meaningful checks, and begin E2 promptly. Do not spend the day reproducing unrelated EDA or E1 work.

### Python/CUDA setup

Use an existing isolated environment if its CUDA training smoke test works. Otherwise, a practical starting candidate is **Python 3.11**, **PyTorch 2.7.1**, **torchvision 0.22.1**, and the official **CUDA 11.8 wheels**. This is a versioned candidate, not a claim that the target computer has already been tested.

The GTX 1070 is compute capability **6.1**, according to [NVIDIA's legacy GPU table](https://developer.nvidia.com/cuda/gpus/legacy). Do not assume the newest default PyTorch/CUDA wheel includes the architecture needed by this GPU. The official [previous-version install instructions](https://pytorch.org/get-started/previous-versions/#v271) list the matching CUDA 11.8 package pair below. Keep all five runs on one verified environment.

For Windows PowerShell, if a new environment is needed:

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\python.exe -m pip install --upgrade pip
.\.venv\Scripts\python.exe -m pip install torch==2.7.1 torchvision==0.22.1 --index-url https://download.pytorch.org/whl/cu118
.\.venv\Scripts\python.exe -m pip install numpy pandas pillow matplotlib tqdm scikit-learn jupyterlab ipykernel nbformat nbconvert
```

Calling the environment's Python directly avoids needing to change PowerShell execution policy. If Python 3.11 is absent, inspect installed compatible versions before deciding what to install. Do not copy the CPU laptop's environment or fall back silently to CPU.

Record `nvidia-smi`, Python/torch/torchvision versions, `torch.version.cuda`, `torch.cuda.get_device_name(0)`, device capability, and `torch.cuda.get_arch_list()`. Verify that a CUDA tensor operation and a ResNet-18 loss/backward/Adam step actually succeed. Incompatible-architecture errors such as "no kernel image" must be resolved before real runs; `is_available() == True` alone is insufficient. Verify the driver/runtime compatibility if necessary, without changing unrelated system settings.

Save a package freeze and hardware summary as `outputs/E2_E3_environment.txt`. No GPU training has been benchmarked on this target machine yet, so do not promise completion based on an invented runtime.

### Dataset access and layout

Use the **3,662 labeled APTOS 2019 images**. The official competition's 1,928 unlabeled test images are not the project's test set and are unnecessary for these experiments.

Expected default layout:

```text
Neural-networks-project/
  aptos2019-blindness-detection/
    train_images/
      <id_code>.png
    train.csv                 # useful for integrity checks, if available
  outputs/
    split.csv                 # already versioned; do not regenerate
```

An existing `data/train_images` or another confirmed location is also acceptable: configure `IMG_DIR` in Josip's new files and log the location. Search likely locations or a supplied `APTOS_DIR`; do not assume the images exist just because the folder exists. Read originals directly. Do not run `preprocess.py`, use `data/prep/original`, or create a preprocessing sweep: a cached "original" image resized to 512 is a different input pipeline from E0's direct original-image resize.

If the images are missing, ask Josip for their location or authenticated Kaggle access. The competition is [APTOS 2019 Blindness Detection](https://www.kaggle.com/competitions/aptos2019-blindness-detection/data); competition terms may need to be accepted by the user. Use credentials locally, outside version control, without requesting that secret values be pasted into chat. Reuse available files before downloading another copy.

The original training PNGs occupy about **8.6 GB**. Allow additional room for the archive, environment, temporary extraction, and checkpoints; **about 30 GB free** is a useful setup target, not a measured requirement on the GPU computer. Extract/download only what is needed when possible. Do not load the full image collection into 16 GB RAM. If storage is insufficient, use an existing suitable drive rather than deleting unrelated files.

## 5. Fixed split and mandatory preflight checks

The exact committed split has columns `id_code`, `diagnosis`, `dup_group`, and `split`:

| Partition | Class 0 | Class 1 | Class 2 | Class 3 | Class 4 | Total |
|---|---:|---:|---:|---:|---:|---:|
| train | 1289 | 264 | 714 | 138 | 210 | 2615 |
| val | 258 | 53 | 142 | 28 | 42 | 523 |
| test | 258 | 53 | 143 | 27 | 43 | 524 |
| Total | 1805 | 370 | 999 | 193 | 295 | 3662 |

Before training, verify:

- Exactly 3,662 unique IDs, valid integer labels 0–4, and the expected partition sizes/counts.
- No ID overlap between partitions and no `dup_group` in more than one partition. The reviewed split has 3,510 groups and **zero** group overlap.
- Every split ID maps to an existing readable image. Check decoding/RGB conversion once and fail clearly on corrupt or absent images; never skip rows silently.
- Loader outputs have shape `[B, 3, img_size, img_size]`, floating-point inputs, integer labels, and valid class range.
- Only training data receives random augmentation, shuffling, or oversampling. Validation/test order follows the filtered `split.csv` order.
- The run stores the split SHA-256, configuration, and environment metadata.

The split prevents leakage of the recorded duplicate groups. Patient IDs are unavailable; do not describe the evaluation as patient-independent or claim all possible patient overlap has been ruled out.

## 6. Common training configuration

| Setting | Value/procedure |
|---|---|
| Model | `build_model("resnet18")`; ImageNet `IMAGENET1K_V1`; all parameters trainable |
| Output | Five logits; prediction is `argmax` |
| Original image loading | PIL `Image.open(...).convert("RGB")` |
| Training transforms | Existing `T.Resize((size, size))`, horizontal flip, vertical flip, `ColorJitter(brightness=0.2, contrast=0.2, saturation=0.1)`, `ToTensor`, normalization |
| Validation/test transforms | Same resize, `ToTensor`, normalization; no stochastic augmentation |
| Normalization mean | `[0.485, 0.456, 0.406]` |
| Normalization std | `[0.229, 0.224, 0.225]` |
| Optimizer | Existing `optim.Adam(model.parameters(), lr=1e-4)` defaults |
| Scheduler | Existing `CosineAnnealingLR(optimizer, T_max=15)`; same step ordering |
| Epoch limit | 15 |
| Early stopping | Patience 4; strict improvement in shared validation QWK; save best checkpoint |
| Base class weights | `[0.41, 1.98, 0.73, 3.79, 2.49]` in label order 0–4 |
| Seed | 42 for every distinct run |
| Precision | Standard FP32, matching the common procedure |
| Batch size | One common physical batch size for all five runs, selected below |
| Windows notebook workers | Start with `num_workers=0`; keep it fixed across the experiment series |
| Data transfer | `pin_memory=True` on CUDA, as in the shared loader |
| Evaluation | Load the best validation checkpoint, not the final epoch's weights |

Retain the base class-weight values exactly, rather than replacing them with newly calculated higher-precision values for this series. They approximate inverse training frequency and are the values actually used by E0/E1. The unrounded train-only formula is `N_train / (5 * n_class)`; the reviewed values were approximately `[0.405741, 1.981061, 0.732493, 3.789855, 2.490476]`.

Do not introduce a new optimizer, AMP/mixed precision, gradient accumulation, model freezing, loss smoothing, threshold tuning, TTA, an ensemble, or a new architecture to save time. Those change the experiment. Keep torchvision's resize behavior consistent within the recorded environment.

### Common batch-size selection

1. Before full E2 runs, try a short **512×512 training smoke test at batch size 32**, using the same two-forward-pass loop behavior, Adam, FP32, and actual loader inputs. This test must never write an official completed result or touch E0's checkpoint.
2. If GPU or host memory is inadequate, try **16**, then **8**, then **4**, in that order. Leave reasonable memory headroom; one successful forward pass is not enough.
3. Select the largest stable size and use it for **224, 384, 512, and both additional E3 runs**. Do not use 32 at 224 and 16 at 512, which would confound resolution with batch size.
4. Dispose of the smoke-test model/optimizer, clear unused CUDA cache, and fully reset randomness before starting the real runs. Every real run begins from a fresh ImageNet initialization, not smoke-test weights.
5. If the common batch size is below E0's 32, record that historical E0 comparisons also differ in batch size. Josip's E2-224 control is the valid matching reference.
6. If a smaller batch is required after completed real runs, those earlier runs do not silently become comparable. Re-run the affected configurations under distinct, recorded protocol/run identities or report the deviation and discuss the time impact with Josip.

Start with `num_workers=0` for reliable Windows notebooks and bounded RAM use. If a separate importable runner is used, a small fixed worker count may be chosen during preflight if it is necessary for throughput. Guard script entry points with `if __name__ == "__main__":`. Do not change worker settings midway through comparable runs.

### Seeding and fresh initialization

Before each real run, reset `random.seed(42)`, `np.random.seed(42)`, `torch.manual_seed(42)`, and `torch.cuda.manual_seed_all(42)`. Set `torch.backends.cudnn.deterministic = True` and `torch.backends.cudnn.benchmark = False` consistently. Use fresh model, optimizer, scheduler, dataset/loader state, and sampler generators for each run.

If adding explicit PyTorch generators for the loader and sampler, use **separate generator objects**, each seeded with 42, and record this choice. Keep model initialization independent of sampler consumption so corresponding runs start with identical trainable weights. If workers are enabled, seed Python/NumPy in each worker from `torch.initial_seed()` as well. Do not claim a fixed seed guarantees identical results across different devices or package versions.

## 7. Exact experiment matrix and run order

### E2: resolution, with class weights enabled

**Question:** How does changing only input resolution affect validation grading quality and computational cost under a fixed training procedure?

| Order | Run key | Resolution | Loss | Train sampler |
|---:|---|---|---|---|
| 1 | `E2_224_weighted_s42` | 224×224 | Existing weighted cross-entropy | Standard shuffled, without replacement |
| 2 | `E2_384_weighted_s42` | 384×384 | Same weights | Same standard procedure |
| 3 | `E2_512_weighted_s42` | 512×512 | Same weights | Same standard procedure |

For each run, train independently, save the best validation checkpoint, and persist the training history and validation predictions immediately. Measure epoch/run time with CUDA synchronization around timed regions so asynchronous operations do not distort the estimate.

After all three runs complete, choose `R_star` using the **highest `best_val_qwk` for seed 42**, as returned by the shared training function. That function rounds QWK to four decimals and treats only a strict increase as an improvement; preserve this behavior. If scores tie at that precision, prefer the **lower resolution** for lower cost. Save the resolution decision before starting E3. Describe close scores as uncertain single-run differences, not statistical proof.

### E3: balancing at the selected resolution

Keep raw images, `R_star`, architecture, seed, batch size, augmentation, optimizer, and stopping procedure fixed.

| Order | Run key | Loss | Train sampler |
|---:|---|---|---|
| Reuse | `E2_<R_star>_weighted_s42` | Existing weighted cross-entropy | Standard shuffle |
| 4 | `E3_<R_star>_no_weights_s42` | Unweighted cross-entropy | Standard shuffle |
| 5 | `E3_<R_star>_oversampling_s42` | Unweighted cross-entropy | Train-only inverse-frequency sampling with replacement |

Reuse the matching E2 checkpoint/results for E3's weighted comparator. There are **five distinct full training runs**, not six, fifteen, or a 3×3 grid. A report can show the weighted comparator in both tables, but must label it as the same run rather than a new independent observation.

**Critical API behavior:** in the shared function, `class_weights=None` means **use `CLASS_WEIGHTS`**. To disable weighting without changing `train_model`, pass:

```python
class_weights=torch.ones(5, dtype=torch.float32, device=DEVICE)
```

An all-ones vector gives ordinary unweighted cross-entropy under this implementation. Pass it for **both** the unweighted and oversampling runs. Do not combine inverse-frequency sampling with class-weighted loss in this comparison.

### Oversampling specification

Extend/replace only the **training** loader in Josip's new files. Reuse the same dataset and transforms. Compute frequencies only from `split == "train"` and align one sample weight with every row of the reset training dataset:

```python
train_df = split_df[split_df["split"] == "train"].reset_index(drop=True)
counts = train_df["diagnosis"].value_counts().reindex(range(5))
sample_weights = train_df["diagnosis"].map(1.0 / counts).to_numpy()
sampler = torch.utils.data.WeightedRandomSampler(
    weights=torch.as_tensor(sample_weights, dtype=torch.double),
    num_samples=len(train_df),  # exactly 2615 draws per epoch
    replacement=True,
    generator=torch.Generator().manual_seed(42),
)
```

Use `sampler=sampler` and **`shuffle=False`** for that training DataLoader; PyTorch does not allow an active sampler together with shuffle. Keep `drop_last=False`, as in the baseline. Keep the validation and test DataLoaders unchanged and unbalanced.

This creates approximately equal expected class proportions, not exactly equal counts in every epoch or batch. Some common-class images will not be drawn in an epoch and minority images may appear more than once, with the usual random augmentation. Keeping **2,615 draws per epoch** preserves the number of training batches/optimizer updates relative to the other methods. Do not expand an epoch to five times the majority-class count. See [PyTorch's sampler documentation](https://docs.pytorch.org/docs/2.7/data.html#torch.utils.data.WeightedRandomSampler).

Check weight alignment, positivity, counts, and the sampler's configured length before the full run. If inspecting a sampled class histogram during preflight, use a throwaway generator/sampler and recreate the actual seed-42 sampler afterward. Do not consume the real run's RNG state in diagnostic cells.

Select the balancing method by validation QWK after all three alternatives are available. For an exact four-decimal tie, retain weighted loss first, then unweighted loss, then oversampling. Always report the actual scores and the tie rather than claiming a unique winner.

## 8. Validation, test use, and interpretation

### During experiment selection

- Use training data for gradient updates and training class counts only.
- Use validation data for checkpoint selection, early stopping, `R_star`, and the final balancing choice.
- Do not evaluate test data during the resolution/balancing search and then tune from its scores.
- Store the selected run keys, validation scores, selection rules, and decision timestamp in the detailed results file.

### Final reporting phase

After the resolution and balancing choices are frozen, load each of the **five best-validation checkpoints** and evaluate each on the held-out project test partition once for the comparison tables. The weighted E3 comparator uses its already evaluated E2 run; do not test it again under a second identity. Evaluating the fixed comparison set in this final phase does not make the test set a selection set. Do not change settings or add runs because test ranking differs.

The existing E0/E1 test results are already public to the team. Acknowledge this historical visibility; do not claim the entire project test set has never been inspected.

Report these metrics per configuration:

- **QWK**, using the shared `compute_metrics` function.
- **Macro-F1**, using the same function.
- **Referral sensitivity**, with the exact existing rule: true and predicted labels **≥ 2** are positive. Keep this threshold fixed; do not introduce a probability threshold search.
- Per-class precision/recall/F1 and support, with labels in order `[0, 1, 2, 3, 4]`.
- A raw and/or row-normalized confusion matrix with clear class labels.
- Epochs run, best epoch, training time, common batch size, and peak CUDA memory if available.
- Optional useful addition: referral specificity at the same fixed label threshold, stored under a new English key.

Keep metrics in the shared summary on a **0–1 scale**, rounded as in E0. Do not write `87.32` into `referral_sens` when the expected value is `0.8732`.

For interpretation, compare 0↔1 and 2↔3 errors, minority-class recall, missed referrals, false referrals, and quality-versus-runtime. Weighted and unweighted loss curves are not on an equivalent scale; a lower loss across different loss definitions does not establish a better model.

This is a **single-seed, sequential study**. Do not manufacture standard deviations, show `± 0.0000` as measured uncertainty, claim statistical significance, or present the reused run as a replicate. The experiment does not measure all resolution–balancing interactions and does not prove that `R_star` is optimal under every balancing method.

## 9. Artifacts, progress saving, and restart behavior

Suggested outputs, all with Josip-specific names:

```text
06_kod_2_E2_E3.ipynb
run_E2_E3.py                         # optional new helper/runner
outputs/
  results_E2_E3.json                 # detailed progress/results journal
  results.json                       # existing shared summary; merge at the end
  E2_E3_environment.txt
  E2_E3_summary.csv
  E2_E3_summary.md
  E2_E3_selection.json               # optional if selection is recorded in the journal
  checkpoints_E2_E3/
    <run_key>_best.pt
  predictions_E2_E3/
    <run_key>_val.csv
    <run_key>_test.csv
  figures_E2_E3/
    <run_key>_learning_curves.png
    <run_key>_confusion_matrix.png
    E2_resolution_comparison.png
    E3_balancing_comparison.png
```

Checkpoint paths can use the existing function without editing it: create `outputs/checkpoints_E2_E3/` first and pass `run_name=f"checkpoints_E2_E3/{run_key}"`. It writes to `OUT_DIR / f"{run_name}_best.pt"`.

The detailed journal should contain:

- A schema version and protocol/configuration metadata, including source commit, fixed-split hash, raw image source, seed, batch size, precision, workers, seeding behavior, weights, package versions, and GPU.
- One record per unique run key, with `experiment`, `arch`, `img_size`, `preprocessing: "none"`, `balancing`, `seed`, and all settings required to distinguish configurations.
- An explicit status such as `running`, `trained`, `complete`, or `failed`; do not infer completion from a checkpoint file alone.
- History arrays (`train_loss`, `val_loss`, `val_qwk`), `epochs_run`, `best_epoch`, `best_val_qwk`, validation metrics, checkpoint path, timing, and prediction paths.
- Test metrics initially absent or `null`, populated only in the final reporting phase.
- The frozen resolution and balancing decisions, with selected comparator/run identities.

Use predictions with explicit **`id_code`, true label, and predicted label**, preserving partition order; class probabilities are optional. This prevents later confusion about ordering and supports recomputing metrics without retraining.

Save completed training/validation records **immediately after every run**, and save each final test result immediately after evaluation. Write JSON atomically using a temporary file in the same directory and `os.replace` so interruption does not destroy the last valid journal. Keep failure details and partial work distinguishable from measured completed runs.

On rerun, skip a configuration only if its recorded settings and split hash match and its required checkpoint/history/predictions are present and valid. If only a trained record exists, continue its pending evaluation; do not retrain unnecessarily. Do not skip solely because a dictionary key exists. Do not reuse stale files under changed settings.

The common best checkpoint contains model weights only. **It is not a full training-resume checkpoint.** If a run is interrupted before training completes, starting a new optimizer/scheduler from those weights is not an exact continuation. Either restart that single run from the agreed initialization while retaining/labeling partial artifacts, or implement an additional separate resume checkpoint that saves model/optimizer/scheduler state, completed epoch, best score/patience state, history, and RNG/generator states without changing the training algorithm. Do not label an approximate restart as identical continuation. Exact mid-epoch resume is unnecessary for this deadline; resume support at epoch boundaries is sufficient if implemented.

## 10. Merging into `outputs/results.json`

After final evaluation, **read the current shared file and merge**, preserving E0 and any new teammate entries. Do not start from a hard-coded dictionary copied from this plan. Re-read the destination before saving, check key collisions, and use an atomic write.

Each of the five unique runs gets a flat entry compatible with the original format. Required existing-style fields are:

```text
arch, img_size, preprocessing, qwk, f1_macro, referral_sens, best_val_qwk
```

Here `qwk`, `f1_macro`, and `referral_sens` are **test** metrics, while `best_val_qwk` is the checkpoint-selection validation score. Keep actual validation metrics and history in the detailed journal. Add English metadata such as `experiment`, `seed`, `balancing`, `batch_size`, `epochs_run`, `best_epoch`, and `minutes` if useful.

Implementation outline, where every value comes from an actual completed run:

```python
shared = json.loads(results_path.read_text(encoding="utf-8")) if results_path.exists() else {}
entry = {
    "arch": "resnet18",
    "img_size": run["img_size"],
    "preprocessing": "none",
    **run["test"],
    "best_val_qwk": run["best_val_qwk"],
    "experiment": run["experiment"],
    "seed": 42,
    "balancing": run["balancing"],
    "batch_size": run["batch_size"],
}
# Validate collision/provenance before assigning; never overwrite another run silently.
shared[run_key] = entry
# Atomically save shared, preserving every unrelated entry.
```

Use balancing values consistently: `"weighted"`, `"none"`, `"oversampling"`. Do not place an invented aggregate mean in a field that otherwise represents an individual run. No dummy/null test scores go into the shared summary. The reused weighted E3 comparator needs no second trained-result entry; reference the selected E2 key in the E3 report.

If the time budget ends before all five runs finish, publish only genuine completed metrics and explicitly list what remains incomplete. Never populate missing cells with E0 scores or anticipated improvements.

## 11. Time management and checks appropriate to this task

Before the full queue, measure a small number of GPU training steps at the selected batch size, including the shared second forward pass, and time image loading sufficiently to make the estimate useful. Reset all affected state afterward. Estimate the three E2 runs plus two runs at the likely selected resolution with a **15-epoch upper bound**; early stopping may shorten actual time.

Execution priority is the matrix order: E2-224, E2-384, E2-512, freeze `R_star`, E3 unweighted, E3 oversampling, freeze balancing, final test/reporting phase. Save progress continuously. Do not train multiple full jobs at once on the same GTX 1070. Close/release only this task's unused models and references between runs.

If the measured schedule will miss Josip's deadline, report the concrete estimate promptly. Keep completed work and continue independent preparation/reporting where useful. Do not silently drop 512, omit oversampling, reduce the shared epoch/scheduler budget, change architecture, or run on CPU to make the checklist appear complete. Any revised scientific scope should be explicit.

Meaningful verification is sufficient; avoid a large test framework that consumes the day's budget. Check:

1. Data/split invariants, image decoding, and transform output shapes.
2. Actual CUDA forward/backward/optimizer behavior and stable common batch memory.
3. Fresh identical seeded initialization across configurations, independent of sampler diagnostics.
4. Correct all-ones loss for both unweighted alternatives and train-only sampler weight alignment/length.
5. Unique checkpoint paths and correct best-checkpoint reload.
6. Metric recomputation from saved predictions and consistency with journal/shared JSON.
7. Preserved E0/teammate entries, unchanged split/original notebooks, and absence of credentials/dataset/checkpoints from staged files.
8. A clear final comparison table, figures, selected configuration, and honest single-seed limitations.

## 12. Git handling and completion checklist

The repository's `.gitignore` ignores the whole `outputs/` directory. Existing `outputs/results.json` and `outputs/split.csv` are already tracked, so their changes appear normally, but **new result artifacts are ignored** even if useful. Do not change `.gitignore` just to make the entire directory visible. If publishing experiment outputs is requested, explicitly stage only the intended small files with `git add -f`, and inspect the staged diff and file list. Never force-add the entire `outputs/` directory.

The current request explicitly authorizes committing and pushing **this plan**. Keep the present commit documentation-only. On the next computer, follow Josip's continuation request for implementing, running, and publishing experiment work; do not assume this plan-only push authorizes an unattended push of future results. Use normal non-forced pushes and preserve remote work.

Completion of the experiment task means:

- [ ] A verified CUDA environment on the GTX 1070 and accessible original images.
- [ ] A new, runnable Josip notebook/runner, with the common procedure and documented loader additions.
- [ ] The exact fixed split and untouched original notebooks/saved outputs.
- [ ] Three completed E2 runs with seed 42 and one common batch size.
- [ ] A validation-only resolution decision saved before E3.
- [ ] Two additional completed E3 runs; the weighted comparator is reused honestly.
- [ ] A validation-only balancing decision saved before final testing.
- [ ] Final metrics for the five unique checkpoints, prediction files, histories, and appropriately named figures.
- [ ] Compatible English entries merged into `outputs/results.json`, preserving E0 and teammates' entries.
- [ ] A concise report/table explaining resolution, balancing, runtime, important errors, and single-seed limitations.
- [ ] A handoff to Andrej containing the selected resolution/balancing, raw-image source, seed, batch size, weights/sampler, checkpoint identity, and validation score.
- [ ] Git changes reviewed and published only within the user's requested scope; no large data or checkpoints committed.

## 13. Remaining questions: ask only when needed

The scientific choices are settled. The next Codex should investigate locally before asking Josip anything already answerable from the computer or repository.

The remaining practical unknowns are:

1. Whether the APTOS images are already on the GPU computer, and their path. If absent, Josip may need to authenticate/accept Kaggle competition terms.
2. The GPU computer's OS, driver, Python/CUDA environment, available disk, and stable batch size. Inspect and smoke-test these.
3. The actual remaining wall-clock budget when execution starts. The original end-of-day target must not be assumed to reset just because the handoff is opened later.

Do not ask again whether to use three seeds, crop/CLAHE, another architecture, or a full resolution-by-balancing grid. The agreed default is the five-run, raw-image, seed-42 plan above.
