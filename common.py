"""
Zajednička infrastruktura za sve eksperimente (E0–E5), Tim 06.

Svaka bilježnica 06_kod_2_E*.ipynb uvozi ovaj modul i poziva `run(Config(...))`,
mijenjajući samo polja konfiguracije koja eksperiment ispituje. Tako svi eksperimenti
dijele isti kod za podatke, model, trening, odabir modela, metrike i spremanje.

Tijek jednog pokretanja (`run`):
    seed -> loaderi nad data/prep/<variant> -> ImageNet model s novim izlaznim slojem
    -> trening `epochs` epoha (Adam + cosine LR) -> checkpoint s najvećim val QWK
    -> evaluacija val i test -> outputs/runs/<name>.json

Ulazne slike čita iz data/prep/<variant>/ (512x512, generira preprocess.py), a
transformacije ih svode na `img_size`.

Odabir modela: trenira se cijeli cosine raspored (bez early stoppinga, jer je val QWK na
523 slike šumovit pa bi jedan slučajan skok mogao prerano zaustaviti trening) i uzima se
epoha s najvećim val QWK. Testni skup ne sudjeluje ni u jednoj odluci.
"""
from __future__ import annotations

import gc
import json
import platform
import random
import time
from dataclasses import asdict, dataclass
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
import torchvision.models as models
import torchvision.transforms as T
from PIL import Image
from sklearn.metrics import cohen_kappa_score, confusion_matrix, f1_score
from torch.utils.data import DataLoader, Dataset, WeightedRandomSampler
from tqdm.auto import tqdm

# ------------------------------------------------------------------ putanje i konstante
ROOT      = Path(__file__).resolve().parent
PREP_DIR  = ROOT / "data" / "prep"
SPLIT_CSV = ROOT / "outputs" / "split.csv"
RUNS_DIR  = ROOT / "outputs" / "runs"          # rezultati (JSON) – idu na git
CKPT_DIR  = ROOT / "outputs" / "checkpoints"   # težine modela – ne idu na git
FIG_DIR   = ROOT / "outputs" / "figures"
for _d in (RUNS_DIR, CKPT_DIR, FIG_DIR):
    _d.mkdir(parents=True, exist_ok=True)

NUM_CLASSES   = 5
CLASS_NAMES   = ["No DR", "Mild", "Moderate", "Severe", "Prolif."]
SPLIT_SIZES   = {"train": 2615, "val": 523, "test": 524}
IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD  = [0.229, 0.224, 0.225]
METRICS       = ["qwk", "accuracy", "f1_macro", "referral_sens", "referral_spec"]

DEVICE = torch.device("cuda" if torch.cuda.is_available() else
                      "mps" if torch.backends.mps.is_available() else "cpu")
torch.backends.cudnn.deterministic = True
torch.backends.cudnn.benchmark = False
if DEVICE.type == "cuda":
    # Na Windowsu driver kod pune GPU memorije tiho prelazi na sistemski RAM (višestruko sporije).
    # Ograničenjem PyTorch umjesto toga javi "CUDA out of memory", pa se odmah vidi da treba accum_steps.
    torch.cuda.set_per_process_memory_fraction(0.85)


# ------------------------------------------------------------------ konfiguracija
@dataclass
class Config:
    name: str                              # jedinstveno ime pokretanja, npr. "E0_s42"
    seed: int = 42
    variant: str = "original"              # mapa u data/prep/: original | crop | crop_he | crop_clahe | crop_ben
    img_size: int = 224                    # rezolucija ulaza u mrežu
    arch: str = "resnet18"                 # resnet18 | efficientnet_b0
    formulation: str = "classification"    # classification (5 izlaza, CE) | ordinal (4 praga, BCE)
    balancing: str = "weighted"            # weighted (težine u gubitku) | none | oversampling
    epochs: int = 15
    lr: float = 1e-4
    batch_size: int = 32
    patience: int | None = None            # None = bez early stoppinga (cijeli cosine raspored)
    num_workers: int = 4
    accum_steps: int = 1                   # batch_size se dijeli na accum_steps manjih batcheva čiji se
                                           # gradijenti zbrajaju (manje GPU memorije za veće rezolucije)


# ------------------------------------------------------------------ pomoćno
def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def seed_worker(worker_id: int) -> None:
    s = torch.initial_seed() % 2**32
    random.seed(s)
    np.random.seed(s)


def env_info() -> dict:
    return {
        "python": platform.python_version(),
        "torch": torch.__version__,
        "device": DEVICE.type,
        "gpu": torch.cuda.get_device_name(0) if DEVICE.type == "cuda" else None,
    }


# ------------------------------------------------------------------ podaci
def load_split() -> pd.DataFrame:
    """Podjela train/val/test, stratificirana po klasi i grupirana po duplikatima."""
    df = pd.read_csv(SPLIT_CSV, dtype={"id_code": str})
    sizes = df.split.value_counts().to_dict()
    if sizes != SPLIT_SIZES:
        raise ValueError(f"Neočekivana podjela {sizes}, očekivano {SPLIT_SIZES}")
    if df.groupby("dup_group").split.nunique().max() > 1:
        raise ValueError("Grupa duplikata pojavljuje se u više skupova (curenje).")
    return df


def class_weights(train_df: pd.DataFrame) -> torch.Tensor:
    """w_c = N / (K * n_c) – obrnuto proporcionalno učestalosti, samo iz trening skupa."""
    counts = train_df.diagnosis.value_counts().reindex(range(NUM_CLASSES)).to_numpy()
    w = len(train_df) / (NUM_CLASSES * counts)
    return torch.tensor(w, dtype=torch.float32)


def get_transforms(train: bool, img_size: int) -> T.Compose:
    if train:
        return T.Compose([
            T.Resize((img_size, img_size)),
            T.RandomHorizontalFlip(),
            T.RandomVerticalFlip(),
            T.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.1),
            T.ToTensor(),
            T.Normalize(IMAGENET_MEAN, IMAGENET_STD),
        ])
    return T.Compose([
        T.Resize((img_size, img_size)),
        T.ToTensor(),
        T.Normalize(IMAGENET_MEAN, IMAGENET_STD),
    ])


class APTOSDataset(Dataset):
    def __init__(self, df: pd.DataFrame, img_dir: Path, transform):
        self.ids = df.id_code.tolist()
        self.labels = df.diagnosis.astype(int).tolist()
        self.img_dir = Path(img_dir)
        self.transform = transform

    def __len__(self):
        return len(self.ids)

    def __getitem__(self, i):
        with Image.open(self.img_dir / f"{self.ids[i]}.png") as im:
            img = im.convert("RGB")
        return self.transform(img), self.labels[i]


def image_dir(variant: str) -> Path:
    d = PREP_DIR / variant
    n = len(list(d.glob("*.png"))) if d.is_dir() else 0
    if n != sum(SPLIT_SIZES.values()):
        raise FileNotFoundError(f"{d}: {n} slika – pokreni najprije `python preprocess.py`")
    return d


def make_loaders(cfg: Config, split_df: pd.DataFrame) -> dict:
    img_dir = image_dir(cfg.variant)
    if cfg.batch_size % cfg.accum_steps:
        raise ValueError("batch_size mora biti djeljiv s accum_steps")
    micro = cfg.batch_size // cfg.accum_steps
    loaders = {}
    for part in ["train", "val", "test"]:
        sub = split_df[split_df.split == part].reset_index(drop=True)
        train = part == "train"
        ds = APTOSDataset(sub, img_dir, get_transforms(train, cfg.img_size))
        gen = torch.Generator().manual_seed(cfg.seed)
        sampler, shuffle = None, train
        if train and cfg.balancing == "oversampling":
            freq = sub.diagnosis.map(sub.diagnosis.value_counts()).to_numpy()
            sampler = WeightedRandomSampler(torch.as_tensor(1.0 / freq, dtype=torch.double),
                                            num_samples=len(sub), replacement=True, generator=gen)
            shuffle = False
        # train i val se čitaju svake epohe -> workeri ostaju živi; test se čita jednom, bez
        # workera (na Windowsu je svaki worker zaseban proces, pa previše njih iscrpi RAM)
        workers = 0 if part == "test" else cfg.num_workers
        loaders[part] = DataLoader(
            ds, batch_size=micro, shuffle=shuffle, sampler=sampler, generator=gen,
            num_workers=workers, worker_init_fn=seed_worker,
            persistent_workers=workers > 0, pin_memory=DEVICE.type == "cuda",
        )
    return loaders


# ------------------------------------------------------------------ model i gubitak
def n_outputs(formulation: str) -> int:
    return {"classification": NUM_CLASSES, "ordinal": NUM_CLASSES - 1}[formulation]


def build_model(arch: str, num_outputs: int) -> nn.Module:
    """ImageNet predtrenirana mreža s novim završnim slojem; svi slojevi se treniraju."""
    if arch == "resnet18":
        m = models.resnet18(weights="IMAGENET1K_V1")
        m.fc = nn.Linear(m.fc.in_features, num_outputs)
    elif arch == "efficientnet_b0":
        m = models.efficientnet_b0(weights="IMAGENET1K_V1")
        m.classifier[1] = nn.Linear(m.classifier[1].in_features, num_outputs)
    else:
        raise ValueError(f"Nepoznata arhitektura: {arch}")
    return m.to(DEVICE)


def ordinal_targets(labels: torch.Tensor) -> torch.Tensor:
    """stupanj y -> [y>0, y>1, y>2, y>3], npr. 2 -> [1, 1, 0, 0]"""
    return (labels[:, None] > torch.arange(NUM_CLASSES - 1, device=labels.device)).float()


def make_criterion(cfg: Config, weights: torch.Tensor):
    """Težine klasa samo kod balancing='weighted' (oversampling i none koriste neotežan gubitak)."""
    w = weights.to(DEVICE) if cfg.balancing == "weighted" else None
    if cfg.formulation == "classification":
        return nn.CrossEntropyLoss(weight=w)

    def ordinal_loss(out, labels):
        per_img = F.binary_cross_entropy_with_logits(out, ordinal_targets(labels),
                                                     reduction="none").mean(dim=1)
        if w is None:
            return per_img.mean()
        wi = w[labels]
        return (wi * per_img).sum() / wi.sum()   # isto normiranje kao otežani CE
    return ordinal_loss


def predict(out: torch.Tensor, formulation: str) -> torch.Tensor:
    if formulation == "ordinal":
        return (out.sigmoid() >= 0.5).sum(dim=1)   # broj prijeđenih pragova
    return out.argmax(dim=1)


# ------------------------------------------------------------------ metrike
def compute_metrics(y_true, y_pred) -> dict:
    y_true, y_pred = np.asarray(y_true), np.asarray(y_pred)
    ref_t, ref_p = y_true >= 2, y_pred >= 2          # referral: stupanj >= 2 (Moderate+)
    tp, fn = (ref_t & ref_p).sum(), (ref_t & ~ref_p).sum()
    tn, fp = (~ref_t & ~ref_p).sum(), (~ref_t & ref_p).sum()
    qwk = cohen_kappa_score(y_true, y_pred, weights="quadratic")
    return {
        "qwk":           round(float(np.nan_to_num(qwk)), 4),
        "accuracy":      round(float((y_true == y_pred).mean()), 4),
        "f1_macro":      round(float(f1_score(y_true, y_pred, labels=range(NUM_CLASSES),
                                              average="macro", zero_division=0)), 4),
        "referral_sens": round(float(tp / max(tp + fn, 1)), 4),
        "referral_spec": round(float(tn / max(tn + fp, 1)), 4),
        "confusion_matrix": confusion_matrix(y_true, y_pred, labels=range(NUM_CLASSES)).tolist(),
    }


# ------------------------------------------------------------------ trening
def train_one_epoch(model, loader, criterion, optimizer, formulation, accum_steps=1):
    model.train()
    total, ys, ps = 0.0, [], []
    optimizer.zero_grad(set_to_none=True)
    for step, (imgs, labels) in enumerate(tqdm(loader, leave=False, desc="train"), start=1):
        imgs, labels = imgs.to(DEVICE, non_blocking=True), labels.to(DEVICE, non_blocking=True)
        out = model(imgs)
        loss = criterion(out, labels)
        (loss / accum_steps).backward()          # gradijenti se zbrajaju kroz accum_steps batcheva
        if step % accum_steps == 0 or step == len(loader):
            optimizer.step()
            optimizer.zero_grad(set_to_none=True)
        total += loss.item() * len(labels)
        ys.append(labels.cpu())
        ps.append(predict(out.detach(), formulation).cpu())
    return total / len(loader.dataset), torch.cat(ys).numpy(), torch.cat(ps).numpy()


@torch.no_grad()
def evaluate(model, loader, criterion, formulation):
    model.eval()
    total, ys, ps = 0.0, [], []
    for imgs, labels in loader:
        imgs, labels = imgs.to(DEVICE, non_blocking=True), labels.to(DEVICE, non_blocking=True)
        out = model(imgs)
        total += criterion(out, labels).item() * len(labels)
        ys.append(labels.cpu())
        ps.append(predict(out, formulation).cpu())
    return total / len(loader.dataset), torch.cat(ys).numpy(), torch.cat(ps).numpy()


def run(cfg: Config, force: bool = False) -> dict:
    """Trenira i evaluira jednu konfiguraciju. Gotova pokretanja učitava iz outputs/runs/."""
    record_path = RUNS_DIR / f"{cfg.name}.json"
    if record_path.exists() and not force:
        rec = json.loads(record_path.read_text(encoding="utf-8"))
        # polja dodana kasnije (npr. accum_steps) u starijim zapisima imaju zadanu vrijednost
        saved = {**asdict(Config(name=cfg.name)), **rec["config"]}
        if saved != asdict(cfg):
            raise ValueError(f"{cfg.name}: spremljeno pokretanje ima drukčiju konfiguraciju "
                             f"({rec['config']}). Promijeni ime ili pozovi run(cfg, force=True).")
        print(f"{cfg.name}: već gotovo (val QWK {rec['val']['qwk']:.4f}) – učitano iz {record_path.name}")
        return rec

    print(f"\n===== {cfg.name} =====  {asdict(cfg)}")
    split_df = load_split()
    set_seed(cfg.seed)
    weights   = class_weights(split_df[split_df.split == "train"])
    loaders   = make_loaders(cfg, split_df)
    model     = build_model(cfg.arch, n_outputs(cfg.formulation))
    criterion = make_criterion(cfg, weights)
    optimizer = optim.Adam(model.parameters(), lr=cfg.lr)
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=cfg.epochs)
    ckpt      = CKPT_DIR / f"{cfg.name}.pt"

    hist = {k: [] for k in ["lr", "train_loss", "train_qwk", "val_loss", "val_qwk", "seconds"]}
    best_qwk, best_epoch, since_best = -np.inf, 0, 0
    t_start = time.time()
    for epoch in range(1, cfg.epochs + 1):
        t0 = time.time()
        lr = optimizer.param_groups[0]["lr"]
        tr_loss, y_tr, p_tr = train_one_epoch(model, loaders["train"], criterion, optimizer,
                                              cfg.formulation, cfg.accum_steps)
        va_loss, y_va, p_va = evaluate(model, loaders["val"], criterion, cfg.formulation)
        scheduler.step()
        tr_qwk = compute_metrics(y_tr, p_tr)["qwk"]
        va_qwk = compute_metrics(y_va, p_va)["qwk"]
        for k, v in zip(hist, [lr, tr_loss, tr_qwk, va_loss, va_qwk, time.time() - t0]):
            hist[k].append(round(float(v), 8))

        mark = ""
        if va_qwk > best_qwk:                    # strogo veće: kod izjednačenja ostaje ranija epoha
            best_qwk, best_epoch, since_best = va_qwk, epoch, 0
            torch.save(model.state_dict(), ckpt)
            mark = "  *"
        else:
            since_best += 1
        print(f"ep {epoch:02d}/{cfg.epochs}  lr={lr:.1e}  train loss={tr_loss:.4f} qwk={tr_qwk:.4f}  "
              f"val loss={va_loss:.4f} qwk={va_qwk:.4f}  ({hist['seconds'][-1]:.0f}s){mark}")
        if cfg.patience is not None and since_best >= cfg.patience:
            print(f"  early stop u epohi {epoch}")
            break

    del loaders["train"]                         # ugasi train workere prije završne evaluacije
    gc.collect()
    model.load_state_dict(torch.load(ckpt, map_location=DEVICE, weights_only=True))
    _, y_va, p_va = evaluate(model, loaders["val"], criterion, cfg.formulation)
    _, y_te, p_te = evaluate(model, loaders["test"], criterion, cfg.formulation)
    rec = {
        "config": asdict(cfg),
        "env": env_info(),
        "class_weights": [round(float(x), 4) for x in weights],
        "best_epoch": best_epoch,
        "epochs_run": len(hist["val_qwk"]),
        "minutes": round((time.time() - t_start) / 60, 1),
        "history": hist,
        "val": compute_metrics(y_va, p_va),
        "test": compute_metrics(y_te, p_te),
        "val_pred": p_va.tolist(),      # redoslijed = redoslijed u split.csv
        "test_pred": p_te.tolist(),
    }
    if abs(rec["val"]["qwk"] - best_qwk) > 1e-4:
        print(f"  UPOZORENJE: ponovljena evaluacija daje val QWK {rec['val']['qwk']} umjesto {best_qwk}")
    tmp = record_path.with_suffix(".tmp")
    tmp.write_text(json.dumps(rec, indent=1), encoding="utf-8")
    tmp.replace(record_path)
    print(f"{cfg.name}: najbolja epoha {best_epoch}, val QWK {rec['val']['qwk']:.4f}, "
          f"test QWK {rec['test']['qwk']:.4f}  ({rec['minutes']} min)")

    del model, loaders                           # ugasi i val workere prije sljedećeg pokretanja
    gc.collect()
    if DEVICE.type == "cuda":
        torch.cuda.empty_cache()
    return rec


# ------------------------------------------------------------------ analiza
def runs_table(records: list[dict]) -> pd.DataFrame:
    """Jedan redak po pokretanju."""
    rows = []
    for r in records:
        c = r["config"]
        row = {k: c[k] for k in ["name", "seed", "variant", "img_size", "arch", "formulation", "balancing"]}
        row.update(best_epoch=r["best_epoch"], epochs_run=r["epochs_run"], minutes=r["minutes"])
        for part in ["val", "test"]:
            row.update({f"{part}_{m}": r[part][m] for m in METRICS})
        rows.append(row)
    return pd.DataFrame(rows)


def summarize(table: pd.DataFrame, by, metrics=("val_qwk", "test_qwk", "test_f1_macro",
                                                 "test_referral_sens", "test_referral_spec")):
    """mean ± std po grupi (npr. po varijanti), preko seedova."""
    g = table.groupby(by, sort=False)[list(metrics)]
    mean, std = g.mean(), g.std().fillna(0)
    pretty = mean.apply(lambda s: s.map("{:.4f}".format)) + " ± " + std.apply(lambda s: s.map("{:.4f}".format))
    pretty.insert(0, "n_seeds", g.size())
    return pretty, mean, std


def noise_threshold(seeds=(42, 43, 44)) -> float:
    """Prag pouzdane razlike: 2·std val QWK između seedova E0."""
    recs = [run(Config(name=f"E0_s{s}", seed=s)) for s in seeds]
    return 2 * float(np.std([r["val"]["qwk"] for r in recs], ddof=1))


def select(records: dict, incumbent: str, noise: float) -> str:
    """
    Pravilo odluke za sve eksperimente: promjenu u odnosu na dosadašnju postavu (`incumbent`)
    prihvaćamo samo ako poboljša val QWK za više od praga `noise`. Ako to vrijedi za više
    kandidata, uzima se onaj s najvećim val QWK. Inače ostaje dosadašnja postava.
    """
    base = records[incumbent]["val"]["qwk"]
    better = {k: r["val"]["qwk"] for k, r in records.items()
              if k != incumbent and r["val"]["qwk"] - base > noise}
    return max(better, key=better.get) if better else incumbent


def recall_table(records: dict, part: str = "test") -> pd.DataFrame:
    """Odziv po klasi za svaki zapis. records: {oznaka: zapis}"""
    return pd.DataFrame({
        k: np.diag(cm) / cm.sum(axis=1)
        for k, r in records.items() for cm in [np.array(r[part]["confusion_matrix"])]
    }, index=CLASS_NAMES).T.round(3)


def plot_histories(records: list[dict], label, title: str, path: Path | None = None):
    """Krivulje učenja; `label(record) -> str` određuje legendu."""
    fig, axes = plt.subplots(1, 3, figsize=(16, 4))
    for i, r in enumerate(records):
        h, col = r["history"], f"C{i % 10}"
        ep = range(1, len(h["val_qwk"]) + 1)
        axes[0].plot(ep, h["train_loss"], color=col, ls="--", alpha=0.6)
        axes[0].plot(ep, h["val_loss"], color=col, label=label(r))
        axes[1].plot(ep, h["train_qwk"], color=col, ls="--", alpha=0.6)
        axes[1].plot(ep, h["val_qwk"], color=col, label=label(r))
        axes[1].plot(r["best_epoch"], h["val_qwk"][r["best_epoch"] - 1], "o", color=col)
        axes[2].plot(ep, h["lr"], color=col)
    axes[0].set_title("gubitak (puna = val, isprekidana = train)")
    axes[1].set_title("QWK (puna = val, isprekidana = train; točka = odabrana epoha)")
    axes[2].set_title("stopa učenja")
    for ax in axes:
        ax.set_xlabel("epoha"); ax.grid(alpha=0.3)
    axes[1].legend(fontsize=8)
    fig.suptitle(title)
    plt.tight_layout()
    if path:
        plt.savefig(path, dpi=120)
    plt.show()


def plot_confusion(groups: dict[str, list[dict]], part: str = "test", path: Path | None = None):
    """Matrice zabune zbrojene preko seedova, normirane po retku. groups: {naslov: [zapisi]}"""
    fig, axes = plt.subplots(1, len(groups), figsize=(6 * len(groups), 5), squeeze=False)
    for ax, (title, recs) in zip(axes[0], groups.items()):
        cm = np.sum([r[part]["confusion_matrix"] for r in recs], axis=0)
        cmn = cm / cm.sum(axis=1, keepdims=True)
        ax.imshow(cmn, cmap="Blues", vmin=0, vmax=1)
        for i in range(NUM_CLASSES):
            for j in range(NUM_CLASSES):
                ax.text(j, i, f"{cm[i, j]}\n{cmn[i, j]:.0%}", ha="center", va="center", fontsize=8,
                        color="white" if cmn[i, j] > 0.55 else "black")
        ax.set_xticks(range(NUM_CLASSES), CLASS_NAMES, rotation=45, ha="right")
        ax.set_yticks(range(NUM_CLASSES), CLASS_NAMES)
        ax.set_xlabel("predviđeno"); ax.set_ylabel("stvarno")
        ax.set_title(f"{title} ({part}, zbroj {len(recs)} seeda)")
    plt.tight_layout()
    if path:
        plt.savefig(path, dpi=120)
    plt.show()
