"""
Offline predobrada slika za E1 (usporedba predobrada).

Iz data/train_images/ generira 5 varijanti, svaku u svoju mapu:

    data/prep/original/      samo resize
    data/prep/crop/          obrezivanje crnog ruba + resize
    data/prep/crop_he/       crop + resize + Histogram Equalization
    data/prep/crop_clahe/    crop + resize + CLAHE
    data/prep/crop_ben/      crop + resize + Ben Graham

Funkcije i parametri preuzeti su nepromijenjeni iz 06_kod_1.ipynb (ćelija s predobradom).

Redoslijed je  crop -> resize na SIZE x SIZE -> poboljšanje kontrasta.
Poboljšanje kontrasta radi se NAKON svođenja na istu veličinu kako bi parametri
(sigma=10 kod Bena, tile=8 kod CLAHE) imali isti učinak na svakoj slici, neovisno
o rezoluciji izvornika (izvornici su od ~640 do ~3200 px širine).

Slike se spremaju u 512x512 (trening je na 224, a 512 omogućuje ponovnu upotrebu u E2).

Pokretanje (iz korijena repozitorija):
    python preprocess.py
    python preprocess.py --size 512 --workers 8

Već postojeće slike se preskaču, pa se skripta može prekinuti i ponovno pokrenuti.
"""
import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import cv2
import numpy as np
from tqdm import tqdm


# ---------------------------------------------------------------- funkcije iz 06_kod_1
def crop_black(img, tol=10):
    gray = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)
    m = gray > tol
    if not m.any():
        return img
    ys, xs = np.where(m)
    return img[ys.min():ys.max() + 1, xs.min():xs.max() + 1]


def hist_eq(img):
    ycc = cv2.cvtColor(img, cv2.COLOR_RGB2YCrCb)
    ycc[..., 0] = cv2.equalizeHist(ycc[..., 0])
    return cv2.cvtColor(ycc, cv2.COLOR_YCrCb2RGB)


def clahe(img, clip=2.0, tile=8):
    lab = cv2.cvtColor(img, cv2.COLOR_RGB2LAB)
    lab[..., 0] = cv2.createCLAHE(clipLimit=clip, tileGridSize=(tile, tile)).apply(lab[..., 0])
    return cv2.cvtColor(lab, cv2.COLOR_LAB2RGB)


def ben_graham(img, sigma=10):
    return cv2.addWeighted(img, 4, cv2.GaussianBlur(img, (0, 0), sigma), -4, 128)


# ---------------------------------------------------------------- pipeline
VARIANTS = ["original", "crop", "crop_he", "crop_clahe", "crop_ben"]


def resize(img, size):
    # INTER_AREA je preporučena interpolacija za smanjivanje
    return cv2.resize(img, (size, size), interpolation=cv2.INTER_AREA)


def make_variants(img, size):
    """img: RGB uint8 -> dict {varijanta: RGB uint8 size x size}"""
    cropped = resize(crop_black(img), size)
    return {
        "original":   resize(img, size),
        "crop":       cropped,
        "crop_he":    hist_eq(cropped),
        "crop_clahe": clahe(cropped),
        "crop_ben":   ben_graham(cropped),
    }


def process_one(args):
    src, dst_root, size = args
    targets = {v: dst_root / v / src.name for v in VARIANTS}
    if all(p.exists() for p in targets.values()):
        return "skip"
    bgr = cv2.imread(str(src), cv2.IMREAD_COLOR)
    if bgr is None:
        return f"ERROR {src.name}"
    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    for v, out in make_variants(rgb, size).items():
        cv2.imwrite(str(targets[v]), cv2.cvtColor(out, cv2.COLOR_RGB2BGR))
    return "ok"


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--src", default="data/train_images")
    ap.add_argument("--dst", default="data/prep")
    ap.add_argument("--size", type=int, default=512)
    ap.add_argument("--workers", type=int, default=4)
    a = ap.parse_args()

    src, dst = Path(a.src), Path(a.dst)
    files = sorted(src.glob("*.png"))
    if not files:
        raise FileNotFoundError(f"Nema .png slika u {src.resolve()}")
    for v in VARIANTS:
        (dst / v).mkdir(parents=True, exist_ok=True)

    print(f"{len(files)} slika  ->  {dst.resolve()}  ({a.size}x{a.size}, {len(VARIANTS)} varijanti)")
    jobs = [(f, dst, a.size) for f in files]
    with ProcessPoolExecutor(max_workers=a.workers) as ex:
        status = list(tqdm(ex.map(process_one, jobs, chunksize=16), total=len(jobs)))

    errors = [s for s in status if s.startswith("ERROR")]
    print(f"gotovo: {status.count('ok')} obrađeno, {status.count('skip')} preskočeno, {len(errors)} grešaka")
    for e in errors:
        print(" ", e)
    for v in VARIANTS:
        print(f"  {v:11s} {len(list((dst / v).glob('*.png')))} slika")


if __name__ == "__main__":   # nužno na Windowsu zbog multiprocessinga
    main()
