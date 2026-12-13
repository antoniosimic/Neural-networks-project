# Neural networks project – Tim 06

Projekt iz kolegija **Neuronske mreže**: automatska procjena stupnja **dijabetičke retinopatije (DR)** iz fundus snimki mrežnice.

**Tim:** Antonio Šimić (voditelj), Jakov Malić, Josip Gregorić, Andrej Pavić

## Skup podataka

[APTOS 2019 Blindness Detection (Kaggle)](https://www.kaggle.com/competitions/aptos2019-blindness-detection/data)

- 3662 označene slike (`train.csv`), 1928 neoznačenih (`test.csv`, ne koristi se), ~10 GB
- 5 klasa (`diagnosis`): 0 – No DR, 1 – Mild, 2 – Moderate, 3 – Severe, 4 – Proliferative DR
- Izražen disbalans klasa (No DR 49.3 % naspram Severe 5.3 %)
- Podjela train / val / test = 2615 / 523 / 524 (`outputs/split.csv`), stratificirana po klasi i grupirana po
  duplikatima (perceptualni hash), tako da ista snimka nikad nije u dva skupa

Podaci nisu dio repozitorija.

## Struktura

```
06_kod_1.ipynb           analiza podataka i podjela (2. termin) -> outputs/split.csv
preprocess.py            offline predobrada slika -> data/prep/<varijanta>/
common.py                zajednička infrastruktura svih eksperimenata
06_kod_2_E0.ipynb        E0  osnovna linija i procjena šuma (3 seeda)
06_kod_2_E1.ipynb        E1  predobrada slike
06_kod_2_E2_E3.ipynb     E2  rezolucija · E3 disbalans klasa
06_kod_2_E4_E5.ipynb     E4  formulacija zadatka · E5 arhitektura
rezultati_prva_verzija.md  rezultati prve verzije eksperimenata (za usporedbu)
izvjestaji/              predani izvještaji
data/                    skup podataka (lokalno, nije na gitu)
  train_images/          izvorne snimke
  prep/                  predobrađene snimke 512x512 (generira preprocess.py)
outputs/
  split.csv              podjela train/val/test
  runs/<ime>.json        rezultat svakog pokretanja: postavke, povijest po epohama, metrike, predikcije
  figures/               grafovi
  E0..E5_summary.csv     sažeci po eksperimentu
  checkpoints/           težine modela (lokalno, ne commitati)
```

## Pokretanje

### 1. Okruženje
Python 3.12 i PyTorch s CUDA podrškom (testirano: torch 2.14 + CUDA 12.6, GTX 1660 Ti 6 GB, Windows 10).

```bash
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu126
pip install numpy pandas matplotlib seaborn opencv-python pillow imagehash tqdm scikit-learn jupyter ipywidgets kaggle
```

### 2. Podaci
Potreban je Kaggle račun, prihvaćena pravila natjecanja i API token u `~/.kaggle/kaggle.json`
(ili ručno preuzimanje sa stranice natjecanja: *Data → Download All*).

```bash
kaggle competitions download -c aptos2019-blindness-detection
unzip -q aptos2019-blindness-detection.zip -d data      # PowerShell: Expand-Archive ... -DestinationPath data
```

Rezultat: `data/train.csv` i `data/train_images/*.png`.

### 3. Predobrada (jednom, ~nekoliko minuta)

```bash
python preprocess.py --workers 8
```

Za svaku sliku stvara 5 varijanti u `data/prep/` (512×512): `original`, `crop`, `crop_he`, `crop_clahe`, `crop_ben`.
Redoslijed je obrezivanje crnog ruba → smanjenje na 512×512 → pojačavanje kontrasta, kako bi parametri
predobrade djelovali jednako na snimke svih rezolucija. Postojeće slike se preskaču.

### 4. Eksperimenti – bilježnice redom
Iz korijena repozitorija pokrenuti redom (`jupyter notebook`, pa *Run All*):

1. `06_kod_2_E0.ipynb`
2. `06_kod_2_E1.ipynb`
3. `06_kod_2_E2_E3.ipynb`
4. `06_kod_2_E4_E5.ipynb`

Redoslijed je bitan: svaki eksperiment koristi postavu odabranu u prethodnima i rezultate E0 (prag šuma).
Gotova pokretanja spremaju se u `outputs/runs/` i pri ponovnom pokretanju samo se učitavaju, pa se bilježnica
smije prekinuti i nastaviti. Za ponovno treniranje obrisati odgovarajući JSON ili pozvati `run(cfg, force=True)`.

Ukupno 13 treniranja, ~70 minuta na GTX 1660 Ti (224 px ~4 min, 384 px ~9 min, 512 px ~17 min).

## Kako su eksperimenti postavljeni

### Zajednička infrastruktura (`common.py`)
Svaka bilježnica poziva `C.run(C.Config(...))` i mijenja samo polje koje eksperiment ispituje:

| Polje | Zadano | Mijenja |
|---|---|---|
| `variant` | `original` | E1 |
| `img_size` | 224 | E2 |
| `balancing` | `weighted` | E3 (`none`, `oversampling`) |
| `formulation` | `classification` | E4 (`ordinal`) |
| `arch` | `resnet18` | E5 (`efficientnet_b0`) |
| `seed` | 42 | E0 (42, 43, 44) |

Zajedničko svim pokretanjima: ImageNet predtrenirana mreža s novim izlaznim slojem (svi slojevi se treniraju),
augmentacija (vodoravno/okomito zrcaljenje, ColorJitter), Adam lr 1e-4, batch 32, 15 epoha s cosine
rasporedom stope učenja, bez early stoppinga, odabir epohe s najvećim val QWK. Težine klasa `N / (5·n_c)`
računaju se iz trening skupa. Na 512 px batch se zbog GPU memorije dijeli na 2 × 16 (gradijentna akumulacija).

**Metrike:** QWK (glavna), točnost, makro-F1, osjetljivost i specifičnost upućivanja (stupanj ≥ 2), matrica zabune.

### Pravilo odluke
Odluke se donose **isključivo na val skupu**; test se samo izvještava. E0 se pokreće s 3 seeda, a dvostruka
standardna devijacija val QWK između seedova (**0.013**) služi kao prag: promjenu u odnosu na dosadašnju
postavu prihvaćamo samo ako poboljša val QWK za više od praga (`common.select`). Ostali eksperimenti koriste seed 42.

## Rezultati (3. termin)

| Eksp. | Pitanje | val QWK po kandidatu | Odluka |
|---|---|---|---|
| E0 | osnovna linija | 0.897 ± 0.007 (test 0.866 ± 0.011) | prag 0.013 |
| E1 | predobrada | original 0.905 · crop 0.903 · Ben Graham 0.902 · CLAHE 0.899 · HE 0.888 | original |
| E2 | rezolucija | 224 px 0.905 · 384 px 0.910 · 512 px 0.917 | 224 px |
| E3 | disbalans | težine 0.905 · bez korekcije 0.907 · oversampling 0.903 | težine |
| E4 | formulacija | klasifikacija 0.905 · ordinalna regresija **0.919** | ordinalna |
| E5 | arhitektura | ResNet-18 **0.919** · EfficientNet-B0 0.901 | ResNet-18 |

**Konačna postava:** izvorne slike, 224 px, otežani gubitak, ordinalna formulacija, ResNet-18 –
val QWK 0.919, test QWK 0.871, osjetljivost upućivanja 0.86, specifičnost 0.96.

Glavni nalazi:
- predobrada ne pomaže predtreniranoj mreži s augmentacijom boje, a globalno izjednačavanje histograma šteti;
- veća rezolucija pokazuje dosljedan, ali (uz jedan seed) nepotvrđen trend poboljšanja;
- bez težina klasa model gotovo ne prepoznaje Severe, što se jedva vidi u QWK – metrika je slabo osjetljiva na rijetke klase;
- ordinalna formulacija smanjuje greške za dva ili više stupnja na račun grešaka za jedan stupanj.

Detaljni rezultati, grafovi i interpretacija nalaze se u bilježnicama i u `outputs/`.

## Napredak

| Termin | Tema | Materijali |
|---|---|---|
| 2. | Podaci i literatura | [`izvjestaji/06_izvjestaj_1.pdf`](izvjestaji/06_izvjestaj_1.pdf), `06_kod_1.ipynb` |
| 3. | Eksperimenti | `06_kod_2_E0.ipynb` … `06_kod_2_E4_E5.ipynb`, `common.py`, `preprocess.py` |

## Napomene
- **Windows:** DataLoader koristi 4 workera; ako se pojavi greška `DataLoader worker exited unexpectedly`,
  restartati kernel ili postaviti `num_workers=0` u `Config`.
- **GPU memorija:** `common.py` ograničava PyTorch na 85 % memorije GPU-a, pa se pri nedostatku memorije
  javlja `CUDA out of memory` (umjesto višestruko sporijeg prelaska u sistemski RAM); tada povećati `accum_steps`.
- **Reproducibilnost:** trening je seedan (model, miješanje podataka, augmentacija), ali zbog nedeterminističkih
  CUDA operacija rezultati na drugom GPU-u mogu se neznatno razlikovati.
