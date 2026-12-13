# Rezultati prve verzije eksperimenata (stanje na commitu `cc40278`)

Zapis rezultata koje je tim dobio prije ponovnog pokretanja cijelog procesa (E0 → E5) sa zajedničkim
`common.py`. Služi samo za usporedbu. Kod i izlazi prve verzije uklonjeni su iz radne mape, ali ostaju
u git povijesti – sve je dostupno na commitu **`cc40278`** (npr. `git checkout cc40278 -- run_E2_E3.py`):

| Eksperiment | Autor | Kod (@ `cc40278`) | Izlazi (@ `cc40278`) |
|---|---|---|---|
| E0 | Antonio Šimić | `06_kod_2.ipynb` | `outputs/results.json`, `outputs/E0_*.png` |
| E1 | Jakov Malić | `06_kod_2_E1.ipynb` | bili samo lokalno (brojke su u tablici ispod) |
| E2, E3 | Josip Gregorić | `run_E2_E3.py`, `e2_e3_shared.py`, `report_E2_E3.py`, `run_E2_E3_crop.py`, `06_kod_2_E2_E3.ipynb` | `outputs/results_E2_E3.json`, `outputs/E2_E3_summary.md`, `outputs/E2_E3_crop/`, `outputs/figures_E2_E3/`, `outputs/predictions_E2_E3/` |
| E4, E5 | Andrej Pavić | `06_kod_2_E4_E5.ipynb` | `outputs/E4_E5_summary.md`, `outputs/E4_E5/`, `outputs/figures_E4_E5/` |

## Zajednička postava prve verzije
ResNet-18 (ImageNet), originalne PNG snimke (resize u torchvisionu, osim E1 koji čita `data/prep/`),
otežani CE s težinama `[0.41, 1.98, 0.73, 3.79, 2.49]` (izračunate na cijelom skupu), Adam lr 1e-4,
batch 32, cosine kroz 15 epoha, **early stopping patience 4**, **dva forward prolaza po batchu**,
**jedan seed (42)**, odabir checkpointa po val QWK.

## Rezultati

| Eksp. | Pokretanje | Ulaz | px | Uređaj | Epoha (najb.) | val QWK | test QWK | test F1 | ref. sens. | ref. spec. |
|---|---|---|---|---|---|---|---|---|---|---|
| E0 | E0 | original | 224 | Mac (MPS) | 14 (10) | 0.8866 | 0.8706 | 0.6725 | 0.8732 | 0.9646 |
| E1 | original | prep/original | 224 | GTX 1660 Ti | 6 (2) | 0.8722 | 0.8278 | 0.6022 | 0.8263 | – |
| E1 | crop | prep/crop | 224 | GTX 1660 Ti | 15 (12) | 0.9076 | 0.8597 | 0.6150 | 0.8779 | – |
| E1 | crop + HE | prep/crop_he | 224 | GTX 1660 Ti | 9 (5) | 0.8884 | 0.8389 | 0.5822 | 0.8967 | – |
| E1 | crop + CLAHE | prep/crop_clahe | 224 | GTX 1660 Ti | 15 (15) | 0.8967 | 0.8722 | 0.6382 | 0.8873 | – |
| E1 | crop + Ben Graham | prep/crop_ben | 224 | GTX 1660 Ti | 14 (10) | 0.9058 | 0.8665 | 0.6253 | 0.8685 | – |
| E2 | E2_224_weighted | original | 224 | GTX 1070 | 10 (6) | 0.8757 | 0.8416 | 0.6168 | 0.8169 | 0.9775 |
| E2 | E2_384_weighted | original | 384 | GTX 1070 | 10 (6) | 0.9081 | 0.8708 | 0.6469 | 0.8732 | 0.9678 |
| E2 | E2_512_weighted | original | 512 | GTX 1070 | 13 (9) | **0.9140** | 0.8664 | 0.6590 | 0.8404 | 0.9743 |
| E2+ | E2_512_weighted_crop | crop (prije resizea) | 512 | GTX 1070 | 10 (6) | 0.9007 | – | – | – | – |
| E3 | E3_512_no_weights | original | 512 | GTX 1070 | 10 (6) | 0.9000 | 0.8749 | 0.6664 | 0.9108 | 0.9486 |
| E3 | E3_512_oversampling | original | 512 | GTX 1070 | 9 (5) | 0.9102 | 0.8547 | 0.6525 | 0.8779 | 0.9614 |
| E4 | E4_224_ordinal | original | 224 | Mac (MPS) | 12 (8) | **0.9154** | 0.8791 | 0.6277 | 0.8967 | 0.9550 |
| E5 | E5_224_efficientnet_b0 | original | 224 | Mac (MPS) | 6 (2) | 0.8731 | 0.8241 | 0.5803 | 0.7746 | 0.9807 |

## Odluke donesene u prvoj verziji
- **E2:** odabrano 512 px (najveći val QWK; 512 vodi pred 384 za 0.0059).
- **E3:** zadržan otežani gubitak (weighted vodi pred oversamplingom za 0.0038).
- **E2+ (crop na 512 px):** crop nije pomogao (−0.0133 val QWK).
- **E4:** ordinalna regresija dala je najveći val QWK (0.9154) i manje grešaka za ≥ 2 stupnja (30 → 23 na testu).
- **E5:** EfficientNet-B0 lošiji od ResNet-18 (test QWK −0.0465), uz 64 % manje parametara.

## Napomene za usporedbu s ponovljenim procesom
- Tri pokretanja iste postave (ResNet-18, 224 px, original, weighted) – E0, E1 original i E2_224 – dala su
  val QWK 0.8722–0.8866 i test QWK 0.8278–0.8706; razlike između eksperimenata manje od toga nisu pouzdane.
- E1 original i E5 zaustavljeni su early stoppingom u 6. epohi nakon slučajnog skoka val QWK u 2. epohi.
- E2–E3 nisu koristili predobradu iz E1, a E4–E5 nisu koristili rezoluciju odabranu u E2 (svi su
  uspoređivani izravno s E0).
