# GEAR-Net

Genomic prediction for unseen genotypes (M1) and unseen environments (M2) across five crops. This private research repository contains the **22 selected crop–trait pairs**, their preprocessing workflows and the GEAR-Net frozen v1 model components.

[Datasets](datasets/) · [Traits and units](datasets/traits.csv) · [Preprocessing](preprocessing/README.md) · [Model code](model/README.md) · [Data sources](datasets/ATTRIBUTION.md)

| Crop | Trait codes | Materials | Environments | Position SNPs | Marker SNPs |
| --- | --- | ---: | ---: | ---: | ---: |
| [Maize](datasets/maize/) | DTA, DTS, PH, EH, ASI, ERN, KN, TKW | 5,036 | 11 | 24,583 | 80,000 |
| [Faba bean](datasets/faba/) | FT, PL, PHM, SY | 222 | 12 | 28,931 | 80,000 |
| [Apple](datasets/apple/) | FSC, FN, SC | 534 | 25 | 17,458 | 80,000 |
| [Wheat](datasets/wheat/) | HD, FH, GY | 312 | 7 | 9,314 | 18,845 |
| [Rice](datasets/rice/) | PH, DTF, GY, PHR | 449 | 10 | 8,114 | 42,708 |

## Data layout

Each crop directory contains a material index (`samples.csv`), aligned phenotype means (`phenotypes.csv`), daily model inputs (`weather.csv`) and two filtered SNP views under `genotypes/`. The SNP views can overlap. Their counts must not be added.

- Read `ID` as text and keep `index0` in ascending order. The 6,553 material rows contain 348,534 observed genotype–environment means. Empty cells represent missing measurements.
- The [task index](datasets/tasks.csv) maps each of the 218 nonempty phenotype columns to a trait and an environment. It distinguishes 215 M2 targets from three wheat columns retained for source history. The wheat environment FPWW024 has four observed materials per trait. Preserve its records when constructing the permitted source set.
- [M1 folds](datasets/splits/m1.csv) assign each material to fit, validation or test for each fold. [M2 splits](datasets/splits/m2.csv) list three inner validation environments per target. Exclude both the outer and held environment from the inner fit across all traits.
- Each SNP manifest specifies the sample file checksum, the annotation table and the marker ranges for lossless float32 blocks. Each block stores markers by materials. [The loader](model/genotypes.py) checks the hashes and returns materials by markers.

## Quick start

Use a Linux compute host with Python 3.12. Select a PyTorch build compatible with the host.

```sh
python -m venv .venv
. .venv/bin/activate
python -m pip install -r requirements.txt
python -B datasets/check.py
python -B -m model.genotypes
python -B -m model.smoke_test
```

The first check inspects phenotype tables and split membership. The second validates all ten genotype views one block at a time. The last uses eight synthetic materials. See the [preprocessing guide](preprocessing/README.md) and [model interfaces](model/README.md) for reconstruction and training.

## Scope and rights

This panel was selected after inspecting the study results. Task indices are local to each crop and were renumbered for this subset. Rebuilding a shared model with fewer outputs may change its predictions. Exact retraining equivalence to the original experiments has not been established.

The original software is under review. All rights are reserved. The [data providers’ terms and credits](datasets/ATTRIBUTION.md) apply independently. Keep the repository private while redistribution rights remain unconfirmed.
