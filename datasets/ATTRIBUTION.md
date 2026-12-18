# Data sources and attribution

**Private research review only.** Keep this repository and its history private. The data providers retain their own terms. The software license does not grant redistribution rights for these data.

The [trait list](traits.csv) contains exactly 22 crop–trait pairs. The [task index](tasks.csv) maps the 218 observed phenotype columns to traits and environments. See the [cohort counts](cohorts.csv) and [source manifest](sources.json) for sample counts, upstream files and available checksums.

| Crop | Selected traits | SNPs by position | SNPs by variance |
| --- | --- | ---: | ---: |
| [Maize](maize/) | DTA, DTS, PH, EH, ASI, ERN, KN, TKW | 24,583 | 80,000 |
| [Faba bean](faba/) | FT, PL, PHM, SY | 28,931 | 80,000 |
| [Apple](apple/) | FSC, FN, SC | 17,458 | 80,000 |
| [Wheat](wheat/) | HD, FH, GY | 9,314 | 18,845 |
| [Rice](rice/) | PH, DTF, GY, PHR | 8,114 | 42,708 |

Each crop directory contains `samples.csv` with zero-based material indices and normalized IDs, `phenotypes.csv` with P0 replicate means in the same order, and `weather.csv` with daily model inputs. The two processed SNP views are packaged in each crop’s `genotypes/` folder via direct upload from the research server. A local copy of the CSV files may omit those matrices. Position-based and variance-ranked views can share markers. Their counts should be reported separately.

## Maize

Laura E. Tibbs-Cortes, Tingting Guo, Carson M. Andorf, Xianran Li and Jianming Yu (2024). [*Comprehensive identification of genomic and environmental determinants of phenotypic plasticity in maize*](https://doi.org/10.1101/gr.279027.124).

We aligned [the authors’ NAM tables](https://github.com/LTibbs/MaizeNAMplasticity/tree/953649cb5f389685e0ecb84a0d5b5f87b52f26ea/data) to [Panzea ZeaGBS v2.7](https://cbsusrv04.tc.cornell.edu/users/panzea/download.aspx?filegroupid=4) imputed V5 genotypes in AGPv4 coordinates. See [Glaubitz et al.](https://doi.org/10.1371/journal.pone.0090346) for the genotyping pipeline. The [phenotype table](maize/phenotypes.csv) contains means for eight traits from 5,036 matched materials. The [weather table](maize/weather.csv) retains 150 days per environment. The authors describe [Panzea phenotypes](https://www.panzea.org/phenotypes), [NOAA GHCN](https://www.ncei.noaa.gov/pub/data/ghcn/daily/by_year/) and [USGS FEWS](https://earlywarning.usgs.gov/fews/product/81) as source data.

The article carries [CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/). Redistribution rights for the individual-level source tables, weather and SNP views remain unconfirmed.

## Apple

Michaela Jung, Carles Quesada-Traver, Morgane Roth, Maria Jose Aranzana, Hélène Muranty, Marijn Rymenants, Walter Guerra, Elias Holzknecht, Nicole Pradas, Lidia Lozano, Frédérique Didelot, François Laurens, Steven Yates, Bruno Studer, Giovanni AL Broggini, Andrea Patocchi (2024). [*Phenotypic, weather, soil, and imputed genomic data for the apple REFPOP*](https://doi.org/10.5281/zenodo.14191209). Zenodo record 14191209.

Five locations over 2018–2022. We averaged replicate measurements by genotype and environment. We summarized hourly weather by day of year, retained days 1–365, interpolated gaps, set the missing precipitation channel to zero and derived proxy features.

See the [associated study](https://doi.org/10.1093/hr/uhae319). The [sample order](apple/samples.csv) and processed SNP views in `apple/genotypes/` derive from this crop’s [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/legalcode) source.

- [apple/phenotypes.csv](apple/phenotypes.csv) — [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/legalcode)
- [apple/weather.csv](apple/weather.csv) — [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/legalcode)

## Faba bean

Elesandro Bornhofen, Troels W. Mouritzen, Sheila Alves, Thomas Ramsay Robertson-Shersby-Harvie, Cathrine Kiel Skovbjerg, Alex Windhorst, Hailin Zhang, Thilani B. Jayakody, Jean-Bernard Magnin-Robert, Grégoire Aubert, Matthieu Floriot, Camille Guiziou, Olaf Sass, Gregor Welna, Ignacio Solís, Linda K. Nielsen, Natalia Gutiérrez, Murukarthick Jayakodi, Frederick L. Stoddard, Donal Martin O'Sullivan, Ana M. Torres, Wolfgang Link, Nadim Tayeh, Luc Janss, Stig U. Andersen (2024). [*Genotypic and phenotypic data for the ProFaba diverse panel of faba bean accessions*](https://doi.org/10.5281/zenodo.13908861). Zenodo v1, record 13908861.

We standardized identifiers and trait names, retained 222 VCF-matched accessions and averaged available scores per accession, trial and trait. Weather comes from NASA POWER. We extended short windows to 150 days and estimated daily minimum temperature from the mean and maximum.

See the [associated study](https://doi.org/10.1186/s13059-026-04181-0). The [sample order](faba/samples.csv) and processed SNP views in `faba/genotypes/` derive from this crop’s [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/legalcode) source.

- [faba/phenotypes.csv](faba/phenotypes.csv) — [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/legalcode)
- [faba/weather.csv](faba/weather.csv) — [NASA POWER](#nasa-power) with environment labels from the crop dataset

## Rice

Inés Rebollo, Sheila Scheffel, Pedro Blanco, Federico Molina, Sebastián Martínez, Gonzalo Carracelas, Fernando Pérez de Vida, Juan E. Rosas (2023). [*Instituto Nacional de Investigación Agropecuaria (INIA) Rice Breeding Program Historical Dataset*](https://doi.org/10.5061/dryad.x69p8czn8). Dryad version 5, ID 248051.

The [INIA README](https://doi.org/10.5061/dryad.x69p8czn8) invites researchers planning reuse to contact the authors about possible collaboration. This is a courtesy request.

We selected 449 Tropical Japonica lines, grouped by harvest year, site and exact sowing date and averaged available plot observations. We aligned 150 days of NASA POWER weather from each sowing date and computed derived weather features.

See the [associated study](https://doi.org/10.1002/csc2.20955). The [sample order](rice/samples.csv) and processed SNP views in `rice/genotypes/` derive from this crop’s [CC0 1.0](https://creativecommons.org/publicdomain/zero/1.0/legalcode) source.

- [rice/phenotypes.csv](rice/phenotypes.csv) — [CC0 1.0](https://creativecommons.org/publicdomain/zero/1.0/legalcode)
- [rice/weather.csv](rice/weather.csv) — [NASA POWER](#nasa-power) with environment labels from the crop dataset

## Wheat

Mike Boss, Lukas Roth, Norbert Kirchgessner (2024). [*FIP 1.0 data*](https://doi.org/10.3929/ethz-b-000697773). FIP 1.0, mikeboss/FIP1 Parquet distribution, exact snapshot unknown.

The [original ETH deposit](https://doi.org/10.3929/ethz-b-000697773) is marked [CC0 1.0](https://creativecommons.org/publicdomain/zero/1.0/). For the Parquet files used here, the archived dataset card lists [*The FIP 1.0 Data Set: Highly Resolved Annotated Image Time Series of 4,000 Wheat Plots Grown in Six Years*](https://huggingface.co/datasets/mikeboss/FIP1/blob/main/README.md) under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). It includes environmental data, phenotypes and anonymized genotype identifiers. We credit the three curators above and retain the distribution’s attribution terms.

We retained the 312 marker-matched anonymized IDs, averaged raw endpoints by experiment and ID, and aggregated hourly weather to daily features for the first 150 days from sowing. No confidential breeding-panel marker data are included.

See the [associated study](https://doi.org/10.1093/gigascience/giaf051). The [sample order](wheat/samples.csv) and processed SNP views in `wheat/genotypes/` derive from this crop’s [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) source.

- [wheat/phenotypes.csv](wheat/phenotypes.csv) — [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)
- [wheat/weather.csv](wheat/weather.csv) — [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)

## NASA POWER

The faba bean and rice daily series use the NASA Langley Research Center Prediction Of Worldwide Energy Resources (POWER) Project, funded by NASA’s Earth Science Division. We used the [Daily Point API](https://power.larc.nasa.gov/docs/services/api/temporal/daily/). The original API version and access dates are unavailable. The [weather windows](weather_windows.json) give observation dates, locations and parameters.

The [POWER listing and terms](https://registry.opendata.aws/nasa-power/) state that use, access and download are unrestricted and request citation. The [POWER referencing guide](https://power.larc.nasa.gov/docs/referencing/) also requests notification when data are redistributed to other researchers. Credit POWER separately from the crop data providers. Retain the original service version and access date for any new extraction.
