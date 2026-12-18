# Rebuilding the 22-trait dataset

Run these scripts from the repository root on a compute host. Use Python 3.10+, NumPy and pandas. Wheat needs PyArrow. The released `datasets/<crop>/samples.csv` fixes the material order. Each phenotype table starts with `index0,ID`. Each subsequent column is the arithmetic mean of observed plots for a trait in one environment. Missing measurements remain blank. Columns without observations are omitted. The supplied weather tables also define the environment inventory.

| Crop | Traits in output order | Trait–environment columns |
| --- | --- | ---: |
| maize | ASI, DTA, DTS, EH, ERN, KN, TKW, PH | 72 |
| faba | flowering_time, plant_height_at_maturity, pod_length, seed_yield | 33 |
| apple | Fruit_number, Color_over, Sugar | 54 |
| rice | GY, PH, DTF, PHR | 38 |
| wheat | heading, height_final, yield | 21 |

## Commands

Point `RAW` to a local folder with one subfolder per crop. Use a separate destination with enough space for dense SNP matrices. Repeating a command replaces its generated files.

```bash
RAW="$HOME/gear-inputs"
OUT="$HOME/gear-rebuilt"
python preprocessing/rebuild_maize.py --raw "$RAW/maize" --output "$OUT/maize"
for crop in faba apple rice wheat
do
  python preprocessing/rebuild_phenotypes.py "$crop" --raw "$RAW/$crop" --output "$OUT/$crop"
done
```

Use the released daily tables directly or rebuild `weather.csv` with the following commands. The two POWER workflows read cached files named `<environment>.json` from the chosen raw folder. Add `--fetch-power` for those crops to request and cache missing NASA POWER responses using the locations and inclusive windows in [weather_windows.json](weather_windows.json). A new request can yield revisions to historical data.

For an archival reconstruction the faba reader prefers `ProFaba_environment_data_NASA_POWER.xlsx` (requires openpyxl), preserves the original daily rows and uses archived files under `nasa_power_extension_cache/` to complete the window. The rice reader also accepts the original site-wide POWER responses under `raw_json/UEPL_19961029_20200515.json` and `raw_json/UEPF_19961029_20200515.json`. The command checks the physical units before deriving rice features. If these original inputs are unavailable, use the supplied tables to recover the exact study weather values.

```bash
python preprocessing/rebuild_weather.py apple --raw "$RAW/apple" --output "$OUT/apple"
python preprocessing/rebuild_weather.py wheat --raw "$RAW/wheat" --output "$OUT/wheat"
python preprocessing/rebuild_weather.py faba --raw "$RAW/faba" --output "$OUT/faba" --fetch-power
python preprocessing/rebuild_weather.py rice --raw "$RAW/rice" --output "$OUT/rice" --fetch-power
```

To regenerate genotypes, run only the crop commands for which you have the source markers and permission to use them.

```bash
for crop in maize faba apple rice wheat
do
  python preprocessing/build_genotypes.py "$crop" --raw "$RAW/$crop" --output "$OUT/$crop/genotypes"
done
```

Each view folder contains `final_model_input.npy`, Unicode `samples.npy`, `selected_snps.csv` and matrix metadata. The final rows follow the study index. Position thinning uses 25 kb spacing up to 40,000 markers. The variance view retains at most 80,000. The original unsupervised marker selection uses the matched genotype cohort across folds.

## Input files and crop-specific steps

* **Maize** uses `traits_ori_full`, `11Env_meta_table` and `11Envs_envParas_DAP150` from the [NAM data release](https://github.com/LTibbs/MaizeNAMplasticity/tree/953649cb5f389685e0ecb84a0d5b5f87b52f26ea/data). The script verifies the joint digest of all 5,036 ordered IDs. Only the genotype command requires `ZeaGBSv27_publicSamples_imputedV5_AGPv4-181023.vcf.gz`.
* **Faba bean** uses `final_profaba_db.txt` and `ProFaba_chrAll_QUAL20_MQ20_2snp_miss20_het0.1_maf0.05_SNPnames.vcf.gz` from [ProFaba](https://doi.org/10.5281/zenodo.13908861). The original daily records were extended to 150 days. The POWER reconstruction uses the same windows and estimates daily minimum temperature as twice the mean minus the maximum.
* **Apple** uses `Pheno_raw.xlsx`, `Weather_raw.xlsx` and the three `SNPs_final_2022` PLINK files with extensions `.bed`, `.bim`, `.fam` from [REFPOP](https://doi.org/10.5281/zenodo.14191209). Genotype QC also reads the phenotype workbook to identify materials. Sample and SNP missingness limits are 10% and 5%, with a minimum minor allele frequency of 5%. Weather uses days 1–365. Precipitation is a zero placeholder and water balance is a proxy.
* **Rice** uses `Phenotypes.txt`, `Trials.txt`, `GenomicInformation.txt` and `SNPs.txt` from [INIA](https://doi.org/10.5061/dryad.x69p8czn8). Plot records join trials by year, trial and location. Harvest year, site and exact original sowing date define each 150-day window. The genotype reader validates 61,260 SNPs and the published dosage strings.
* **Wheat** uses all [FIP1](https://huggingface.co/datasets/mikeboss/FIP1) Parquet shards in the same raw folder. The genotype step requires populated biallelic markers and matching metadata. Hourly weather is summarized by day from sowing, retaining 150 days. The original Parquet revision is unknown.

The non-apple marker readers use a 1% minimum minor allele frequency, a nominal 20% maximum missing fraction and mean imputation. Marker ranking ties and source revisions can affect rebuilt matrices. Verify IDs, marker order and numerical values before substituting regenerated inputs.
