# Empirical Public-Data Replication Results (`qreg-rs`)

> **Generated programmatically** on `2026-12-29T17:38:57Z` by [`examples/real_data_analysis.py`](../examples/real_data_analysis.py) invoking the compiled pure-Rust binary `qreg 0.1.0 (grid=19 quantiles, cpus=18)` on real U.S. federal agency datasets in `$REAL_DATA_DIR` (`/Volumes/T7/rust-econ-fleet/real_data`). Every estimate, standard error, test statistic, bootstrap confidence band, and solver diagnostic below is directly observed from the compiled `qreg` binary — zero synthetic or hand-transcribed figures.

---

## 1. Fleet Data Inventory & Agency Provenance

`$REAL_DATA_DIR` (`/Volumes/T7/rust-econ-fleet/real_data`) was inspected directly (`23` real public CSV files present).

- **`acs_pums_wages.csv` availability:** `NOT PRESENT` in `$REAL_DATA_DIR` on this host.
- **Selected real public datasets for `qreg-rs`:** Two complementary, high-resolution U.S. federal agency cross-sections that exercise the full `qreg-rs` econometric stack (19-quantile Frisch–Newton process, Portnoy–Koenker 1997 exact globbing at $N \ge 4{,}000$, heteroskedastic & cluster-robust Powell 1991 / Parente–Santos Silva 2016 sandwich SEs, 90–10 interquantile & joint Wald slope-equality tests, and Chernozhukov–Fernández-Val–Melly 2013 counterfactual distribution decomposition with `200` cluster-bootstrap uniform bands and KS/CMS functional tests):

| Study | Source File (`$REAL_DATA_DIR`) | Federal Agency & Public Dataset | Vintage | Raw Rows | Complete Sample ($N$) | Clusters ($G$) | Raw Size (bytes) | SHA-256 (prefix) |
| :--- | :--- | :--- | :--- | ---: | ---: | ---: | ---: | :--- |
| **Study 1** | `cdc_places_acs_real.csv` | U.S. Census Bureau (American Community Survey) via CDC PLACES SDOH | ACS 2017-2021 5-Year Estimates | `20,000` | `2,149` tracts | `106` counties | `2,737,007` | `9cc874311760e74c` |
| **Study 2 (A & B)** | `cms_hrrp_real.csv` | Centers for Medicare & Medicaid Services (CMS), Medicare Post-Acute Care and Hospice Utilization and Payment Public Use File (PAC PUF — Skilled Nursing Facilities) | FY 2024 (SNF) | `13,837` | `9,573` SNFs | `51` states+DC | `2,080,213` | `7f5a905abbe8998c` |

**Extracted working slices** are written to gitignored `benchmarks/data/*.csv` (`benchmarks/data/real_cdc_places_acs.csv`, `benchmarks/data/real_cms_snf_actual.csv`, `benchmarks/data/real_cms_snf_stdzd.csv`) and are never committed to Git.

---

## 2. Solver Numerical Diagnostics & Execution Performance

All three real-data estimations ran on the full canonical 19-quantile grid $\tau \in \{0.05, 0.10, \dots, 0.95\}$ with interior-point tolerance `1e-10`, deterministic seed `2026`, and `B = 200` cluster block bootstrap replications for CFM (2013) uniform bands and KS/CMS tests:

| Specification | $N$ | $p$ | $G$ | Globbing Used | Process (ms) | Inference (ms) | CFM + `200` Boot (ms) | Max Duality Gap | Max Primal Res. | Max Dual Res. | Crossing Obs | CFM Identity Err |
| :--- | ---: | ---: | ---: | :---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **1. ACS / CDC PLACES (`pov150`)** | `2,149` | `10` | `106` | `0/19` | `3.58` | `1.35` | `256.67` | `8.23e-11` | `3.77e-16` | `8.02e-15` | `81` (`3.77%`) | `0.00e+00` |
| **2A. CMS SNF Actual Payment** | `9,573` | `8` | `51` | `19/19` | `10.27` | `2.16` | `1084.07` | `8.23e-11` | `1.51e-16` | `1.39e-12` | `98` (`1.02%`) | `0.00e+00` |
| **2B. CMS SNF Standardized Payment** | `9,573` | `8` | `51` | `19/19` | `9.64` | `2.13` | `1081.02` | `8.69e-11` | `1.51e-16` | `9.98e-12` | `9` (`0.09%`) | `0.00e+00` |

*Note:* Portnoy–Koenker (1997) exact globbing activates automatically for $N \ge 4{,}000$ (`0/19` on Study 1 with $N = 2,149$; **`19/19`** on Studies 2A and 2B with $N = 9,573$, completing all 19 quantiles in `10.27 ms` and `9.64 ms` respectively with exact KKT duality gaps `< 1e-10`).

---

## 3. Study 1 — Neighborhood Poverty Distribution (U.S. Census ACS 2017–2021 via CDC PLACES)

### 3.1 Sample Construction & Provenance
- **Primary Source:** `cdc_places_acs_real.csv` (`20,000` long-format rows covering `2,689` distinct census tracts across `29` states; `acs_period = 2017-2021`).
- **Complete-Case Filtering:** Pivoting on `(tract_fips, state_abbr, county_fips, total_population)` and requiring all 9 ACS SDOH indicators (`POV150`, `REMNRTY`, `NOHSDP`, `UNEMP`, `HCOST`, `CROWD`, `SNGPNT`, `AGE65`, `BROAD`) plus `total_population > 0` yields **`N = 2,149` complete census tracts** nested in **`G = 106` counties** across 4 states (`AK`: 174, `AL`: 1,429, `AZ`: 545, `WV`: 1).
- **Specification:** Conditional quantile process of tract poverty rate (`pov150`, % below 150% FPL) on `p = 10` regressors (intercept + 8 socioeconomic/demographic covariates + `high_minority`), with Powell (1991) / Parente–Santos Silva (2016) standard errors clustered by county (`county_fips`).
- **CFM (2013) Group Partition:** `high_minority = 1[REMNRTY >= 35.3%]` (sample median) — Group 0 (`low_minority`, `n_0 = 1,071`) vs. Group 1 (`high_minority`, `n_1 = 1,078`).

### 3.2 Descriptive Statistics (`N = 2,149` Census Tracts)

| Variable | Description | Mean | SD | P10 | Median | P90 |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: |
| `pov150` | Residents below 150% of Federal Poverty Level (%) | `26.693` | `15.639` | `8.600` | `24.200` | `48.120` |
| `nohsdp` | Adults 25+ with no high school diploma (%) | `13.373` | `9.323` | `2.900` | `11.900` | `25.120` |
| `unemp` | Civilian labor force aged 16+ unemployed (%) | `6.171` | `5.042` | `1.200` | `4.900` | `12.600` |
| `hcost` | Housing cost-burdened households (%) | `25.103` | `11.807` | `11.780` | `22.900` | `41.700` |
| `crowd` | Crowded housing units (%) | `3.275` | `5.008` | `0.000` | `1.600` | `8.520` |
| `sngpnt` | Single-parent households (%) | `7.254` | `5.931` | `1.200` | `6.000` | `14.400` |
| `age65` | Residents aged 65 years or older (%) | `17.102` | `10.259` | `7.300` | `16.000` | `25.700` |
| `broad` | Households with no broadband internet subscription (%) | `18.465` | `13.079` | `4.300` | `15.800` | `36.140` |
| `log_pop` | Log census tract total population | `8.126` | `0.487` | `7.466` | `8.200` | `8.683` |
| `remnrty` | Racial/ethnic minority resident share (%, CFM split variable) | `41.894` | `28.566` | `8.700` | `35.300` | `88.120` |
| `high_minority` | Binary indicator: 1[REMNRTY >= sample median 35.3%] | `0.502` | `0.500` | `0.000` | `1.000` | `1.000` |

### 3.3 Quantile Process Estimates & 90–10 Interquantile Tests

Values report $\hat{\beta}(\tau)$ with county-clustered Powell (1991) SEs in parentheses (`G = 106` counties, exact KKT dual subgradient scores):

| Covariate | $\tau = 0.10$ | $\tau = 0.25$ | $\tau = 0.50$ | $\tau = 0.75$ | $\tau = 0.90$ | $\hat{\beta}(0.90) - \hat{\beta}(0.10)$ | Cluster $t$ | $p$-value |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `intercept` | `+5.5997` (`4.8207`) | `+6.7433` (`4.3527`) | `+16.5503` (`4.4297`) | `+35.7108` (`6.8934`) | `+59.7085` (`12.8477`) | `+54.1089` | `+4.11` | `7.91e-05` |
| `nohsdp` | `+0.2595` (`0.0416`) | `+0.3194` (`0.0784`) | `+0.3845` (`0.0787`) | `+0.4144` (`0.1072`) | `+0.4602` (`0.1352`) | `+0.2007` | `+1.81` | `0.0737` |
| `unemp` | `+0.3343` (`0.0534`) | `+0.4245` (`0.0498`) | `+0.4121` (`0.0795`) | `+0.4376` (`0.0867`) | `+0.4739` (`0.1131`) | `+0.1396` | `+1.36` | `0.1755` |
| `hcost` | `+0.3000` (`0.0434`) | `+0.3674` (`0.0449`) | `+0.4294` (`0.0416`) | `+0.4894` (`0.0539`) | `+0.5806` (`0.1118`) | `+0.2806` | `+2.97` | `0.0037` |
| `crowd` | `+0.1506` (`0.0929`) | `+0.0781` (`0.0907`) | `+0.0444` (`0.0588`) | `+0.0497` (`0.1175`) | `+0.2198` (`0.1462`) | `+0.0691` | `+0.39` | `0.6954` |
| `sngpnt` | `+0.3900` (`0.0590`) | `+0.4462` (`0.0710`) | `+0.5290` (`0.0769`) | `+0.4380` (`0.0721`) | `+0.2491` (`0.1655`) | `-0.1409` | `-0.91` | `0.3642` |
| `age65` | `-0.0127` (`0.0184`) | `-0.0185` (`0.0165`) | `-0.0233` (`0.0201`) | `-0.0647` (`0.0364`) | `-0.1214` (`0.0533`) | `-0.1087` | `-1.99` | `0.0488` |
| `broad` | `+0.3494` (`0.0316`) | `+0.4023` (`0.0367`) | `+0.4166` (`0.0444`) | `+0.4490` (`0.0551`) | `+0.4386` (`0.0760`) | `+0.0892` | `+1.27` | `0.2064` |
| `log_pop` | `-1.3975` (`0.5453`) | `-1.4605` (`0.5093`) | `-2.4808` (`0.5174`) | `-4.3771` (`0.7681`) | `-6.7752` (`1.4516`) | `-5.3778` | `-3.62` | `0.0005` |
| `high_minority` | `-0.4603` (`0.5512`) | `-0.7769` (`0.4841`) | `-0.0362` (`0.6079`) | `+0.5100` (`0.8913`) | `+0.6332` (`1.1739`) | `+1.0935` | `+0.97` | `0.3349` |
| *Pseudo-$R^1(\tau)$* | `0.3833` | `0.4479` | `0.4960` | `0.5125` | `0.5160` | — | — | — |
| *IP Iterations* | `15` | `14` | `12` | `13` | `14` | — | — | — |

- **Joint Wald slope-equality test ($H_0: \beta_{-0}(0.90) = \beta_{-0}(0.10)$, 9 slopes):** $\chi^2(9) = 166.80$ ($p = 2.86e-31$), $F(9, 105) = 18.53$ ($p = 4.06e-18$). Pure location-shift is decisively rejected.
- **Key distributional mechanisms:**
  - **Housing cost burden (`hcost`)** exhibits strong upper-tail amplification: its slope rises by `+0.2806` from $\tau = 0.10$ to $\tau = 0.90$ (cluster SE `0.0946`, $t = +2.97$, $p = 0.0037$).
  - **Tract population scale (`log_pop`)** sharply compresses extreme upper-tail poverty: the 90–10 slope difference is `-5.3778` (cluster SE `1.4870`, $t = -3.62$, $p = 0.0005$).
  - **Senior resident share (`age65`)** reduces upper-tail poverty dispersion (`90–10 diff = -0.1087`, $t = -1.99$, $p = 0.0488$).

### 3.4 Inference Comparison at the Median ($\tau = 0.50$, Powell Bandwidth = `2.6860`)

| Covariate | $\hat{\beta}(0.50)$ | IID SE | Powell HC SE | Powell Cluster SE | Cluster / HC Ratio |
| :--- | ---: | ---: | ---: | ---: | ---: |
| `intercept` | `+16.5503` | `3.4429` | `4.2102` | `4.4297` | `1.05×` |
| `nohsdp` | `+0.3845` | `0.0241` | `0.0317` | `0.0787` | `2.48×` |
| `unemp` | `+0.4121` | `0.0393` | `0.0568` | `0.0795` | `1.40×` |
| `hcost` | `+0.4294` | `0.0174` | `0.0240` | `0.0416` | `1.73×` |
| `crowd` | `+0.0444` | `0.0412` | `0.0494` | `0.0588` | `1.19×` |
| `sngpnt` | `+0.5290` | `0.0359` | `0.0564` | `0.0769` | `1.36×` |
| `age65` | `-0.0233` | `0.0195` | `0.0204` | `0.0201` | `0.99×` |
| `broad` | `+0.4166` | `0.0172` | `0.0228` | `0.0444` | `1.94×` |
| `log_pop` | `-2.4808` | `0.3991` | `0.4905` | `0.5174` | `1.05×` |
| `high_minority` | `-0.0362` | `0.4294` | `0.5086` | `0.6079` | `1.20×` |

County-level clustering inflates SEs relative to heteroskedastic Powell HC SEs on key spatial covariates (reflecting within-county spatial correlation across census tracts), underscoring why cluster-robust inference is essential for tract-level ACS analysis.

### 3.5 CFM (2013) Counterfactual Decomposition (`high_minority` vs. `low_minority` Tracts)

Reference group = Group 0 (`low_minority`, `n_0 = 1,071`), comparison group = Group 1 (`high_minority`, `n_1 = 1,078`), `B = 200` county-cluster block bootstrap draws. Identity `Total = Structure + Composition` holds to `0.00e+00`.

| $\tau$ | Total Effect [95% Unif. CI] | Structure Effect [95% Unif. CI] | Composition Effect [95% Unif. CI] | Spec. Error |
| ---: | ---: | ---: | ---: | ---: |
| `0.10` | `+6.802` [`+4.337`, `+9.266`] | `-0.252` [`-2.105`, `+1.601`] | `+7.054` [`+4.976`, `+9.131`] | `-1.302` |
| `0.25` | `+9.558` [`+6.455`, `+12.661`] | `+0.325` [`-1.887`, `+2.537`] | `+9.233` [`+6.674`, `+11.793`] | `-0.558` |
| `0.50` | `+12.626` [`+8.925`, `+16.327`] | `+0.457` [`-2.761`, `+3.675`] | `+12.169` [`+9.032`, `+15.306`] | `+0.674` |
| `0.75` | `+15.806` [`+11.161`, `+20.450`] | `+0.113` [`-5.044`, `+5.270`] | `+15.693` [`+11.833`, `+19.553`] | `+0.894` |
| `0.90` | `+19.122` [`+14.730`, `+23.515`] | `-0.412` [`-7.010`, `+6.185`] | `+19.534` [`+14.279`, `+24.789`] | `+0.778` |

**Functional Hypothesis Tests (Simultaneous over $\tau \in [0.05, 0.95]$):**

| Component | Null Hypothesis | KS Statistic | KS $p$-value | CMS Statistic | CMS $p$-value |
| :--- | :--- | ---: | ---: | ---: | ---: |
| `total` | `zero_effect` | `10.8071` | `0.0000` | `71.2114` | `0.0000` |
| `total` | `constant_effect` | `8.1298` | `0.0000` | `10.5152` | `0.0000` |
| `total` | `dominance_nonneg` | `0.0000` | `1.0000` | `0.0000` | `1.0000` |
| `total` | `dominance_nonpos` | `10.8071` | `0.0000` | `71.2114` | `0.0000` |
| `structure` | `zero_effect` | `0.9519` | `0.6300` | `0.1235` | `0.8250` |
| `structure` | `constant_effect` | `1.1140` | `0.4700` | `0.1164` | `0.6600` |
| `structure` | `dominance_nonneg` | `0.9519` | `0.2350` | `0.0559` | `0.3800` |
| `structure` | `dominance_nonpos` | `0.4903` | `0.5800` | `0.0676` | `0.5700` |
| `composition` | `zero_effect` | `10.5267` | `0.0000` | `91.6693` | `0.0000` |
| `composition` | `constant_effect` | `8.9243` | `0.0000` | `13.0383` | `0.0000` |
| `composition` | `dominance_nonneg` | `0.0000` | `1.0000` | `0.0000` | `1.0000` |
| `composition` | `dominance_nonpos` | `10.5267` | `0.0000` | `91.6693` | `0.0000` |

**Empirical finding:** The unconditional poverty gap between high-minority and low-minority tracts nearly triples from **`+6.802` pp** at $\tau = 0.10$ to **`+12.626` pp** at the median and **`+19.122` pp** at $\tau = 0.90$ (constant-effect rejected: KS `8.13`, $p = 0.0000$). Virtually the entire distributional gap is accounted for by **Composition** (differences in educational attainment, unemployment, housing cost burden, crowding, single-parent households, and broadband access: `+7.054` pp $\to$ `+12.169` pp $\to$ `+19.534` pp; zero-effect KS `10.53`, $p = 0.0000$), while the conditional **Structure** effect stays between `-0.412` and `+0.486` pp over $\tau \in [0.10, 0.90]$ and is statistically indistinguishable from zero across the entire distribution (zero-effect KS `0.9519`, $p = 0.6300$, CMS $p = 0.8250$).

---

## 4. Study 2 — Medicare Skilled Nursing Facility Reimbursement Distribution (CMS FY 2024 PAC PUF)

### 4.1 Sample Construction & Provenance
- **Primary Source:** `cms_hrrp_real.csv` — Centers for Medicare & Medicaid Services (CMS), Medicare Post-Acute Care and Hospice Utilization and Payment Public Use File (PAC PUF — Skilled Nursing Facilities) (`FY 2024 (SNF)`, `13,837` total rows = `1` national aggregate + `52` state/territory aggregates + `13,784` individual SNF providers). National aggregate covers `1,171,990` distinct Medicare beneficiaries, `1,586,658` stays, and `$25.45B` in FY 2024 Medicare SNF payments.
- **Complete-Case Filtering:** Restricting to `smry_ctgry = PROVIDER` with complete, strictly positive payment, stay, day, charge, and beneficiary fields drops exactly `4,211` providers where CMS suppresses `bene_dual_pct` for small dual-eligible cell sizes (dropping jurisdiction(s): `PR`), yielding **`N = 9,573` SNF providers** across all **`G = 51` U.S. jurisdictions (50 states + DC)**.
- **Two-Outcome Identification Design:**
  - **Model 2A (`log_pymt_per_stay`):** Log actual Medicare payment per stay (`tot_mdcr_pymt_amt / tot_epsd_stay_cnt`), which includes CMS area wage-index geographic adjustments.
  - **Model 2B (`log_stdzd_pymt_per_stay`):** Log geographically standardized Medicare payment per stay (`tot_mdcr_stdzd_pymt_amt / tot_epsd_stay_cnt`), where CMS removes area wage-index differentials to isolate case-mix / Patient-Driven Payment Model (PDPM) reimbursement structure.
- **CFM (2013) Group Partition:** `high_dual = 1[bene_dual_pct >= 39.0%]` (sample median dual-eligible share) — Group 0 (`low_dual`, `n_0 = 4,698`) vs. Group 1 (`high_dual`, `n_1 = 4,875`), clustered by state (`G = 51`).

### 4.2 Descriptive Statistics (`N = 9,573` SNF Providers)

| Variable | Description | Mean | SD | P10 | Median | P90 |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: |
| `log_pymt_per_stay` | Log actual Medicare payment per SNF stay | `9.557` | `0.305` | `9.224` | `9.521` | `9.961` |
| `log_stdzd_pymt_per_stay` | Log geographically standardized Medicare payment per SNF stay | `9.627` | `0.230` | `9.351` | `9.620` | `9.921` |
| `pymt_per_stay_usd` | Actual Medicare payment per SNF stay (USD) | `14874.745` | `5237.363` | `10139.092` | `13639.127` | `21178.356` |
| `stdzd_pymt_per_stay_usd` | Geographically standardized Medicare payment per stay (USD) | `15577.026` | `3634.646` | `11513.603` | `15059.079` | `20343.309` |
| `log_days_per_stay` | Log mean covered service days per stay | `3.296` | `0.250` | `2.992` | `3.295` | `3.619` |
| `bene_avg_risk_scre` | Mean beneficiary CMS-HCC risk score | `2.831` | `0.656` | `2.170` | `2.710` | `3.600` |
| `bene_avg_age` | Mean beneficiary age (years) | `78.859` | `3.762` | `74.000` | `79.000` | `83.000` |
| `log_stays` | Log total SNF episode stays (facility volume) | `4.702` | `0.726` | `3.784` | `4.663` | `5.677` |
| `stays_per_bene` | Mean stays per distinct Medicare beneficiary | `1.237` | `0.108` | `1.120` | `1.221` | `1.375` |
| `alowd_to_chrg` | Allowed-to-charged ratio (tot_alowd_amt / tot_chrg_amt) | `0.978` | `0.308` | `0.634` | `0.930` | `1.389` |
| `bene_dual_pct` | Medicare-Medicaid dual-eligible beneficiary share (%, CFM split) | `40.305` | `20.195` | `15.000` | `39.000` | `67.000` |
| `high_dual` | Binary indicator: 1[bene_dual_pct >= sample median 39.0%] | `0.509` | `0.500` | `0.000` | `1.000` | `1.000` |

### 4.3 Model 2A — Actual Medicare Payment per Stay (`log_pymt_per_stay`)

Quantile coefficients with state-clustered Powell (1991) SEs (`G = 51` states+DC; Portnoy–Koenker globbing used on `19/19` quantiles):

| Covariate | $\tau = 0.10$ | $\tau = 0.25$ | $\tau = 0.50$ | $\tau = 0.75$ | $\tau = 0.90$ | $\hat{\beta}(0.90) - \hat{\beta}(0.10)$ | Cluster $t$ | $p$-value |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `intercept` | `+6.7949` (`0.2321`) | `+6.9414` (`0.2531`) | `+6.6757` (`0.5317`) | `+6.0709` (`0.3927`) | `+6.0213` (`0.2373`) | `-0.7737` | `-2.84` | `0.0065` |
| `log_days_per_stay` | `+0.7820` (`0.0336`) | `+0.8002` (`0.0353`) | `+0.8505` (`0.0553`) | `+0.9391` (`0.0704`) | `+0.9819` (`0.0302`) | `+0.1999` | `+4.99` | `7.78e-06` |
| `bene_avg_risk_scre` | `+0.0339` (`0.0121`) | `+0.0207` (`0.0123`) | `+0.0235` (`0.0172`) | `+0.0315` (`0.0140`) | `+0.0300` (`0.0169`) | `-0.0039` | `-0.23` | `0.8154` |
| `bene_avg_age` | `-0.0019` (`0.0018`) | `-0.0039` (`0.0016`) | `-0.0033` (`0.0031`) | `-0.0004` (`0.0022`) | `+0.0000` (`0.0021`) | `+0.0019` | `+0.74` | `0.4628` |
| `log_stays` | `+0.0661` (`0.0139`) | `+0.0712` (`0.0239`) | `+0.0945` (`0.0370`) | `+0.1339` (`0.0375`) | `+0.1349` (`0.0200`) | `+0.0688` | `+3.90` | `0.0003` |
| `stays_per_bene` | `-0.2459` (`0.0539`) | `-0.2326` (`0.0564`) | `-0.2208` (`0.0644`) | `-0.2525` (`0.0893`) | `-0.2821` (`0.0630`) | `-0.0362` | `-0.59` | `0.5582` |
| `alowd_to_chrg` | `+0.0443` (`0.0220`) | `+0.0597` (`0.0183`) | `+0.0651` (`0.0242`) | `+0.0699` (`0.0218`) | `+0.0868` (`0.0248`) | `+0.0426` | `+1.39` | `0.1722` |
| `high_dual` | `-0.0043` (`0.0184`) | `+0.0061` (`0.0234`) | `+0.0261` (`0.0431`) | `+0.0840` (`0.0517`) | `+0.1229` (`0.0731`) | `+0.1272` | `+1.96` | `0.0560` |
| *Pseudo-$R^1(\tau)$* | `0.4419` | `0.4317` | `0.4246` | `0.4334` | `0.4510` | — | — | — |
| *IP Iterations* | `21` | `12` | `15` | `15` | `33` | — | — | — |

- **Joint Wald slope-equality test ($H_0: \beta_{-0}(0.90) = \beta_{-0}(0.10)$, 7 slopes):** $\chi^2(7) = 90.97$ ($p = 7.82e-17$), $F(7, 50) = 13.00$ ($p = 2.19e-09$).
- **Length-of-stay elasticity (`log_days_per_stay`)** increases by `+0.1999` between $\tau = 0.10$ and $\tau = 0.90$ (state-cluster $t = +4.99$, $p = 7.78e-06$), and **facility volume (`log_stays`)** widens upper-tail payments by `+0.0688` ($t = +3.90$, $p = 0.0003$).

**Inference Comparison at the Median ($\tau = 0.50$, Powell Bandwidth = `0.0336`):**

| Covariate | $\hat{\beta}(0.50)$ | IID SE | Powell HC SE | Powell Cluster SE | Cluster / HC Ratio |
| :--- | ---: | ---: | ---: | ---: | ---: |
| `intercept` | `+6.6757` | `0.0605` | `0.0721` | `0.5317` | `7.37×` |
| `log_days_per_stay` | `+0.8505` | `0.0077` | `0.0084` | `0.0553` | `6.59×` |
| `bene_avg_risk_scre` | `+0.0235` | `0.0034` | `0.0037` | `0.0172` | `4.66×` |
| `bene_avg_age` | `-0.0033` | `0.0006` | `0.0007` | `0.0031` | `4.24×` |
| `log_stays` | `+0.0945` | `0.0026` | `0.0034` | `0.0370` | `11.02×` |
| `stays_per_bene` | `-0.2208` | `0.0178` | `0.0195` | `0.0644` | `3.31×` |
| `alowd_to_chrg` | `+0.0651` | `0.0060` | `0.0073` | `0.0242` | `3.30×` |
| `high_dual` | `+0.0261` | `0.0046` | `0.0051` | `0.0431` | `8.46×` |

**CFM (2013) Counterfactual Decomposition — Actual Payment (`high_dual` vs. `low_dual` SNFs, `B = 200` state-cluster draws):**

| $\tau$ | Total Effect [95% Unif. CI] | Structure Effect [95% Unif. CI] | Composition Effect [95% Unif. CI] | Spec. Error |
| ---: | ---: | ---: | ---: | ---: |
| `0.10` | `+0.0933` [`+0.0528`, `+0.1337`] | `+0.0063` [`-0.0350`, `+0.0475`] | `+0.0870` [`+0.0455`, `+0.1284`] | `+0.0116` |
| `0.25` | `+0.1180` [`+0.0492`, `+0.1869`] | `+0.0190` [`-0.0428`, `+0.0807`] | `+0.0991` [`+0.0534`, `+0.1448`] | `-0.0049` |
| `0.50` | `+0.1577` [`+0.0358`, `+0.2796`] | `+0.0413` [`-0.0676`, `+0.1502`] | `+0.1165` [`+0.0713`, `+0.1616`] | `-0.0144` |
| `0.75` | `+0.2107` [`+0.0117`, `+0.4097`] | `+0.0820` [`-0.0894`, `+0.2533`] | `+0.1287` [`+0.0846`, `+0.1728`] | `-0.0127` |
| `0.90` | `+0.2733` [`+0.0306`, `+0.5159`] | `+0.1401` [`-0.0979`, `+0.3781`] | `+0.1332` [`+0.0815`, `+0.1849`] | `+0.0647` |

| Component | Null Hypothesis | KS Statistic | KS $p$-value | CMS Statistic | CMS $p$-value |
| :--- | :--- | ---: | ---: | ---: | ---: |
| `total` | `zero_effect` | `7.3028` | `0.0000` | `15.9510` | `0.0050` |
| `total` | `constant_effect` | `6.7570` | `0.1000` | `5.3264` | `0.0350` |
| `total` | `dominance_nonneg` | `0.0000` | `1.0000` | `0.0000` | `1.0000` |
| `total` | `dominance_nonpos` | `7.3028` | `0.0000` | `15.9510` | `0.0050` |
| `structure` | `zero_effect` | `1.6236` | `0.2600` | `0.9802` | `0.3100` |
| `structure` | `constant_effect` | `3.7737` | `0.2500` | `2.0451` | `0.1900` |
| `structure` | `dominance_nonneg` | `0.0000` | `1.0000` | `0.0000` | `1.0000` |
| `structure` | `dominance_nonpos` | `1.6236` | `0.1450` | `0.9802` | `0.1650` |
| `composition` | `zero_effect` | `7.6246` | `0.0000` | `41.8315` | `0.0000` |
| `composition` | `constant_effect` | `1.7282` | `0.0300` | `0.8377` | `0.0050` |
| `composition` | `dominance_nonneg` | `0.0000` | `1.0000` | `0.0000` | `1.0000` |
| `composition` | `dominance_nonpos` | `7.6246` | `0.0000` | `41.8315` | `0.0000` |

### 4.4 Model 2B — Geographically Standardized Payment per Stay (`log_stdzd_pymt_per_stay`)

Quantile coefficients with state-clustered Powell (1991) SEs (`G = 51` states+DC; Portnoy–Koenker globbing used on `19/19` quantiles):

| Covariate | $\tau = 0.10$ | $\tau = 0.25$ | $\tau = 0.50$ | $\tau = 0.75$ | $\tau = 0.90$ | $\hat{\beta}(0.90) - \hat{\beta}(0.10)$ | Cluster $t$ | $p$-value |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `intercept` | `+6.9561` (`0.0739`) | `+6.9720` (`0.0722`) | `+6.9674` (`0.0789`) | `+6.9425` (`0.0994`) | `+6.9371` (`0.0961`) | `-0.0189` | `-0.21` | `0.8328` |
| `log_days_per_stay` | `+0.8134` (`0.0128`) | `+0.8333` (`0.0118`) | `+0.8514` (`0.0145`) | `+0.8737` (`0.0148`) | `+0.8853` (`0.0162`) | `+0.0719` | `+5.25` | `3.11e-06` |
| `bene_avg_risk_scre` | `+0.0125` (`0.0033`) | `+0.0135` (`0.0035`) | `+0.0147` (`0.0044`) | `+0.0189` (`0.0059`) | `+0.0263` (`0.0067`) | `+0.0138` | `+2.52` | `0.0150` |
| `bene_avg_age` | `-0.0025` (`0.0006`) | `-0.0035` (`0.0005`) | `-0.0039` (`0.0005`) | `-0.0040` (`0.0007`) | `-0.0040` (`0.0008`) | `-0.0014` | `-1.61` | `0.1129` |
| `log_stays` | `+0.0360` (`0.0035`) | `+0.0367` (`0.0040`) | `+0.0374` (`0.0050`) | `+0.0373` (`0.0054`) | `+0.0362` (`0.0062`) | `+0.0002` | `+0.04` | `0.9705` |
| `stays_per_bene` | `-0.0929` (`0.0183`) | `-0.0761` (`0.0163`) | `-0.0617` (`0.0179`) | `-0.0636` (`0.0198`) | `-0.0631` (`0.0238`) | `+0.0298` | `+1.65` | `0.1055` |
| `alowd_to_chrg` | `+0.0187` (`0.0068`) | `+0.0224` (`0.0079`) | `+0.0200` (`0.0115`) | `+0.0159` (`0.0130`) | `+0.0037` (`0.0124`) | `-0.0150` | `-1.44` | `0.1551` |
| `high_dual` | `-0.0044` (`0.0051`) | `-0.0045` (`0.0056`) | `-0.0037` (`0.0074`) | `-0.0009` (`0.0095`) | `+0.0044` (`0.0118`) | `+0.0088` | `+0.89` | `0.3760` |
| *Pseudo-$R^1(\tau)$* | `0.7177` | `0.7057` | `0.6999` | `0.6926` | `0.6814` | — | — | — |
| *IP Iterations* | `22` | `13` | `12` | `20` | `30` | — | — | — |

- **Joint Wald slope-equality test ($H_0: \beta_{-0}(0.90) = \beta_{-0}(0.10)$, 7 slopes):** $\chi^2(7) = 68.07$ ($p = 3.63e-12$), $F(7, 50) = 9.72$ ($p = 1.41e-07$).

**CFM (2013) Counterfactual Decomposition — Standardized Payment (`high_dual` vs. `low_dual` SNFs, `B = 200` state-cluster draws):**

| $\tau$ | Total Effect [95% Unif. CI] | Structure Effect [95% Unif. CI] | Composition Effect [95% Unif. CI] | Spec. Error |
| ---: | ---: | ---: | ---: | ---: |
| `0.10` | `+0.1104` [`+0.0752`, `+0.1455`] | `-0.0134` [`-0.0259`, `-0.0010`] | `+0.1238` [`+0.0888`, `+0.1589`] | `+0.0035` |
| `0.25` | `+0.1282` [`+0.0850`, `+0.1714`] | `-0.0123` [`-0.0264`, `+0.0017`] | `+0.1405` [`+0.1027`, `+0.1783`] | `-0.0015` |
| `0.50` | `+0.1519` [`+0.0975`, `+0.2062`] | `-0.0105` [`-0.0291`, `+0.0082`] | `+0.1624` [`+0.1213`, `+0.2034`] | `-0.0016` |
| `0.75` | `+0.1767` [`+0.1150`, `+0.2385`] | `-0.0049` [`-0.0282`, `+0.0185`] | `+0.1816` [`+0.1379`, `+0.2253`] | `-0.0044` |
| `0.90` | `+0.1921` [`+0.1239`, `+0.2602`] | `+0.0010` [`-0.0306`, `+0.0326`] | `+0.1911` [`+0.1503`, `+0.2318`] | `-0.0003` |

| Component | Null Hypothesis | KS Statistic | KS $p$-value | CMS Statistic | CMS $p$-value |
| :--- | :--- | ---: | ---: | ---: | ---: |
| `total` | `zero_effect` | `7.8343` | `0.0000` | `45.5236` | `0.0000` |
| `total` | `constant_effect` | `3.0418` | `0.0000` | `1.8756` | `0.0000` |
| `total` | `dominance_nonneg` | `0.0000` | `1.0000` | `0.0000` | `1.0000` |
| `total` | `dominance_nonpos` | `7.8343` | `0.0000` | `45.5236` | `0.0000` |
| `structure` | `zero_effect` | `2.3418` | `0.0300` | `1.8700` | `0.1300` |
| `structure` | `constant_effect` | `0.9157` | `0.4850` | `0.2914` | `0.3650` |
| `structure` | `dominance_nonneg` | `2.3418` | `0.0050` | `1.8624` | `0.0700` |
| `structure` | `dominance_nonpos` | `0.3729` | `0.5900` | `0.0076` | `0.6100` |
| `composition` | `zero_effect` | `10.9504` | `0.0000` | `84.7091` | `0.0000` |
| `composition` | `constant_effect` | `2.4563` | `0.0000` | `1.7737` | `0.0000` |
| `composition` | `dominance_nonneg` | `0.0000` | `1.0000` | `0.0000` | `1.0000` |
| `composition` | `dominance_nonpos` | `10.9504` | `0.0000` | `84.7091` | `0.0000` |

### 4.5 Substantive Synthesis: Actual vs. Standardized CMS Payment Decomposition

Comparing Model 2A against Model 2B directly isolates the distributional role of Medicare's geographic wage-index adjustment:
- In **actual Medicare payments (Model 2A)**, the high-dual vs. low-dual SNF payment gap nearly triples across the distribution — from **`+0.0933`** log points at $\tau = 0.10$ to **`+0.1577`** at $\tau = 0.50$ and **`+0.2733`** at $\tau = 0.90$ (zero-effect KS `7.30`, $p = 0.0000$). While Composition accounts for `93.3%` of the lower-tail gap (`+0.0870`), an unexplained upper-tail **Structure** point estimate grows to **`+0.1401`** log points (`51.3%` of the total gap) at $\tau = 0.90$ — with wide state-clustered uncertainty (Cluster/HC SE ratios up to `11.02×` at $\tau = 0.50$) driven by cross-state wage-index dispersion.
- In **geographically standardized payments (Model 2B)**, the total gap still widens significantly across quantiles (`+0.1104` $\to$ `+0.1519` $\to$ `+0.1921`; constant-effect rejected: KS `3.04`, $p = 0.0000$), while the upper-tail **Structure** effect collapses from `+0.1401` to **`+0.0010`** (with its 95% uniform band tightening sharply to [`-0.0306`, `+0.0326`]) — leaving **Composition** to explain **`99.5%`** of the standardized 90th-percentile gap (`+0.1911`; zero-effect KS `10.95`, $p = 0.0000$). Thus, conditional on stay length, clinical risk score, age, volume, and allowed-to-charge ratio, Medicare's national standardized PDPM schedule treats high-dual and low-dual SNFs nearly symmetrically, whereas the large upper-tail structure gap and state-level variance in actual payments reflect area wage-index concentration across states.

---

## 5. Exact Reproduction

```bash
# Build the zero-dependency pure-Rust CLI in release mode
cargo build --release --workspace

# Run the real-data replication pipeline (uses $REAL_DATA_DIR; writes gitignored slices to benchmarks/data/)
python3 examples/real_data_analysis.py --bootstrap-reps 200 --seed 2026

# Verify all local Rust formatting, clippy, test, and workflow hygiene gates
bash scripts/verify.sh
```
