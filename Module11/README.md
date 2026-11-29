# What Drives the Price of a Car?



## Project Overview

This project applies the **CRISP-DM** framework to a Kaggle dataset of **426,880** used-car online listings (`data/vehicles.csv`, downsampled from 3 million records) to identify what factors drive **used-car asking prices** and provide data-grounded inventory and pricing recommendations to a used-car dealership.

> **Important Scope Note:** The dataset records **listed asking prices** rather than finalized sale prices. All price-driver insights reflect what sellers ask for vehicles with given attributes rather than confirmed transaction prices or sales velocity.

## The CRISP-DM Framework


  ![CRISP-DM pic](./images/crisp.png)

### 1. Business Understanding
- **Business Goal:** Help a used-car dealership understand which vehicle attributes (mileage, model year, body type, drivetrain, fuel type, title status, condition, manufacturer, and model) command higher or lower asking prices so it can appraise and price inventory more accurately.
- **Data Task Framing:** Supervised regression modeling where asking `price` is the continuous target variable, evaluated across multiple model families and both raw `price` and `log(price)` targets using 5-fold cross-validation and a held-out test set ($R^2$, MAE, and RMSE), paired with test-set permutation importance for interpretability.

### 2. Data Understanding
- **Raw Dataset:** 426,880 rows and 18 columns (`id`, `region`, `price`, `year`, `manufacturer`, `model`, `condition`, `cylinders`, `fuel`, `odometer`, `title_status`, `transmission`, `VIN`, `drive`, `size`, `type`, `paint_color`, `state`).
- **Key Data Quality Findings:**
  - **Zero-price listings:** 32,895 rows have `price == 0`.
  - **High-missingness columns (after removing `$0` listings, 393,985 rows):** `size` (71.8%), `cylinders` (40.7%), `VIN` (38.6%), `condition` (38.4%), `drive` (30.5%), `paint_color` (30.5%), and `type` (21.8%).
  - **Extreme outliers:** Raw asking prices range up to multi-billion-dollar entry errors, and odometer readings exceed 1,000,000 miles in hundreds of listings, masking linear correlations until cleaned.

## Data Preparation and Cleaning Pipeline

All cleaning and preprocessing steps match `prompt_II_project.ipynb`:

1. **Column Removal:** Dropped identifier, redundant, and heavily missing columns (`VIN`, `id`, `region`, `cylinders`, `paint_color`, `size`), retaining 12 columns (`price` + 11 predictors).
2. **Integrity Filtering and Deduplication:** Removed `price == 0` listings (32,895 rows), impossible records (`year < 1948` with `automatic` transmission), and exact duplicates, reducing the dataset to **278,169** rows.
3. **Missing-Value Handling (Avoiding Mode Distortion and Leakage):**
   - Assigned `"unknown"` to missing categorical values (`condition`, `drive`, `type`, `manufacturer`, `model`, `fuel`, `title_status`, `transmission`) rather than filling 22%–38% missingness with the mode.
   - Left remaining numerical missing values (`year`: 845 rows; `odometer`: 1,343 rows) to be imputed via `SimpleImputer(strategy="median")` **inside** the modeling pipeline on training data only.
4. **Outlier Filtering (Applied Before Correlation Analysis):** Filtered to `$100 < price < $100,000` and `0 <= odometer <= 500,000` miles (retaining rows with `NaN` odometer for pipeline imputation), yielding **274,844** cleaned listings (median asking price **$13,950**, mean **$17,584**, IQR `$6,789–$25,240`).

## Post-Cleaning Exploratory Findings

**Profiling  report** - [View Report](https://htmlpreview.github.io/?https://github.com/batrarajeev-dev/UCB_project/blob/main/Module11/data/car_resale_cleaned_profile_report.html)

### Post-Cleaning Numerical Correlations (`n = 274,844`)
Recomputing correlations after removing extreme price and odometer outliers reveals clear numerical relationships that were previously near zero (`-0.005` and `+0.011` before cleaning):

| Feature Pair | Pearson Correlation ($r$) |
| :--- | ---: |
| `price` vs. `odometer` | **-0.5045** |
| `price` vs. `year` | **+0.3477** |
| `year` vs. `odometer` | **-0.2891** |
| `log(1 + price)` vs. `odometer` | **-0.4633** |
| `log(1 + price)` vs. `year` | **+0.3340** |


  ![Corelationpic](./images/PC_Num_Corelation.png)

### Key Drivers of Asking Price (Cleaned Dataset)
- **Odometer Mileage:** Median asking price declines steeply from **$28,995** (`0–25k` mi) and **$24,995** (`25k–50k` mi) to **$15,000** (`50k–100k` mi) and **$8,995** (`100k–150k` mi), then flattens at **$6,100** (`150k–200k` mi) and **$5,200** (`200k–500k` mi).
- **Model Year (Non-Linear):** Median asking price increases sharply across newer cohorts—**$4,995** (`2000–2005`), **$6,995** (`2006–2010`), **$13,995** (`2011–2015`), **$24,990** (`2016–2018`), and **$33,590** (`2019+`)—while pre-2000 listings (`<=1999`) rebound to **$7,000** due to classic/collector vehicles.
- **Vehicle Type and Drivetrain:** `pickup` (**$26,907**) and `truck` (**$22,990**) listings have more than double the median asking price of `sedan` (**$10,000**) and `mini-van` (**$6,995**). `4wd` (**$17,995**) and `rwd` (**$16,500**) list well above `fwd` (**$9,700**); `"unknown"` drivetrain listings sit at **$13,000**.
- **Fuel Type:** `diesel` listings command the highest median asking price (**$28,947**), followed by `electric` (**$20,545**), versus `gas` (**$12,000**) and `hybrid` (**$11,492**).
- **Title Status and Condition:** `clean` title listings (**$13,999**) list significantly higher than `rebuilt` (**$10,000**), `salvage` (**$7,500**), `missing` (**$2,700**), and `parts only` (**$1,500**). Reported `new` (**$21,000**), `good` (**$16,990**), and `like new` (**$14,999**) listings sit far above `fair` (**$2,800**) and `salvage` (**$1,997**).
- **Manufacturer (Price vs. Volume):** Among brands with at least 500 listings, luxury/EV and truck brands lead median asking prices (`tesla` **$37,990**, `porsche` **$29,950**, `alfa-romeo` **$28,990**, `ram` **$27,995**). High-volume listing brands (`ford` 44,484 listings at **$15,000**, `chevrolet` 34,815 at **$14,362**, `toyota` 22,583 at **$11,988**, `honda` 15,054 at **$8,577**) reflect broad inventory volume across ages and mileage rather than top asking prices.


 ![Corelationpic](./images/AP_By_Year_n_Milage.png)


 ![Corelationpic](./images/Log_AP_By_Mfg.png)

 ![Corelationpic](./images/Log_AP_By_Condition.png)

  
## Predictive Modeling Framework and Evaluation

### Train/Test Split and Leakage-Free Preprocessing
- **Split:** 75% training / 25% test (`random_state=42`), performed **before** any imputation, encoding, or scaling.
- **Preprocessing (`ColumnTransformer`, fitted on training folds only):**
  - **Numerical (`year`, `odometer`):** `SimpleImputer(strategy="median")` + `StandardScaler()`.
  - **Low/Medium-Cardinality Categoricals (`manufacturer`, `condition`, `fuel`, `title_status`, `transmission`, `drive`, `type`, `state`):** `OneHotEncoder(handle_unknown="ignore", min_frequency=50, sparse_output=False)`.
  - **High-Cardinality Categorical (`model`):** `TargetEncoder(random_state=42)` inside the pipeline (using internal cross-fitting on training data only).

### Model Comparison Matrix
The notebook evaluates four model families on both raw `price` and `log(1 + price)` (via `TransformedTargetRegressor`, scored back in original dollar units) using 5-fold cross-validation and the 25% held-out test set:

| Model                | Target     | Best Params                                                             |   CV R2 |   CV MAE ($) |   Test R2 |   Test MAE ($) |   Test RMSE ($) |
|:---------------------|:-----------|:------------------------------------------------------------------------|--------:|-------------:|----------:|---------------:|----------------:|
| HistGradientBoosting | Raw price  | {'reg__learning_rate': 0.1, 'reg__max_depth': 10}                       |  0.7944 |      3773.9  |    0.8    |        3733.65 |         6356.96 |
| HistGradientBoosting | log(price) | {'regressor__reg__learning_rate': 0.1, 'regressor__reg__max_depth': 10} |  0.733  |      4162.99 |    0.7391 |        4127.23 |         7260.96 |
| Linear Regression    | Raw price  | Default                                                                 |  0.6589 |      5328.68 |    0.6722 |        5170.04 |         8138.48 |
| Ridge                | Raw price  | {'reg__alpha': 10.0}                                                    |  0.6589 |      5327.48 |    0.6722 |        5169.54 |         8139.36 |
| Lasso                | Raw price  | {'reg__alpha': 1.0}                                                     |  0.6588 |      5322.04 |    0.672  |        5166    |         8141.65 |
| Ridge                | log(price) | {'regressor__reg__alpha': 100.0}                                        |  0.5961 |      5519.37 |    0.5985 |        5511.61 |         9007.86 |
| Linear Regression    | log(price) | Default                                                                 |  0.5959 |      5528.96 |    0.5987 |        5518.53 |         9004.9  |
| Lasso                | log(price) | {'regressor__reg__alpha': 0.0005}                                       |  0.5944 |      5505.83 |    0.5961 |        5501.9  |         9034.17 |

![Corelationpic](./images/Best_Model.png)


## Dealership Recommendations and Limitations

1. **Anchor Appraisals on Mileage and Model Year Curves:** Because asking prices drop most steeply between **25,000 and 150,000 miles** and across **2011–2019+** model years (with a classic-car rebound for pre-2000 listings), use non-linear tree-based pricing models (`HistGradientBoostingRegressor`) rather than simple linear depreciation rules.
2. **Segment High-Value Configurations Separately:** Diesel engines (`$28,947` median), pickups/trucks (`$22,990–$26,907`), and 4WD drivetrains (`$17,995`) sit in a substantially higher asking-price tier than FWD sedans (`$9,700–$10,000`) and should be appraised with configuration-specific benchmarks.
3. **Price Non-Clean Titles and Complete Intake Data Consistently:** Rebuilt (`$10,000`) and salvage (`$7,500`) titles list well below clean-title vehicles (`$13,999`). Capturing `condition`, `drive`, and `type` consistently at intake avoids the 22%–38% missingness present in online listings.

![Corelationpic](./images/Test_Permutation_Importance.png)
![Corelationpic](./images/AP_with_options.png)
![Corelationpic](./images/MP_By_DtriveTrain_and_TiltleStatus.png)

4. **Next Steps:** Pair listing data with actual closed transaction prices, days-on-lot, trim level, and accident/service history to measure true consumer demand and realized dealership margins.

## Technical Setup and Execution Instructions

### Prerequisites
Python 3.10+ with `scikit-learn >= 1.3` (required for `TargetEncoder`).

### Install Dependencies
```bash
pip install numpy pandas matplotlib seaborn scipy scikit-learn ydata-profiling tabulate
```

### Run the Notebook
1. Place the dataset at `data/vehicles.csv`.
2. Launch Jupyter:
   ```bash
   jupyter notebook
   ```
3. Open `prompt_II_project.ipynb` and run all cells sequentially to reproduce the cleaning pipeline, post-cleaning correlations, model comparison table (`results_df`), residual diagnostics, permutation importance, and asking-price visualizations.
