# Practical Application III: Comparing Classifiers

## Overview
This project analyzes the UCI Bank Marketing dataset (`bank-additional-full.csv`, representing **17 direct marketing campaigns** run by a Portuguese banking institution between May 2008 and November 2010) and compares four classifiers to predict whether a client will subscribe to a term deposit (`y = yes/no`):
- Logistic Regression
- K-Nearest Neighbors (KNN)
- Decision Trees
- Support Vector Machines (SVM)

Because only **11.27%** of calls result in a subscription, the notebook evaluates models across **Recall, Precision, F1-score, ROC-AUC, Accuracy, and Training Time** under baseline, default, and hyperparameter-tuned configurations.

## The CRISP-DM Process Framework

![CRISP-DM pic](./images/crisp.png)

We follow the CRISP-DM framework across business understanding, data understanding, leakage-free data preparation, modeling, imbalance-aware evaluation, and actionable bank recommendations.

## Dataset
- **Source**: [UCI Machine Learning Repository — Bank Marketing Dataset](https://archive.ics.uci.edu/ml/datasets/bank+marketing) 
- **Campaigns Represented**: 17 direct marketing campaigns (May 2008 – November 2010)
- **File Used**: `data/bank-additional-full.csv`
- **Records**: 41,188 client contacts across 20 input features
- **Target (`y`)**: Binary term-deposit subscription — **4,640 `yes` (11.27%)** vs. **36,548 `no` (88.73%)**

![EDA pic](./images/duration_vs_job.png)

![EDA pic](./images/monthly_distribution.png)

## Technical Pipeline and Data Preparation Fixes
- **Leakage Removal (`duration` dropped)**: Call `duration` is inspected only during EDA and **explicitly dropped before modeling**, because call length is unknown before placing a call (and `y` is already known once a call ends).

![EDA pic](./images/campaign_vs_duration.png)

- **Sentinel Handling (`pdays` → `previously_contacted`)**: Rather than replacing `pdays = 999` ("never contacted") with `0` ("contacted today"), we engineer a binary indicator `previously_contacted = (pdays != 999).astype(int)` and drop the raw sentinel column.
- **Preserved Job Categories**: Original `job` levels are retained instead of collapsing `student` (**31.43%** conversion) and `retired` (**25.23%** conversion) into `unemployed` (**14.20%**). `'unknown'` levels are retained as distinct categories to avoid pre-split imputation leakage.
- **Pipeline-Based Encoding and Scaling**: After a **stratified 80/20 train/test split**, a `ColumnTransformer` applies `OneHotEncoder(handle_unknown='ignore')` to nominal categorical variables (`job`, `marital`, `education`, `month`, `contact`, `poutcome`, etc.) and `StandardScaler` to numeric features **inside each scikit-learn `Pipeline`**, ensuring transformers are fit strictly on training folds.
- **Imbalance-Aware Evaluation and Tuning**:
  - **Baseline**: Majority-class prediction achieves **88.73% accuracy** but **0.00 Recall, 0.00 Precision, 0.00 F1**, and **0.50 ROC-AUC** on subscribers.
  - **Hyperparameter Tuning**: All four classifiers are tuned with 5-fold stratified `GridSearchCV` optimizing **`f1`**, including **`class_weight='balanced'`** (for Logistic Regression, Decision Tree, and SVM) to improve subscriber recall.
  - **Accurate Timing and GitHub Charts**: Each tuned classifier records its own `refit_time_`.

![EDA pic](./images/FeatureCorelationandSentinal.png)

![EDA pic](./images/EDA_MultiPlot.png)


## Model Evaluation Results


| Model | Train Time (s) | Train Accuracy | Test Accuracy | Precision (y=1) | Recall (y=1) | F1 Score (y=1) | ROC-AUC |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| SVM (Tuned) | 14.748 | 0.8550 | 0.8577 | 0.4140 | 0.6325 | 0.5004 | 0.7828 |
| Logistic Regression (Tuned) | 0.110 | 0.8292 | 0.8354 | 0.3684 | 0.6455 | 0.4691 | 0.8010 |
| Decision Tree (Tuned) | 0.099 | 0.8309 | 0.8314 | 0.3604 | 0.6412 | 0.4614 | 0.7939 |
| K-Nearest Neighbors | 0.026 | 0.9124 | 0.8971 | 0.5823 | 0.3050 | 0.4003 | 0.7440 |
| KNN (Tuned) | 0.048 | 0.9077 | 0.8994 | 0.6122 | 0.2909 | 0.3944 | 0.7614 |
| SVM | 18.170 | 0.9050 | 0.9035 | 0.6950 | 0.2554 | 0.3735 | 0.7060 |
| Logistic Regression | 0.080 | 0.9000 | 0.9008 | 0.6881 | 0.2188 | 0.3320 | 0.8008 |
| Decision Tree | 0.156 | 0.9954 | 0.8411 | 0.3101 | 0.3351 | 0.3221 | 0.6227 |
| Baseline (Majority Class) | 0.000 | 0.8873 | 0.8874 | 0.0000 | 0.0000 | 0.0000 | 0.5000 |

### Recommended Model and Rationale
- **Primary Candidate — Tuned Logistic Regression (`class_weight='balanced'`)**: Fast training and inference, interpretable log-odds coefficients, and calibrated probabilities that let the bank rank call queues and adjust the probability threshold to match call-center capacity.
- **Interpretable Alternative — Tuned Decision Tree (`class_weight='balanced'`)**: Fast training with transparent, auditable targeting rules and strong subscriber recall when balancing precision vs. recall.
- **Why Not SVM or KNN for Production**: SVM is substantially slower to train and tune on ~41k one-hot encoded rows without matching interpretability, and KNN incurs high prediction latency and degrades in high-dimensional one-hot feature spaces.


![EDA pic](./images/Model_Comparison_Imbalance-Aware_Metrics(TS).png)


### Key Subscription Drivers (Model Interpretability)
![EDA pic](./images/Predictors_and_FeatrureImportance.png)

## Key Findings and Recommendations for the Bank

### Client and Campaign Factors Driving Subscription (from `bank-additional-full.csv`)
- **Prior Campaign Success**: Clients previously contacted (`previously_contacted = 1`) convert at **63.83%** vs. **9.26%** for first-time contacts; clients with `poutcome = success` convert at **65.11%**.
- **High-Converting Demographics**: **Students (31.43%)** and **Retirees (25.23%)**—and clients aged **65+ (46.85%)** or **≤25 (20.95%)**—convert at 2x–4x the 11.27% average, whereas `blue-collar` (6.89%) and `services` (8.14%) convert lowest.
- **Contact Channel**: **Cellular** calls convert at **14.74%** vs. **5.23%** for landline **telephone** (~2.8x higher).
- **Campaign Call Fatigue**: Conversion falls steadily with repeated calls: **13.04%** (1st call) → **11.46%** (2nd) → **10.75%** (3rd) → **8.68%** (4–5 calls) → **6.32%** (6–10 calls) → **3.11%** (11+ calls).
- **Seasonality and Macro Conditions**: Conversion is highest in **March (50.55%)**, **December (48.90%)**, **September (44.91%)**, and **October (43.87%)**, whereas **May** accounts for one-third of all calls (13,769) at just **6.43%** conversion. Lower `nr.employed` (r = -0.35), `euribor3m` (r = -0.31), and `emp.var.rate` (r = -0.30) strongly favor term-deposit subscriptions.




### Actionable Targeting Strategy
1. **Rank Call Lists by Predicted Probability**: Replace a fixed 0.50 accuracy threshold with probability-ranked outreach tuned to call-center capacity and expected deposit ROI.
2. **Prioritize Warm Leads and High-Yield Segments**: Focus first on `poutcome = success` / `previously_contacted = 1` clients, followed by `student`, `retired`, and clients aged 65+ or ≤25.
3. **Shift Volume to Cellular**: Favor cellular contact numbers over landline telephones.
4. **Cap Outreach at 3–4 Contacts per Campaign**: Limit repeated follow-ups to prevent diminishing returns and wasted agent time.
5. **Reallocate Seasonal Capacity**: Shift agent bandwidth away from oversaturated low-yield months (e.g., May) into high-converting windows (March, April, September, October, December) and lower-Euribor periods.

## How to Run
1. Ensure dependencies are installed (`pandas`, `numpy`, `scikit-learn`, `matplotlib`, `seaborn`, `plotly`, `kaleido`).
2. Place `bank-additional-full.csv` at `data/bank-additional-full.csv`.
3. Open `prompt_III.ipynb` in Jupyter Notebook or JupyterLab and run all cells top-to-bottom. Static charts will be saved to `images/`.
