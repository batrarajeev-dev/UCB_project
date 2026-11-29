# Exploratory Data Analysis of Driving Coupon Acceptance

An Exploratory Data Analysis (EDA) examining the driver and contextual attributes that influence whether a customer accepts an in-vehicle dining, bar, or coffee coupon, based on survey data from the UCI Machine Learning Repository.

---

## Project Overview
Imagine driving through town when a coupon pops up on your phone for a nearby restaurant, bar, or coffee house. Would you take a short detour to use it? Would your decision change based on the weather, who is in the car with you, or how often you already visit that type of venue?

This project compares customers who accepted a driving coupon with those who declined it using statistical summaries, probability comparisons, and visualizations. Because this is an exploratory analysis (no predictive model is trained here), it serves as a foundation for future targeting rules or machine learning models.

---

## Dataset Description
The dataset comes from the **UCI Machine Learning Repository** and was collected through crowdsourced surveys on Amazon Mechanical Turk. Each row represents a driving scenario:
* **User Attributes:** Gender, Age, Marital Status, Children, Education, Occupation, Annual Income, and monthly visit frequency for bars, coffee houses, takeaway food, and restaurants.
* **Contextual Attributes:** Destination (Home, Work, No Urgent Place), driving time/direction relative to the venue, Weather (Sunny, Rainy, Snowy), Temperature ($30^\circ F$, $55^\circ F$, $80^\circ F$), Time of day, and Passenger (Alone, Friend(s), Kid(s), Partner).
* **Coupon Attributes:** Venue category and expiration window (2 hours or 1 day).
* **Target Variable ($Y$):** `1` if the coupon was accepted (driver went right away or before expiration) or `0` if declined.

### Coupon Categories
1. Less expensive restaurants (under \$20)
2. Coffee houses
3. Carry out & Take away
4. Bars
5. More expensive restaurants (\$20 - \$50)

---

## Data Cleaning
Before analyzing the data, two cleaning steps were applied:
* **Dropping High-Missing Column:** The `car` column was missing **99.15%** of its values, so it was dropped because it contained too little data to be useful.
* **Filling Missing Frequency Values:** Five categorical columns with a small share of missing values (each under 2%: `Bar`, `CoffeeHouse`, `CarryAway`, `RestaurantLessThan20`, `Restaurant20To50`) were filled using each column's most common value (**mode**).

---

## Key Insights

### 1. Overall Acceptance Rate
* **56.84%** of all coupons were accepted across all categories combined, while **43.16%** were declined.

 ![Coupon_Accpetance](./images/CouponAccpetanceandrejectionoverall_updated.png)


### 2. Distribution Across Coupon Types and Occupations
Coupon distribution and acceptance vary across venue types and occupations, with broad-appeal options like **Carry out & Take away** and **Restaurant (<$20)** attracting wider engagement than **Bar** coupons.


 ![Coupon_distribution](./images/Coupon_Type_distribution_updated.png)

 ![Coupon_distribution](./images/Coupon_accepted_by_Occupation.png)

### 3. Bar Coupon Findings and Hypothesis
Overall bar coupon acceptance is **41.00%**, but acceptance rises sharply among drivers who already visit bars regularly:
* **Bar Visit Frequency:** Drivers who visit bars **4 or more times a month** (`4~8`, `gt8`) accepted at **76.88%** (~77%), compared with **37.07%** (~37%) for those who go **3 or fewer times a month** (`never`, `less1`, `1~3`).
* **Age × Frequency (>1/month vs. ≤1/month):** Frequent bar-goers accepted at **69.52%** (over 25) and **67.05%** (25 and under), while infrequent bar-goers accepted at **26.35%** (over 25) and **39.33%** (25 and under).
* **Passenger & Occupation Filter:** Among drivers without child passengers in non-farming/fishing/forestry occupations, frequent bar-goers (>1/month) accepted at **71.32%** (n = 551), compared with **30.94%** (n = 1,254) for infrequent bar-goers and **29.60%** (n = 1,466) for all other bar-coupon drivers.
* **Three-Group Comparison (Question 6):**
  * Frequent bar-goers (>1/month), no kid passengers, not widowed: **71.32%** (n = 551)
  * Frequent bar-goers (>1/month) under age 30: **72.17%** (n = 345)
  * Frequent cheap-restaurant diners (>4/month) with income under $50K (all bar-coupon drivers): **45.35%** (n = 344)

**Hypothesis:** Existing bar-visiting frequency is the strongest driver of bar coupon acceptance (**76.88%** vs. **37.07%**), with the highest acceptance among frequent bar-goers under 30 (**72.17%**) and those riding without children (**71.32%**). Dining at cheap restaurants with lower income does not by itself produce high bar-coupon acceptance (**45.35%**).


![Coupon_distribution](./images/BarCoupon2.png)

![Coupon_distribution](./images/BarCoupon1.png)

### 4. Coffee House Coupon Findings
Overall Coffee House coupon acceptance is **49.92%**, and—just like bars—prior visiting habit is the main separator:
* **Coffee House Visit Frequency:** Frequent visitors (**4 or more times a month**: `4~8`, `gt8`) accepted at **67.50%**, compared with **44.96%** (~45%) for infrequent visitors (**3 or fewer times a month**: `never`, `less1`, `1~3`).
* **Age × Frequency (>1/month vs. ≤1/month):** Frequent coffee-house visitors accepted at **71.28%** (age 25 and under) and **63.84%** (over 25), compared with **35.65%** (25 and under) and **34.81%** (over 25) for infrequent visitors.
* **Students & Unemployed Drivers:** Within this occupation segment, frequent coffee-house visitors (>1/month) accepted at **70.51%** (n = 573), compared with **43.75%** (n = 496) for infrequent visitors.


![Coupon_distribution](./images/Coffee_House_acceptance.png)
---

## Practical Targeting Recommendations
Based on these findings, coupon delivery can be focused on the segments most likely to accept:
1. **Bar Coupons → Frequent Bar-Goers & Younger Drivers Without Kids:** Prioritize drivers who visit bars more than once a month (especially 4+ times/month at **76.88%**), drivers under 30 (**72.17%** among frequent bar-goers), and trips without child passengers (**71.32%**). Avoid sending bar coupons to infrequent bar-goers over 25 (**26.35%** acceptance) or targeting solely on lower income and cheap-restaurant visits (**45.35%**).
2. **Coffee House Coupons → Regular Coffee-House Visitors:** Focus delivery on drivers who already visit coffee houses regularly (4+ times/month accepted at **67.50%** vs. **44.96%** for infrequent visitors), with the strongest uptake among frequent visitors aged 25 and under (**71.28%**) and frequent Student/Unemployed visitors (**70.51%**). Limit untargeted sends to infrequent visitors (~35% acceptance).
3. **Broad-Reach Coupons → General Audiences:** Reserve broader distribution for higher-acceptance everyday categories (overall acceptance is **56.84%**, led by Carry out & Take away and Restaurant (<$20)), while keeping Bar and Coffee House coupons tightly matched to user habits.

---

## Tech Stack
* **Language:** Python 3
* **Libraries:**
  * `pandas` for data manipulation
  * `numpy` for numerical calculations
  * `matplotlib.pyplot` for plotting
  * `seaborn` for statistical charts and distributions
  * `textwrap` for wrapping long chart labels

---

## Repository Structure

```text
├── data/
│   └── coupons.csv                             # Raw dataset from UCI repository
├── images/                                     # Plots generated from the EDA
│   ├── CouponAccpetanceandrejectionoverall.png
│   ├── Coupon_Type_distribution.png
│   ├── Coupon_accepted_by_population.png
│   ├── Analysis_under_and_over_25.png
│   ├── Analysis_across_groups.png
│   └── Coffee_House_acceptance.png
├── prompt.ipynb                                # Main Jupyter Notebook containing analysis
└── README.md                                   # Project documentation and summary report
```

---

## Running Instructions

```bash
pip install pandas numpy matplotlib seaborn notebook

jupyter notebook
```

Open `prompt.ipynb` and run all cells sequentially.