# California Organic Waste Outflow Forecasting

**BANA 212 — Team 10 | MSBA Program, University of California, Irvine**

**Authors:** Moeez Qureshi, Qingyuan Zhu, Ali Bakhiet, Srija Kotha, Sharon Tsai

A machine learning project that forecasts next-quarter organic waste tonnage leaving California jurisdictions, and flags quarters where outflows are likely to be unusually high ("elevated"). The goal is to give waste planners an early signal for capacity and logistics decisions.

---

## Table of Contents

- [Overview](#overview)
- [Business Questions](#business-questions)
- [Dataset](#dataset)
- [Methodology](#methodology)
- [Models](#models)
- [Results](#results)
- [Key Findings](#key-findings)
- [Limitations](#limitations)
- [Getting Started](#getting-started)
- [Repository Structure](#repository-structure)
- [Tech Stack](#tech-stack)
- [Team](#team)
- [Contact](#contact)

---

## Overview

California tracks where its waste goes after it leaves each jurisdiction. This project focuses on **organic materials** (food waste, green waste, compost, biosolids, etc.) sent for **recycling/composting**, and builds two kinds of predictions for each sender jurisdiction and material subcategory:

1. **Regression:** how many tons will be sent next quarter?
2. **Classification:** will next quarter's tonnage be *elevated* (above the 75th percentile of historical training values)?

Every model is compared against a simple **historical baseline** (use this quarter's tons as next quarter's forecast) to test whether machine learning adds real value.

## Business Questions

- Can we accurately forecast next-quarter organic waste outflows by jurisdiction and material type?
- Can we reliably flag quarters with unusually high outflows so planners can prepare?
- Do ML models actually beat a naïve "same as last quarter" approach?

## Dataset

- **Source file:** `California_Waste_Outflows_Nov2026.xlsx` (not included in this repo; see [Getting Started](#getting-started))
- **Raw size:** 35,958 rows × 12 columns
- **Key fields:** Year, Quarter, Sender Jurisdiction, Destination Region, Material Stream, Material Category, Material Subcategory, Material Type, Tons Sent

### Cleaning and filtering steps

| Step | Result |
|---|---|
| Check for missing values and duplicates | None found |
| Drop unused columns (`End User Category`, `Constituent Materials`) | 10 columns remain |
| Group rare `Material Type` / `Material Subcategory` values (< 30 records) into "Other" | Reduces sparse categories |
| Keep only `Material Category == "Organics"` | Organics only |
| Keep only `Material Stream == "Recycling/Composting"` | 4,211 rows |
| Remove unknown sender jurisdictions | **4,056 rows** |

## Methodology

### Feature engineering

Data is aggregated to **one row per sender jurisdiction × material subcategory × year × quarter**, then:

- Four small subcategories (Manure, Non-Paper Packaging and Rigids, Organics, Other) are merged into **Other Organics**.
- Tonnage is log-transformed with `log1p` to handle heavy skew.
- A **one-quarter lag** (`log_lag1`) is created per sender/subcategory.
- **Targets** are next-quarter tons (`next_log_tons`) and a binary `elevated` flag (next-quarter tons above the training-set 75th percentile).
- Rows are kept only where the previous and next quarters are truly consecutive, so gaps in reporting don't leak into the lag or target.
- Subcategories are one-hot encoded (Green Waste is the reference category).

**9 features:** `Year`, `Quarter`, `log_tons`, `log_lag1`, and one-hot columns for Biosolids, Compost, Food Waste, Mixed Organics, and Other Organics.

### Train / test split

A **chronological split by target year** avoids look-ahead bias:

- **Train:** target year < 2026 (1,090 rows)
- **Test:** target year = 2026 (457 rows)

The elevated-outflow threshold is computed from training data only.

## Models

| Task | Models |
|---|---|
| Regression (next-quarter tons) | Historical baseline, Linear Regression, Random Forest Regressor |
| Classification (elevated: yes/no) | Historical baseline, Logistic Regression, Decision Tree, Random Forest Classifier |

Hyperparameters used:

- **Decision Tree:** `max_depth=8`, `min_samples_leaf=20`
- **Random Forest (both):** `n_estimators=100`, `max_depth=6`, `min_samples_leaf=5`, `max_features="sqrt"` (classifier uses `criterion="entropy"`)
- **Logistic Regression:** standardized features, `max_iter=1000`, 0.5 probability cutoff

All random seeds are set to `42`.

## Results

### Regression: next-quarter tonnage

| Model | MAE (tons) | RMSE (tons) | R² |
|---|---:|---:|---:|
| **Historical Baseline** | **973.08** | **2,391.63** | **0.958** |
| Linear Regression | 1,175.76 | 3,037.20 | 0.933 |
| Random Forest Regression | 1,664.72 | 5,486.44 | 0.781 |

### Classification: elevated outflow flag

| Model | Accuracy | Precision | Recall | F1 | ROC AUC |
|---|---:|---:|---:|---:|---:|
| Historical Baseline | 0.9540 | 0.9083 | 0.9160 | 0.9121 | **0.9844** |
| Logistic Regression | 0.9431 | 0.8780 | 0.9076 | 0.8926 | 0.9817 |
| Decision Tree | 0.9300 | 0.8537 | 0.8824 | 0.8678 | 0.9759 |
| **Random Forest Classification** | **0.9584** | **0.9098** | **0.9328** | **0.9212** | 0.9836 |

### Feature importance (Random Forest)

In both random forest models, nearly all predictive power comes from two features:

- `log_tons` (current-quarter tonnage): ~59%
- `log_lag1` (previous-quarter tonnage): ~37%

Material subcategory, year, and quarter contribute very little.

## Key Findings

- **The historical baseline wins on quantity forecasting.** Simply using this quarter's tonnage as next quarter's forecast produced the lowest MAE and RMSE, beating both Linear Regression and Random Forest.
- **Random Forest is the best alert model.** At a 0.5 cutoff it caught **111 of 119** elevated cases (vs. 109 for the baseline) with the same number of false alerts (11 each). The baseline had a marginally higher ROC AUC.
- **Recommended hybrid approach:** use the historical forecast for routine quantity planning, and use the random forest classifier as an alert system that triggers human review of potentially elevated quarters.
- The random forest shows no overfitting concern in classification (training accuracy 0.958 vs. test accuracy 0.958).

## Limitations

- **Short time series.** More quarters of data are needed to confirm results hold across different periods.
- **Persistence dominates.** Outflows are highly autocorrelated, which is why the naïve baseline is hard to beat.
- **No capacity or cost data.** The dataset doesn't include processing capacity or costs, so this project does not support claims about shortages or cost savings.
- **Single-year test set.** Evaluation uses only 2026 target quarters.
- **Threshold choice.** The "elevated" label depends on a 75th-percentile cutoff and a 0.5 probability threshold, both of which could be tuned for specific operational needs.

## Getting Started

### Prerequisites

- Python 3.9+
- Jupyter Notebook or Google Colab

### Install dependencies

```bash
pip install pandas numpy scikit-learn matplotlib seaborn openpyxl
```

### Run the notebook

1. Clone this repository:
   ```bash
   git clone https://github.com/<your-username>/<your-repo-name>.git
   cd <your-repo-name>
   ```
2. Obtain `California_Waste_Outflows_Nov2026.xlsx` and place it in the project folder (or upload it to Colab when prompted).
3. Open `Team_10_Project_212.ipynb` and run all cells in order.

> **Note:** The notebook was written for Google Colab and uses `google.colab.files` for upload and download. If running locally, replace those calls with a local path, e.g. `pd.read_excel("California_Waste_Outflows_Nov2026.xlsx")`, and skip the final `files.download(...)` cell.

### Output

The final cell exports `California_Organics_Final_Results.xlsx` with these sheets: Cleaned Data, Model Ready Data, Regression Comparison, Classification Comparison, RF Regression Importance, and RF Class Importance.

## Repository Structure

```
.
├── Team_10_Project_212.ipynb      # Full analysis notebook
├── California_Waste_Outflows_Nov2026.xlsx   # Input data (add locally)
└── README.md
```

## Tech Stack

- **Language:** Python
- **Data:** pandas, NumPy
- **Modeling:** scikit-learn (Linear/Logistic Regression, Decision Tree, Random Forest)
- **Visualization:** matplotlib, seaborn
- **Environment:** Google Colab

## Team

**BANA 212 — Team 10**, MSBA Program, University of California, Irvine

- Moeez Qureshi
- Qingyuan Zhu
- Ali Bakhiet
- Srija Kotha
- Sharon Tsai

## Contact

**Moeez Qureshi** · MS in Business Analytics, University of California, Irvine
- Email: [qureshi.moeez02@gmail.com](mailto:qureshi.moeez02@gmail.com)
- LinkedIn: [linkedin.com/in/moeez-qureshi](https://www.linkedin.com/in/moeez-qureshi/)
