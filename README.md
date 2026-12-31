# Singapore HDB Resale Price Analysis & Prediction

> **Grade Achieved: A+ | Nanyang Technological University (NTU)**
>
> *Special thanks to my group mates, Terrence and Jun Ren, for their collaboration on this project.*

## Executive Summary

Buying or selling a public housing (HDB) flat in Singapore is one of the largest financial decisions a household makes, yet prices fluctuate widely even between flats of the same size and age. Our team set out to answer a practical question:

**How accurately can we predict HDB resale prices, and how much do nearby amenities such as MRT stations, top schools, and hawker centres affect the value of housing?**

Instead of relying solely on standard property details (like floor area, flat type, and town), **our key differentiator was enriching the dataset with custom geospatial mapping and macroeconomic context.** We built an end-to-end data pipeline that pinpoints the exact location of flats relative to Singapore's urban infrastructure and interest rate trends.

### Highlights & Business Impact

* **Awarded an A+ grade** in a module with ~700 students for solving a real-world valuation problem using rigorous data science techniques.
* **Custom Geospatial Advantage:** Automated the collection and mapping of Singapore's urban amenities (transit, schools, healthcare, parks, malls, and industrial zones) to quantify the real-world value of location.
* **Practical Application:** Provides a data-driven benchmark that can flag unusually overpriced or underpriced listings relative to comparable neighborhood transactions.
* **Production-Minded Engineering:** Built resilient API extraction tools (with multi-threading, retry logic, and checkpointing) rather than relying solely on pre-packaged datasets.

## Reflections & Key Learnings

Prior to starting this project, our team assumed that larger, more complex models would automatically deliver better results across any problem. Throughout the project, we tested several tree-based methods against a simpler linear benchmark (Ridge Regression). While the tree-based models achieved very high training $R^2$ scores, comparing them on unseen validation data taught us an important lesson about overfitting versus generalization: a higher training score does not guarantee a better real-world model, and choosing the right metric to evaluate generalization matters.

Another challenge that initially stumped us was observing strong heteroskedasticity in our residuals that we could not remove regardless of the modeling tweaks we tried. After weeks of debugging and experimentation, we discovered this stemmed from a subtle data-splitting mistake: using a standard random train-test split destroyed the temporal structure and autocorrelation in the housing transaction data. Switching to a **chronological split** (training on earlier periods and validating on future periods) resolved the leakage issue and produced a far more realistic evaluation.

## Technical Scope & Methodology

For those looking to explore the architecture, feature engineering, and modeling decisions in detail, the full workflow is documented inside the project notebook.

### 1. Problem Statement & Approach

* **Objective:** Predict HDB resale transaction prices and isolate the marginal valuation impact of proximity to urban amenities beyond structural property attributes.
* **Workflow:** Multi-source API ingestion $\rightarrow$ Geospatial geocoding & spatial indexing $\rightarrow$ Temporal alignment of macroeconomic indicators $\rightarrow$ Chronological train/validation splitting $\rightarrow$ Model training, tuning, and evaluation ($RMSE$, $MAE$, $R^2$).

### 2. Data Sources & Engineering Pipeline

We curated and merged three distinct categories of real-world data:

* **Core Housing Transactions:** Historical HDB resale records (HDB / Data.gov.sg).
* **Macroeconomic & Policy Context:**
  * *Selected Feature:* Daily Singapore Overnight Rate Average (SORA from MAS), aggregated to monthly averages to align temporally with transaction records.
  * *Policy Context:* Cooling measures and housing policies (ABSD, TDSR, CPF grants, and LTV limits).
  * *Scoped Trade-offs:* Explored annual CPI (World Bank) and quarterly unemployment (SingStat) but intentionally excluded them from the primary feature set due to granularity mismatches (documented as future work).
* **Geospatial & Amenity Data:** MRT stations, hawker centres, parks, polyclinics/hospitals, shopping malls, primary/secondary schools (including balloting/cutoff data), and industrial land use areas sourced via **OneMap API**, **NEA**, **NParks**, **MOH**, and **URA**.
* **Helper Utilities:** Implemented OAuth authentication for OneMap, multi-threaded geocoding with automated retries and checkpointing, and paginated amenity querying to handle API rate limits gracefully.

### 3. Tech Stack

* **Data Manipulation & Geospatial:** `pandas`, `numpy`, `geopandas`, `shapely`, `scipy`
* **Spatial Queries & Machine Learning:** `scikit-learn` (`BallTree`, `RidgeCV`, `RandomForestRegressor`), `xgboost`, `lightgbm`
* **Visualization:** `matplotlib`, `seaborn`

## Key Findings & Model Evaluation

All models were evaluated using a chronological split (Train: `2017-03` to `2024-01`; Validation: `2024-02` to `2024-04`) on log-transformed resale prices.

| Model | Metric | Train | Val | Raw Diff (`Val - Train`) | `% Change` ($\frac{\text{Train} - \text{Val}}{\text{Train}}$) |
| :--- | :--- | :---: | :---: | :---: | :---: |
| **LightGBM** | **RMSE (log)** | 0.04580 | **0.07870** | +0.03290 | -71.83% |
| | **MAE (log)** | 0.03450 | **0.06298** | +0.02848 | -82.55% |
| | **$R^2$** | 0.9812 | **0.9306** | **-0.0506** | **+5.16%** |
| **XGBoost** | **RMSE (log)** | 0.05912 | 0.08633 | **+0.02721** | -46.03% |
| | **MAE (log)** | 0.04510 | 0.06884 | **+0.02374** | -52.64% |
| | **$R^2$** | 0.9686 | 0.9164 | -0.0522 | +5.39% |
| **Random Forest** | **RMSE (log)** | 0.04954 | 0.10213 | +0.05259 | -106.16% |
| | **MAE (log)** | 0.03753 | 0.08125 | +0.04372 | -116.49% |
| | **$R^2$** | 0.9780 | 0.8831 | -0.0949 | +9.70% |
| **Ridge (`RidgeCV`)** | **RMSE (log)** | 0.11251 | 0.15431 | +0.04180 | **-37.15%** |
| | **MAE (log)** | 0.08734 | 0.12812 | +0.04078 | **-46.69%** |
| | **$R^2$** | 0.8863 | 0.7331 | -0.1532 | +17.29% |

### Model Takeaways

* **LightGBM is the overall winner on unseen data**, achieving the lowest validation RMSE (`0.07870`, roughly an **8.2%** price error via $e^{\text{RMSE}} - 1$), lowest validation MAE (`0.06298`), highest validation $R^2$ (`0.9306`), and smallest raw $R^2$ drop (`-0.0506`).
* **XGBoost showed the tightest raw error gap** between training and validation (`+0.02721` RMSE, `+0.02374` MAE), making it a strong, stable runner-up.
* **Why percentage drops can be misleading:** Ridge had the smallest *percentage* increase in RMSE (`-37.15%`), but only because its baseline training error (`0.11251`) was already high (underfitting). In raw terms, it suffered the largest $R^2$ drop (`-0.1532`) and worst validation error (`0.15431`).

* **Top Location Drivers:** *\[Highlight which urban amenities—e.g., distance to nearest MRT, school popularity, or mall proximity—had the strongest impact on resale valuation.\]*
* **Visuals:** *\[Embed charts such as the monthly SORA trend, geospatial distribution maps, or feature importance plots here using `![Description](path/to/image.png)`.\]*

## Limitations & Future Work

* **Macroeconomic Granularity:** Integrating higher-frequency monthly CPI and unemployment series from SingStat could improve model sensitivity during rapid macroeconomic shifts.
* **Dynamic Urban Changes:** Incorporating upcoming infrastructure timelines (e.g., future MRT lines or BTO launches) would allow the model to capture forward-looking price appreciation.
