# Beauty Salon: Service-to-Retail Cross-Sell and Client Segmentation

This is our semester project for Data Science. We analyze the POS ticket history of a beauty salon. We find out which treatments lead to product purchases, and we group the clients into behavioral personas. The results are used in a Front-Desk Checkout Assistant built with Streamlit.

Data privacy: the POS export in `Salon/` is proprietary. Do not upload it, or the generated `artifacts/`, to GitHub, Kaggle or any other public storage. `.gitignore` excludes both folders. Clients are only identified by the anonymized `Customer Code`. The client name column is dropped directly after loading, and all outputs are checked for name patterns.

## Repository layout

```
Salon/                     raw POS exports (Sale Ticket Detail, Retail / Salon Product List, Service List)
src/salon/                 shared code for all notebooks and the app
  io.py                    loaders
  cleaning.py              artifact removal, PII drop, dates, code normalization, line classes, joins
  categories.py            business categories for services and retail products
  variants.py              merges size, trial and re-coded variants of one item into one base item
  baskets.py               customer-day sessions, one-hot baskets, attachment rate
  rules.py                 FP-Growth, directed rules, Zhang's metric, pruning, holdout scoring
  two_level.py             category-level rules and the product choice inside each category
  segments.py              RFM tiers, behavior features, KMeans pipeline, persona names
  talking_points.py        talking point templates for the receptionist
  viz.py                   chart style
notebooks/
  01_cleaning_eda.ipynb            Phase 1: cleaning, data audit, baskets, EDA, baseline attachment rate
  02_rules_segmentation.ipynb      Phase 2: item-level and two-level rules, RFM tiers, KMeans personas
  03_validation_simulation.ipynb   Phase 3: 80/20 chronological holdout, revenue simulation, app artifacts
  04_purchase_propensity.ipynb     which treatment visits are likely to include a retail purchase (XGBoost, time-series CV)
artifacts/                 generated anonymized outputs (input for the app)
figures/                   PNG charts from the notebooks (for the report)
app.py                     Streamlit Front-Desk Checkout Assistant
.streamlit/config.toml     app theme
task_distribution.md       task table of the team (submitted separately)
make_zip.ps1               builds dist/final_submission.zip
```

## Setup

Requires Python 3.14 (tested on Windows, other recent 3.x versions should also work).

```bash
py -m pip install -r requirements.txt

cd notebooks
py -m jupyter nbconvert --to notebook --execute --inplace 01_cleaning_eda.ipynb
py -m jupyter nbconvert --to notebook --execute --inplace 02_rules_segmentation.ipynb
py -m jupyter nbconvert --to notebook --execute --inplace 03_validation_simulation.ipynb
cd ..

py -m streamlit run app.py
```

The notebooks must run in this order, because each one writes the artifacts for the next one. On macOS/Linux use `python` instead of `py`. All results are deterministic (`random_state = 42`).

## Key decisions

| Topic | Decision |
|---|---|
| Report artifacts | Grand Total, cash drawer and blank rows are removed. Ticket fields are only on the first line of a ticket, so they are forward-filled for reference, and revenue uses the line totals. The ticket totals match the POS Grand Total exactly. |
| Dates | The export uses `DD-MM-YYYY`. A month-first parse silently breaks about 60% of the rows. |
| Item types | There are 10 POS type codes. Only S (service) and P/L (retail) go into baskets. Package (C/G) and credit (T/U/CP/CP(R)/SP(R)) lines are used for the audit and for the `Package_FOC_Ratio` feature. |
| FOC / 0-MYR lines | All 0-MYR lines are excluded from baskets: package redemptions, FOC sessions and free promo items. They are still classified and counted in the data audit. |
| Basket | Customer Code + calendar day (compared with Reference No. in notebook 01). |
| Item variants | Sizes (200ml / 30ml), first-trial codes and re-coded or misspelled names of one item are merged into one base item (274 codes → 233 base items). Treatments that are really different (e.g. with machine) stay separate. |
| Rule baseline | Service → Retail rules are mined on customer-days with a paid treatment (1,808 of 2,371). Retail-only visits would make P(product) too high and push almost every lift below 1. |
| Item-level rules | FP-Growth with `min_support = 0.001`. A rule needs ≥ 3 visits from ≥ 2 different clients, Lift > 1.2 and Zhang > 0. Redundant rules are removed. |
| Two-level rules | Treatment category → product category (≥ 5 visits from ≥ 5 clients, Lift > 1.2, Zhang > 0), then the most bought product of this category that is still sold (product lift > 1). |
| Segmentation | RFM quartile tiers plus KMeans (k = 7) on ratio and category share features, in a `ColumnTransformer(log1p) → StandardScaler → KMeans` pipeline. |
| Validation | First 80% of visit dates = Train, last 20% = Test, for item and category rules. A rule is stable if it has Lift > 1.2 in Test. |

## Main results

* Baseline Service-to-Retail attachment rate: 11.4% of paid service visits include a paid retail product.
* Item level: 25 Service → Retail rules and 20 different Service → Service combinations. Before variant merging and the treatment-visit baseline there were only 10 Service → Retail rules. The item rules have 3-10 visits each (median 4).
* Category level: 11 rules from treatment category to product category. The largest one has 33 visits from 29 clients (Laser & Energy Devices → Masks). Laser → masks / moisturizers / sun protection and Machine & Luxe Facials → cleansers & toners have the best support.
* Chronological holdout: 6 of the 10 item-level Service → Retail rules that can be checked in the Test window keep Lift > 1.2. 14 of the 25 Phase 2 rules are labeled as stable. 8 of the 11 category rules are stable, including Laser → Masks. Machine & Luxe Facials → Cleansers & Toners is not confirmed. The Test window has only 294 treatment visits, so these checks are based on few purchases.
* 7 behavioral personas, e.g. Skincare Retail Buyers, Prepaid Package Redeemers, Slimming & Body Package Regulars and Promo-Driven Machine & Luxe Facial Clients. They are archetypes on a continuum and not hard clusters (see notebook 02, section B6).
* Revenue (10-15% conversion uplift, revenue and not margin because the POS cost fields are empty): the top 5 item-level pairs that are still active give about MYR 860-1,290 per quarter. The two-level prompts reach about 3 times more visits and give MYR 1,550-2,320 per quarter, or MYR 630-950 if we only count the category rules confirmed in the holdout. The two estimates are alternatives and should not be added.
* Purchase propensity: on the Test visits the model has ROC-AUC 0.62 (90% interval 0.54-0.69) and PR-AUC 0.28 with a base rate of 0.18. The 30% of visits with the highest score include 51% of the buyers.

## Front-Desk Checkout Assistant

Start the app with `py -m streamlit run app.py`. Then:

1. Optional: enter the Customer Code of the client. This fills in the persona, the value tier and an at-risk warning.
2. Select the completed treatment(s). ★ marks treatments with their own proven product pairing.
3. The app shows two kinds of product cards. Each card has the price, metrics with a short explanation, a stability badge and a talking point for the treatment and persona:
   * proven for this treatment (item-level rule: specific, but few visits)
   * proven for the treatment category (category rule plus the product these clients choose most often, more evidence). One slot is kept for this card if the category has a rule.
4. Package and promo personas also get a cheaper size of the same product (e.g. the 15g mask instead of 50g).
5. For treatments without any rule, the app shows the products that are bought most often after the same treatment category.
