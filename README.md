# Beauty Salon: Service-to-Retail Cross-Sell and Client Segmentation

This is our semester project for Data Science. We analyze the POS ticket history of a beauty salon. We find out which treatments lead to product purchases, we group the clients into behavioral personas, and we check which visits are likely to include a purchase. The results are used in a Front-Desk Checkout Assistant built with Streamlit.

Data privacy: the POS export in `Salon/` is proprietary. Do not upload it, or the generated `artifacts/`, to GitHub, Kaggle or any other public storage. `.gitignore` excludes both folders. Clients are only identified by the anonymized `Customer Code`. The client name column is dropped directly after loading, and all outputs are checked for name patterns.

## Repository layout

```
Salon/                     raw POS exports (Sale Ticket Detail, Retail / Salon Product List, Service List), not in git
src/salon/                 shared code for all notebooks and the app
  config.py                paths, random seed and thresholds
  io.py                    loaders
  cleaning.py              artifact removal, PII drop, dates, code normalization, line classes, joins
  categories.py            business categories for services and retail products
  variants.py              merges size, trial and re-coded variants of one item into one base item
  baskets.py               customer-day sessions, one-hot baskets, attachment rate, chronological cut
  retail_days.py           days with the most retail purchases
  rules.py                 FP-Growth, directed rules, Zhang's metric, pruning, package share, holdout scoring
  two_level.py             category-level rules and the product choice inside each category
  stats.py                 Fisher test, Benjamini-Hochberg, Bayesian shrinkage, permutation test, bootstrap, evidence tiers
  segments.py              RFM tiers, behavior features, KMeans pipeline, persona names
  propensity.py            visit table, history features and metrics of the purchase propensity model
  checkout.py              logic of the checkout screen: product cards, next booking, client history, pilot log
  talking_points.py        talking point templates for the receptionist
  icons.py                 icons of the app
  viz.py                   chart style
notebooks/
  01_cleaning_eda.ipynb            Phase 1: cleaning, data audit, baskets, EDA, baseline attachment rate
  02_rules_segmentation.ipynb      Phase 2: item-level and two-level rules, significance, RFM tiers, KMeans personas
  03_validation_simulation.ipynb   Phase 3: 80/20 chronological holdout, evidence tiers, revenue simulation, app artifacts
  04_purchase_propensity.ipynb     which treatment visits are likely to include a retail purchase
tests/                     pytest tests for src/salon and for the app
tools/screenshots.py       saves the three app screenshots in figures/ (development only, needs playwright)
artifacts/                 generated anonymized outputs (input for the app), not in git
figures/                   PNG charts from the notebooks and app screenshots (for the report)
app.py                     Streamlit Front-Desk Checkout Assistant
.streamlit/config.toml     app theme
task_distribution.md       task table of the team (submitted separately)
```

## Setup

Requires Python 3.12 or newer (tested on Windows with 3.13 and 3.14). The raw exports must be in `Salon/`.

```powershell
py -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt

cd notebooks
python -m jupyter nbconvert --to notebook --execute --inplace 01_cleaning_eda.ipynb
python -m jupyter nbconvert --to notebook --execute --inplace 02_rules_segmentation.ipynb
python -m jupyter nbconvert --to notebook --execute --inplace 03_validation_simulation.ipynb
python -m jupyter nbconvert --to notebook --execute --inplace 04_purchase_propensity.ipynb
cd ..

pytest
python -m streamlit run app.py
```

Activate the venv before you run nbconvert. Otherwise the notebooks can start with another Python installation that does not have the packages. On macOS/Linux use `python3 -m venv .venv` and `source .venv/bin/activate`.

The notebooks must run in this order, because each one writes the artifacts for the next one. The app needs the artifacts of all four. Run `pytest` after the notebooks: the app tests are skipped if there are no artifacts. The random seed is fixed (`random_state = 42`), so the results are the same in every run.

## Key decisions

| Topic | Decision |
|---|---|
| Report artifacts | Grand Total, cash drawer and blank rows are removed. Ticket fields are only on the first line of a ticket, so they are forward-filled for reference, and revenue uses the line totals. The ticket totals match the POS Grand Total exactly. |
| Dates | The export uses `DD-MM-YYYY`. A month-first parse silently breaks about 60% of the rows. |
| Item types | There are 10 POS type codes. Only S (service) and P/L (retail) go into baskets. Package (C/G) and credit (T/U/CP/CP(R)/SP(R)) lines are used for the audit and for the `Package_FOC_Ratio` feature. |
| Wrong item type | HARMONY FACIAL is a facial, but the POS codes it as a retail product. `KIND_OVERRIDES` in `cleaning.py` sets it to service. |
| FOC / 0-MYR lines | All 0-MYR lines are excluded from baskets: package redemptions, FOC sessions and free promo items. They are still classified and counted in the data audit. |
| Products inside packages | 45 product lines have a price, but they were sold as a part of a package. They get the class `package_component`. They are not in the baskets and not in the attachment rate, and their money counts as package revenue. |
| Basket | Customer Code + calendar day (compared with Reference No. in notebook 01). |
| Item variants | Sizes (200ml / 30ml), first-trial codes and re-coded or misspelled names of one item are merged into one base item (274 codes → 233 base items). Treatments that are really different (e.g. with machine) stay separate. |
| Rule baseline | Service → Retail rules are mined on customer-days with a paid treatment (1,821 of 2,360). Retail-only visits would make P(product) too high and push almost every lift below 1. |
| Item-level rules | FP-Growth with `min_support = 0.001`. A rule needs ≥ 3 visits from ≥ 2 different clients, Lift > 1.2 and Zhang > 0. Redundant rules are removed. |
| Two-level rules | Treatment category → product category (≥ 5 visits from ≥ 5 clients, Lift > 1.2, Zhang > 0), then the most bought product of this category that is still sold (product lift > 1). |
| Package compositions | If at least half of the visits behind a rule are package sales of the same items, the rule shows what is in a package. It is marked and not suggested as a next booking. |
| Significance | One-sided Fisher exact test with the Benjamini-Hochberg correction. The test family contains every pair that could reach p ≤ 0.05 with its visit counts, also pairs that were never seen together. |
| Small counts | The lift is also shown after Bayesian shrinkage (Beta prior at the base rate of the product, worth 20 visits). The app ranks with this value. |
| Validation | First 80% of visit dates = Train (until 19 Nov 2024), last 20% = Test. A rule is confirmed if it has Lift > 1.2 and at least 2 purchases in Test. |
| Evidence tiers | proven = significant on Train only (q < 0.05) and confirmed on Test. promising = only one of the two. exploratory = neither, or the two periods point in different directions. |
| Segmentation | RFM quartile tiers plus KMeans (k = 8) on ratio and category share features, in a `ColumnTransformer(log1p) → StandardScaler → KMeans` pipeline. 8 is the smallest k with a separate group of retail buyers. |
| Purchase propensity | One row is one visit with a paid treatment. The target is a paid product on the same day. Visits that only redeem a package are left out, because only the Train window has them. The model is chosen by time-series cross-validation on Train. |
| Revenue headline | At most 5 item-level Service → Retail rules that are proven or promising, with a treatment that was sold in the last 12 months. We assume that an extra 10-15% of the eligible visits buy the product at list price. |

## Main results

* Baseline Service-to-Retail attachment rate: 11.0% of the paid service visits include a paid retail product (201 of 1,821). Retail brings 18% of the revenue, services 73% and packages 9%.
* Retail depends on few clients: the top 10% of the 291 product buyers bring 50% of the retail revenue.
* Item level: 26 Service → Retail rules with 3-10 visits each (median 3), and 20 different Service → Service combinations. 9 of these 20 are package compositions.
* Category level: 9 rules from treatment category to product category. The largest one has 26 visits from 25 clients (Machine & Luxe Facials → Cleansers & Toners).
* Significance: no Service → Retail rule is significant after the correction for many tests, on item level or on category level.
* Chronological holdout: 9 of the 26 item rules and 3 of the 9 category rules are confirmed. No Service → Retail rule is proven. 4 item rules and 3 category rules are promising. The Test window has only 303 treatment visits, so these checks are based on few purchases.
* 8 behavioral personas, e.g. Laser & Device Clients, Skincare Retail Buyers, Prepaid Package Redeemers and Slimming & Body Package Regulars. They are archetypes on a continuum and not hard clusters (see notebook 02, section B6).
* Purchase propensity: the chosen logistic regression has a ROC-AUC of 0.62 on Test (90% interval 0.54-0.69) and a PR-AUC of 0.23 with a base rate of 0.15. One simple question does at least as well: clients who bought products before buy again on 28% of their visits, the others on 9%. The app uses this question and not the model.
* Revenue: the four promising item rules give about MYR 1,670 per quarter if an extra 12.5% of the eligible visits buy (90% interval 1,420-1,920). With 10% it is MYR 1,340 and with 15% MYR 2,000. This is revenue and not margin, because the POS cost fields are empty. The uplift is an assumption from the project brief and was not measured. The category rules are an alternative scenario (notebook 03, section 2b) and should not be added.

## Front-Desk Checkout Assistant

Start the app with `python -m streamlit run app.py`. Everything is on one screen:

1. Sidebar: enter the Customer Code (optional). This fills in the persona, and you can change it. Without a code the client is an unknown walk-in. There is also a box for visits paid with a package and a switch that hides the exploratory suggestions.
2. Client row: persona, value tier and earlier product purchases. Clients who bought products before get the badge "Retail-friendly client". The badge is hidden if the visit is paid with a package. At-risk regulars get a note to offer the next booking.
3. Completed treatment(s): select one or more. ★ marks treatments that have a product with strong or some evidence. Treatments without a visit in the last 12 months are hidden until you tick "Show older treatments".
4. Product cards (at most 3): product, price, evidence badge, the visits behind the rule, what happened in the newest year, and a talking point for the treatment and the persona. Package and promo personas also see a smaller size of the same product if there is one. "What do these numbers mean?" explains Lift, Confidence, Zhang, the q-value and P(lift > 1).
5. Suggest for the next booking: other treatments that clients combine with this one. This part is only shown if there is such a rule.

The badges show the evidence tiers:

| Badge | Tier | Meaning |
|---|---|---|
| Strong evidence | proven | the pattern is clear in the older sales and it came back in the newest sales |
| Some evidence | promising | only one of these two checks was passed |
| Exploratory | exploratory | not enough proof yet, so it is only an idea |

The cards are sorted by badge and then by the shrunk lift. If a treatment category has no rule, the app shows the products that are bought most often after this category, always as exploratory. At the moment no product card has strong evidence.

Pilot log: each product card has the buttons "Offered - bought", "Offered - not bought" and "Not offered". Every click adds one row to `artifacts/pilot_log.csv` (time, Customer Code or walk-in, treatments, product, evidence tier, outcome). "Pilot so far" shows the offers, purchases and conversion rate per badge. Set the environment variable `SALON_PILOT_LOG` to use another file.
