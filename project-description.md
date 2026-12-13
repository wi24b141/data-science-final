# Semester Project Brief: Beauty Salon Service-to-Retail Cross-Sell & Client Segmentation

Data Science

**Tech Stack:** Python (pandas, numpy, matplotlib/seaborn, mlxtend, scikit-learn, and streamlit)

**Dataset:** Proprietary Beauty Salon POS Export (Sale Ticket Detail & Retail Product List)

## 1. Business Context & Problem Statement

A full-service beauty salon generates revenue from two distinct streams: **professional treatments** (facials, massages, specialized machine therapies) and **take-home retail products** (creams, serums, masks, cleansers). While treatments drive foot traffic, retail skincare products carry high profit margins and reinforce treatment results between visits.

As the salon's Data Science team, your objective is to analyze historical Point-of-Sale (POS) ticket data to uncover **Service-to-Retail cross-sell patterns** and **client purchasing personas**. Your final deliverable must provide management with data-backed recommendations on checkout upsells, service bundles, and targeted client retention strategies—culminating in an interactive **Front-Desk Checkout Assistant** built in Streamlit.

## 2. Dataset & Data Governance Rules

You are provided with two raw POS exports:

1.  **Sale Ticket Detail:** Line-item transaction records including Date, Reference No. (Ticket & Invoice ID), Customer Code, Employee, Item Code, Item Name, Type (S = Service vs. Retail), Package Item, Qty, Price (MYR), Discount (MYR), FOC, and Total (MYR).

2.  **Retail Product List:** Product lookup table mapping Code to Name, Section, Category, Cost (MYR), and Price (MYR).

**Mandatory Data Privacy Policy:** This is a proprietary business dataset. You must **not** upload the raw Excel/CSV files or full client transaction logs to public GitHub repositories, Kaggle, or public cloud storage. In all notebooks, reports, Streamlit apps, and presentations, identify clients strictly by anonymized Customer Code (e.g., CS00003) and strip customer names during Phase 1 preprocessing.

## 3. Technical Requirements & Project Phases

### Phase 1: Data Cleaning, Normalization & Domain EDA

Real-world POS exports require careful wrangling before modeling. Your notebook must explicitly address and document:

  - **Report Artifact Removal:** Strip POS summary rows (e.g., Grand Total rows where \# is null) and cast currency/quantity fields to numeric types.

  - **Key Normalization & Joins:** Standardize Item Code formatting (strip whitespace, uppercase) to join Sale Ticket Detail with Retail Product List category metadata.

  - **Handling FOC & Packages:** Distinguish between paid service visits, prepaid package redemptions (FOC = Yes on core treatments), and $0 promotional freebies (which must be excluded so they do not distort association rules).

  - **Basket Construction (Sessionization):** Group transactions by Reference No. (or Customer Code + Date visit session) and transform line items into a one-hot encoded basket matrix (mlxtend.preprocessing.TransactionEncoder).

  - **Exploratory Analysis:** Quantify total revenue vs. transaction volume by Type (Service vs. Retail), compute the baseline **Service-to-Retail Attachment Rate** (% of service visits that include at least one retail product), and visualize basket size distributions.

### Phase 2: Association Rule Mining & Behavioral Client Segmentation

#### Part A: Directed Association Rule Mining (mlxtend)

  - **Frequent Itemset Mining:** Apply **FP-Growth** (mlxtend.frequent\_patterns.fpgrowth) across appropriate min\_support thresholds. Discuss why FP-Growth is preferred over Apriori for sparse retail data.

  - **Directed Rule Filtering:** Generate rules via association\_rules() and isolate actionable **Service $\rightarrow$ Retail Product** rules (as well as **Service $\rightarrow$ Service** upgrade pairings).

  - **Metric Evaluation:** Rank rules using **Lift** ($\text{Lift} > 1.2$), **Confidence**, and **Zhang's Metric** rather than Support alone, explicitly explaining how you avoid popularity bias from flagship treatments.

#### Part B: Behavioral & Category-Affinity Clustering (scikit-learn)

  - **Methodological Rationale — Why Raw RFM Clustering Fails Here:** Do **not** feed raw Recency, Frequency, and Monetary (RFM) variables directly into KMeans. In retail and salon POS data, raw RFM forms a heavily right-skewed, continuous cloud rather than distinct, separated clusters:

    1.  **Outlier Distortion:** A small number of high-spending VIP package buyers will isolate into tiny outlier clusters while lumping 90%+ of regular clients together.

    2.  **Collinearity & Arbitrary Slicing:** Frequency and Monetary are strongly correlated ($r > 0.8$), causing KMeans to double-weight spending volume and arbitrarily slice a continuous gradient into *"Low / Medium / High Spend"* tiers (yielding weak Silhouette scores).

    3.  **Lack of Product Context:** Knowing a client is "High Frequency" does not tell a receptionist *which* product to recommend at checkout.

  - **Required Two-Layer Segmentation Approach:**

    1.  **Deterministic RFM Value Tiering (Rule-Based):** Compute Recency, Frequency, and Monetary per Customer Code and assign deterministic quartile scores (pd.qcut) to tag client value tiers (*e.g., Champions, At-Risk Regulars, One-Time Walk-Ins*).

    2.  **Behavioral & Category-Affinity Clustering (KMeans):** Engineer behavioral ratio and preference features per client:

        - Retail\_Spend\_Ratio (% of total spend on retail products vs. services)

        - Package\_FOC\_Ratio (% of visits utilizing prepaid packages or FOC = Yes redemptions)

        - Discount\_Sensitivity (average discount rate across paid items)

        - Category\_Spend\_Shares (% of spend across treatment types, e.g., *Classic Facials*, *Machine/Luxe Therapies*, *Body/Massage*)

        - Log\_Avg\_Ticket (np.log1p transformed average visit spend to handle right-skewness)

    3.  **Pipeline & Cluster Validation:** Build a leakage-free sklearn.pipeline.Pipeline (FunctionTransformer(np.log1p) where applicable + StandardScaler + KMeans), evaluate $k \in [2, 8]$ using both the **Elbow Method** and **Silhouette Score**, and critique whether the resulting clusters represent discrete groups or behavioral archetypes along a continuum.

### Phase 3: Temporal Validation, Business Simulation & Streamlit App

  - **Chronological Holdout Validation:** Split the dataset chronologically (first 80% of dates = Train, final 20% = Test). Evaluate how many of your top Train rules remain statistically valid ($\text{Lift} > 1.2$) in the Test window.

  - **Financial Impact Simulation:** Select your top 3–5 high-Lift, moderate-Confidence Service -\> Retail pairings and estimate projected quarterly revenue gain assuming a realistic front-desk conversion uplift (e.g., 10%–15% of eligible service visits).

  - **Front-Desk Checkout Assistant (streamlit):** Build an interactive web application (app.py) designed for salon receptionists at checkout. The app must allow the user to select the service(s) a client just completed—and optionally filter or tailor by their **Behavioral Persona Cluster** (e.g., *Skincare Retail Buyer* vs. *Package Regular*)—to dynamically display:

      - **Top Recommended Retail Products** (ranked by Lift / Confidence) along with unit price (MYR).

      - **Association Strength Metrics** (Lift score, Confidence %, and Zhang's Metric) clearly explained for non-technical staff.

      - **Actionable Front-Desk Talking Points** (a tailored 1–2 sentence sales prompt linking the completed treatment's benefits—and the client's persona—to the recommended take-home product).

## 4. Required Deliverables & Milestone Schedule

| **Milestone** | **Deliverable** | **Format** |
|---|---|---|
| **Phase 1** | Cleaned dataset pipeline, EDA visualizations, and baseline attachment rate summary | Jupyter Notebook (.ipynb) |
| **Phase 2** | FP-Growth rule tables (Service -> Retail & Service -> Service) + Deterministic RFM tags & KMeans behavioral cluster profiles | Jupyter Notebook (.ipynb) |
| **Phase 3** | Temporal Validation, Business Simulation | Jupyter Notebook (.ipynb) |
| **Final Submission** | Phase 1 & 2 & 3. Front-Desk App with Complete reproducible code repository (including app.py & requirements.txt) + Executive Report (4–6 pages: docx or pdf) + 8-minute live demo & presentation (recorded; post the link on moodle forum)<br><br>**Include a table showing distribution of tasks** as a separate file (do **not** include in Executive Report) | .zip |

### Executive Report Structure (4–6 Pages)

1.  **Executive Summary & Headline Recommendations (0.5–1 Page)**

      - **The Core Problem & Opportunity:** Briefly state the salon's current Service-to-Retail attachment rate and why closing this gap represents high-margin growth.

      - **Top 3 Strategic Recommendations:** Summarize the exact actions management should take next quarter (e.g., which product bundles to launch, which treatments require mandatory checkout prompts, and which client segment to target first) alongside the projected quarterly MYR revenue uplift.

2.  **Business Baseline & POS Data Hygiene Summary (0.5–1 Page)**

      - **Revenue & Volume Mix:** Present a clean visual contrasting service vs. retail revenue share, top-performing treatments, and current retail attachment rates across categories.

      - **Data Audit Highlights (Non-Technical):** Briefly summarize key data findings management should know about their POS system—such as how prepaid package redemptions (FOC), promotional freebies, and multi-line tickets affect reporting accuracy, and confirm that all client PII was anonymized.

3.  **Service-to-Retail Cross-Sell Findings (1–1.5 Pages)**

      - **Top Association Rules Table:** Present the top 5–8 **Service -\> Retail** (and **Service -\> Service**) pairings translated into plain business English (avoiding raw Python output). Include Support, Confidence, Lift, and Zhang's Metric, explaining briefly what Lift means for front-desk staff (e.g., *"Clients receiving Treatment X are 2.8x more likely to purchase Product Y"*).

      - **Temporal Validation Proof:** Show the 80/20 chronological holdout results to prove to management that these buying patterns are stable over time rather than one-off seasonal flukes.

4.  **Client Personas & Value Segmentation (1 Page)**

      - **Persona Profiles:** Present the KMeans behavioral clusters alongside the deterministic RFM value tiers in a clear comparison table (giving each cluster an intuitive business name like *Prepaid Package Regulars*, *Full-Price Skincare Enthusiasts*, or *Occasional Massage Walk-Ins*).

      - **Cross-Sell Strategy by Persona:** Explain how checkout recommendations and promotions should differ for each group (e.g., pitching full-size retail regimens to *Skincare Enthusiasts* vs. lower-priced trial/travel sizes or add-on boosters to *Package Regulars*).

5.  **Actionable Recommendations, ROI Simulation & Checkout Tool (1–1.5 Pages)**

      - **Concrete Operational Actions:**

          - *Front-Desk Checkout Protocol:* How receptionists should use the **Streamlit Checkout Assistant** (include 1–2 annotated screenshots showing the recommended product, Lift badge, and talking point).

          - *Menu & Bundle Design:* Specific service + retail packages to promote at the counter or on social media.

          - *Retention & Win-Back Campaigns:* Targeted offers for "At-Risk Regulars" identified in the RFM tiering.

      - **Financial Impact (ROI) Table:** Detail the assumptions behind the quarterly revenue simulation (e.g., current eligible service volume, baseline attachment rate, conservative 10%–15% conversion uplift, and projected net MYR gain).

      - **Limitations & Next Steps:** Note data gaps discovered during the project (e.g., missing product cost fields in the POS export preventing gross-margin optimization, or tracking receptionist conversion rates once the Streamlit tool is deployed).

## 5. Evaluation Rubric (100 Points)

| **Category**                                                     | **Weight** | **Criteria for Full Marks**                                                                                                                                                                       |
| ---------------------------------------------------------------- | ---------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| **1. Data Wrangling & Hygiene**                                  | **20%**    | Clean handling of POS summary rows, multi-row ticket totals (NaNs), Item Code whitespace normalization, FOC/freebie filtering, and strict removal of client PII.                                  |
| **2. Association Rule Mining**                                   | **25%**    | Well-justified min\_support selection; clean separation of Service -\> Retail rules; insightful interpretation of Support, Confidence, Lift, and Zhang's Metric.                                  |
| **3. Segmentation & Validation**                                 | **20%**    | Sound justification for separating deterministic RFM from behavioral/affinity KMeans clustering; log1p/scaling Pipeline; Silhouette & continuum critique; 80/20 temporal validation of top rules. |
| **4. Business Acumen & ROI**                                     | **15%**    | Practical, salon-specific recommendations grounded in the numbers as presented in the report.                                                                                                     |
| **5. Front-Desk Checkout Assistant (Streamlit) & Communication** | **20%**    | Functional, intuitive app.py displaying top product recommendations, Lift scores, persona-aware prompts, and tailored receptionist talking points; clean code and clear executive storytelling.   |
