# LendScope 360 – Phase Plan

The project is delivered in complete, testable phases using four core technologies: Python, SQL, Scikit-learn and Power BI.

## Phase 1 – Python Data Audit & Preprocessing Foundation (starter included)
- CSV/GZIP chunk ingestion
- dataset summary, column profile and missingness reports
- conservative text/date normalization
- chunked cleaned CSV output
- CLI and unit tests
**Exit:** run against the full accepted dataset; row counts reconcile; tests pass.

## Phase 2 – Advanced Data Quality & Feature Engineering
- Lending Club data dictionary and domain validation rules
- invalid-value and duplicate analysis with scalable strategy
- outlier diagnostics (report, do not blindly delete)
- origination-time features and feature lineage
**Exit:** every feature has a definition, source, and validation.

## Phase 3 – Exploratory Data Analysis & Business Metrics
- portfolio, issuance, grade, purpose, state, term and FICO analysis
- resolved-loan cohort, repayment and recovery analysis where supported
- documented financial definitions and visual reports
**Exit:** reproducible metrics and findings from actual source data.

## Phase 4 – SQL Data Warehouse & Analytics Layer
- schema, fact/dimension design, bulk loading, indexes and constraints
- reporting views and analytical queries
- reconciliation with Python
**Exit:** database and reporting views work; key metrics reconcile.

## Phase 5 – Scikit-learn Credit Risk Modelling
- target cohort and outcome mapping
- origination-time feature eligibility and leakage checks
- Logistic Regression, Random Forest, Gradient Boosting
- stratified validation, ROC-AUC, PR-AUC, precision, recall, F1
- model card and reproducible artifacts
**Exit:** reproducible model evaluation and documented limitations.

## Phase 6 – Batch Scoring & Risk Analytics Data Products
- scoring pipeline, probabilities, risk bands
- feature importance, prediction exports, model version metadata
**Exit:** scored records trace to a model version and validate.

## Phase 7 – Power BI Semantic Model & Four-Page Dashboard
- star schema, DAX measures, relationships
- Executive Overview
- Loan Portfolio Analysis
- Credit Risk Intelligence
- Insights & Scenario Analysis
- dark navy/blue/purple reference visual style
**Exit:** interactive pages work and measures reconcile.

## Phase 8 – Scenario Analysis, Validation & Portfolio Delivery
- transparent what-if assumptions
- scenario loss calculations only where inputs support them
- performance tuning, end-to-end tests, screenshots and documentation
- GitHub-ready README and architecture
**Exit:** reproducible end-to-end project; no fabricated metrics.

## Cross-phase rules
- Raw source files remain unchanged.
- Accepted loans alone do not provide rejected applications or a valid approval-rate denominator.
- Do not claim 90+ DPD/NPA without supported delinquency history.
- Never use post-origination payments, recoveries, collections or terminal outcomes as origination-time predictors.
- Distinguish observed, estimated, modelled and hypothetical values.
