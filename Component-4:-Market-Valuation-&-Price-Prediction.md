# Component 4: Market Valuation & Price Prediction

This is the final stage of the Watinakama.LK pipeline. It takes a vehicle's basic details together with the outputs of the other three components (VIN status, body condition score, engine fault class) and returns a fair market value, a negotiation range, and a plain-English explanation.

## Purpose

Second-hand car listings in Sri Lanka are priced by the seller with no independent reference point. This component predicts what a vehicle is actually worth given its age, mileage, ownership history, and the mechanical/body/VIN condition detected by Components 1–3, then compares that to the seller's listed price to tell the buyer whether it's a good deal, fair, overpriced, or (in the case of an altered VIN) not worth buying at all.

## How it works

1. *VIN gate* — if vin_status is "altered", the request is short-circuited: no price is calculated, and the response is a DO_NOT_BUY warning.
2. *Base price prediction* — a trained regression pipeline (models/saved/advanced_best_model.joblib) predicts a holistic price directly from vehicle features and the component outputs (fault_class, confidence, body_score) — the model has learned depreciation from condition, so no separate deduction step is needed for the price itself.
3. *Repair-cost lookups* — data/repair_costs.json (a field survey of 5 local sellers/repair centers, Sri Lanka 2026) maps the engine fault class and body damage category to LKR repair cost ranges. These aren't subtracted from the price directly — they're used to compute the negotiation range and to build the human-readable explanation.
4. *Verdict* — the listed price is compared to the predicted fair value:
   - > 105% of fair value → OVERPRICED
   - < 95% of fair value → GOOD_DEAL
   - otherwise → FAIR_PRICE
5. *Explanation* — a short, negotiation-oriented summary is generated referencing the verdict, any engine fault, any body damage, and any VIN concern.

## Model

| | |
|---|---|
| Architecture | Stacking ensemble (Random Forest + XGBoost + LightGBM, Ridge final estimator), wrapped in a Pipeline that also handles one-hot encoding and scaling |
| Training data | 338 real Suzuki Alto listings (2012–2017, riyasewana.lk) expanded via a holistic synthetic augmentation pass to cover a wider range of condition/mileage/price combinations |
| Accuracy | 96.70% (MAPE), MAE ≈ LKR 121,000, R² ≈ 0.72 |
| Training script | models/train_model.py (baseline) / models/advanced_model_optimization.py (stacking ensemble) |
| Saved artifacts | models/saved/advanced_best_model.joblib, advanced_feature_names.json |

Current model coverage is Suzuki Alto only — this is the main scope limitation to be aware of when interpreting valuations for other makes/models.

## API

Flask app in api/app.py, port 5004 by default (FLASK_PORT in .env). Swagger UI at /apidocs/ once running.

### GET /api/v1/health
No auth required. Returns {"status": "ok", "models_loaded": true}.

### POST /api/v1/valuate
Requires Authorization: Bearer <API_SECRET_TOKEN>.

*Request body*

| Field | Type | Required | From |
|---|---|---|---|
| maf_year | int | yes | Vehicle info |
| reg_year | int | yes | Vehicle info |
| mileage_km | int | yes | Vehicle info |
| previous_owners | int | yes | Vehicle info |
| is_reconditioned | 0/1 | yes | Vehicle info |
| power_shutters | 0/1 | yes | Vehicle info |
| power_mirrors | 0/1 | yes | Vehicle info |
| listed_price_million | float | yes | Vehicle info (seller's asking price) |
| fault_class | string | no (default healthy) | Component 3 output |
| confidence | float 0–1 | no (default 1.0) | Component 3 output |
| body_score | int 0–100 | no (default 100) | Component 2 output |
| vin_status | string | no (default original) | Component 1 output |

fault_class accepts: healthy, knocking, misfiring, tappet, rotational_imbalance, battery_fault.
vin_status accepts: original, altered, need review / needs review / unknown.

*Example response* (fair price, healthy vehicle)

json
{
  "status": "success",
  "verdict": "FAIR_PRICE",
  "verdict_message": "This vehicle is listed at approximately fair market value.",
  "explanation": "This vehicle is underpriced by LKR 45,000 relative to its fair market value of LKR 3,850,000.",
  "fair_value_lkr": 3850000,
  "negotiation_min_lkr": 3750000,
  "negotiation_max_lkr": 3900000,
  "recommended_offer_lkr": 3820000,
  "engine_fault": "healthy",
  "body_damage_category": "none",
  "vin_status": "original",
  "vin_warning": null
}


*Example response* (altered VIN — blocked)

json
{
  "status": "warning",
  "verdict": "DO_NOT_BUY",
  "verdict_message": "This vehicle VIN has been altered. This is a serious legal risk. Do not purchase.",
  "listed_price_lkr": 3800000
}


## Data

- data/repair_costs.json — hand-collected repair cost ranges (LKR) for engine faults, body damage categories, individual body parts, and electrical faults. Used for negotiation-range and explanation text, not for the price prediction itself.
- data/processed/ — training data for the price model.
- preprocessing/ — clean_data.py, augment_data.py, augment_holistic.py for building/expanding the training dataset.
- data/dataset_log.md exists but is currently empty — worth filling in with a record of dataset versions/changes as the model gets retrained.

## Folder structure

- api/ — Flask REST API (app.py)
- inference/ — valuate.py, the core valuation logic used by the API
- models/ — training scripts and saved/ model artifacts
- preprocessing/ — dataset cleaning and augmentation scripts
- data/ — repair cost reference data and training datasets
- tests/ — currently a placeholder; see the "Add automated tests" task on the board
- test_api.py — a manual/ad-hoc script for hitting the running API

## Running it

See [RUNNING.md](../RUNNING.md) at the repo root for setup and run instructions. In short:

bash
cd component4-market-valuation
python -m venv venv
venv\Scripts\activate
pip install -r requirements.txt
copy .env.example .env
python api/app.py