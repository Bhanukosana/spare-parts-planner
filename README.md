# AI-Based Spare Parts Demand and Maintenance Prioritization Planner

Manufacturing, Problem Statement 2. A planning assistant that forecasts spare-part demand, flags shortages,
ranks which assets need maintenance first, and explains every recommendation.

## Problem
Plants either run out of critical spares (downtime, emergency buying) or hold low-use parts for too long
(carrying cost). Planning often relies on history and manual judgment. This tool combines demand, asset health,
criticality and vendor lead times into one explainable priority view.

## Approach
1. **Synthetic data** (`generate_data.py`): assets, spare parts, vendors, production schedule, work orders,
   weekly sensor readings, breakdown events. Includes seasonal demand, supplier delays and messy part names.
2. **Cleaning**: standardise part names, drop duplicate work orders, map parts to assets.
3. **Demand forecast**: exponential smoothing on monthly usage per part, adjusted upward for high-risk assets.
4. **Asset failure risk**: Random Forest predicts failure within 30 days from vibration, temperature, trends,
   runtime and asset age.
5. **Shortage alerts**: flag when stock < demand over lead time + safety stock (CRITICAL / REORDER / OVERSTOCK / OK).
6. **Priority score**: criticality x failure risk x shortage urgency, with a plain-English reason per row.
7. **Natural-language assistant**: rule-based intents answering from the computed tables (no invented numbers).

## Run
```
pip install -r requirements.txt
python generate_data.py
python -m streamlit run app.py
```
`python planner.py` prints the results in the terminal.

## Files
| File | Purpose |
|---|---|
| `generate_data.py` | Creates the synthetic CSVs in `data/` |
| `planner.py` | Cleaning, forecast, risk model, priorities, alerts, assistant |
| `app.py` | Streamlit dashboard |

## Limitations
Synthetic data; about 90 breakdown events feed the risk model; stock is a static snapshot; the forecast is a
statistical baseline. Next steps: real ERP/CMMS data, LLM phrasing layer, lead-time-aware simulation.
