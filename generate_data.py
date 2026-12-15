"""Synthetic data generator: AI-Based Spare Parts Demand & Maintenance Prioritization Planner.

Creates 6 CSVs in ./data:
  assets, spare_parts, vendors, production_schedule, work_orders, sensor_readings
Includes: seasonal/fluctuating demand, supplier delays, failure events preceded by
sensor degradation, and deliberately messy (duplicate) part names for cleaning.
Run:  python generate_data.py
"""
import os
import numpy as np
import pandas as pd

rng = np.random.default_rng(42)
os.makedirs("data", exist_ok=True)

START, END = pd.Timestamp("2024-01-01"), pd.Timestamp("2025-12-31")
DAYS = pd.date_range(START, END, freq="D")

# ---------------------------------------------------------------- assets
ASSET_TYPES = ["CNC Machine", "Conveyor", "Hydraulic Press", "Pump", "Compressor", "Furnace Fan"]
CRIT_PROB = {"A": 0.25, "B": 0.45, "C": 0.30}  # A = production-critical
assets = pd.DataFrame({
    "asset_id": [f"AST{i:03d}" for i in range(1, 25)],
    "asset_type": rng.choice(ASSET_TYPES, 24),
    "line": rng.choice(["Line-1", "Line-2", "Line-3", "Line-4"], 24),
    "criticality": rng.choice(list(CRIT_PROB), 24, p=list(CRIT_PROB.values())),
    "install_year": rng.integers(2008, 2022, 24),
})
assets["failure_rate"] = assets["criticality"].map({"A": 0.012, "B": 0.008, "C": 0.005}) \
    * (1 + (2025 - assets["install_year"]) / 30)  # older assets fail more

# ---------------------------------------------------------------- spare parts
PART_NAMES = ["Bearing 6205", "Drive Belt", "Hydraulic Seal Kit", "Motor Brush Set", "Coolant Filter",
              "Proximity Sensor", "Contactor 40A", "Gear Coupling", "Oil Filter", "Pressure Valve",
              "Fan Blade", "Thermocouple", "Pump Impeller", "Limit Switch", "Gasket Set"]
parts = []
for i in range(1, 61):
    base = PART_NAMES[(i - 1) % len(PART_NAMES)]
    unit_cost = round(float(rng.lognormal(5, 0.9)), 2)
    parts.append({
        "part_id": f"SP{i:03d}",
        "part_name": f"{base} #{(i - 1) // len(PART_NAMES) + 1}",
        "asset_id": rng.choice(assets["asset_id"]),
        "unit_cost": unit_cost,
        "current_stock": int(rng.integers(0, 40)),
        "reorder_level": int(rng.integers(5, 20)),
        "avg_monthly_use": round(float(rng.uniform(1, 12)), 1),
    })
parts = pd.DataFrame(parts)

# ---------------------------------------------------------------- vendors
vendors = pd.DataFrame({
    "part_id": parts["part_id"],
    "vendor": rng.choice(["Vendor-A", "Vendor-B", "Vendor-C", "Vendor-D"], len(parts)),
    "lead_time_days": rng.integers(3, 45, len(parts)),
})
vendors["delay_std_days"] = (vendors["lead_time_days"] * rng.uniform(0.1, 0.4, len(parts))).round(1)
vendors["on_time_rate"] = rng.uniform(0.6, 0.98, len(parts)).round(2)

# ---------------------------------------------------------------- production schedule
months = pd.period_range(START, END, freq="M")
production = pd.DataFrame([
    {"month": str(m), "line": ln,
     # seasonal load (peak Q4) + noise
     "planned_load_pct": round(float(np.clip(70 + 15 * np.sin((m.month - 6) / 12 * 2 * np.pi)
                                              + rng.normal(0, 5), 40, 100)), 1)}
    for m in months for ln in ["Line-1", "Line-2", "Line-3", "Line-4"]
])
load = production.set_index(["month", "line"])["planned_load_pct"]

# ---------------------------------------------------------------- work orders + breakdowns + sensors
NOISE = [str.lower, str.upper, lambda s: s.replace(" ", "-"), lambda s: s + " ", lambda s: s]
wo, breakdowns, sensors = [], [], []
part_by_asset = parts.groupby("asset_id")["part_id"].apply(list).to_dict()
name_of = parts.set_index("part_id")["part_name"].to_dict()

for _, a in assets.iterrows():
    a_parts = part_by_asset.get(a.asset_id, [])
    health = 0.0                       # 0 = healthy, rises toward failure
    for d in DAYS:
        lp = load.get((str(d.to_period("M")), a.line), 70) / 100
        health += rng.uniform(0, 0.012) * lp
        fail = rng.random() < a.failure_rate * lp * (1 + 2 * health) / 1.4
        if d.dayofweek == 0:           # weekly sensor reading
            sensors.append({
                "asset_id": a.asset_id, "date": d,
                "vibration_mm_s": round(2 + 6 * health + rng.normal(0, 0.4), 2),
                "temperature_c": round(60 + 25 * health + rng.normal(0, 2), 1),
                "runtime_hours": round(168 * lp, 1),
            })
        if fail and a_parts:
            dt = round(float(rng.gamma(2, 3 if a.criticality != "A" else 5)), 1)
            breakdowns.append({"asset_id": a.asset_id, "date": d, "downtime_hours": dt})
            for p in rng.choice(a_parts, size=min(len(a_parts), rng.integers(1, 3)), replace=False):
                wo.append({"date": d, "asset_id": a.asset_id, "part_id": p, "work_type": "Corrective",
                           "qty_used": int(rng.integers(1, 4)), "downtime_hours": dt})
            health = 0.0               # repaired
        elif d.day in (5, 15, 25) and a_parts and rng.random() < 0.5:   # preventive maintenance
            p = rng.choice(a_parts)
            wo.append({"date": d, "asset_id": a.asset_id, "part_id": p, "work_type": "Preventive",
                       "qty_used": int(rng.integers(1, 3)), "downtime_hours": 0.0})
            health = max(0.0, health - 0.3)

work_orders = pd.DataFrame(wo)
# make part names messy (duplicates/casing/spacing) -> forces a cleaning step
work_orders["part_name_raw"] = [rng.choice(NOISE)(name_of[p]) for p in work_orders["part_id"]]
work_orders["maintenance_note"] = rng.choice(
    ["bearing noise reported", "leak found during inspection", "overheating alarm",
     "routine replacement", "vibration above limit", "operator reported stoppage"], len(work_orders))
# a few real duplicate rows
work_orders = pd.concat([work_orders, work_orders.sample(15, random_state=1)]).sort_values("date")

# ---------------------------------------------------------------- save
tables = {"assets": assets, "spare_parts": parts, "vendors": vendors, "production_schedule": production,
          "work_orders": work_orders, "sensor_readings": pd.DataFrame(sensors),
          "breakdown_events": pd.DataFrame(breakdowns)}
for name, df in tables.items():
    df.to_csv(f"data/{name}.csv", index=False)
    print(f"{name:22s} {len(df):6d} rows")
