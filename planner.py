"""Core logic: clean -> forecast demand -> asset risk (ML) -> priorities -> alerts -> NL assistant."""
import re
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier

D = "data/"
CRIT_W = {"A": 3, "B": 2, "C": 1}


# ------------------------------------------------------------ 1. load + clean
def load_clean():
    assets = pd.read_csv(D + "assets.csv")
    parts = pd.read_csv(D + "spare_parts.csv")
    vendors = pd.read_csv(D + "vendors.csv")
    prod = pd.read_csv(D + "production_schedule.csv")
    wo = pd.read_csv(D + "work_orders.csv", parse_dates=["date"])
    sens = pd.read_csv(D + "sensor_readings.csv", parse_dates=["date"])
    bd = pd.read_csv(D + "breakdown_events.csv", parse_dates=["date"])

    # standardise messy part names (case, hyphens, spaces) and drop duplicate rows
    norm = lambda s: re.sub(r"[\s\-]+", " ", str(s)).strip().lower()
    wo["part_name_clean"] = wo["part_name_raw"].map(norm)
    wo = wo.drop_duplicates().copy()
    parts["part_name_clean"] = parts["part_name"].map(norm)
    wo["part_id"] = wo["part_id"].fillna(wo["part_name_clean"].map(
        parts.set_index("part_name_clean")["part_id"]))
    return assets, parts, vendors, prod, wo, sens, bd


# ------------------------------------------------------------ 2. asset failure risk (Random Forest)
def asset_risk(assets, sens, bd):
    s = sens.sort_values(["asset_id", "date"]).copy()
    g = s.groupby("asset_id")
    s["vib_trend"] = s["vibration_mm_s"] - g["vibration_mm_s"].shift(4)
    s["temp_trend"] = s["temperature_c"] - g["temperature_c"].shift(4)
    s = s.dropna()
    # label: breakdown within next 30 days of this reading
    def label(r):
        b = bd[bd.asset_id == r.asset_id].date
        return int(((b > r.date) & (b <= r.date + pd.Timedelta(days=30))).any())
    s["y"] = s.apply(label, axis=1)
    s = s.merge(assets[["asset_id", "install_year"]], on="asset_id")
    s["age"] = 2025 - s["install_year"]
    X_cols = ["vibration_mm_s", "temperature_c", "vib_trend", "temp_trend", "runtime_hours", "age"]
    model = RandomForestClassifier(n_estimators=150, max_depth=6, class_weight="balanced", random_state=0)
    model.fit(s[X_cols], s["y"])
    latest = s.sort_values("date").groupby("asset_id").tail(1).copy()
    latest["risk"] = model.predict_proba(latest[X_cols])[:, 1].round(3)
    imp = dict(zip(X_cols, model.feature_importances_))
    return latest[["asset_id", "vibration_mm_s", "temperature_c", "vib_trend", "risk"]], imp


# ------------------------------------------------------------ 3. demand forecast
def forecast(parts, wo, horizon=3):
    m = (wo.assign(month=wo["date"].dt.to_period("M"))
           .groupby(["part_id", "month"])["qty_used"].sum().unstack(fill_value=0))
    m = m.reindex(columns=pd.period_range(m.columns.min(), m.columns.max(), freq="M"), fill_value=0)
    ewm = m.apply(lambda r: r.ewm(alpha=0.4).mean().iloc[-1], axis=1)  # smoothing baseline
    out = parts[["part_id"]].copy()
    out["monthly_forecast"] = out["part_id"].map(ewm).fillna(0)
    out["demand_outlook"] = out["monthly_forecast"] * horizon
    return out, m


# ------------------------------------------------------------ 4. priorities + alerts
def build_plan():
    assets, parts, vendors, prod, wo, sens, bd = load_clean()
    risk, imp = asset_risk(assets, sens, bd)
    fc, hist = forecast(parts, wo)

    df = (parts.merge(fc, on="part_id").merge(vendors, on="part_id")
               .merge(assets[["asset_id", "asset_type", "line", "criticality"]], on="asset_id")
               .merge(risk[["asset_id", "risk"]], on="asset_id"))
    # risk-adjusted demand: higher failure risk -> more parts expected
    df["adj_monthly"] = df["monthly_forecast"] * (1 + df["risk"])
    daily = (df["adj_monthly"] / 30).clip(lower=0.01)
    df["days_cover"] = (df["current_stock"] / daily).round(1)
    df["lead_demand"] = (daily * (df["lead_time_days"] + df["delay_std_days"])).round(1)
    df["safety_stock"] = (daily * df["delay_std_days"] * 1.65).round(1)
    df["reorder_point"] = (df["lead_demand"] + df["safety_stock"]).round(1)
    df["shortage_gap"] = (df["reorder_point"] - df["current_stock"]).round(1)
    df["alert"] = np.where(df["shortage_gap"] > 0,
                           np.where(df["days_cover"] < df["lead_time_days"], "CRITICAL", "REORDER"), "OK")
    # overstock: > 6 months of cover and low risk
    df.loc[(df["days_cover"] > 180) & (df["risk"] < 0.3) & (df["alert"] == "OK"), "alert"] = "OVERSTOCK"

    # priority score: criticality x failure risk x shortage urgency (0-100)
    urgency = (df["shortage_gap"].clip(lower=0) / df["reorder_point"].clip(lower=1)).clip(upper=1)
    raw = df["criticality"].map(CRIT_W) * (0.3 + df["risk"]) * (0.2 + urgency)
    df["priority_score"] = (100 * raw / raw.max()).round(1)

    def why(r):
        bits = [f"asset {r.asset_id} is criticality {r.criticality}",
                f"failure risk {r.risk:.0%}",
                f"stock covers {r.days_cover:.0f} days vs {r.lead_time_days} day lead time"]
        if r.alert in ("CRITICAL", "REORDER"):
            bits.append(f"order ~{max(0, round(r.shortage_gap + r.adj_monthly))} units")
        if r.alert == "OVERSTOCK":
            bits = ["excess stock, low risk: hold off reordering"] + bits[:1]
        return "; ".join(bits)
    df["reason"] = df.apply(why, axis=1)
    df = df.sort_values("priority_score", ascending=False).reset_index(drop=True)

    # maintenance ranking per asset
    mp = (df.groupby("asset_id").agg(criticality=("criticality", "first"), risk=("risk", "first"),
                                     parts_at_risk=("alert", lambda s: int(s.isin(["CRITICAL", "REORDER"]).sum())))
            .reset_index().merge(risk[["asset_id", "vibration_mm_s", "temperature_c"]], on="asset_id"))
    mp["maint_priority"] = (100 * mp["criticality"].map(CRIT_W) * (0.2 + mp["risk"]) / 3).round(1)
    mp["reason"] = mp.apply(lambda r: f"criticality {r.criticality}, failure risk {r.risk:.0%}, "
                                      f"vibration {r.vibration_mm_s} mm/s, {r.parts_at_risk} part(s) short", axis=1)
    mp = mp.sort_values("maint_priority", ascending=False).reset_index(drop=True)
    return df, mp, hist, imp


# ------------------------------------------------------------ 5. natural-language assistant (rule-based intents)
def ask(q, df, mp):
    q = q.lower()
    m = re.search(r"(ast\d{3})", q)
    p = re.search(r"(sp\d{3})", q)
    if p:
        r = df[df.part_id == p.group(1).upper()]
        return r.iloc[0]["reason"] if len(r) else "Part not found."
    if m:
        a = mp[mp.asset_id == m.group(1).upper()]
        return a.iloc[0]["reason"] if len(a) else "Asset not found."
    if any(k in q for k in ["service", "maintenance", "maintain", "asset"]):
        t = mp.head(5)
        return "Top maintenance priorities:\n" + "\n".join(
            f"{i+1}. {r.asset_id}: {r.reason}" for i, r in t.iterrows())
    if any(k in q for k in ["overstock", "excess", "too much"]):
        t = df[df.alert == "OVERSTOCK"].head(5)
        return "Overstocked parts:\n" + "\n".join(f"- {r.part_id} {r.part_name}: {r.days_cover:.0f} days cover" for _, r in t.iterrows()) if len(t) else "No overstock found."
    if any(k in q for k in ["short", "stock", "run out", "reorder", "order", "critical"]):
        t = df[df.alert.isin(["CRITICAL", "REORDER"])].head(5).reset_index(drop=True)
        return "Reorder first:\n" + "\n".join(f"{i+1}. {r.part_id} {r.part_name} [{r.alert}]: {r.reason}" for i, r in t.iterrows()) if len(t) else "No shortages expected."
    return "Try: 'Which parts will run short?', 'What should we service first?', 'Why is SP012 flagged?', 'Show overstock'."


if __name__ == "__main__":
    df, mp, hist, imp = build_plan()
    print(df["alert"].value_counts(), "\n")
    print(df[["part_id", "part_name", "alert", "days_cover", "priority_score"]].head(8).to_string(), "\n")
    print(mp.head(5)[["asset_id", "criticality", "risk", "maint_priority"]].to_string(), "\n")
    print(imp)
    for q in ["Which parts will run short?", "What should we service first?", "show overstock"]:
        print("\nQ:", q, "\n" + ask(q, df, mp))
