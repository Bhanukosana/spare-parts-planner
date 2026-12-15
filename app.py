"""Streamlit dashboard. Run: streamlit run app.py"""
import streamlit as st
import pandas as pd
from planner import build_plan, ask

st.set_page_config(page_title="Spare Parts & Maintenance Planner", layout="wide")
st.title("AI-Based Spare Parts Demand & Maintenance Prioritization Planner")

@st.cache_data
def get():
    return build_plan()
df, mp, hist, imp = get()

c1, c2, c3, c4 = st.columns(4)
c1.metric("Critical shortages", int((df.alert == "CRITICAL").sum()))
c2.metric("Reorder soon", int((df.alert == "REORDER").sum()))
c3.metric("Overstocked", int((df.alert == "OVERSTOCK").sum()))
c4.metric("High-risk assets (>40%)", int((mp.risk > 0.4).sum()))

t1, t2, t3, t4 = st.tabs(["Shortage alerts", "Maintenance priorities", "Demand outlook", "Ask the planner"])

with t1:
    st.subheader("Suggested reorder priorities")
    a = df[df.alert != "OK"][["part_id", "part_name", "asset_id", "criticality", "alert", "current_stock",
                              "days_cover", "lead_time_days", "reorder_point", "priority_score", "reason"]]
    st.dataframe(a, use_container_width=True, hide_index=True)

with t2:
    st.subheader("Which assets need preventive attention first")
    st.dataframe(mp[["asset_id", "criticality", "risk", "maint_priority", "reason"]],
                 use_container_width=True, hide_index=True)
    st.bar_chart(pd.Series(imp, name="importance"), height=200)
    st.caption("Chart: what the failure-risk model relies on most.")

with t3:
    st.subheader("Demand history and outlook")
    pid = st.selectbox("Part", df.part_id)
    row = df[df.part_id == pid].iloc[0]
    h = hist.loc[pid].astype(float)
    h.index = h.index.astype(str)
    st.line_chart(h)
    st.write(f"**{row.part_name}**: forecast {row.monthly_forecast:.1f}/month "
             f"(risk-adjusted {row.adj_monthly:.1f}); 3-month outlook {row.demand_outlook:.1f} units.")
    st.info(row.reason)

with t4:
    q = st.text_input("Ask a planning question", "Which parts will run short?")
    if q:
        st.text(ask(q, df, mp))
