"""
export_dashboard_data.py
------------------------
Joins three sources into a single flat CSV for the Streamlit dashboard:
  1. medicare_ipps_processed.csv        → Provider metadata (state, name, payments)
  2. hospital_sepsis_analysis_filtered  → Sepsis rates per hospital
  3. sepsis_models/provider_predictions → Model risk tiers (test-set hospitals)

Output: dashboard_data.csv
Columns: Provider_Id, Provider_Name, State, Total_Discharges, Avg_Payment,
         Sepsis_Discharges, Sepsis_Rate, logit_proba, Risk_Tier,
         Has_Model_Prediction
"""

import os
import pandas as pd
import numpy as np

BASE = os.path.dirname(os.path.abspath(__file__))


# ── 1. Provider metadata from processed file ─────────────────────────────────
print("Loading processed data…")
proc = pd.read_csv(
    os.path.join(BASE, "medicare_ipps_processed.csv"),
    usecols=[
        "Rndrng_Prvdr_CCN",
        "Rndrng_Prvdr_Org_Name",
        "Rndrng_Prvdr_State_Abrvtn",
        "Tot_Dschrgs",
        "Avg_Tot_Pymt_Amt",
        "Avg_Mdcr_Pymt_Amt",
    ],
    dtype={"Rndrng_Prvdr_CCN": str},
)
proc = proc.rename(
    columns={
        "Rndrng_Prvdr_CCN": "Provider_Id",
        "Rndrng_Prvdr_Org_Name": "Provider_Name",
        "Rndrng_Prvdr_State_Abrvtn": "State",
        "Tot_Dschrgs": "Tot_Dschrgs_DRG",
        "Avg_Tot_Pymt_Amt": "Avg_Tot_Pymt",
        "Avg_Mdcr_Pymt_Amt": "Avg_Mdcr_Pymt",
    }
)

# Weighted-average payment and total discharges across all DRGs per provider
proc["_pmt_vol"] = proc["Avg_Tot_Pymt"] * proc["Tot_Dschrgs_DRG"]
proc["_mcd_vol"] = proc["Avg_Mdcr_Pymt"] * proc["Tot_Dschrgs_DRG"]

hosp_meta = (
    proc.groupby("Provider_Id", sort=False)
    .agg(
        Provider_Name=("Provider_Name", "first"),
        State=("State", "first"),
        Total_Discharges=("Tot_Dschrgs_DRG", "sum"),
        _pmt_vol=("_pmt_vol", "sum"),
        _mcd_vol=("_mcd_vol", "sum"),
    )
    .reset_index()
)
hosp_meta["Avg_Payment"] = hosp_meta["_pmt_vol"] / hosp_meta["Total_Discharges"]
hosp_meta["Avg_Medicare_Payment"] = hosp_meta["_mcd_vol"] / hosp_meta["Total_Discharges"]
hosp_meta = hosp_meta.drop(columns=["_pmt_vol", "_mcd_vol"])

print(f"  {len(hosp_meta):,} unique providers in processed data")


# ── 2. Sepsis rates per hospital ──────────────────────────────────────────────
print("Loading sepsis analysis…")
sepsis = pd.read_csv(
    os.path.join(BASE, "hospital_sepsis_analysis_filtered.csv"),
    dtype={"Provider_Id": str},
)
# Normalise column names to what we expect
if "Sepsis_Ratio" in sepsis.columns:
    sepsis = sepsis.rename(columns={"Sepsis_Ratio": "Sepsis_Rate"})

sepsis = sepsis[["Provider_Id", "Sepsis_Discharges", "Sepsis_Rate"]].copy()
print(f"  {len(sepsis):,} hospitals in sepsis analysis")


# ── 3. Model predictions (test set) ──────────────────────────────────────────
print("Loading model predictions…")
preds = pd.read_csv(
    os.path.join(BASE, "sepsis_models", "provider_predictions.csv"),
    dtype={"Provider_Id": str},
)

# Three-tier classification from logit probability
def assign_risk_tier(p: float) -> str:
    if p >= 0.70:
        return "High"
    elif p >= 0.30:
        return "Medium"
    return "Low"

preds["Risk_Tier_Model"] = preds["logit_proba"].apply(assign_risk_tier)
preds = preds[["Provider_Id", "logit_proba", "logit_pred", "Risk_Tier_Model"]].copy()
print(f"  {len(preds):,} hospitals in model test set")


# ── 4. Join into flat file ────────────────────────────────────────────────────
print("Building flat file…")

# Base: all hospitals that have sepsis rate data
df = sepsis.merge(hosp_meta, on="Provider_Id", how="left")

# Attach model predictions where available
df = df.merge(preds, on="Provider_Id", how="left")

df["Has_Model_Prediction"] = df["logit_proba"].notna()

# For non-test-set hospitals fall back to rule-based tier from sepsis rate
# (threshold mirrors the 26.9% cutoff used to train the model)
SEPSIS_THRESHOLD = 0.269
df["Risk_Tier"] = df["Risk_Tier_Model"].where(
    df["Has_Model_Prediction"],
    other=df["Sepsis_Rate"].apply(
        lambda r: "High" if r >= SEPSIS_THRESHOLD else "Low"
    ),
)
df = df.drop(columns=["Risk_Tier_Model"])

# Ensure types
df["logit_proba"] = df["logit_proba"].fillna(
    df["Sepsis_Rate"].clip(0, 1)
)

# Drop rows with no state (shouldn't happen but just in case)
df = df.dropna(subset=["State"])

# ── 5. State-level summary (for choropleth) ───────────────────────────────────
state_summary = (
    df.groupby("State", sort=True)
    .agg(
        Hospital_Count=("Provider_Id", "count"),
        Avg_Sepsis_Rate=("Sepsis_Rate", "mean"),
        High_Risk_Count=("Risk_Tier", lambda x: (x == "High").sum()),
        Avg_Payment=("Avg_Payment", "mean"),
        Total_Discharges=("Total_Discharges", "sum"),
    )
    .reset_index()
)
state_summary["High_Risk_Pct"] = (
    state_summary["High_Risk_Count"] / state_summary["Hospital_Count"] * 100
).round(1)
state_summary["Avg_Sepsis_Rate_Pct"] = (state_summary["Avg_Sepsis_Rate"] * 100).round(2)

# ── 6. Save ───────────────────────────────────────────────────────────────────
hosp_out = os.path.join(BASE, "dashboard_data.csv")
state_out = os.path.join(BASE, "dashboard_state_summary.csv")

df.to_csv(hosp_out, index=False)
state_summary.to_csv(state_out, index=False)

print(f"\nSaved {len(df):,} hospitals -> {hosp_out}")
print(f"Saved {len(state_summary):,} states  -> {state_out}")
print("\nHospital-level columns:", df.columns.tolist())
print("\nRisk Tier distribution:")
print(df["Risk_Tier"].value_counts().to_string())
print("\nSample rows:")
print(df.head(3).to_string())
