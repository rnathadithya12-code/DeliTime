from __future__ import annotations

import io
import math
import re
from datetime import date, datetime, time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import plotly.express as px
import streamlit as st
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import (
    ExtraTreesRegressor,
    HistGradientBoostingRegressor,
    RandomForestRegressor,
    StackingRegressor,
    VotingRegressor,
)
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from foodpredict_models import AverageRegressor


st.set_page_config(page_title="FoodPredict | Delivery intelligence", page_icon="🍱", layout="wide")

TARGET_DEFAULT = "Time_taken (min)"
DEFAULT_DATA = Path(__file__).parent / "data" / "food_delivery_train.csv"
DROP_COLUMNS = {"ID", "Delivery_person_ID", "Time_Order_picked"}
DATE_COL = "Order_Date"
ORDER_TIME_COL = "Time_Orderd"
NUMERIC_RAW = [
    "Delivery_person_Age", "Delivery_person_Ratings", "Restaurant_latitude",
    "Restaurant_longitude", "Delivery_location_latitude",
    "Delivery_location_longitude", "Vehicle_condition", "multiple_deliveries",
]
CAT_RAW = [
    "Weather_conditions", "Road_traffic_density", "Type_of_order",
    "Type_of_vehicle", "Festival", "City",
]


def parse_clock(value: object) -> tuple[float, float]:
    """Parse dataset clock strings, including values such as 24:10:00."""
    if pd.isna(value):
        return np.nan, np.nan
    match = re.search(r"(\d{1,2}):(\d{2})", str(value))
    if not match:
        return np.nan, np.nan
    hour, minute = int(match.group(1)), int(match.group(2))
    return float(hour % 24), float(minute)


def haversine_km(lat1: pd.Series, lon1: pd.Series, lat2: pd.Series, lon2: pd.Series) -> pd.Series:
    radius = 6371.0
    a1, a2 = np.radians(lat1), np.radians(lat2)
    dlat, dlon = np.radians(lat2 - lat1), np.radians(lon2 - lon1)
    a = np.sin(dlat / 2) ** 2 + np.cos(a1) * np.cos(a2) * np.sin(dlon / 2) ** 2
    return 2 * radius * np.arcsin(np.sqrt(np.clip(a, 0, 1)))


def engineer_features(frame: pd.DataFrame) -> pd.DataFrame:
    x = frame.drop(columns=[c for c in DROP_COLUMNS if c in frame.columns], errors="ignore").copy()
    if DATE_COL in x:
        parsed = pd.to_datetime(x[DATE_COL], dayfirst=True, errors="coerce")
        x["Order_month"] = parsed.dt.month
        x["Order_day_of_week"] = parsed.dt.dayofweek
        x["Order_day_of_year"] = parsed.dt.dayofyear
        x["Order_is_weekend"] = parsed.dt.dayofweek.isin([5, 6]).astype(float)
        x = x.drop(columns=[DATE_COL])
    if ORDER_TIME_COL in x:
        parts = x[ORDER_TIME_COL].map(parse_clock)
        x["Order_hour"] = [p[0] for p in parts]
        x["Order_minute"] = [p[1] for p in parts]
        x = x.drop(columns=[ORDER_TIME_COL])
    coord = {"Restaurant_latitude", "Restaurant_longitude", "Delivery_location_latitude", "Delivery_location_longitude"}
    if coord.issubset(x.columns):
        x["Distance_km"] = haversine_km(
            x["Restaurant_latitude"], x["Restaurant_longitude"],
            x["Delivery_location_latitude"], x["Delivery_location_longitude"],
        )
    for col in x.columns:
        if x[col].dtype == "object" or isinstance(x[col].dtype, pd.StringDtype):
            cleaned = x[col].astype("string").str.strip().replace({"": pd.NA, "NaN": pd.NA, "nan": pd.NA})
            x[col] = cleaned.astype(object).where(cleaned.notna(), np.nan)
    return x


def make_preprocessor(x: pd.DataFrame) -> ColumnTransformer:
    numeric = x.select_dtypes(include=["number", "bool"]).columns.tolist()
    categorical = [c for c in x.columns if c not in numeric]
    numeric_pipe = Pipeline([("impute", SimpleImputer(strategy="median")), ("scale", StandardScaler())])
    categorical_pipe = Pipeline([
        ("impute", SimpleImputer(strategy="most_frequent")),
        ("encode", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
    ])
    return ColumnTransformer(
        [("numeric", numeric_pipe, numeric), ("categorical", categorical_pipe, categorical)],
        remainder="drop", verbose_feature_names_out=False,
    )


def make_models(x: pd.DataFrame, seed: int, include_stacking: bool) -> dict[str, Pipeline]:
    pre = make_preprocessor(x)
    rf = RandomForestRegressor(n_estimators=70, max_depth=18, min_samples_leaf=2, max_features=0.9, n_jobs=1, random_state=seed)
    et = ExtraTreesRegressor(n_estimators=70, max_depth=18, min_samples_leaf=2, max_features=0.9, n_jobs=1, random_state=seed)
    hgb = HistGradientBoostingRegressor(max_iter=120, learning_rate=0.08, l2_regularization=1.0, random_state=seed)
    ridge = Ridge(alpha=10.0)
    learners = [("random_forest", rf), ("extra_trees", et), ("hist_gradient_boosting", hgb)]
    raw = {
        "Ridge baseline": ridge,
        "Random Forest": rf,
        "Extra Trees": et,
        "Histogram Gradient Boosting": hgb,
    }
    if include_stacking:
        raw["Stacking Ensemble"] = StackingRegressor(
            estimators=learners, final_estimator=Ridge(alpha=5.0), cv=3, n_jobs=1,
        )
    return {name: Pipeline([("preprocess", make_preprocessor(x)), ("model", model)]) for name, model in raw.items()}


def metric_row(name: str, y_true: pd.Series, pred: np.ndarray) -> dict[str, float | str]:
    return {
        "Model": name,
        "MAE (min)": mean_absolute_error(y_true, pred),
        "RMSE (min)": math.sqrt(mean_squared_error(y_true, pred)),
        "R²": r2_score(y_true, pred),
    }


def format_minutes(value: float) -> str:
    return f"{value:.1f} min"


st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;600;700&family=Manrope:wght@500;600;700;800&display=swap');
html, body, [class*="css"] { font-family: 'DM Sans', sans-serif; }
.stApp { background: #f5f7fb; }
.block-container { padding-top: 1.8rem; max-width: 1440px; }
h1, h2, h3 { font-family: 'Manrope', sans-serif; color: #132a3a; }
.hero { background: linear-gradient(120deg,#0d3541,#116c67 62%,#25a57f); color:#f7fffc; padding:28px 32px; border-radius:20px; margin-bottom:20px; box-shadow:0 12px 34px #113c3920; }
.hero h1 { color:#fff; margin:0; font-size:2.1rem; }
.hero p { color:#d5f3e9; margin:.45rem 0 0; font-size:1rem; }
.mini { color:#678; font-size:.9rem; }
.stMetric { background:white; border:1px solid #e5ebef; padding:14px 16px; border-radius:14px; }
div[data-testid="stSidebar"] { background:#102a38; }
div[data-testid="stSidebar"] * { color:#eef8f5; }
</style>
<div class="hero"><h1>🍱 FoodPredict</h1><p>Ensemble machine learning for delivery time · Explore, compare, predict</p></div>
""", unsafe_allow_html=True)

with st.sidebar:
    st.markdown("## Project controls")
    st.caption("Choose the training data, then compare models and make estimates.")
    uploaded = st.file_uploader("Replace or upload training data (CSV)", type=["csv"])
    if DEFAULT_DATA.exists():
        st.caption("Provided FoodPredict dataset is ready below.")
    test_size = st.slider("Test set size", min_value=0.15, max_value=0.35, value=0.20, step=0.05)
    seed = st.number_input("Random seed", min_value=0, max_value=99999, value=42, step=1)
    include_stacking = st.checkbox("Train stacking ensemble (takes longer)", value=True)
    train = st.button("Train and compare models", type="primary", use_container_width=True)

if uploaded is None and not DEFAULT_DATA.exists():
    st.info("Upload **food_delivery_train.csv** in the sidebar to start. FoodPredict uses historical data; it does not connect to live traffic or delivery tracking.")
    st.markdown("### What the app includes")
    a, b, c = st.columns(3)
    a.markdown("**Model comparison**\n\nRidge baseline, Random Forest, Extra Trees, gradient boosting, voting, and stacking.")
    b.markdown("**Delivery features**\n\nDistance and order-time features, missing value handling, and categorical encoding.")
    c.markdown("**Interactive predictions**\n\nEnter order conditions and get an estimated delivery duration after training.")
    st.stop()

try:
    data = pd.read_csv(uploaded if uploaded is not None else DEFAULT_DATA)
except Exception as exc:
    st.error(f"Could not read this CSV: {exc}")
    st.stop()

if data.empty:
    st.error("The uploaded CSV has no rows.")
    st.stop()
target_guess = TARGET_DEFAULT if TARGET_DEFAULT in data.columns else next((c for c in data.columns if "time" in c.lower() and "taken" in c.lower()), data.columns[-1])
target = st.selectbox("Prediction target", data.columns.tolist(), index=data.columns.get_loc(target_guess))
if not pd.api.types.is_numeric_dtype(data[target]):
    st.error("Choose a numeric target column for delivery-time regression.")
    st.stop()

left, right = st.columns([1.1, 1])
with left:
    st.subheader("Dataset overview")
    st.write(f"**{len(data):,} rows · {len(data.columns)} columns** · Target: **{target}**")
    st.dataframe(data.head(8), use_container_width=True, height=270)
with right:
    st.subheader("Data quality")
    missing = data.isna().sum().rename("Missing values").to_frame()
    missing = missing[missing["Missing values"] > 0].sort_values("Missing values", ascending=False)
    if missing.empty:
        st.success("No missing values detected.")
    else:
        st.dataframe(missing, use_container_width=True, height=230)
    st.caption(f"Target average: {data[target].mean():.1f} min · median: {data[target].median():.1f} min")

if train:
    excluded = {target} | (DROP_COLUMNS & set(data.columns))
    raw_x = data.drop(columns=list(excluded))
    features = engineer_features(raw_x)
    y = pd.to_numeric(data[target], errors="coerce")
    valid = y.notna()
    features, y = features.loc[valid].reset_index(drop=True), y.loc[valid].reset_index(drop=True)
    if features.shape[1] == 0:
        st.error("No usable feature columns remain after excluding the target and identifier fields.")
        st.stop()
    x_train, x_test, y_train, y_test = train_test_split(features, y, test_size=test_size, random_state=int(seed))
    model_map = make_models(x_train, int(seed), include_stacking)
    score_rows, fitted = [], {}
    base_names = ["Random Forest", "Extra Trees", "Histogram Gradient Boosting"]
    stack_name = "Stacking Ensemble"
    total_steps = len(model_map) + 1
    progress = st.progress(0, text="Training models…")
    status = st.empty()
    base_models = [(name, model) for name, model in model_map.items() if name != stack_name]
    for i, (name, model) in enumerate(base_models, start=1):
        status.write(f"Training **{name}** ({i}/{total_steps})")
        model.fit(x_train, y_train)
        fitted[name] = model
        score_rows.append(metric_row(name, y_test, model.predict(x_test)))
        progress.progress(i / total_steps, text=f"Completed {name}")
    vote = AverageRegressor([fitted[name] for name in base_names])
    fitted["Voting Ensemble"] = vote
    score_rows.append(metric_row("Voting Ensemble", y_test, vote.predict(x_test)))
    step = len(base_models) + 1
    progress.progress(step / total_steps, text="Completed Voting Ensemble")
    if include_stacking:
        status.write(f"Training **Stacking Ensemble** ({step + 1}/{total_steps})")
        stacked = model_map[stack_name]
        stacked.fit(x_train, y_train)
        fitted[stack_name] = stacked
        score_rows.append(metric_row(stack_name, y_test, stacked.predict(x_test)))
        step += 1
        progress.progress(step / total_steps, text="Completed Stacking Ensemble")
    results = pd.DataFrame(score_rows).sort_values("MAE (min)").reset_index(drop=True)
    st.session_state["foodpredict_run"] = {
        "models": fitted, "results": results, "features": list(features.columns),
        "raw_columns": list(raw_x.columns), "target": target, "x_test": x_test,
        "y_test": y_test, "test_predictions": {name: model.predict(x_test) for name, model in fitted.items()},
        "seed": int(seed), "test_size": test_size,
    }
    status.success("Training complete. All models used the same held-out test set.")

run = st.session_state.get("foodpredict_run")
if run:
    st.divider()
    st.subheader("Model leaderboard")
    best = run["results"].iloc[0]
    k1, k2, k3 = st.columns(3)
    k1.metric("Best model by MAE", str(best["Model"]))
    k2.metric("Test MAE", format_minutes(float(best["MAE (min)"])))
    k3.metric("Test R²", f"{best['R²']:.3f}")
    lcol, rcol = st.columns([1.1, 1])
    with lcol:
        st.dataframe(run["results"].style.format({"MAE (min)": "{:.3f}", "RMSE (min)": "{:.3f}", "R²": "{:.4f}"}), use_container_width=True, hide_index=True)
    with rcol:
        fig = px.bar(run["results"].sort_values("MAE (min)"), x="MAE (min)", y="Model", orientation="h", color="Model", title="Lower MAE is better", template="plotly_white")
        fig.update_layout(showlegend=False, height=330, margin=dict(l=0,r=10,t=45,b=10))
        st.plotly_chart(fig, use_container_width=True)

    st.subheader("Prediction quality")
    best_name = str(best["Model"])
    actual = run["y_test"].to_numpy()
    predicted = run["test_predictions"][best_name]
    fig2 = px.scatter(x=actual, y=predicted, labels={"x": "Actual delivery time (min)", "y": "Predicted delivery time (min)"}, title=f"Actual vs predicted · {best_name}", template="plotly_white", opacity=.45)
    lo, hi = float(min(actual.min(), predicted.min())), float(max(actual.max(), predicted.max()))
    fig2.add_shape(type="line", x0=lo, y0=lo, x1=hi, y1=hi, line=dict(color="#e87442", dash="dash"))
    fig2.update_layout(height=390)
    st.plotly_chart(fig2, use_container_width=True)

    st.subheader("Predict a delivery")
    st.caption("Enter order-time information available when the order is placed. Pickup time and row IDs are excluded to avoid leakage.")
    raw_cols = run["raw_columns"]
    known = set(raw_cols)
    with st.form("prediction_form"):
        entries: dict[str, object] = {}
        cols = st.columns(3)
        for i, col in enumerate(raw_cols):
            box = cols[i % 3]
            if col == DATE_COL:
                val = box.date_input("Order date", value=date.today())
                entries[col] = val.strftime("%d-%m-%Y")
            elif col == ORDER_TIME_COL:
                val = box.time_input("Order time", value=time(19, 0))
                entries[col] = val.strftime("%H:%M")
            elif col in CAT_RAW:
                opts = sorted(data[col].dropna().astype(str).unique().tolist()) if col in data else []
                entries[col] = box.selectbox(col.replace("_", " ").title(), opts) if opts else box.text_input(col.replace("_", " ").title())
            else:
                series = pd.to_numeric(data[col], errors="coerce") if col in data else pd.Series(dtype=float)
                default = float(series.median()) if series.notna().any() else 0.0
                entries[col] = box.number_input(col.replace("_", " ").title(), value=default, format="%.4f")
        chosen = st.selectbox("Model for this prediction", run["results"]["Model"].tolist(), index=run["results"]["Model"].tolist().index(best_name), key="prediction_model")
        submitted = st.form_submit_button("Estimate delivery time", type="primary")
    if submitted:
        one = pd.DataFrame([entries])
        one = engineer_features(one)
        one = one.reindex(columns=run["features"])
        estimate = float(run["models"][chosen].predict(one)[0])
        st.success(f"Estimated delivery time: **{max(0, estimate):.0f} minutes** ({estimate:.1f} min)")

    with st.expander("Previous experiment results (reference)"):
        st.caption("Recorded in the project brief. These scores are reference-only until their original split and settings are confirmed against this run.")
        history = pd.DataFrame([
            {"Model": "Stacking", "MAE (min)": 3.8663, "RMSE (min)": 4.9530, "R²": .7219},
            {"Model": "Random Forest", "MAE (min)": 3.8469, "RMSE (min)": 4.9536, "R²": .7219},
            {"Model": "Extra Trees", "MAE (min)": 4.1341, "RMSE (min)": 5.3851, "R²": .6713},
            {"Model": "Gradient Boosting", "MAE (min)": 4.8875, "RMSE (min)": 6.2280, "R²": .5604},
        ])
        st.dataframe(history, hide_index=True, use_container_width=True)

    st.subheader("Download your trained model")
    export_name = st.selectbox("Model to save", run["results"]["Model"].tolist(), key="export_model")
    payload = io.BytesIO()
    joblib.dump({"pipeline": run["models"][export_name], "target": run["target"], "features": run["features"], "model_name": export_name}, payload)
    st.download_button("Download model (.joblib)", data=payload.getvalue(), file_name="foodpredict_model.joblib", mime="application/octet-stream")

st.divider()
st.caption("FoodPredict · Historical-data demonstration · Results depend on the uploaded data, split, and random seed.")
