import pandas as pd
import streamlit as st

from model.predict import inference, load_artifact
from model.preprocess import CURRENT_YEAR

st.set_page_config(page_title="Used Car Price Predictor", page_icon="🚗", layout="centered")

artifact = load_artifact()
brand_models = artifact["brand_models"]
options = artifact["options"]
year_min, year_max = artifact["year_range"]
metrics = artifact["test_metrics"]


def fmt_inr(x: float) -> str:
    return f"₹{x:,.0f}"


st.title("🚗 Used Car Price Predictor")
st.caption("Estimates the market price of a used car in India. Trained on the CarDekho dataset (prices as of 2020).")

single_tab, batch_tab, about_tab = st.tabs(["Single car", "Batch (CSV upload)", "About the model"])

# ---------------- Single prediction ----------------
with single_tab:
    col1, col2 = st.columns(2)
    with col1:
        brands = sorted(brand_models)
        brand = st.selectbox("Brand", brands, index=brands.index("Maruti") if "Maruti" in brands else 0)
        car_model = st.selectbox("Model", brand_models[brand])
        year = st.slider("Model year", year_min, CURRENT_YEAR, 2015)
        km_driven = st.number_input("Kilometers driven", min_value=0, max_value=1_000_000,
                                    value=50_000, step=1_000)
    with col2:
        fuel = st.selectbox("Fuel type", options["fuel"], index=options["fuel"].index("Petrol"))
        transmission = st.selectbox("Transmission", options["transmission"],
                                    index=options["transmission"].index("Manual"))
        owner = st.selectbox("Owner", options["owner"], index=options["owner"].index("First Owner"))
        seller_type = st.selectbox("Seller type", options["seller_type"],
                                   index=options["seller_type"].index("Individual"))

    car = {"car_model": car_model, "year": year, "km_driven": km_driven, "fuel": fuel,
           "seller_type": seller_type, "transmission": transmission, "owner": owner}

    if st.button("Predict price", type="primary", use_container_width=True):
        result = inference(car)[0]

        st.success(f"### Estimated price: {fmt_inr(result['price'])}")
        st.write(f"Likely range: **{fmt_inr(result['low'])} – {fmt_inr(result['high'])}** "
                 f"(the model's typical error is about ±{artifact['median_pct_error']:.0f}%).")

        # simple "what if" explanation: how the price moves when one input changes
        st.markdown("#### What affects this estimate")
        scenarios = {
            "1 year older": {**car, "year": year - 1},
            "+20,000 km": {**car, "km_driven": km_driven + 20_000},
            "Next owner level": {**car, "owner": "Second Owner" if owner == "First Owner" else "Third Owner"},
            "Other transmission": {**car, "transmission": "Automatic" if transmission == "Manual" else "Manual"},
        }
        rows = []
        for label, changed in scenarios.items():
            new_price = inference(changed)[0]["price"]
            diff = new_price - result["price"]
            rows.append({"If the car was...": label, "Price": fmt_inr(new_price),
                         "Change": f"{'+' if diff >= 0 else '−'}{fmt_inr(abs(diff))} "
                                   f"({diff / result['price'] * 100:+.1f}%)"})
        st.table(pd.DataFrame(rows).set_index("If the car was..."))
        st.caption(f"Car age used by the model: {CURRENT_YEAR - year} years (age = {CURRENT_YEAR} − model year).")

# ---------------- Batch prediction ----------------
with batch_tab:
    st.write("Upload a CSV with these columns: `name` (or `car_model`), `year`, `km_driven`, "
             "`fuel`, `seller_type`, `transmission`, `owner`. The original dataset file works too.")
    uploaded = st.file_uploader("CSV file", type="csv")
    if uploaded is not None:
        try:
            data = pd.read_csv(uploaded)
            preds = pd.DataFrame(inference(data))
            out = data.copy()
            out["predicted_price"] = preds["price"].round(0)
            out["low"] = preds["low"].round(0)
            out["high"] = preds["high"].round(0)
            st.write(f"Predicted {len(out)} cars.")
            st.dataframe(out, use_container_width=True)
            st.download_button("Download predictions", out.to_csv(index=False),
                               "predictions.csv", "text/csv")
        except Exception as e:
            st.error(f"Could not process the file: {e}")

# ---------------- About ----------------
with about_tab:
    st.markdown(f"""
**Model:** {artifact['model_name']} trained on `log(price)`, inside a scikit-learn Pipeline
(One-Hot Encoding + Standard Scaling).

**Features:** brand, car model, fuel, seller type, transmission, owner, car age, log(km driven).

**Test set performance (716 unseen cars):**
""")
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("R² (log price)", f"{metrics['R2 (log price)']:.3f}")
    c2.metric("MAE", fmt_inr(metrics["MAE (INR)"]))
    c3.metric("MAPE", f"{metrics['MAPE (%)']:.1f}%")
    c4.metric("Median error", f"{artifact['median_pct_error']:.1f}%")
    st.caption("Limitations: the dataset has no engine size, power or condition info, "
               "and prices reflect the Indian market around 2020.")
