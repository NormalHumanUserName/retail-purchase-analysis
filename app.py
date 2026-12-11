from pathlib import Path
import json
import joblib
import numpy as np
import pandas as pd
import streamlit as st
import matplotlib.pyplot as plt

st.set_page_config(page_title="Retail Purchase Analysis", page_icon="🛒", layout="wide")
BASE_DIR = Path(__file__).resolve().parent

@st.cache_data
def load_csv(filename):
    path = BASE_DIR / filename
    if not path.exists():
        st.error(f"Missing file: {filename}. Put it in the same folder as app.py.")
        st.stop()
    return pd.read_csv(path)

@st.cache_data
def load_json(filename):
    path = BASE_DIR / filename
    if not path.exists():
        st.error(f"Missing file: {filename}. Put it in the same folder as app.py.")
        st.stop()
    return json.loads(path.read_text(encoding="utf-8"))

@st.cache_resource
def load_model():
    path = BASE_DIR / "predictive_model.joblib"
    if not path.exists():
        st.error("Missing file: predictive_model.joblib. Put it beside app.py.")
        st.stop()
    return joblib.load(path)

metrics = load_json("overview_metrics.json")
model_metrics = load_json("model_metrics.json")
page = st.sidebar.radio(
    "Navigate",
    ["Overview", "Product & Department Analysis", "Pricing Analysis", "Weekly Trends", "Prediction", "Model Performance"]
)

st.sidebar.markdown("---")
st.sidebar.caption("Retail transaction analysis · Linear regression project")

if page == "Overview":
    st.title("🛒 Retail Purchase Analysis")
    st.write("Explore retail transactions, product pricing, purchasing behavior, and a one-week-ahead quantity prediction model.")
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Cleaned transaction rows", f"{metrics['cleaned_transaction_rows']:,}")
    c2.metric("Product-store-week records", f"{metrics['weekly_product_store_records']:,}")
    c3.metric("Departments", f"{metrics['department_count']}")
    c4.metric("Weeks covered", f"{metrics['week_min']}–{metrics['week_max']}")
    c5, c6, c7 = st.columns(3)
    c5.metric("Total sales", f"${metrics['total_sales']:,.2f}")
    c6.metric("Average unit price", f"${metrics['average_unit_price']:.2f}")
    c7.metric("Median unit price", f"${metrics['median_unit_price']:.2f}")
    st.subheader("Project questions")
    st.markdown("1. Does product price have a statistically significant relationship with the quantity purchased?\n2. How accurately can next week's product purchase quantity be predicted using historical prices and transaction information?")
    st.info("The predictive model is evaluated on product-store combinations with purchases in consecutive weeks. It does not represent every possible product-store week, including weeks with no recorded purchase.")

elif page == "Product & Department Analysis":
    st.title("Product & Department Analysis")
    dept = load_csv("department_summary.csv")
    st.write("Compare purchase quantities, prices, and sales across product departments.")
    options = ["All departments"] + sorted(dept["DEPARTMENT"].dropna().unique().tolist())
    chosen = st.selectbox("Choose a department", options)
    view = dept if chosen == "All departments" else dept[dept["DEPARTMENT"] == chosen]
    st.dataframe(view.sort_values("total_sales", ascending=False), use_container_width=True, hide_index=True)
    if chosen == "All departments":
        chart = dept.sort_values("transaction_count", ascending=True)
        fig, ax = plt.subplots(figsize=(10, 7))
        ax.barh(chart["DEPARTMENT"], chart["transaction_count"])
        ax.set_xlabel("Transaction records")
        ax.set_title("Transaction Records by Department")
        fig.tight_layout()
        st.pyplot(fig)
        plt.close(fig)
    else:
        row = view.iloc[0]
        a, b, c = st.columns(3)
        a.metric("Transaction records", f"{int(row['transaction_count']):,}")
        b.metric("Average quantity", f"{row['average_quantity']:.2f}")
        c.metric("Average unit price", f"${row['average_unit_price']:.2f}")

elif page == "Pricing Analysis":
    st.title("Pricing & Purchase Quantity")
    st.write("Explore the relationship between realized unit price and quantity in a sample of cleaned transactions.")
    data = load_csv("price_quantity_sample.csv")
    depts = ["All"] + sorted(data["DEPARTMENT"].dropna().unique().tolist())
    chosen = st.selectbox("Filter by department", depts)
    view = data if chosen == "All" else data[data["DEPARTMENT"] == chosen]
    st.caption(f"Displaying {len(view):,} sampled records.")
    fig, ax = plt.subplots(figsize=(9, 5))
    ax.scatter(view["UNIT_PRICE"], view["QUANTITY"], alpha=0.25, s=12)
    ax.set_xlabel("Realized unit price ($)")
    ax.set_ylabel("Purchase quantity")
    ax.set_title("Unit Price vs. Purchase Quantity")
    fig.tight_layout()
    st.pyplot(fig)
    plt.close(fig)
    st.markdown("**Notebook finding:** Pearson correlation = −0.135; Spearman correlation = −0.269. Both indicate a negative association. Statistical significance does not establish that price causes changes in quantity.")
    st.caption("Unit price is calculated as sales value divided by quantity, so it represents realized transaction price rather than necessarily the shelf price.")

elif page == "Weekly Trends":
    st.title("Weekly Retail Trends")
    weekly = load_csv("weekly_summary.csv").sort_values("WEEK_NO")
    metric = st.selectbox("Choose a measure", ["weekly_quantity", "weekly_sales", "average_unit_price", "product_store_records"], format_func=lambda x: {"weekly_quantity":"Weekly quantity", "weekly_sales":"Weekly sales ($)", "average_unit_price":"Average unit price ($)", "product_store_records":"Product-store records"}[x])
    fig, ax = plt.subplots(figsize=(10, 5))
    ax.plot(weekly["WEEK_NO"], weekly[metric], marker="o", markersize=3)
    ax.set_xlabel("Week number")
    ax.set_ylabel(metric.replace("_", " ").title())
    ax.set_title(f"{metric.replace('_', ' ').title()} by Week")
    ax.grid(alpha=0.25)
    fig.tight_layout()
    st.pyplot(fig)
    plt.close(fig)
    st.dataframe(weekly, use_container_width=True, hide_index=True)

elif page == "Prediction":
    st.title("Predict Weekly Purchase Quantity")
    st.write("Enter the previous week's information. Discount amounts use the dataset's sign convention: discounts are usually negative values.")
    bundle = load_model()
    model = bundle["model"]
    features = bundle["features"]
    with st.form("prediction_form"):
        col1, col2 = st.columns(2)
        with col1:
            prev_qty = st.number_input("Previous week's quantity", min_value=0.0, value=1.0, step=1.0)
            prev_price = st.number_input("Previous week's unit price ($)", min_value=0.0, value=2.50, step=0.10)
            prev_retail = st.number_input("Previous week's retail discount ($)", value=0.0, step=0.10, help="Enter a negative value for a discount, for example -0.50.")
        with col2:
            prev_coupon = st.number_input("Previous week's coupon discount ($)", value=0.0, step=0.10)
            prev_match = st.number_input("Previous week's coupon-match discount ($)", value=0.0, step=0.10)
        submitted = st.form_submit_button("Predict next week's quantity", type="primary")
    if submitted:
        row = pd.DataFrame([[prev_qty, prev_price, prev_retail, prev_coupon, prev_match]], columns=features)
        raw_prediction = float(model.predict(row)[0])
        final_prediction = max(0.0, raw_prediction)
        st.subheader("Prediction result")
        st.metric("Estimated next-week quantity", f"{final_prediction:.2f} units")
        if raw_prediction < 0:
            st.warning(f"The raw linear regression prediction was {raw_prediction:.2f}. It has been adjusted to zero because purchase quantity cannot be negative.")
        st.caption("This is an estimate from the fitted linear regression model, not a guarantee. Its test-set R² after clipping was approximately 0.177.")

elif page == "Model Performance":
    st.title("Predictive Model Performance")
    st.write("The model uses previous-week quantity, unit price, and discount amounts to predict the next week's quantity.")
    c1, c2, c3 = st.columns(3)
    c1.metric("Clipped MAE", f"{model_metrics['mae_clipped']:.3f}")
    c2.metric("Clipped RMSE", f"{model_metrics['rmse_clipped']:.3f}")
    c3.metric("Clipped R²", f"{model_metrics['r2_clipped']:.3f}")
    st.subheader("Baseline comparison")
    compare = pd.DataFrame({
        "Model": ["Previous-week baseline", "Linear regression (original)", "Linear regression (clipped)"],
        "MAE": [model_metrics["baseline_mae"], model_metrics["mae_original"], model_metrics["mae_clipped"]],
        "RMSE": [model_metrics["baseline_rmse"], model_metrics["rmse_original"], model_metrics["rmse_clipped"]],
        "R²": [model_metrics["baseline_r2"], model_metrics["r2_original"], model_metrics["r2_clipped"]]
    })
    st.dataframe(compare, use_container_width=True, hide_index=True)
    st.caption(f"Training observations: {model_metrics['training_observations']:,} · Test observations: {model_metrics['testing_observations']:,}")
    st.subheader("Actual vs. predicted quantities")
    plot_data = load_csv("prediction_plot_sample.csv")
    fig, ax = plt.subplots(figsize=(8, 6))
    ax.scatter(plot_data["actual"], plot_data["predicted"], alpha=0.25, s=12)
    upper = max(float(plot_data["actual"].max()), float(plot_data["predicted"].max()))
    ax.plot([0, upper], [0, upper], linestyle="--", linewidth=1.5, label="Perfect prediction")
    ax.set_xlabel("Actual weekly quantity")
    ax.set_ylabel("Predicted weekly quantity")
    ax.set_title("Actual vs. Predicted Weekly Purchase Quantity")
    ax.legend()
    fig.tight_layout()
    st.pyplot(fig)
    plt.close(fig)
    st.info("The regression model has better RMSE and R² than the baseline, but slightly worse MAE. Its R² is modest, so substantial variation in purchasing behavior remains unexplained.")
    st.warning("Scope limitation: the predictive sample includes only product-store combinations with purchases in consecutive weeks. Weeks without recorded purchases are not represented in this evaluation.")

st.markdown("---")
st.caption("Academic retail transaction analysis · Results are associations and predictions, not evidence of causation.")
