import streamlit as st

from inference.predict_freight import predict_freight_cost
from inference.predict_invoice_flag import predict_invoice_flag


# ============================================================
# PAGE CONFIGURATION
# ============================================================

st.set_page_config(
    page_title="Vendor Invoice Intelligence Portal",
    page_icon="📦",
    layout="wide"
)


# ============================================================
# CUSTOM CSS
# ============================================================

st.markdown(
    """
<style>

.prediction-card {
    margin-top: 25px;
    padding: 32px;
    border-radius: 18px;
    text-align: center;
    background-color: #11141b;
    border: 1px solid #30343d;
    box-shadow: 0 6px 20px rgba(0, 0, 0, 0.25);
}

.prediction-icon {
    font-size: 52px;
    margin-bottom: 10px;
}

.prediction-label {
    font-size: 14px;
    letter-spacing: 2px;
    font-weight: 600;
    color: #8b93a1;
}

.prediction-title {
    font-size: 30px;
    font-weight: 700;
    margin: 10px 0;
}

.prediction-message {
    font-size: 16px;
    color: #b8bec9;
    line-height: 1.6;
}

.safe {
    border-top: 4px solid #00c896;
}

.safe .prediction-title {
    color: #00c896;
}

.risk {
    border-top: 4px solid #ff4b4b;
}

.risk .prediction-title {
    color: #ff4b4b;
}

.freight-card {
    border-top: 4px solid #4da3ff;
}

.freight-card .prediction-title {
    color: #4da3ff;
}

.prediction-value {
    font-size: 38px;
    font-weight: 700;
    color: #ffffff;
    margin: 15px 0;
}

</style>
""",
    unsafe_allow_html=True
)


# ============================================================
# HEADER SECTION
# ============================================================

st.markdown(
    """
# 📦 Vendor Invoice Intelligence Portal

### AI-Driven Freight Cost Prediction and Invoice Risk Flagging

This internal analytics portal leverages machine learning to:

- **Forecast freight costs accurately**
- **Detect risky or anomalous vendor invoices**
- **Reduce financial leakage and manual workload**
"""
)

st.divider()


# ============================================================
# SIDEBAR SECTION
# ============================================================

st.sidebar.header("Model Selection")

selected_model = st.sidebar.radio(
    "Choose Prediction Module",
    [
        "Freight Cost Prediction",
        "Invoice Manual Approval Flag"
    ]
)

st.sidebar.markdown(
    """
### **Business Impact**

- Improved cost forecasting
- Reduced invoice fraud & anomalies
- Faster finance operations
"""
)


# ============================================================
# FREIGHT COST PREDICTION
# ============================================================

if selected_model == "Freight Cost Prediction":

    st.subheader("📦 Freight Cost Prediction")

    st.markdown(
        """
**Objective:**  
Predict the freight cost for a given invoice using **Invoice Amount**
to support better financial planning, cost management, and vendor negotiation.
"""
    )

    with st.form("freight_form"):

        col1, col2 = st.columns(2)

        # ----------------------------------------------------
        # Quantity
        # ----------------------------------------------------

        with col1:

            quantity = st.number_input(
                "📦 Quantity",
                min_value=1,
                value=1200
            )

        # ----------------------------------------------------
        # Invoice Dollars
        # ----------------------------------------------------

        with col2:

            dollars = st.number_input(
                "💵 Invoice Dollars",
                min_value=1.0,
                value=18500.0
            )

        submitted = st.form_submit_button(
            "Predict Freight Cost"
        )

    # --------------------------------------------------------
    # Freight Prediction
    # --------------------------------------------------------

    if submitted:

        # Current freight model was trained using
        # only the Dollars feature.
        input_data = {
            "Dollars": [dollars]
        }

        try:

            prediction = predict_freight_cost(
                input_data
            )

            freight_cost = prediction[
                "Predicted_Freight"
            ].iloc[0]

            # ------------------------------------------------
            # Freight Prediction Card
            # ------------------------------------------------

            st.markdown(
                f"""
<div class="prediction-card freight-card">
    <div class="prediction-icon">📦</div>
    <div class="prediction-label">PREDICTION RESULT</div>
    <div class="prediction-title">Estimated Freight Cost</div>
    <div class="prediction-value">${freight_cost:,.2f}</div>
    <div class="prediction-message">
        Estimated freight cost for an invoice amount of
        <b>${dollars:,.2f}</b>.
    </div>
</div>
""",
                unsafe_allow_html=True
            )

        except Exception as e:

            st.error(
                f"Unable to generate freight prediction: {e}"
            )


# ============================================================
# INVOICE FLAG PREDICTION
# ============================================================

else:

    st.subheader(
        "📦 Invoice Manual Approval Prediction"
    )

    st.markdown(
        """
**Objective:**  
Predict whether a given invoice requires **manual approval**
based on abnormal cost, freight, and purchase patterns.
"""
    )

    with st.form("invoice_flag_form"):

        col1, col2, col3 = st.columns(3)

        # ----------------------------------------------------
        # Column 1
        # ----------------------------------------------------

        with col1:

            invoice_quantity = st.number_input(
                "Invoice Quantity",
                min_value=1,
                value=100
            )

            freight = st.number_input(
                "Freight Cost",
                min_value=0.0,
                value=50.0
            )

        # ----------------------------------------------------
        # Column 2
        # ----------------------------------------------------

        with col2:

            invoice_dollars = st.number_input(
                "Invoice Dollars",
                min_value=1.0,
                value=3000.0
            )

            total_item_quantity = st.number_input(
                "Total Item Quantity",
                min_value=1,
                value=100
            )

        # ----------------------------------------------------
        # Column 3
        # ----------------------------------------------------

        with col3:

            total_item_dollars = st.number_input(
                "Total Item Dollars",
                min_value=1.0,
                value=2998.0
            )

        submitted = st.form_submit_button(
            "Evaluate Invoice Risk"
        )

    # --------------------------------------------------------
    # Invoice Prediction
    # --------------------------------------------------------

    if submitted:

        input_data = {
            "invoice_quantity": [invoice_quantity],
            "invoice_dollars": [invoice_dollars],
            "Freight": [freight],
            "total_item_quantity": [total_item_quantity],
            "total_item_dollars": [total_item_dollars]
        }

        try:

            prediction = predict_invoice_flag(
                input_data
            )

            flag_prediction = prediction[
                "Predicted_Invoice_Flag"
            ].iloc[0]

            is_flagged = bool(flag_prediction)

            # ------------------------------------------------
            # Risk Result
            # ------------------------------------------------

            if is_flagged:

                st.markdown(
                    """
<div class="prediction-card risk">
    <div class="prediction-icon">⚠️</div>
    <div class="prediction-label">PREDICTION RESULT</div>
    <div class="prediction-title">Manual Review Required</div>
    <div class="prediction-message">
        Potential invoice anomalies detected.<br>
        This invoice should be reviewed before approval.
    </div>
</div>
""",
                    unsafe_allow_html=True
                )

            # ------------------------------------------------
            # Safe Result
            # ------------------------------------------------

            else:

                st.markdown(
                    """
<div class="prediction-card safe">
    <div class="prediction-icon">✅</div>
    <div class="prediction-label">PREDICTION RESULT</div>
    <div class="prediction-title">Safe for Auto-Approval</div>
    <div class="prediction-message">
        No significant anomalies detected.<br>
        Standard automated processing authorized.
    </div>
</div>
""",
                    unsafe_allow_html=True
                )

        except Exception as e:

            st.error(
                f"Unable to evaluate invoice risk: {e}"
            )


# ============================================================
# FOOTER
# ============================================================

st.divider()

st.caption(
    "Vendor Invoice Intelligence Portal • "
    "Machine Learning Decision Support System"
)