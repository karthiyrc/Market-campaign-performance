"""
pages/2_Profit_Loss_Prediction.py
Profit / Loss Prediction Page (Classification)
"""

import streamlit as st
import pandas as pd
import joblib

st.set_page_config(page_title="Profit/Loss Prediction", page_icon="✅", layout="wide")

# ═══════════════════════════════════════════════════════════
# LOAD MODEL AND ENCODERS
# ═══════════════════════════════════════════════════════════

@st.cache_resource
def load_classification_assets():
    profit_loss_model = joblib.load('profit_loss_model.pkl')
    le_campaign = joblib.load('le_campaign.pkl')
    le_audience = joblib.load('le_audience.pkl')
    le_language = joblib.load('le_language.pkl')
    le_segment = joblib.load('le_segment.pkl')
    channel_columns = joblib.load('channel_columns.pkl')
    classification_features = joblib.load('classification_features.pkl')
    return (profit_loss_model, le_campaign, le_audience, le_language,
            le_segment, channel_columns, classification_features)

try:
    (profit_loss_model, le_campaign, le_audience, le_language,
     le_segment, channel_columns, classification_features) = load_classification_assets()
    assets_loaded = True
except FileNotFoundError as e:
    assets_loaded = False
    st.error(f"Required file not found: {e}")

# ═══════════════════════════════════════════════════════════
# PAGE CONTENT
# ═══════════════════════════════════════════════════════════

st.title("✅ Profit / Loss Prediction")
st.markdown("Predict whether a campaign will be **Profitable** or result in a **Loss**.")
st.markdown("---")

if assets_loaded:

    st.subheader("Campaign Details")

    col1, col2, col3 = st.columns(3)

    with col1:
        campaign_type = st.selectbox("Campaign Type", options=le_campaign.classes_.tolist())
        target_audience = st.selectbox("Target Audience", options=le_audience.classes_.tolist())
        language = st.selectbox("Language", options=le_language.classes_.tolist())
        customer_segment = st.selectbox("Customer Segment", options=le_segment.classes_.tolist())

    with col2:
        duration = st.number_input("Duration (days)", min_value=1, max_value=90, value=20)
        impressions = st.number_input("Impressions", min_value=0, value=55000, step=1000)
        clicks = st.number_input("Clicks", min_value=0, value=5000, step=100)
        leads = st.number_input("Leads", min_value=0, value=2500, step=50)

    with col3:
        conversions = st.number_input("Conversions", min_value=0, value=1600, step=50)
        acquisition_cost = st.number_input("Acquisition Cost (₹)", min_value=0.01, value=150.0, step=10.0)
        engagement_score = st.number_input("Engagement Score", min_value=0.0, max_value=100.0, value=15.0, step=1.0)

    st.markdown("**Channels Used** (select all that apply)")
    channel_cols_ui = st.columns(len(channel_columns))
    selected_channels = {}
    for i, channel in enumerate(channel_columns):
        with channel_cols_ui[i]:
            selected_channels[channel] = st.checkbox(channel, value=(i == 0), key=f"cls_{channel}")

    st.markdown("---")

    if st.button("🔮 Predict Profit/Loss", type="primary"):

        campaign_type_enc = le_campaign.transform([campaign_type])[0]
        target_audience_enc = le_audience.transform([target_audience])[0]
        language_enc = le_language.transform([language])[0]
        customer_segment_enc = le_segment.transform([customer_segment])[0]

        input_data = {
            'Campaign_Type': campaign_type_enc,
            'Target_Audience': target_audience_enc,
            'Duration': duration,
            'Impressions': impressions,
            'Clicks': clicks,
            'Leads': leads,
            'Conversions': conversions,
            'Language': language_enc,
            'Engagement_Score': engagement_score,
            'Customer_Segment': customer_segment_enc,
            'Acquisition_Cost': acquisition_cost,
        }
        for channel in channel_columns:
            input_data[channel] = 1 if selected_channels[channel] else 0

        input_df = pd.DataFrame([input_data])
        input_df_class = input_df.reindex(columns=classification_features, fill_value=0)

        predicted_class = profit_loss_model.predict(input_df_class)[0]
        predicted_proba = profit_loss_model.predict_proba(input_df_class)[0]

        st.markdown("## Prediction Result")

        label = "Profit" if predicted_class == 1 else "Loss"
        emoji = "✅" if predicted_class == 1 else "⚠️"
        confidence = predicted_proba[predicted_class] * 100

        st.metric(label=f"{emoji} Predicted Outcome", value=label, delta=f"{confidence:.1f}% confidence")

        if predicted_class == 1:
            st.success("This campaign configuration is predicted to be **profitable**.")
        else:
            st.warning(
                "This campaign configuration is predicted to result in a **loss**. "
                "Consider adjusting channels, target audience, or acquisition cost."
            )

        with st.expander("📋 View Input Summary"):
            st.dataframe(input_df)

else:
    st.info(
        "Please make sure profit_loss_model.pkl, the encoder .pkl files, "
        "channel_columns.pkl, and classification_features.pkl are in the "
        "same folder as app.py."
    )
