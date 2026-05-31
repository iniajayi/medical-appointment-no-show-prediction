import streamlit as st
import pandas as pd
import plotly.express as px
import pickle

# Load data and model
df = pd.read_csv("data/cleaned_appointments.csv")

with open("models/no_show_model.pkl", "rb") as file:
    model = pickle.load(file)

# Page setup
st.set_page_config(
    page_title="Medical Appointment No-show Dashboard",
    layout="wide"
)

# Simple custom styling
st.markdown("""
<style>
.stApp {
    background-color: #f7fbff;
}

section[data-testid="stSidebar"] {
    background-color: white;
    border-right: 2px solid #cfe8ff;
}

h1, h2, h3 {
    color: #124559 !important;
}

p, label, li {
    color: #124559 !important;
}

div[data-testid="metric-container"] {
    background-color: white;
    border: 2px solid #cfe8ff;
    padding: 15px;
    border-radius: 12px;
}

[data-testid="stPlotlyChart"] {
    background-color: white;
    border: 2px solid #cfe8ff;
    border-radius: 12px;
    padding: 5px;
}
</style>
""", unsafe_allow_html=True)

st.title("Medical Appointment No-show Prediction Dashboard")

st.write("""
This dashboard explores missed medical appointments and uses a machine learning model to estimate whether a patient may be at risk of not attending.
""")

# Sidebar filters
st.sidebar.header("Filters")

selected_gender = st.sidebar.multiselect(
    "Gender",
    options=df["gender"].unique(),
    default=df["gender"].unique()
)

selected_age_group = st.sidebar.multiselect(
    "Age group",
    options=df["age_group"].dropna().unique(),
    default=df["age_group"].dropna().unique()
)

selected_waiting_group = st.sidebar.multiselect(
    "Waiting time group",
    options=df["waiting_time_group"].dropna().unique(),
    default=df["waiting_time_group"].dropna().unique()
)

filtered_df = df[
    (df["gender"].isin(selected_gender)) &
    (df["age_group"].isin(selected_age_group)) &
    (df["waiting_time_group"].isin(selected_waiting_group))
]

# KPIs
total_appointments = len(filtered_df)
missed_appointments = filtered_df["no_show_binary"].sum()
no_show_rate = filtered_df["no_show_binary"].mean() * 100
average_waiting_days = filtered_df["waiting_days"].mean()

col1, col2, col3, col4 = st.columns(4)

col1.metric("Total Appointments", f"{total_appointments:,}")
col2.metric("Missed Appointments", f"{missed_appointments:,}")
col3.metric("No-show Rate", f"{no_show_rate:.2f}%")
col4.metric("Average Waiting Days", f"{average_waiting_days:.1f}")

st.divider()

# Chart 1
age_summary = (
    filtered_df
    .groupby("age_group", observed=False)["no_show_binary"]
    .mean()
    .reset_index()
)

fig1 = px.bar(
    age_summary,
    x="age_group",
    y="no_show_binary",
    title="No-show Rate by Age Group",
    labels={
        "age_group": "Age Group",
        "no_show_binary": "No-show Rate"
    }
)

fig1.update_layout(
    plot_bgcolor="white",
    paper_bgcolor="white",
    font=dict(color="#124559"),
    title=dict(font=dict(color="#124559", size=22))
)

st.plotly_chart(fig1, use_container_width=True)

# Chart 2
waiting_summary = (
    filtered_df
    .groupby("waiting_time_group", observed=False)["no_show_binary"]
    .mean()
    .reset_index()
)

fig2 = px.bar(
    waiting_summary,
    x="waiting_time_group",
    y="no_show_binary",
    title="No-show Rate by Waiting Time",
    labels={
        "waiting_time_group": "Waiting Time Group",
        "no_show_binary": "No-show Rate"
    }
)

fig2.update_layout(
    plot_bgcolor="white",
    paper_bgcolor="white",
    font=dict(color="#124559"),
    title=dict(font=dict(color="#124559", size=22))
)

st.plotly_chart(fig2, use_container_width=True)

# Chart 3
sms_summary = (
    filtered_df
    .groupby("sms_received")["no_show_binary"]
    .mean()
    .reset_index()
)

fig3 = px.bar(
    sms_summary,
    x="sms_received",
    y="no_show_binary",
    title="No-show Rate by SMS Reminder Status",
    labels={
        "sms_received": "SMS Received",
        "no_show_binary": "No-show Rate"
    }
)

fig3.update_layout(
    plot_bgcolor="white",
    paper_bgcolor="white",
    font=dict(color="#124559"),
    title=dict(font=dict(color="#124559", size=22))
)

st.plotly_chart(fig3, use_container_width=True)

st.divider()

# Prediction tool
st.subheader("Predict No-show Risk")

st.write("""
Enter patient and appointment details below to estimate whether the patient may be at risk of missing their appointment.
""")

pred_col1, pred_col2, pred_col3 = st.columns(3)

with pred_col1:
    input_gender = st.selectbox("Gender", options=df["gender"].unique())
    input_age = st.number_input("Age", min_value=0, max_value=120, value=35)
    input_waiting_days = st.number_input("Waiting days", min_value=0, max_value=365, value=7)

with pred_col2:
    input_sms = st.selectbox("SMS received", options=[0, 1])
    input_scholarship = st.selectbox("Scholarship", options=[0, 1])
    input_hypertension = st.selectbox("Hypertension", options=[0, 1])

with pred_col3:
    input_diabetes = st.selectbox("Diabetes", options=[0, 1])
    input_alcoholism = st.selectbox("Alcoholism", options=[0, 1])
    input_neighbourhood = st.selectbox(
        "Neighbourhood",
        options=sorted(df["neighbourhood"].unique())
    )

input_age_group = pd.cut(
    [input_age],
    bins=[0, 18, 35, 50, 65, 120],
    labels=["0-18", "19-35", "36-50", "51-65", "66+"],
    include_lowest=True
)[0]

input_waiting_time_group = pd.cut(
    [input_waiting_days],
    bins=[-1, 0, 7, 30, 365],
    labels=["Same day", "1-7 days", "8-30 days", "31+ days"]
)[0]

prediction_data = pd.DataFrame({
    "gender": [input_gender],
    "age": [input_age],
    "neighbourhood": [input_neighbourhood],
    "scholarship": [input_scholarship],
    "hypertension": [input_hypertension],
    "diabetes": [input_diabetes],
    "alcoholism": [input_alcoholism],
    "handicap": [0],
    "sms_received": [input_sms],
    "waiting_days": [input_waiting_days],
    "age_group": [input_age_group],
    "waiting_time_group": [input_waiting_time_group]
})

if st.button("Predict no-show risk"):
    prediction = model.predict(prediction_data)[0]
    probability = model.predict_proba(prediction_data)[0][1] * 100

    if prediction == 1:
        st.error(f"High no-show risk: {probability:.1f}% estimated probability")
    else:
        st.success(f"Lower no-show risk: {probability:.1f}% estimated probability")

st.divider()

st.subheader("Model Performance")

perf_col1, perf_col2, perf_col3, perf_col4 = st.columns(4)

perf_col1.metric("Model Type", "Logistic Regression")
perf_col2.metric("Task", "Classification")
perf_col3.metric("Target", "No-show")
perf_col4.metric("Use Case", "Risk flagging")

st.markdown("""
The model was designed as a baseline classification model. In this type of healthcare operations problem, recall is especially important because the organisation wants to identify as many likely missed appointments as possible.
""")

st.divider()

st.subheader("SQL Analysis Summary")

st.markdown("""
The SQL analysis was used to investigate operational patterns in missed appointments.

- No-show rates were compared across age groups.
- SMS reminder status was analysed to understand its relationship with attendance.
- Waiting time groups were used to explore whether longer delays between scheduling and appointment date increased missed appointments.
- Neighbourhood-level analysis helped identify locations with higher no-show rates.
""")

st.divider()

st.subheader("Recommendations")

st.markdown("""
- Prioritise reminder interventions for patients with longer waiting times.
- Monitor neighbourhoods with consistently higher no-show rates.
- Use no-show risk predictions to support appointment planning and targeted follow-up.
- Combine model outputs with operational judgement rather than using predictions as the sole decision-making tool.
""")

st.divider()

st.subheader("Filtered Data Preview")

st.dataframe(filtered_df, use_container_width=True)