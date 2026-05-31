import pandas as pd
import numpy as np
from pathlib import Path

input_path = Path("data/raw_appointments.csv")
output_path = Path("data/cleaned_appointments.csv")

df = pd.read_csv(input_path)

print("Original shape:", df.shape)
print(df.head())

# Make column names easier to work with
df.columns = (
    df.columns
    .str.strip()
    .str.lower()
    .str.replace("-", "_")
    .str.replace(" ", "_")
)

# Rename columns so they are clearer
df = df.rename(columns={
    "patientid": "patient_id",
    "appointmentid": "appointment_id",
    "scheduledday": "scheduled_day",
    "appointmentday": "appointment_day",
    "hipertension": "hypertension",
    "handcap": "handicap",
    "no_show": "no_show"
})

# Convert dates to datetime format
df["scheduled_day"] = pd.to_datetime(df["scheduled_day"])
df["appointment_day"] = pd.to_datetime(df["appointment_day"])

# Calculate waiting days between booking and appointment
df["waiting_days"] = (
    df["appointment_day"].dt.date - df["scheduled_day"].dt.date
).apply(lambda x: x.days)

# Remove unrealistic rows
df = df[df["age"] >= 0]
df = df[df["waiting_days"] >= 0]

# Convert target into binary
# In this dataset, "Yes" means the patient did NOT attend
df["no_show_binary"] = np.where(df["no_show"] == "Yes", 1, 0)

# Create age groups for analysis
df["age_group"] = pd.cut(
    df["age"],
    bins=[0, 18, 35, 50, 65, 120],
    labels=["0-18", "19-35", "36-50", "51-65", "66+"],
    include_lowest=True
)

# Create waiting time groups
df["waiting_time_group"] = pd.cut(
    df["waiting_days"],
    bins=[-1, 0, 7, 30, 365],
    labels=["Same day", "1-7 days", "8-30 days", "31+ days"]
)

# Clean text columns
df["gender"] = df["gender"].str.strip()
df["neighbourhood"] = df["neighbourhood"].str.strip()

df.to_csv(output_path, index=False)

print("Cleaned shape:", df.shape)
print("Cleaned data saved to:", output_path)
print(df.head())