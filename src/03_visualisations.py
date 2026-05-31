import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path

df = pd.read_csv("data/cleaned_appointments.csv")

Path("visuals").mkdir(exist_ok=True)

# Chart 1: overall attendance
plt.figure(figsize=(7, 5))
sns.countplot(data=df, x="no_show")
plt.title("Appointment Attendance Status")
plt.xlabel("No-show")
plt.ylabel("Number of Appointments")
plt.tight_layout()
plt.savefig("visuals/attendance_status.png")
plt.close()

# Chart 2: no-show rate by age group
age_summary = (
    df.groupby("age_group", observed=False)["no_show_binary"]
    .mean()
    .reset_index()
)

plt.figure(figsize=(8, 5))
sns.barplot(data=age_summary, x="age_group", y="no_show_binary")
plt.title("No-show Rate by Age Group")
plt.xlabel("Age Group")
plt.ylabel("No-show Rate")
plt.tight_layout()
plt.savefig("visuals/no_show_by_age_group.png")
plt.close()

# Chart 3: no-show rate by waiting time
waiting_summary = (
    df.groupby("waiting_time_group", observed=False)["no_show_binary"]
    .mean()
    .reset_index()
)

plt.figure(figsize=(8, 5))
sns.barplot(data=waiting_summary, x="waiting_time_group", y="no_show_binary")
plt.title("No-show Rate by Waiting Time")
plt.xlabel("Waiting Time")
plt.ylabel("No-show Rate")
plt.tight_layout()
plt.savefig("visuals/no_show_by_waiting_time.png")
plt.close()

print("Visualisations saved in visuals folder.")