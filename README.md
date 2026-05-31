# Medical Appointment No-show Prediction

## Live Dashboard

Add your Streamlit link here after deployment.

## Project Overview

This project analyses missed medical appointments and builds a machine learning model to estimate whether a patient may be at risk of not attending their appointment.

Missed appointments are a real healthcare operations problem because they waste clinical capacity, increase waiting times and reduce service efficiency.

## Dataset

The dataset used is the Kaggle Medical Appointment No Shows dataset.

It contains over 110,000 medical appointments and includes patient, appointment and health-related variables.

## Tools Used

- Python
- pandas
- NumPy
- SQL / SQLite
- Matplotlib
- Seaborn
- Plotly
- Streamlit
- scikit-learn
- Git and GitHub

## Business Problem

Can we identify patients who are more likely to miss appointments so healthcare providers can better target reminders and reduce wasted appointment capacity?

## Project Workflow

1. Downloaded and cleaned appointment data
2. Created new features such as waiting days, age group and waiting time group
3. Stored the cleaned dataset in a SQLite database
4. Used SQL to analyse no-show patterns
5. Created visualisations to explore trends
6. Built a Logistic Regression classification model
7. Integrated the model into a Streamlit dashboard
8. Deployed the dashboard publicly using Streamlit Community Cloud

## SQL Analysis

SQL was used to answer questions such as:

- What is the overall no-show rate?
- Which age groups have the highest no-show rates?
- Does SMS reminder status relate to attendance?
- Do longer waiting times increase no-show risk?
- Which neighbourhoods have the highest no-show rates?

## Machine Learning

A Logistic Regression model was trained to classify whether a patient was likely to miss an appointment.

The model used features including:

- age
- gender
- neighbourhood
- waiting days
- SMS reminder status
- hypertension
- diabetes
- alcoholism
- age group
- waiting time group

## Dashboard Features

The dashboard allows users to:

- filter appointments by gender, age group and waiting time
- view key appointment metrics
- explore no-show rates across different groups
- generate live no-show risk predictions
- read business recommendations

## Key Insights

- Waiting time is an important operational factor to investigate.
- SMS reminder status can be analysed as part of attendance behaviour.
- Age and neighbourhood patterns may help identify groups requiring targeted follow-up.
- Predictive modelling can support healthcare operations, but should not replace human judgement.

## Recommendations

- Target reminder interventions towards higher-risk appointments.
- Monitor neighbourhoods or groups with consistently higher no-show rates.
- Use predictive modelling as a support tool for appointment planning.
- Continue improving the model with more detailed patient and operational data.

## Project Structure

```text
medical-appointment-no-show-prediction/
│
├── dashboard/
│   └── app.py
├── data/
├── models/
├── sql/
├── src/
├── visuals/
├── README.md
├── requirements.txt
└── .gitignore