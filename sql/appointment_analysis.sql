-- 1. Overall no-show rate
SELECT
    ROUND(AVG(no_show_binary) * 100, 2) AS no_show_rate_percentage
FROM appointments;

-- 2. No-show rate by age group
SELECT
    age_group,
    COUNT(*) AS total_appointments,
    ROUND(AVG(no_show_binary) * 100, 2) AS no_show_rate_percentage
FROM appointments
GROUP BY age_group
ORDER BY no_show_rate_percentage DESC;

-- 3. No-show rate by SMS reminder status
SELECT
    sms_received,
    COUNT(*) AS total_appointments,
    ROUND(AVG(no_show_binary) * 100, 2) AS no_show_rate_percentage
FROM appointments
GROUP BY sms_received
ORDER BY no_show_rate_percentage DESC;

-- 4. No-show rate by waiting time group
SELECT
    waiting_time_group,
    COUNT(*) AS total_appointments,
    ROUND(AVG(no_show_binary) * 100, 2) AS no_show_rate_percentage
FROM appointments
GROUP BY waiting_time_group
ORDER BY no_show_rate_percentage DESC;

-- 5. Highest no-show neighbourhoods
SELECT
    neighbourhood,
    COUNT(*) AS total_appointments,
    ROUND(AVG(no_show_binary) * 100, 2) AS no_show_rate_percentage
FROM appointments
GROUP BY neighbourhood
HAVING total_appointments >= 100
ORDER BY no_show_rate_percentage DESC
LIMIT 10;

-- 6. No-show rate by health condition
SELECT
    hypertension,
    diabetes,
    COUNT(*) AS total_appointments,
    ROUND(AVG(no_show_binary) * 100, 2) AS no_show_rate_percentage
FROM appointments
GROUP BY hypertension, diabetes
ORDER BY no_show_rate_percentage DESC;