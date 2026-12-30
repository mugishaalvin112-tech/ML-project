# Data Dictionary

**Dataset file:** `data/students.csv`
**Dataset type:** Synthetic (fictional) — created for educational demonstration only.
**Number of records:** 150 students
**Target variable:** `final_result`

| Column | Meaning | Data Type | Feature or Target |
|--------|---------|-----------|-------------------|
| attendance_rate | Percentage of school attendance (0–100) | float (numeric) | Feature |
| study_hours | Average study hours per week | float (numeric) | Feature |
| previous_score | Previous academic score (0–100) | float (numeric) | Feature |
| assignment_completion | Percentage of assignments completed (0–100) | float (numeric) | Feature |
| class_participation | Class participation score (0–100) | float (numeric) | Feature |
| final_result | Whether the student is expected to Pass or Fail | string (categorical) | Target |

## How the target was created

The `final_result` column was derived from a weighted combination of the five
features (attendance rate, study hours, previous score, assignment completion,
and class participation), with random noise added. A student is labelled **Pass**
when the combined score is 60 or higher, and **Fail** otherwise.

No column such as "final exam score" was used, so there is no target leakage:
the model must learn from academic and attendance information alone.

## Notes

- This is a synthetic dataset. No real student names or identification numbers
  are included.
- Student names and ID numbers are intentionally excluded because they are not
  useful as model features and would risk exposing personal data.
- Values are realistic but fictional.
