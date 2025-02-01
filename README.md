# Online Education Dropout Prediction

Predicts which online course students will withdraw before completion, using
the [OULAD dataset](https://analyse.kmi.open.ac.uk/open_dataset) (Open
University Learning Analytics Dataset): `studentVle`, `studentAssessment`,
`studentRegistration`, `studentInfo`, `assessments`, `courses`, and `vle`.

## Approach

Student engagement is reconstructed from raw VLE clickstream and assessment
logs into six features per student:

- `spring_session` — whether the student's session was Spring or Fall
- `days_until_first_click` — how long before a student engages at all
- `percentage_active_days` — share of the course length spent active
- `average_clicks_per_day` — overall engagement intensity
- `mean_interaction_gap` — average gap between VLE interactions
- `submission_gap` — gap between assessment due date and submission

The target is a binary withdrawal indicator built from
`studentRegistration`. Outliers in `average_clicks_per_day` are filtered
before modeling. Five classifiers (Logistic Regression, KNN, Gradient
Boosting, Random Forest, SVM) are tuned with `GridSearchCV` (5-fold CV) and
compared on held-out accuracy and AUC.

## Results

| Model | Accuracy | AUC |
|---|---|---|
| Logistic Regression | 0.85 | 0.86 |
| KNN (k=9) | 0.85 | 0.89 |
| SVM (rbf, C=10) | 0.87 | 0.92 |
| Gradient Boosting | 0.87 | **0.93** |
| Random Forest | 0.87 | **0.93** |

Gradient Boosting and Random Forest tie for best AUC at 0.93. Logistic
regression odds ratios show `percentage_active_days` as the strongest
predictor of retention (each point of active-day share cuts withdrawal odds
by roughly 11x), followed by `mean_interaction_gap` and
`days_until_first_click` — students who engage consistently and early are
far less likely to withdraw than students who click a lot in short bursts.

## Notes on this repo

This started as coursework. `final.ipynb` is the canonical version with the
full pipeline: data loading, feature engineering, visualization, and the
model comparison above. `MIT Interview Project_Riya Li.pdf` is the project
presentation.

## Stack

Python, pandas, numpy, scikit-learn, scipy, matplotlib, seaborn.

## Running it

Requires the OULAD CSVs (`studentVle.csv`, `studentAssessment.csv`,
`studentRegistration.csv`, `studentInfo.csv`, `assessments.csv`,
`courses.csv`, `vle.csv`) in the project root — `studentVle.csv` is ~450MB,
not included in version control. Open and run `final.ipynb` top to bottom.
