# Analysis-of-Sleep

Predicting sleep disorders from lifestyle and health data. This project compares a **Random Forest** model against an **SVM** model on a 3-class classification task, then uses **LIME** to explain which features drive individual predictions.

## Dataset

[`Sleep_health_and_lifestyle_dataset.csv`](Sleep_health_and_lifestyle_dataset.csv) — 374 records, 13 features including:

- Demographics: `Age`, `Gender`, `Occupation`
- Sleep: `Sleep Duration`, `Quality of Sleep`
- Health: `Physical Activity Level`, `Stress Level`, `BMI Category`, `Blood Pressure`, `Heart Rate`, `Daily Steps`

**Target — `Sleep Disorder`** (3 classes):
| Class | Count |
|---|---|
| None | 219 |
| Sleep Apnea | 78 |
| Insomnia | 77 |

## Approach

1. **Preprocessing** — split `Blood Pressure` into `Systolic`/`Diastolic`, one-hot encode categorical features (`Gender`, `Occupation`, `BMI Category`), and fill missing `Sleep Disorder` values with `None`.
2. **Train/test split** — 80/20, stratified on `Sleep Disorder` to preserve class balance across the split.
3. **Modeling**
   - **SVM** (`sklearn.svm.SVC`, poly kernel, `class_weight='balanced'`) trained on standardized features.
   - **Random Forest**, tuned via `GridSearchCV` over `n_estimators`, `max_depth`, and `min_samples_split`.
4. **Explainability** — [LIME](https://github.com/marcotcr/lime) is used to explain individual Random Forest predictions, e.g. showing which factors (blood pressure, occupation, BMI category) pushed a specific patient's prediction toward "Sleep Apnea."

## Results

| Model | Test Accuracy |
|---|---|
| SVM | 92.0% |
| Random Forest | 96.0% |

Top predictors of sleep disorders are visualized via Random Forest feature importances.

## Tech Stack

`pandas` · `numpy` · `scikit-learn` · `matplotlib` · `lime`

## Usage

```bash
pip install pandas numpy scikit-learn matplotlib lime
jupyter notebook sleep_analysis.ipynb
```

## Files

- `sleep_analysis.ipynb` — full analysis: preprocessing, model training, evaluation, and LIME explanations
- `Sleep_health_and_lifestyle_dataset.csv` — source data
