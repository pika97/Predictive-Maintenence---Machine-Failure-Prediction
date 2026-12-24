# Predictive Maintenance: Machine Failure Prediction Using Machine Learning

## 1. Project Overview

Unexpected equipment failures can disrupt manufacturing operations, increase maintenance costs, reduce productivity, and create potential safety risks.

Predictive maintenance uses historical operating data and machine learning to identify patterns associated with equipment failure. This can help organisations make more informed maintenance decisions before failures occur.

This project develops and evaluates supervised machine learning classification models using the **AI4I 2020 Predictive Maintenance Dataset**. The objective is to predict machine failures using operational parameters such as air temperature, process temperature, rotational speed, torque, and tool wear.

With a background in Biomedical Engineering and experience in quality investigations, I was interested in exploring how data-driven approaches can support equipment reliability, failure investigation, and proactive maintenance.

## 2. Business Problem

Unexpected machine failures can result in:

- Production delays and operational downtime.
- Increased repair and maintenance costs.
- Reduced equipment availability.
- Potential product quality issues.
- Health and safety risks.

The project explores whether historical machine operating conditions can be used to identify observations associated with failure and support proactive maintenance planning.

## 3. Project Objectives

- Explore and understand industrial machine operating data.
- Investigate patterns and relationships between operating parameters and machine failures.
- Develop and compare supervised classification models.
- Address the challenges associated with imbalanced failure data.
- Evaluate model performance using appropriate classification metrics.
- Identify how predictive analytics could support equipment reliability and maintenance decisions.

## 4. Dataset

**Dataset:** AI4I 2020 Predictive Maintenance Dataset

The dataset contains 10,000 observations and 14 columns, including:

- Product type
- Air temperature
- Process temperature
- Rotational speed
- Torque
- Tool wear
- Machine failure indicator

The target variable is `Machine failure`:

- `0` – No failure
- `1` – Failure

The dataset is imbalanced, with approximately 3.39% of observations labelled as machine failures. Therefore, model evaluation considers precision, recall, F1-score, and precision-recall performance rather than relying on accuracy alone.

## 5. Technologies and Libraries

| Technology | Application |
|---|---|
| Python | Main programming language |
| Pandas | Data loading and manipulation |
| NumPy | Numerical operations |
| Matplotlib | Data visualisation |
| Scikit-learn | Preprocessing, modelling and evaluation |

## 6. Methodology

The project follows a supervised machine learning workflow:

1. **Data exploration:** Examine dataset structure, data types, missing values, duplicate records, and class distribution.
2. **Preprocessing:** Apply numerical scaling and categorical encoding using `StandardScaler` and `OneHotEncoder`.
3. **Data splitting:** Use an 80:20 stratified training and testing split.
4. **Feature engineering:** Create additional features, including temperature difference, estimated power, and wear multiplied by torque.
5. **Model development:** Train and compare multiple classification algorithms.
6. **Cross-validation:** Use stratified 5-fold cross-validation to assess model performance.
7. **Threshold optimisation:** Explore classification thresholds using the F2-score to give greater importance to identifying failures.
8. **Final evaluation:** Assess the selected model on the held-out test dataset.

## 7. Machine Learning Models

The notebook evaluates the following classifiers:

- Dummy Classifier – baseline comparison.
- Logistic Regression – linear classification approach.
- Random Forest Classifier – ensemble of decision trees.
- HistGradientBoosting Classifier – gradient boosting approach.

Class imbalance is considered during model development through appropriate model configurations and evaluation metrics.

## 8. Model Evaluation

The models are evaluated using:

- Precision
- Recall
- F1-score
- F2-score
- ROC-AUC
- PR-AUC (Average Precision)
- Confusion Matrix
- Precision-Recall Curve

Particular attention is given to recall and precision-recall performance because failing to identify an actual machine failure can have significant operational consequences.

## 9. Results and Discussion

## 9. Results and Discussion

Three machine learning models were compared using precision, recall, F1-score, PR-AUC and ROC-AUC.

### Final Model Comparison

| Model | Threshold | Precision | Recall | F1-score | PR-AUC | ROC-AUC |
|---|---:|---:|---:|---:|---:|---:|
| Logistic Regression | 0.500 | 0.1418 | 0.8235 | 0.2419 | 0.3818 | 0.9070 |
| Random Forest | 0.500 | 0.9062 | 0.4265 | 0.5800 | 0.7720 | 0.9636 |
| HistGradientBoosting | 0.500 | 0.9231 | 0.7059 | 0.8000 | 0.8470 | 0.9689 |
| HistGradientBoosting (Optimised) | 0.058 | 0.6835 | 0.7941 | 0.7347 | 0.8470 | 0.9689 |

### Key Findings

- HistGradientBoosting achieved the strongest default-threshold performance, with an F1-score of 0.80 and ROC-AUC of 0.9689.
- Threshold optimisation increased failure recall from 70.59% to 79.41%.
- The optimised threshold detected 54 of 68 failures, compared with 48 using the default threshold.
- This improvement came at the cost of additional false positives, demonstrating the trade-off between failure detection and unnecessary inspections.

**Selected Model:** HistGradientBoosting, with the default threshold providing the strongest F1-score. The optimised threshold offers higher failure recall when detecting more potential failures is the priority.

## 10. Key Learning Outcomes

Through this project, I explored:

- End-to-end supervised machine learning workflows.
- Data exploration and preprocessing.
- Feature engineering for industrial operating data.
- Classification with imbalanced datasets.
- Cross-validation and model comparison.
- Classification threshold optimisation.
- Evaluation of machine learning models beyond accuracy.

## 11. Future Improvements

Potential extensions include:

- Further investigation of model interpretability and feature importance.
- Testing additional classification algorithms.
- Exploring explainable AI techniques.
- Developing a simple application for interactive failure-risk prediction.
- Investigating how the approach could be adapted to real-world equipment monitoring data.

---

**Project focus:** Machine Learning | Predictive Maintenance | Classification | Industrial Data Analytics
