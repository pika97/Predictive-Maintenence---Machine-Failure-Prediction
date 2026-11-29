The Bussiness Problem: The manufacturing company that operates hundreds of machines.

Machines sometimes fail unexpectedly, causing:

Production delays.
Increased maintenance costs.
Equipment downtime.
Product quality issues.
Potential safety risks.
Predictive Maintenance: Machine Failure Prediction Using Machine Learning

Project Overview
This project focuses on developing a supervised machine learning model to predict machine failures using industrial operating data. The objective is to identify potential equipment failures based on parameters such as air temperature, process temperature, rotational speed, torque and tool wear.

I chose predictive maintenance because unexpected equipment failures can lead to production downtime, increased maintenance costs and operational inefficiencies. With my background in Biomedical Engineering and experience in quality investigations, I wanted to explore how machine learning can be applied to equipment reliability, failure prediction and preventive decision-making.

I selected supervised learning because the AI4I 2020 dataset contains labelled historical observations, including a 'Machine Failure' target indicating whether a failure occurred (0 = No Failure, 1 = Failure). This allows a classification model to learn patterns from labelled data and predict failures in previously unseen observations.

Python Libraries and Methods Used
- Python: Main programming language.
- Pandas & NumPy: Data loading, exploration, cleaning and numerical operations.
- Matplotlib: Exploratory data analysis and data visualisation.
- Scikit-learn: Data preprocessing, feature engineering, model training and evaluation.
- Data Cleaning: Missing-value handling, duplicate checks and outlier investigation.
- Preprocessing: Median imputation, feature scaling using StandardScaler and categorical encoding using OneHotEncoder.
- Data Splitting: 80% training and 20% testing.
- Machine Learning Models: Logistic Regression and Random Forest Classifier.
- Model Evaluation: Accuracy, Precision, Recall, F1-score, ROC-AUC, PR-AUC and Confusion Matrix.

Project Objective
To build, evaluate and compare supervised classification models, identify important machine operating parameters associated with failures, and explore how predictive analytics can support proactive equipment maintenance.
