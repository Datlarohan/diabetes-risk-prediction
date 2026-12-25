# Diabetes Risk Prediction

Predicting diabetes or prediabetes from health survey answers using data analysis and supervised machine learning.

> This is a learning project, not a medical tool.

## Project files
| File | Description |
|---|---|
| [ML_Diabetes_Analysis.ipynb](ML_Diabetes_Analysis.ipynb) | Full code, explanations and outputs |
| [requirements.txt](requirements.txt) | Python libraries used |
| [images/](images/) | Charts from the notebook |

## Dataset
[CDC Diabetes Health Indicators](https://archive.ics.uci.edu/dataset/891/cdc+diabetes+health+indicators) from the UCI Machine Learning Repository.

- 253,680 records and 21 input features
- Target `Diabetes_binary`: 0 = no diabetes (218,334), 1 = prediabetes or diabetes (35,346)
- No missing values
- 24,206 repeated rows (after removing the ID) were kept, since different people can give the same answers

## Workflow
1. Data loading and checks
2. Exploratory data analysis
3. 18 chi-square tests
4. Train-test split (80/20) and feature scaling
5. Training 17 supervised models (SVM and KNN use a 20,000-row sample)
6. Class weights, SMOTE, hyperparameter tuning and threshold selection
7. Final evaluation and prediction test

## Exploratory analysis
![Class distribution](images/class_distribution.png)
![Correlation heatmap](images/correlation_heatmap.png)

In the chi-square tests, general health, high blood pressure, difficulty walking and high cholesterol had the strongest links with diabetes.

## Model comparison (default threshold)
| Model | Accuracy | Precision | Recall | F1 |
|---|---|---|---|---|
| XGBoost | 0.866 | 0.565 | 0.167 | 0.257 |
| LightGBM | 0.866 | 0.560 | 0.161 | 0.250 |
| Random Forest | 0.865 | 0.584 | 0.111 | 0.187 |
| Neural Network (MLP) | 0.865 | 0.556 | 0.150 | 0.236 |
| Gradient Boosting | 0.865 | 0.546 | 0.170 | 0.260 |
| SVM | 0.864 | 0.579 | 0.082 | 0.143 |
| Extra Trees | 0.863 | 0.611 | 0.054 | 0.098 |
| Decision Tree | 0.863 | 0.537 | 0.142 | 0.225 |
| AdaBoost | 0.863 | 0.519 | 0.182 | 0.270 |
| Ridge Classifier | 0.862 | 0.584 | 0.039 | 0.074 |
| Logistic Regression | 0.862 | 0.517 | 0.158 | 0.242 |
| K-Nearest Neighbours | 0.862 | 0.527 | 0.086 | 0.148 |
| SGD Classifier | 0.861 | 0.000 | 0.000 | 0.000 |
| Linear Discriminant Analysis | 0.859 | 0.488 | 0.200 | 0.283 |
| Bernoulli Naive Bayes | 0.813 | 0.369 | 0.482 | 0.418 |
| Quadratic Discriminant Analysis | 0.780 | 0.321 | 0.522 | 0.398 |
| Gaussian Naive Bayes | 0.772 | 0.320 | 0.564 | 0.408 |

![Accuracy comparison](images/accuracy_comparison.png)

Always predicting "no diabetes" gives about 86% accuracy, so accuracy alone is misleading here.

## Final model: tuned LightGBM
Decision threshold: 0.24

| Metric | Test score |
|---|---|
| ROC-AUC | 0.827 |
| Recall | 0.60 |
| Precision | 0.39 |
| F1 | 0.47 |
| Accuracy | 0.81 |

The model finds more real cases than the default models, at the cost of more false alarms.

![Confusion matrix](images/confusion_matrix.png)
![ROC curve](images/roc_curve.png)
![Feature importance](images/feature_importance.png)

## How to run
1. Open [the notebook](ML_Diabetes_Analysis.ipynb) and download it.
2. Upload it to [Google Colab](https://colab.research.google.com).
3. Choose **Runtime > Run all**. The dataset downloads automatically.

To run locally, install the libraries with `pip install -r requirements.txt`.

## Limitations and future work
- The data is self-reported survey data.
- Precision is low, so results need confirmation by a medical test.
- Next steps: better features, probability calibration and a simple web app.

