# Predict Customer Churn

- **Project:** Predict Customer Churn
- **Program:** ML DevOps Engineer Nanodegree (Udacity)

## Project Description
The goal of this project is to identify credit card customers who are most likely to churn. By analyzing customer data (such as age, salary, marital status, and credit card usage), the project builds a machine learning pipeline to predict attrition.

This repository refactors a prototyping Jupyter Notebook into a production-ready Python library. It applies software engineering best practices, including:
- Modular code structure
- PEP 8 coding standards
- Unit testing with `pytest` and `logging`
- Documentation strings

The pipeline creates two models: a **Random Forest Classifier** and a **Logistic Regression** model, comparing their performance and generating feature importance reports.

## Files and Data Description

### Structure
```text
.
├── data/
│   └── bank_data.csv              # The primary dataset
├── images/                        # Generated EDA and Model evaluation plots
│   ├── churn_distribution.png
│   ├── correlation_heatmap.png
│   ├── ...
│   └── roc_curve.png
├── logs/
│   └── churn_library.log          # Execution logs created by the test script
├── models/
│   ├── logistic_model.pkl         # Saved Logistic Regression model
│   └── rfc_model.pkl              # Saved Random Forest model
├── churn_library.py               # Main library containing all functions
├── churn_script_logging_and_tests.py  # Testing and logging script
├── churn_notebook.ipynb           # Original prototyping notebook
├── README.md                      # Project documentation
└── requirements.txt               # Python dependencies