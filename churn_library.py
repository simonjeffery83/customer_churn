# churn_library.py

"""
A library of functions to find customers who are likely to churn.
This library handles data import, exploratory data analysis,
feature engineering, model training, and evaluation.

Author: [Your Name/User]
Date: [Current Date]
"""

# import libraries
import os
import joblib
from matplotlib import category
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import RocCurveDisplay, classification_report

# Set environment variable for headless display
os.environ['QT_QPA_PLATFORM'] = 'offscreen'
sns.set()


def import_data(pth):
    '''
    returns dataframe for the csv found at pth

    input:
            pth: a path to the csv
    output:
            df: pandas dataframe
    '''
    try:
        df = pd.read_csv(pth)
        # Create Churn column based on Attrition_Flag as done in the notebook
        df['Churn'] = df['Attrition_Flag'].apply(
            lambda val: 0 if val == "Existing Customer" else 1
        )
        df = df.drop(columns=['Attrition_Flag'])
        return df
    except FileNotFoundError:
        print(f"Error: The file at {pth} was not found.")
        return None


def perform_eda(df):
    '''
    perform eda on df and save figures to images folder
    input:
            df: pandas dataframe

    output:
            None
    '''
    # Ensure images directory exists
    if not os.path.exists('images'):
        os.makedirs('images')

    # Plot 1: Churn Histogram
    plt.figure(figsize=(20, 10))
    df['Churn'].hist()
    plt.title('Churn Distribution')
    plt.savefig('images/eda/churn_distribution.png')
    plt.close()

    # Plot 2: Customer Age Histogram
    plt.figure(figsize=(20, 10))
    df['Customer_Age'].hist()
    plt.title('Customer Age Distribution')
    plt.savefig('images/eda/customer_age_distribution.png')
    plt.close()

    # Plot 3: Marital Status Bar Plot
    plt.figure(figsize=(20, 10))
    df.Marital_Status.value_counts('normalize').plot(kind='bar')
    plt.title('Marital Status Distribution')
    plt.savefig('images/eda/marital_status_distribution.png')
    plt.close()

    # Plot 4: Total Transaction Count Distplot
    plt.figure(figsize=(20, 10))
    # Using histplot with kde=True as distplot is deprecated/legacy
    sns.histplot(df['Total_Trans_Ct'], stat='density', kde=True)
    plt.title('Total Transaction Count Distribution')
    plt.savefig('images/eda/total_trans_ct_distribution.png')
    plt.close()

    # Plot 5: Correlation Heatmap

    plt.figure(figsize=(20, 10))
    sns.heatmap(
        df.corr(
            numeric_only=True),
        annot=False,
        cmap='Dark2_r',
        linewidths=2)
    plt.title('Correlation Heatmap')
    plt.savefig('images/eda/correlation_heatmap.png')
    plt.close()


def encoder_helper(df, category_lst, response):
    '''
    helper function to turn each categorical column into a new column with
    propotion of churn for each category - associated with cell 15 from the notebook

    input:
            df: pandas dataframe
            category_lst: list of columns that contain categorical features
            response: string of response name [optional argument that could be used for naming variables or index y column]

    output:
            df: pandas dataframe with new columns for
    '''
    for category in category_lst:
        lst = []
        # This selects the 'response' column FIRST, then calculates the mean
        # (Safe & Faster)
        groups = df.groupby(category)[response].mean()
        for val in df[category]:
            lst.append(groups.loc[val])
        # Create new column with the mean encoded values
        df[category + '_' + response] = lst

    return df


def perform_feature_engineering(df, response):
    '''
    input:
              df: pandas dataframe
              response: string of response name [optional argument that could be used for naming variables or index y column]

    output:
              X_train: X training data
              X_test: X testing data
              y_train: y training data
              y_test: y testing data
    '''
    keep_cols = [
        'Customer_Age', 'Dependent_count', 'Months_on_book',
        'Total_Relationship_Count', 'Months_Inactive_12_mon',
        'Contacts_Count_12_mon', 'Credit_Limit', 'Total_Revolving_Bal',
        'Avg_Open_To_Buy', 'Total_Amt_Chng_Q4_Q1', 'Total_Trans_Amt',
        'Total_Trans_Ct', 'Total_Ct_Chng_Q4_Q1', 'Avg_Utilization_Ratio',
        'Gender_Churn', 'Education_Level_Churn', 'Marital_Status_Churn',
        'Income_Category_Churn', 'Card_Category_Churn'
    ]

    # Assign X and y
    # We assume encoder_helper has already been called on df to create the
    # _Churn columns
    X = pd.DataFrame()
    X[keep_cols] = df[keep_cols]
    y = df[response]

    # Train test split
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.3, random_state=42
    )

    return X_train, X_test, y_train, y_test


def classification_report_image(y_train,
                                y_test,
                                y_train_preds_lr,
                                y_train_preds_rf,
                                y_test_preds_lr,
                                y_test_preds_rf):
    '''
    produces classification report for training and testing results and stores report as image
    in images folder
    input:
            y_train: training response values
            y_test:  test response values
            y_train_preds_lr: training predictions from logistic regression
            y_train_preds_rf: training predictions from random forest
            y_test_preds_lr: test predictions from logistic regression
            y_test_preds_rf: test predictions from random forest

    output:
             None
    '''
    # Generate Random Forest Report Image
    plt.rc('figure', figsize=(5, 5))
    # plt.text parameters: x, y, string, kwargs
    plt.text(0.01, 1.25, str('Random Forest Train'), {
             'fontsize': 10}, fontproperties='monospace')
    plt.text(
        0.01, 0.05, str(
            classification_report(
                y_train, y_train_preds_rf)), {
            'fontsize': 10}, fontproperties='monospace')
    plt.text(0.01, 0.6, str('Random Forest Test'), {
             'fontsize': 10}, fontproperties='monospace')
    plt.text(
        0.01, 0.7, str(
            classification_report(
                y_test, y_test_preds_rf)), {
            'fontsize': 10}, fontproperties='monospace')
    plt.axis('off')
    plt.savefig('images/results/rf_classification_report.png')
    plt.close()

    # Generate Logistic Regression Report Image
    plt.figure(figsize=(5, 5))
    plt.text(0.01, 1.25, str('Logistic Regression Train'),
             {'fontsize': 10}, fontproperties='monospace')
    plt.text(
        0.01, 0.05, str(
            classification_report(
                y_train, y_train_preds_lr)), {
            'fontsize': 10}, fontproperties='monospace')
    plt.text(0.01, 0.6, str('Logistic Regression Test'), {
             'fontsize': 10}, fontproperties='monospace')
    plt.text(
        0.01, 0.7, str(
            classification_report(
                y_test, y_test_preds_lr)), {
            'fontsize': 10}, fontproperties='monospace')
    plt.axis('off')
    plt.savefig('images/results/lr_classification_report.png')
    plt.close()


def feature_importance_plot(model, X_data, output_pth):
    '''
    creates and stores the feature importances in pth
    input:
            model: model object containing feature_importances_
            X_data: pandas dataframe of X values
            output_pth: path to store the figure

    output:
             None
    '''
    # Calculate feature importances
    importances = model.feature_importances_
    # Sort feature importances in descending order
    indices = np.argsort(importances)[::-1]
    # Rearrange feature names so they match the sorted feature importances
    names = [X_data.columns[i] for i in indices]

    # Create plot
    plt.figure(figsize=(20, 5))
    plt.title("Feature Importance")
    plt.ylabel('Importance')
    plt.bar(range(X_data.shape[1]), importances[indices])
    plt.xticks(range(X_data.shape[1]), names, rotation=90)

    # Save plot
    plt.savefig(output_pth)
    plt.close()


def train_models(X_train, X_test, y_train, y_test):
    '''
    train, store model results: images + scores, and store models
    input:
              X_train: X training data
              X_test: X testing data
              y_train: y training data
              y_test: y testing data
    output:
              None
    '''
    rfc = RandomForestClassifier(random_state=42)
    lrc = LogisticRegression(solver='lbfgs', max_iter=3000)

    # Define param grid for Random Forest
    param_grid = {
        'n_estimators': [200, 500],
        'max_features': ['auto', 'sqrt'],
        'max_depth': [4, 5, 100],
        'criterion': ['gini', 'entropy']
    }

    # Perform Grid Search
    cv_rfc = GridSearchCV(estimator=rfc, param_grid=param_grid, cv=5)

    # Fit Models
    cv_rfc.fit(X_train, y_train)
    lrc.fit(X_train, y_train)

    # Get Predictions
    y_train_preds_rf = cv_rfc.best_estimator_.predict(X_train)
    y_test_preds_rf = cv_rfc.best_estimator_.predict(X_test)
    y_train_preds_lr = lrc.predict(X_train)
    y_test_preds_lr = lrc.predict(X_test)

    # Save Classification Reports
    classification_report_image(
        y_train,
        y_test,
        y_train_preds_lr,
        y_train_preds_rf,
        y_test_preds_lr,
        y_test_preds_rf)

    # Save ROC Curves
    plt.figure(figsize=(15, 8))
    ax = plt.gca()
    # Note: Using plot_roc_curve as typically expected in this specific refactoring project environment
    # despite recent deprecation in latest sklearn versions.
    RocCurveDisplay.from_estimator(
        cv_rfc.best_estimator_,
        X_test,
        y_test,
        ax=ax,
        alpha=0.8)
    RocCurveDisplay.from_estimator(lrc, X_test, y_test, ax=ax, alpha=0.8)
    if not os.path.exists('images'):
        os.makedirs('images')
    plt.savefig('images/results/roc_curve.png')
    plt.close()

    # Save Feature Importance Plot
    feature_importance_plot(
        cv_rfc.best_estimator_,
        X_train,
        'images/results/feature_importance.png')

    # Save Models
    if not os.path.exists('models'):
        os.makedirs('models')
    joblib.dump(cv_rfc.best_estimator_, 'models/rfc_model.pkl')
    joblib.dump(lrc, 'models/logistic_model.pkl')


if __name__ == "__main__":
    # Define Path
    PATH = r"./data/bank_data.csv"

    # 1. Load Data
    print("Loading data...")
    df_data = import_data(PATH)

    # 2. Perform EDA
    print("Performing EDA...")
    perform_eda(df_data)

    # 3. Encode Categorical Data
    print("Encoding categorical features...")
    cat_columns = [
        'Gender', 'Education_Level', 'Marital_Status',
        'Income_Category', 'Card_Category'
    ]
    df_data = encoder_helper(df_data, cat_columns, 'Churn')

    # 4. Feature Engineering
    print("Performing feature engineering...")
    X_train, X_test, y_train, y_test = perform_feature_engineering(
        df_data, 'Churn')

    # 5. Train Models and Store Results
    print("Training models...")
    train_models(X_train, X_test, y_train, y_test)

    print("Process completed successfully.")

