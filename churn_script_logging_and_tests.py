import os
import logging
import churn_library as cls # FIXED: Corrected import name

logging.basicConfig(
    filename='./logs/churn_library.log',
    level=logging.INFO,
    filemode='w',
    format='%(name)s - %(levelname)s - %(message)s')


def test_import(import_data):
    '''
    test data import - this example is completed for you to assist with the other test functions
    '''
    try:
        df = import_data("./data/bank_data.csv")
        logging.info("Testing import_data: SUCCESS")
    except FileNotFoundError as err:
        logging.error("Testing import_eda: The file wasn't found")
        raise err

    try:
        assert df.shape[0] > 0
        assert df.shape[1] > 0
    except AssertionError as err:
        logging.error(
            "Testing import_data: The file doesn't appear to have rows and columns")
        raise err
    
    return df # FIXED: Added return statement


def test_eda(perform_eda, df):
    '''
    test perform eda function
    '''
    try:
        perform_eda(df)

        # Check if the expected images were created
        expected_images = [
            "churn_distribution.png",
            "customer_age_distribution.png",
            "marital_status_distribution.png",
            "total_trans_ct_distribution.png",
            "correlation_heatmap.png"
        ]

        for img in expected_images:
            assert os.path.isfile(f"./images/eda/{img}")

        logging.info("Testing perform_eda: SUCCESS")
    except AssertionError as err:
        logging.warning(
            "Testing perform_eda: One or more plots were not found in the images folder")
        raise err
    except Exception as err:
        logging.error("Testing perform_eda: Failed to execute")
        raise err


def test_encoder_helper(encoder_helper, df):
    '''
    test encoder helper
    '''
    try:
        cat_columns = [
            'Gender', 'Education_Level', 'Marital_Status',
            'Income_Category', 'Card_Category'
        ]

        df = encoder_helper(df, cat_columns, 'Churn')

        # Check if new columns were created
        for col in cat_columns:
            assert col + "_Churn" in df.columns

        logging.info("Testing encoder_helper: SUCCESS")
        return df
    except AssertionError as err:
        logging.error(
            "Testing encoder_helper: New columns were not created correctly")
        raise err
    except Exception as err:
        logging.error("Testing encoder_helper: Failed to execute")
        raise err


def test_perform_feature_engineering(perform_feature_engineering, df):
    '''
    test perform_feature_engineering
    '''
    try:
        X_train, X_test, y_train, y_test = perform_feature_engineering(
            df, 'Churn')

        # Check shapes
        assert len(X_train) == len(y_train)
        assert len(X_test) == len(y_test)
        # Train set should be larger than test set
        assert len(X_train) > len(X_test)

        logging.info("Testing perform_feature_engineering: SUCCESS")
        return X_train, X_test, y_train, y_test
    except AssertionError as err:
        logging.error(
            "Testing perform_feature_engineering: Dataset shapes are incorrect")
        raise err
    except Exception as err:
        logging.error("Testing perform_feature_engineering: Failed to execute")
        raise err


def test_train_models(train_models, X_train, X_test, y_train, y_test):
    '''
    test train_models
    '''
    try:
        train_models(X_train, X_test, y_train, y_test)

        # Check if model files exist
        assert os.path.isfile("./models/rfc_model.pkl")
        assert os.path.isfile("./models/logistic_model.pkl")

        # Check if ROC curve image exists
        assert os.path.isfile("./images/results/roc_curve.png")

        logging.info("Testing train_models: SUCCESS")
    except AssertionError as err:
        logging.error(
            "Testing train_models: Models or report images not found")
        raise err
    except Exception as err:
        logging.error("Testing train_models: Failed to execute")
        raise err

# FIXED: Wrapped in main() to avoid global variable shadowing warnings
def main():
    # 1. Test Import and get DataFrame
    print("Testing Import Data...")
    df = test_import(cls.import_data)

    # 2. Test EDA
    print("Testing EDA...")
    test_eda(cls.perform_eda, df)

    # 3. Test Encoder Helper
    print("Testing Encoder Helper...")
    df = test_encoder_helper(cls.encoder_helper, df)

    # 4. Test Feature Engineering
    print("Testing Feature Engineering...")
    X_train, X_test, y_train, y_test = test_perform_feature_engineering(
        cls.perform_feature_engineering, df)

    # 5. Test Model Training
    print("Testing Model Training...")
    test_train_models(cls.train_models, X_train, X_test, y_train, y_test)

    print("All tests passed! Check logs/churn_library.log for details.")

if __name__ == "__main__":
    main()