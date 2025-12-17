from sklearn.experimental import enable_iterative_imputer  # noqa
from sklearn.impute import IterativeImputer
from sklearn.impute import SimpleImputer
import numpy as np
import pandas as pd


def handle_missing_values(train_data, test_data):
    """ Handle missing values in the DataFrame
    """
    # test data missing values: Age:86, Fare:1 rowa
    test_data = handle_test_missing_values(train_data, test_data)

    # train data missing values: Age:177, Embarked:2 rows
    train_data = handle_train_missing_values(train_data)

    # Handle missing Age values in both train and test data
    # using IterativeImputer
    # This will fill missing Age values based on other features
    train_data, test_data = handle_age_missing_values(train_data, test_data)

    return train_data, test_data


def handle_test_missing_values(train_data, test_data):
    """ Handle missing values in column Fare in the test DataFrame
    """
    # Fill missing Fare values with the median fare
    #  Group by Pclass and title to fill missing Fare values
    imp = SimpleImputer(missing_values=np.nan, strategy="most_frequent")
    test_data["Fare"] = imp.fit_transform(test_data[["Fare"]])
    # test_data['Fare'].fillna(
    #     train_data.groupby(['Pclass', 'Embarked'])['Fare'].
    #     transform(lambda x: x.median()),
    #     inplace=True
    # )

    # print('location 152 df')
    # print(df.loc[152])

    return test_data


def handle_train_missing_values(train_data):
    """ Handle missing values in column Embarked in the train DataFrame
    """
    # Fill missing Embarked values with the mode (most common value)
    # based on group by of Pclass and title
    imp = SimpleImputer(missing_values=np.nan, strategy="most_frequent")
    train_data["Embarked"] = imp.fit_transform(
        train_data[["Embarked"]]).ravel()
    # train_data['Embarked'].fillna(
    #     train_data.groupby(['Pclass', 'Sex', 'Cabin'])['Embarked'].
    #     transform(lambda x: x.mode()),
    #     inplace=True
    # )

    train_data['Embarked'].astype(int, errors='ignore')

    # print('location 61 df')
    # print(df.loc[61])

    # print('location 829 df')
    # print(df.loc[829])

    return train_data


def handle_age_missing_values(train_data, test_data):
    """ Handle missing Age values in the DataFrame
    """
    # Fill missing Age values

    #  train data
    # x_train = train_data[train_data['Age'].notnull()]
    # y_train = x_train['Age']
    # x_train.drop(columns=['Age'], inplace=True)

    # test data
    # x_test = test_data[test_data['Age'].notnull()]
    # y_test = x_test['Age']
    # x_test.drop(columns=['Age'], inplace=True)

    # Concatenate train and test data
    # x_train = x_train._append(x_test)
    # y_train = y_train._append(y_test)

    # Calculate train_data size
    # train_size = train_data.shape[0]
    # train_data = train_data._append(test_data)

    # Imputer for Age
    # Use IterativeImputer to fill missing Age values based on other features
    # This is a more sophisticated method that uses other features to
    # predict missing values
    # It can be more accurate than simple imputation methods like
    # mean or median
    # Set up the IterativeImputer
    imp_age = IterativeImputer(
        max_iter=100,
        random_state=34,
        n_nearest_features=4
    )
    df = pd.concat([train_data, test_data], ignore_index=True)
    # Impute Age
    df["Age"] = np.round(imp_age.fit_transform(df[["Age"]]))
    train_data["Age"] = np.round(imp_age.transform(train_data[["Age"]]))
    test_data["Age"] = np.round(imp_age.transform(test_data[["Age"]]))

    return train_data, test_data
