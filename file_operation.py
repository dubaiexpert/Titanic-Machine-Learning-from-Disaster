import pandas as pd
from os.path import join
import warnings
# Suppress FutureWarning messages
warnings.simplefilter(action='ignore', category=FutureWarning)

file_path = 'data/'
file_train = 'train.csv'
file_test = 'test.csv'


def load_data():
    """ Load the training and test datasets from CSV files.
    """
    train_data = pd.read_csv(join(file_path, file_train))
    test_data = pd.read_csv(join(file_path, file_test))

    # Extract labels from the training data
    train_label = train_data[['Survived']]
    train_data.drop(columns=['Survived'], inplace=True)

    # Prepare test labels
    test_label = test_data[['PassengerId']]
    test_label['Survived'] = -1  # Initialize with -1, will be updated later

    return train_data, test_data, train_label, test_label


def save_submission(test_label, file_name='submission.csv'):
    """ Save the test labels to a CSV file.
    """
    test_label.to_csv(join(file_path, file_name), index=False)
