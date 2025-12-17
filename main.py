
from file_operation import load_data, save_submission
from pre_processing import pre_process_data
from data_modeling import train_model_with_bayes
from missing_value import handle_missing_values
from plot_data import plot_importance, print_data_info

if __name__ == '__main__':
    # This is the main entry point of the script

    # Load the training and test datasets
    train_data, test_data, train_label, test_label = load_data()

    # Handle missing values in the datasets
    train_data, test_data = handle_missing_values(train_data, test_data)

    # Preprocess the data
    train_data = pre_process_data(train_data)
    test_data = pre_process_data(test_data)

    # print the information and statistics of the datasets
    print_data_info(train_data, train_label)
    print_data_info(test_data, test_label)

    # data modeling and training would go here
    model = train_model_with_bayes(train_data, train_label)
    y = model.predict(test_data)
    test_label = test_label[['PassengerId']].assign(Survived=y)

    # Plot feature importance
    plot_importance(model, train_data.columns)

    # Save the processed data to CSV files
    save_submission(test_label)
    print("Submission file saved successfully.")
