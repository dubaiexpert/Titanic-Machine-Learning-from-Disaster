# Titanic - Machine Learning from Disaster

This repository contains a complete solution for the Kaggle challenge: [Titanic - Machine Learning from Disaster](https://www.kaggle.com/c/titanic). The goal is to predict which passengers survived the Titanic shipwreck using machine learning techniques.

## Project Structure

```
.
├── data/                # Raw and processed data files
├── feature_review.ipynb # Exploratory data analysis and feature engineering notebook
├── main.py              # Main script for data processing, modeling, and prediction
├── data_modeling.py     # Model training and hyperparameter optimization
├── missing_value.py     # Handling missing values
├── plot_data.py         # Visualization utilities
├── README.md            # Project documentation
```

## Approach

1. **Exploratory Data Analysis (EDA):**

   - Review and visualize each feature to understand its distribution and relationship with survival.
   - Identify important features and engineer new ones (e.g., Title, Family Size, Ticket Grouping).

2. **Data Preprocessing:**

   - Handle missing values using advanced imputation techniques.
   - Encode categorical variables using one-hot encoding and label grouping.

3. **Modeling:**

   - Train and tune machine learning models (Random Forest, XGBoost, CatBoost) using Bayesian optimization and cross-validation.
   - Evaluate model performance and select the best estimator.

4. **Prediction & Submission:**
   - Generate predictions on the test set.
   - Save results in the required Kaggle submission format.

## How to Run

1. **Install dependencies:**

   - Python 3.8+
   - Install required packages:
     ```sh
     pip install -r requirements.txt
     ```
   - For Mac users running XGBoost, install OpenMP:
     ```sh
     brew install libomp
     ```

2. **Prepare data:**

   - Download the Titanic dataset from Kaggle and place it in the `data/` directory.

3. **Run the pipeline:**

   ```sh
   python main.py
   ```

4. **Explore notebooks:**
   - Open `feature_review.ipynb` for EDA and feature engineering insights.

## Notebooks

- **feature_review.ipynb:** Step-by-step EDA, feature analysis, and engineering.

## Key Features

- Advanced feature engineering (titles, family size, ticket/cabin grouping)
- Robust missing value imputation
- Automated hyperparameter tuning with Bayesian optimization
- Model ensembling and feature importance visualization

## Results

- The pipeline achieves competitive accuracy on the Kaggle Titanic leaderboard.
- Feature importance plots and EDA visualizations are included for interpretability.

## License

This project is for educational and research purposes.

---

**Author:** Javad Zomorodian

**Kaggle:** [Kaggle Profile](https://www.kaggle.com/javadzomorodian)
