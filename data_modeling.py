from sklearn.ensemble import RandomForestClassifier
import warnings
from sklearn.exceptions import DataConversionWarning
from skopt import BayesSearchCV
from skopt.space import Real, Categorical, Integer
from sklearn.model_selection import StratifiedKFold
from catboost import CatBoostClassifier
from xgboost import XGBClassifier

# Suppress DataConversionWarning
warnings.filterwarnings(action='ignore', category=DataConversionWarning)

n_splits = 10


def train_model_with_bayes(train_data, train_label):
    # 1. Define the model
    # 2. Define the search space for parameters
    model, search_spaces = xgboost_classification()
    # model, search_spaces = random_forest_classification()
    # model, search_spaces = catboost_classification()

    # Using StratifiedKFold is best practice for classification tasks
    # to preserve class balance.
    cv_strategy = StratifiedKFold(
        n_splits=n_splits,
        shuffle=True,
        # random_state=42
    )
    # 3. Set up the Bayesian Search
    # n_iter is the number of combinations to try
    opt = BayesSearchCV(
        estimator=model,
        search_spaces=search_spaces,
        n_iter=200,  # Often needs fewer iterations than RandomizedSearch
        cv=cv_strategy,  # Pass the shuffling strategy here,
        n_jobs=-1,  # Use all available cores
        # verbose=False,  # Set to True for more output
        # random_state=42,
    )

    # 4. Fit the Bayesian optimization to your data
    opt.fit(train_data, train_label)

    # 5. Print the best score
    print("✅ Best parameters found: \n", opt.best_params_)
    print("\n✅ Best cross-validation score (Accuracy): \n", opt.best_score_)

    return opt.best_estimator_


def random_forest_classification():
    """ Train a Random Forest model for classification
    """
    model = RandomForestClassifier(
        random_state=34,
        verbose=0,  # Suppress verbose output during training
    )
    search_spaces = {
        'n_estimators': Integer(50, 500),
        'max_depth': Integer(3, 20),
        'min_samples_leaf': Integer(1, 10),
        'min_samples_split': Integer(2, 20),
        'max_leaf_nodes': Integer(2, 10),
        'max_features': Categorical(['sqrt', 'log2', None]),
        'criterion': Categorical(['gini', 'entropy', 'log_loss']),
        # 'verbose': False,
    }

    return model, search_spaces


def catboost_classification():
    """ Train a CatBoost model for classification
    """
    cat_features = ['Sex', 'Pclass_1', 'Pclass_2', 'Pclass_3',
                    'Embarked_C', 'Embarked_Q', 'Embarked_S',
                    'Ticket_first_Ticket_high', 'Ticket_first_Ticket_low',
                    'Ticket_first_Ticket_middle',
                    'Deck_Cabin_high', 'Deck_Cabin_low', 'Deck_Cabin_middle',
                    'Title_Title_high', 'Title_Title_low',
                    'Title_Title_middle',
                    'Family_size_Alone', 'Family_size_Small_family',
                    'Family_size_Big_family',
                    ]
    model = CatBoostClassifier(
        # random_seed=42,
        cat_features=cat_features,
        verbose=False,  # Suppress verbose output during training
        loss_function='MultiClass',
        eval_metric='MultiClass',
    )
    search_spaces = {
        'iterations': Integer(100, 1000),
        'depth': Integer(4, 10),
        'learning_rate': Real(0.01, 0.3, 'log-uniform'),
        'l2_leaf_reg': Real(1.0, 10.0, 'uniform'),
        'random_strength': Real(1e-9, 10.0, 'log-uniform'),
        'bagging_temperature': Real(0.0, 1.0, 'uniform')
    }

    return model, search_spaces


def xgboost_classification():
    """ Train a XGBoost model for classification
    """
    model = XGBClassifier(
        use_label_encoder=False,
        eval_metric='logloss',
        random_state=34,
        verbosity=0,  # Suppress verbose output during training
        verbose=0,  # Suppress verbose output during training
    )
    search_spaces = {
        'n_estimators': Integer(50, 500),
        'max_depth': Integer(3, 20),
        'min_child_weight': Integer(1, 10),
        'subsample': Real(0.5, 1.0),
        'colsample_bytree': Real(0.5, 1.0),
        'learning_rate': Real(0.01, 0.3, 'log-uniform'),
        'gamma': Real(0.0, 5.0),
        'reg_alpha': Real(0.0, 5.0),
        'reg_lambda': Real(0.0, 5.0),
    }

    return model, search_spaces
