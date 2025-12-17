import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt
from sklearn.metrics import confusion_matrix


def plot_importance(model, feature_names):
    importances = model.feature_importances_

    # Create a pandas series with feature importances
    importance = pd.Series(
        importances,
        index=feature_names
    ).sort_values(ascending=False)

    sns.barplot(x=importance, y=importance.index)
    # Add labels to your graph
    plt.xlabel('Importance')
    plt.ylabel('Feature')
    plt.title("Important Features")
    plt.savefig('plot/feature_importance.png', dpi=300, bbox_inches='tight')


def print_data_info(data, label):
    print(data.info())
    print(data.describe())
    print(label.info())


def print_confusion_matrix(y_true, y_pred):

    cm = confusion_matrix(y_true, y_pred)
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues')
    plt.xlabel('Predicted')
    plt.ylabel('True')
    plt.title('Confusion Matrix')
    plt.show()
    plt.savefig('plot/confusion_matrix.png', dpi=300, bbox_inches='tight')
