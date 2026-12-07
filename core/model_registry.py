
from sklearn.linear_model import LogisticRegression, LinearRegression, Ridge
from sklearn.neighbors import KNeighborsClassifier
from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.svm import SVC, SVR


def get_models(task_type):
    """
    Return a collection of lightweight baseline models
    for the selected machine learning task.
    """

    if task_type == "Classification":

        return {
            "Logistic Regression": LogisticRegression(
                max_iter=1000,
                random_state=42
            ),

            "K-Nearest Neighbors": KNeighborsClassifier(
                n_neighbors=5
            ),

            "Decision Tree": DecisionTreeClassifier(
                max_depth=8,
                random_state=42
            ),

            "Random Forest": RandomForestClassifier(
                n_estimators=100,
                max_depth=8,
                random_state=42,
                n_jobs=1
            ),

            "Support Vector Machine": SVC(
                kernel="rbf",
                probability=True,
                random_state=42
            )
        }

    elif task_type == "Regression":

        return {
            "Linear Regression": LinearRegression(),

            "Ridge Regression": Ridge(
                alpha=1.0
            ),

            "Decision Tree": DecisionTreeRegressor(
                max_depth=8,
                random_state=42
            ),

            "Random Forest": RandomForestRegressor(
                n_estimators=100,
                max_depth=8,
                random_state=42,
                n_jobs=1
            ),

            "Support Vector Regression": SVR(
                kernel="rbf"
            )
        }

    else:
        raise ValueError("Unsupported machine learning task.")
