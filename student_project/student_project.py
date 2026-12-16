# student_project/student_project.py
"""
Student starter (broken by design) for CS4100/5100 Phase 1.
This file is intentionally TODO-heavy. Students must implement the functions
below to pass the tests.

Design goals:
- Clear error messages (NotImplementedError) instead of silent wrong types.
- Helpful guidance in docstrings about expected behavior.
- Safe to import (no heavy compute at import time).
"""

from pathlib import Path
import os
import pandas as pd
import numpy as np
from collections import Counter
from sklearn.preprocessing import MinMaxScaler

# -------------------------
# Section A: Data Loading
# -------------------------
def load_data(path=None):
    """
    Load the student dataset.

    Behavior expected by autograder / tests:
    - If path is None:
        prefer "student-mat-mini.csv" in repo root (fast), else
        prefer "datasets/student-mat-mini.csv", else
        fall back to "datasets/student-mat.csv" or "student-mat.csv".
    - Return: pandas.DataFrame

    NOTE TO STUDENTS: Implement this to read CSV using the correct separator
    (UCI full dataset uses ';'). If you don't have the full dataset locally,
    run the provided generator script to create the mini CSV.

    Currently this function is left as a TODO for you to implement.
    """
    # Helpful explicit error rather than returning None
    # Students should implement the loading logic described above.
    if path is None:
        if Path("student-mat-mini.csv").exists():
            path = "student-mat-mini.csv"
        elif Path("datasets/student-mat-mini.csv").exists():
            path = "datasets/student-mat-mini.csv"
        elif Path("datasets/student-mat.csv").exists():
            path = "datasets/student-mat.csv"
        elif Path("student-mat.csv").exists():
            path = "student-mat.csv"
        else:
            raise FileNotFoundError("No suitable student dataset found.")

    sep = "," if "student-mat-mini" in path else ";"
    return pd.read_csv(path, sep=sep)
    raise NotImplementedError(
        "load_data() is not implemented. Please load 'student-mat-mini.csv' (repo root) "
        "or 'datasets/student-mat-mini.csv' and return a pandas DataFrame. "
        "See scripts/generate_mini_dataset.py for generating the mini CSV."
    )


# -------------------------
# Section B: Exploratory / Preprocessing helpers
# -------------------------
def summary_stats():
    """
    Return a dictionary of summary statistics, e.g.:
        {"mean_G3": ..., "median_absences": ...}

    TODO: implement using load_data().
    """
    df = load_data()
    mean_G3 = df['G3'].mean()
    median_absences = df['absences'].median()
    
    return {"mean_G3": mean_G3, "median_absences": median_absences}
    raise NotImplementedError("summary_stats() not implemented. Compute mean_G3 and median_absences.")


def compute_correlations():
    """
    Compute and return a pandas DataFrame of correlations (df.corr()) for numeric columns.

    TODO: implement using load_data().
    """
    df = load_data()
    return df.corr(numeric_only=True)
    raise NotImplementedError("compute_correlations() not implemented. Return df.corr(numeric_only=True).")


def preprocess_data(df):
    """
    Preprocess the provided DataFrame and return a processed DataFrame ready for modeling.

    Expected contract (must meet autograder checks):
    - Create target column 'at_risk' as: (df['G3'] < 10).astype(int)
    - Drop grade columns (G1, G2, G3) from the feature matrix to avoid leakage
    - Encode categorical variables (one-hot or similar) so NO object dtypes remain
    - Impute missing values
    - Scale numeric columns to [0,1] range
    - Return a pandas DataFrame that includes 'at_risk' and only numeric columns otherwise

    NOTE: Tests assert target is exactly (G3 < 10) and will fail if you change it.
    """
    df = df.copy()
    #create target col 
    target = (df['G3'] < 10).astype(int)
    df['at_risk'] = target

    #drop grade cols 
    df = df.drop(columns=['G1', 'G2', 'G3'])

    #enocde categorical variables
    df = pd.get_dummies(df, drop_first=True, dtype=int)

    #impute missing vals
    df = df.fillna(df.median())

    #scale to [0,1]
    feature_cols = [c for c in df.columns if c != "at_risk"]
    numeric_cols = df[feature_cols].select_dtypes(include="number").columns
    df[numeric_cols] = MinMaxScaler().fit_transform(df[numeric_cols])

    return df

    raise NotImplementedError("preprocess_data(df) not implemented. See docstring for expected contract.")


# -------------------------
# Section B: Gradient Boosting Pipeline (Broken starter)
# -------------------------
def train_gb_pipeline(X_train=None, y_train=None):
    """
    Build and fit a sklearn Pipeline that includes:
      ("preprocessor", ColumnTransformer(...)) and ("classifier", GradientBoostingClassifier)

    - Must return a fitted sklearn-like pipeline with .predict() and preferably .predict_proba()
    - Tests expect a named step "preprocessor" to exist (if you return a Pipeline)

    TODO: implement. The starter returns an unfitted pipeline / raises if sklearn is missing.
    """
    try:
        from sklearn.pipeline import Pipeline
        from sklearn.ensemble import GradientBoostingClassifier
        from sklearn.compose import ColumnTransformer
    except Exception:
        raise NotImplementedError("sklearn not available in the environment; install dependencies.")
    from sklearn.preprocessing import MinMaxScaler

    #numeric columns for preprocessing
    numeric_cols = X_train.columns 
    #preprocessor for numeric columns
    preprocessor = ColumnTransformer(
        transformers=[
            ("num", MinMaxScaler(), numeric_cols)
        ]
    )
    #classifier step for the pipeline
    classifier = GradientBoostingClassifier()
    # model pipeline with preprocessor and classifier steps
    model = Pipeline([
        ("preprocessor", preprocessor),
        ("classifier", classifier)
    ])
    #fit with X_train and y_train
    model.fit(X_train, y_train)
    #return model 
    return model
    


# -------------------------
# Section C: Random Forest (From Scratch) skeleton
# -------------------------
class DecisionTree:
    def __init__(self, max_depth=None):
        """
        Simple DecisionTree skeleton. Students may implement any reasonable tree
        representation (tuple/dict/class with 'predict' method).
        """
        self.max_depth = max_depth
        self.tree = None

    def build_tree(self, X, y, depth):
        '''
        Recursively build the decision tree.
        Returns a dictionary representing a node or leaf.
        '''
        if (len(np.unique(y)) == 1) or (depth == self.max_depth) or (len(y) <= 1):
            #return leaf(value = majority_class(y)))
            return {"type": "leaf", "class": Counter(y).most_common(1)[0][0]}
        best_feature, best_threshold = self.best_split(X, y)
        #if no split reduces impurity: return leaf(value - majority_class(y))
        if best_feature is None:
            return {"type": "leaf", "class": Counter(y).most_common(1)[0][0]}
        
        #split rows into x_left, y_left where X[:, best_feature] <= best_threshold, (x_right, y_right)
        left_mask = X[:, best_feature] <= best_threshold
        X_left, y_left = X[left_mask], y[left_mask]
        X_right, y_right = X[~left_mask], y[~left_mask]

        # if either split is empty, return leaf with majority class
        if len(y_left) == 0 or len(y_right) == 0:
            return {"type": "leaf", "class": Counter(y).most_common(1)[0][0]}
        return {
            "type": "node",
            "feature": best_feature,
            "threshold": best_threshold,
            "left": self.build_tree(X_left, y_left, depth + 1),
            "right": self.build_tree(X_right, y_right, depth + 1)
        }

    def best_split(self, X, y):
        '''
        Find the best feature and threshold to split the data.
        Returns (best_feature, best_threshold).
        '''
        #find the best split by iterating over all features and thresholds
        best_gini = float("inf")
        best_feature, best_threshold = None, None

        #iterate over all features and all unique values of each feature as potential thresholds
        for feature in range(X.shape[1]):
            for threshold in np.unique(X[:, feature]):
                #create mask based on threshold
                left_mask = X[:, feature] <= threshold
                y_left, y_right = y[left_mask], y[~left_mask]
                #skip this split if it results in an empty left or right partition
                if len(y_left) == 0 or len(y_right) == 0:
                    continue
                #compute gini impurity for left and right partitions
                gini_left = self.gini(y_left)
                gini_right = self.gini(y_right)

                #compute weighted gini for this split
                weighted_gini = (len(y_left) * gini_left + len(y_right) * gini_right) / len(y)

                #update best split if this split has lower weighted gini than current best
                if weighted_gini < best_gini:
                    best_gini = weighted_gini
                    best_feature = feature
                    best_threshold = threshold
        return best_feature, best_threshold

    def gini(self, y):
        '''
        Compute the Gini impurity for a set of labels y.
        '''
        p_c = np.array([np.mean(y == c) for c in np.unique(y)])
        return 1 - np.sum(p_c ** 2)
    
    def fit(self, X, y):
        """Student: implement recursive split building and store in self.tree"""
        self.tree = self.build_tree(X, y, 0) 

    def predict(self, X):
        """Student: implement prediction traversal using self.tree"""
        #for each row in x: walk tree from root going left/right by comparing row[node["feature"]] with node["threshold"]
        #until reaching a leaf, then return the leaf's prediction
        #return array of vals 
        predictions = []
        for row in X:
            node = self.tree
            while "type" in node and node["type"] != "leaf":
                if row[node["feature"]] <= node["threshold"]:
                    node = node["left"]
                else:
                    node = node["right"]
            predictions.append(node["class"])
        return np.array(predictions)
        #raise NotImplementedError("DecisionTree.predict not implemented (student task)")


class RandomForest:
    def __init__(self, n_estimators=10, max_depth=None, sample_size=None, random_state=42):
        """
        RandomForest skeleton (bagging). Students must implement fit/predict.
        The autograder expects:
         - fit(X, y): populates self.trees (list of DecisionTree instances)
         - predict(X): returns a list/array of labels (same length as X)
        """
        self.n_estimators = int(n_estimators)
        self.max_depth = max_depth
        self.sample_size = sample_size
        self.random_state = random_state
        self.trees = []

    def fit(self, X, y):
        """Student: implement bagging + DecisionTree training"""
        #rng with random state
        rng = np.random.default_rng(self.random_state)
        #n = len(X) size = sample size
        n = len(X)
        size = self.sample_size if self.sample_size is not None else n
        #for each estimator
        for _ in range(self.n_estimators):
            #bootrap sample from X, y with replacement
            indices = rng.choice(n, size=size, replace=True)
            X_sample = X[indices]
            y_sample = y[indices]
            #train a DecisionTree on the bootstrap sample
            tree = DecisionTree(max_depth=self.max_depth)
            tree.fit(X_sample, y_sample)
            #append the trained tree to self.trees
            self.trees.append(tree)
        
        #raise NotImplementedError("RandomForest.fit not implemented (student task)")

    def predict(self, X):
        """Student: implement majority-vote across self.trees"""
        #for each row index: final_pred = majority vote of self.trees predictions for that row 
        #solve ties by choosing the first encountered class
        predictions = []
        for row in X:
            votes = [tree.predict(np.array([row]))[0] for tree in self.trees]
            final_pred = max(set(votes), key=votes.count)
            predictions.append(final_pred)
        return np.array(predictions)
        #raise NotImplementedError("RandomForest.predict not implemented (student task)")

    ##############################################
    #For PHASE 2
    ##############################################
    
    def predict_proba(self, X):
        '''
        Return class probabilities for each row in X.
        '''
        if not self.trees:
            raise ValueError("RandomForest must be fitted before calling predict_proba")

        #hardcode two columns as [0,1] dont make classes from predictions
        classes = np.array([0, 1])
        probabilities = np.zeros((len(X), len(classes)), dtype=float)

        #count each tree vote for each row and class
        for tree in self.trees:
            #predictions directly index the [0,1] columns
            predictions = tree.predict(X).astype(int)
            probabilities[np.arange(len(X)), predictions] += 1
        #normalize vote counts into probabilities
        probabilities /= len(self.trees)
        return probabilities
