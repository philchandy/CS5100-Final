import pandas as pd
import numpy as np
from dataclasses import dataclass

from student_project import RandomForest
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold, train_test_split


@dataclass
class FittedEncoder:
    impute_stats: dict
    columns: list

############################
#DATA PREP
############################

def build_raw_feature_frame(df):
    """Build the raw feature frame from the input DataFrame."""
    #drop G1/g2/g3 create at_risk target, dont encode/impute/scale 
    y = (df["G3"] < 10).astype(int)
    x_raw = df.drop(columns=["G1", "G2", "G3"]).copy()

    #return (x_raw, y) with object dtype categoricals still untouched
    return x_raw, y

def fit_encoder(X_raw_train):
    '''
    Fit an encoder on training features by imputing missing values and one-hot
    encoding categorical columns. Return the encoded training frame and a fitted
    encoder containing the imputation statistics and encoded column names.
    '''
    #compute per-column impute stats from X_raw_train only; 
    #impute+get_dummies X_raw_train
    #return (X_train_enc, fitted)
    #fitted bundles the impute stats + resulting dummy column list

    impute_stats = {}
    X_imputed = X_raw_train.copy()
    for column in X_imputed.columns:
        #numeric columns use the median
        if pd.api.types.is_numeric_dtype(X_imputed[column]):
            stat = X_imputed[column].median()
        else:
            #categorical columns use the mode
            modes = X_imputed[column].mode(dropna=True)
            #if column has no non-null values use NaN 
            stat = modes.iloc[0] if not modes.empty else np.nan

        #store and fill missing values with the computed statistic
        impute_stats[column] = stat
        X_imputed[column] = X_imputed[column].fillna(stat)

    #one-hot encode categorical columns
    X_train_enc = pd.get_dummies(X_imputed, drop_first=True, dtype=int)

    #fitted encoder with imputation stats and encoded column names
    fitted = FittedEncoder(impute_stats=impute_stats, columns=X_train_enc.columns.tolist())
    return X_train_enc, fitted

def apply_encoder(X_raw, fitted):
    '''
    Apply a fitted encoder to raw features using its imputation stats and
    dummy columns, returning an encoded DataFrame aligned to the fitted columns.
    '''
    #copy raw features before imputation
    X_imputed = X_raw.copy()
    for column, stat in fitted.impute_stats.items():
        X_imputed[column] = X_imputed[column].fillna(stat)
    #impute X_raw using fitted's stats, get_dummies
    X_enc = pd.get_dummies(X_imputed, drop_first=True, dtype=int)

    #reindex to fitted cols 
    return X_enc.reindex(columns=fitted.columns, fill_value=0)

############################
#FOLD MECHANICS
############################

def outer_split(X_raw, y, test_size=0.2, random_state=None):
    '''
    Split raw features and labels into stratified outer train and test sets.

    Returns (X_outer_train_raw, X_outer_test_raw, y_outer_train, y_outer_test).
    '''
    X_outer_train_raw, X_outer_test_raw, y_outer_train, y_outer_test = train_test_split(
        X_raw, y, test_size=test_size, random_state=random_state, stratify=y
    )
    return X_outer_train_raw, X_outer_test_raw, y_outer_train, y_outer_test

def make_inner_folds(X_outer_train_raw, y_outer_train, n_splits=5, random_state=None):
    '''
    Make stratified inner folds from the outer training data.

    Returns a list of (train_idx, val_idx) pairs.
    '''
    #StratifiedKFold = list of (train_idx, val_idx)
    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=random_state)
    return list(skf.split(X_outer_train_raw, y_outer_train))

def permutation_importance_fold(model, X_val_enc, y_val, feature_names, R=20, rng=None):
    '''
    Compute per-feature permutation importance for one validation fold.
    '''
    rng = np.random.default_rng(rng)
    y_val_arr = y_val.to_numpy() if hasattr(y_val, "to_numpy") else np.asarray(y_val)
    baseline_auc = roc_auc_score(y_val_arr, model.predict_proba(X_val_enc.to_numpy())[:, 1])
    importances = np.zeros(len(feature_names), dtype=float)

    #shuffle one feature at a time, keeping all other columns unchanged
    #average the AUC drops across R shuffles for this feature
    for i, feature in enumerate(feature_names):
        drops = []
        for _ in range(R):
            X_shuffled = X_val_enc.copy()
            X_shuffled[feature] = rng.permutation(X_shuffled[feature].to_numpy())
            shuffled_auc = roc_auc_score(y_val_arr, model.predict_proba(X_shuffled.to_numpy())[:, 1])
            drops.append(baseline_auc - shuffled_auc)
        
        #store the mean drop in the corresponding position of the importances array
        importances[i] = np.mean(drops)

    return importances



############################
#AGGREGATION + SELECTION
############################

def aggregate_importances(per_fold_importances, feature_names):
    '''
    Aggregate per-fold importances into a report table with mean and std per feature.
    '''
    #stack the 5 folds' arrays, then compute per-feature mean
    #std across folds, then return both in a DataFrame (for report table)
    importances = np.vstack(per_fold_importances)
    return pd.DataFrame({
        "feature": feature_names,
        "mean_importance": importances.mean(axis=0),
        "std_importance": importances.std(axis=0),
    })

def select_top_k(importance_df, k):
    '''
    Select up to k features with the highest positive mean importance.
    '''
    #sort desc, discard mean <= 0, slice top k (or fewer if filter removes more than k)
    return (
        importance_df.loc[importance_df["mean_importance"] > 0]
        .sort_values("mean_importance", ascending=False)
        .head(k)
    )

def grid_search_k(X_outer_train_raw, y_outer_train, inner_folds, importance_df,
                   candidate_ks=(10, 15, 20)):
    '''
    Choose the number of features by mean inner-fold validation ROC AUC.
    '''
    #for each K subset to select_top_k(),
    #refit RF per fold using fit_encoder and apply_encoder
    #mean val AUC across folds then pick K* (argmax, tie-break smaller)
    best_k = None
    best_auc = -np.inf

    positive_table = importance_df[importance_df["mean_importance"] > 0]
    if positive_table.empty:
        positive_table = importance_df.nlargest(1, "mean_importance")

    #evaluate each candidate K across the inner folds and keep the best mean AUC
    per_k_scores = {}
    for k in candidate_ks:
        selected_features = positive_table.nlargest(k, "mean_importance")["feature"].tolist()
        if not selected_features:
            continue

        fold_aucs = []

        #fit the encoder on each training fold only to avoid validation leakage
        for fold_idx, (train_idx, val_idx) in enumerate(inner_folds):
            X_train_raw = X_outer_train_raw.iloc[train_idx]
            X_val_raw = X_outer_train_raw.iloc[val_idx]

            y_train = y_outer_train.iloc[train_idx].to_numpy()
            y_val = y_outer_train.iloc[val_idx].to_numpy()

            X_train_enc, fitted_encoder = fit_encoder(X_train_raw)
            X_val_enc = apply_encoder(X_val_raw, fitted_encoder)

            X_train_k = X_train_enc.reindex(columns=selected_features, fill_value=0.0).to_numpy()
            X_val_k = X_val_enc.reindex(columns=selected_features, fill_value=0.0).to_numpy()

            #fit the random forest and score validation probabilities with ROC AUC
            model = RandomForest(n_estimators=20, max_depth=4)
            model.fit(X_train_k, y_train)
            fold_aucs.append(
                roc_auc_score(y_val, model.predict_proba(X_val_k)[:, 1])
            )

        #average validation auc and update the best K (ties go to the smaller K)
        per_k_scores[k] = float(np.mean(fold_aucs))

    return per_k_scores

#############################
#ORCHESTRATOR
#############################
def run_feature_selection(df, candidate_ks=(10, 15, 20), n_folds=5, R=20,
                           random_state=42):
    '''
    Run the feature selection pipeline and return the selected features,
    importance table, per-K validation scores, and the outer train/test splits.
    '''

    #use build_raw_feature_frame(df) to construct the raw feature frame
    X_raw, y = build_raw_feature_frame(df)

    #call outer_split()
    outer_train_raw, outer_test_raw, y_outer_train, y_outer_test = outer_split(
        X_raw, y, test_size=0.2, random_state=random_state
    )

    #for each inner fold fit RF on all 39 features
    #call permutation_importance_fold(model, X_val_enc, y_val, feature_names, R=20, rng=random_state) then aggregate_importances(fold_importances, feature_names) acress folds

    inner_folds = list(make_inner_folds(
        outer_train_raw, y_outer_train, n_splits=n_folds, random_state=random_state
    ))


    #wire fit_encoder/apply_encoder into main importance loop inside per-fold loop

    _, outer_fitted = fit_encoder(outer_train_raw)
    reference_columns = list(outer_fitted.columns)
    fold_importances = []

    
    for fold_idx, (train_idx, val_idx) in enumerate(inner_folds):

        X_train_raw = outer_train_raw.iloc[train_idx]
        X_val_raw = outer_train_raw.iloc[val_idx]

        y_train = y_outer_train.iloc[train_idx].to_numpy()
        y_val = y_outer_train.iloc[val_idx].to_numpy()
    
        X_train_enc, fitted = fit_encoder(X_train_raw)
        X_val_enc = apply_encoder(X_val_raw, fitted)

        #fit a random forest on the encoded training fold
        rf = RandomForest(n_estimators=20, max_depth=4)
        rf.fit(X_train_enc.to_numpy(), y_train)

        #compute permutation importance on the validation fold
        fold_imp = permutation_importance_fold(
            rf, 
            X_val_enc, 
            y_val, 
            list(fitted.columns), 
            R=R, 
            rng=random_state + fold_idx
        )

        #align importances to the outer training columns, filling missing columns with zero
        aligned_imp = (
            pd.Series(fold_imp, index=fitted.columns)
            .reindex(reference_columns, fill_value=0.0)
            .to_numpy()
        )

        #store aligned importances
        fold_importances.append(aligned_imp)

    #aggregate importances across folds
    importance_table = aggregate_importances(fold_importances, reference_columns)

    #select the best number of features using inner-fold validation scores
    per_k_scores = grid_search_k(
        outer_train_raw,
        y_outer_train,
        inner_folds,
        importance_table,
        candidate_ks=candidate_ks,
    )

    #keep positively important features, falling back to the top feature if none are positive
    positive_table = importance_table[importance_table["mean_importance"] > 0]
    if positive_table.empty:
        positive_table = importance_table.nlargest(1, "mean_importance")

    #select the top best_k features from the positive importance table
    best_k = max(per_k_scores, key=lambda k: per_k_scores[k])
    selected_features = positive_table.nlargest(best_k, "mean_importance")["feature"].tolist()

    return (
        selected_features,
        importance_table,
        per_k_scores,
        outer_train_raw,
        outer_test_raw,
        y_outer_train,
        y_outer_test,
    )