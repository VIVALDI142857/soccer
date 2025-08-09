import pandas as pd
import numpy as np
import seaborn as sns
import matplotlib.pyplot as plt
import xml.etree.ElementTree as ET
pd.set_option('display.max_columns', None)
pd.set_option('display.max_rows', 30)
import phik
import ast
from catboost import CatBoostRegressor
from xgboost import XGBRegressor
from lightgbm import LGBMRegressor
from sklearn.model_selection import train_test_split
from sklearn.multiclass import OneVsRestClassifier
from sklearn.preprocessing import OneHotEncoder, OrdinalEncoder
from sklearn.pipeline import Pipeline
from ydata_profiling import ProfileReport
import re
from sklearn.base import BaseEstimator, TransformerMixin
from collections import defaultdict
from sklearn.preprocessing import PowerTransformer
from sklearn.metrics import balanced_accuracy_score, fbeta_score, accuracy_score, mean_absolute_error, mean_squared_error,mean_squared_error, mean_absolute_error, r2_score, mean_absolute_percentage_error, explained_variance_score
from sklearn.model_selection import cross_val_score
from sklearn.compose import ColumnTransformer
import optuna
import mlflow
from category_encoders import CatBoostEncoder
from mlflow.models import infer_signature
from typing import Literal
from catboost import CatBoostClassifier
from lightgbm import LGBMClassifier
from xgboost import XGBClassifier
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score
import json
from sqlalchemy import create_engine, text
from airflow import DAG
from airflow.operators.python import PythonOperator
# from airflow.operators.trigger_dagrun import TriggerDagRunOperator
from datetime import datetime
from io import StringIO
from google.cloud import storage
import os
from dotenv import load_dotenv



# class DHAImputer(BaseEstimator, TransformerMixin):
#     def __init__(self):
#         pass
    
#     def fit(self, X, y=None):
#         self.res_class = defaultdict(list)
#         for col in list(X.columns):
#             if re.search(r'D$', col):
#                 self.res_class['draw'].append(col)
#             elif re.search(r'H$', col):
#                 self.res_class['home'].append(col)
#             elif re.search(r'A$', col):
#                 self.res_class['away'].append(col)
#         return self

#     def transform(self, X):
#         X = X.reset_index().copy()
        
#         # AWAY
#         for col_a in self.res_class['away']:
#             nans = X[X[col_a].isna()].index
#             for idx in nans:
#                 team_id = X.loc[idx, 'away_team_api_id']
#                 m_date = X.loc[idx, 'match_date']
#                 past_matches = X[
#                     (X['away_team_api_id'] == team_id) &
#                     (X['match_date'] < m_date)
#                 ].sort_values('match_date')

#                 if not past_matches.empty and not past_matches[col_a].dropna().empty:
#                     past_matches = past_matches.set_index('match_date')
#                     rolling_avg = past_matches[col_a].rolling(window=30, min_periods=1).mean()
#                     if not rolling_avg.empty:
#                         X.loc[idx, col_a] = rolling_avg.iloc[-1]
#                         continue

#                 team_median = X[X['away_team_api_id'] == team_id][col_a].median()
#                 if not np.isnan(team_median):
#                     X.loc[idx, col_a] = team_median
#                 else:
#                     X.loc[idx, col_a] = X[col_a].median()

#         # HOME
#         for col_h in self.res_class['home']:
#             nans = X[X[col_h].isna()].index
#             for idx in nans:
#                 team_id = X.loc[idx, 'home_team_api_id']
#                 m_date = X.loc[idx, 'match_date']
#                 past_matches = X[
#                     (X['home_team_api_id'] == team_id) &
#                     (X['match_date'] < m_date)
#                 ].sort_values('match_date')

#                 if not past_matches.empty and not past_matches[col_h].dropna().empty:
#                     past_matches = past_matches.set_index('match_date')
#                     rolling_avg = past_matches[col_h].rolling(window=30, min_periods=1).mean()
#                     if not rolling_avg.empty:
#                         X.loc[idx, col_h] = rolling_avg.iloc[-1]
#                         continue

#                 team_median = X[X['home_team_api_id'] == team_id][col_h].median()
#                 if not np.isnan(team_median):
#                     X.loc[idx, col_h] = team_median
#                 else:
#                     X.loc[idx, col_h] = X[col_h].median()
#         for col_d in self.res_class['draw']:
#             nans = X[X[col_d].isna()].index
#             for idx in nans:
#                 X.loc[idx, col_d] = X[col_d].median()
#         if 'match_date' in X.columns:
#             X = X.set_index('match_date').sort_index().reset_index(drop=True)
            
#         return X
    
# class WrapOneHot(BaseEstimator, TransformerMixin):
#     def __init__(self):
#         self.encoder = OneHotEncoder(sparse_output=False, handle_unknown='ignore')
    
#     def fit(self, X, y=None):
#         X = X.copy()
#         self.cat_df = X.select_dtypes(include=['object'])
#         self.cols = list(self.cat_df.columns)
#         self.encoder.fit(X[self.cols])
#         self.feature_names = []
#         for i in self.cat_df.columns:
#             for k in self.cat_df[i].unique():
#                 k_no_space = k.replace(' ', '_')
#                 self.feature_names.append(f'{k_no_space}_{i}')
#         return self

#     def transform(self, X):
#         X = X.copy()
#         ohe_data = self.encoder.transform(X[self.cols])
#         ohe_df = pd.DataFrame(ohe_data, columns=self.feature_names, index=X.index)
        
#         X = X.drop(columns=self.cols)
#         X = pd.concat([X, ohe_df], axis=1)
#         return X
    


# class MedianFromPastImputer(BaseEstimator, TransformerMixin):
#     def __init__(self):
#         pass
#     def fit(self, X, y=None):
#         return self 

#     def transform(self, X):
#         X = X.copy()
#         for col in X.columns:
#             nans = X[X[col].isna()].index
#             for idx in nans:
#                 past_matches = X.loc[:idx, col]
#                 X.loc[idx, col] = past_matches.median()
#         return X

# def create_catboost_pipeline(trial):
#     cat = list(X_train.select_dtypes(include=['object']).columns)
#     l_cols = [col for col in X_train.columns if X_train[col].isna().sum() != 0]
#     used_cols = cat + l_cols
#     rest_cols = [col for col in X_train.columns if col not in used_cols]
    
#     params = {
#                 'learning_rate': trial.suggest_float('learning_rate', 1e-3, 0.3, log=True),
#                 'depth': trial.suggest_int('depth', 4, 10),
#                 'l2_leaf_reg': trial.suggest_float('l2_leaf_reg', 1e-2, 100.0, log=True),
#                 'border_count': trial.suggest_int('border_count', 32, 255),
#                 'bagging_temperature': trial.suggest_float('bagging_temperature', 0.0, 1.0),
#                 'random_strength': trial.suggest_float('random_strength', 1e-3, 10.0, log=True),
#                 'grow_policy': trial.suggest_categorical('grow_policy', ['SymmetricTree', 'Depthwise', 'Lossguide']),
#                 'random_state': 42
#     }
    
#     model = CatBoostClassifier(cat_features=cat, **params)
#     preprocessor = ColumnTransformer(
#         transformers=[
#             ('rest', MedianFromPastImputer(), l_cols),
#             ('passthrough', 'passthrough', rest_cols)
#         ]
#     )

#     pipeline = Pipeline([
#         ('bets_imputer', DHAImputer()),
#         ('preprocessor', preprocessor),
#         ('transformer', PowerTransformer()),
#         ('model', model)
#     ])

#     return pipeline

# def score_objective(trial):
#     pipeline = create_catboost_pipeline(trial)
#     pipeline.fit(X_train, y_train)
#     y_pred = pipeline.predict(X_test)
#     fbeta = fbeta_score(y_test, y_pred, beta=0.5, average='macro')
#     return fbeta

# study = optuna.create_study(direction='maximize')
# study.optimize(score_objective, n_trials=10)

# best_trial = study.best_trial
# best_score_pipeline = create_catboost_pipeline(best_trial)
# best_score_pipeline.fit(X_train, y_train)
# previous_model = mlflow.pyfunc.load_model('gs://mlflow_gt/mlruns/19/5c7489eb43a1464bb25d3422f51dbbc6/artifacts/catboost_home')
# previous_pred = previous_model.predict(X_test)
# score_pred = best_score_pipeline.predict(X_test)
# proba = best_score_pipeline.predict_proba(X_test)

# fbeta_new = fbeta_score(y_pred=score_pred, y_true=y_test, beta=0.5, average='macro')

# fbeta_old = fbeta_score(y_pred=previous_pred, y_true=y_test, beta=0.5, average='macro')

# if fbeta_new > fbeta_old + 0.05:
#     with mlflow.start_run():
        
#         mlflow.log_params(best_trial.params)
        
#         best_score_pipeline.fit(X_train, y_train)
#         predictions = best_score_pipeline.predict(X_test).round()
        
#         example_input = X_test_away[:5]
#         signature = infer_signature(X_test, predictions)
#         mlflow.sklearn.log_model(best_score_pipeline, artifact_path=f"score {datetime.now()}", signature=signature, input_example=example_input)
        
        
#         acc = accuracy_score(y_test, score_pred)
#         f1 = f1_score(y_test, score_pred, average='weighted')
#         report = classification_report(y_test, score_pred, output_dict=True)
#         cm = confusion_matrix(y_test, score_pred)

#         mlflow.log_metrics({
#             "Accuracy_outcome_classification": acc,
#             "F1_outcome_classification": f1,
#         })

#         # Log classification report as artifact
#         import json
#         with open("classification_report_match_outcome.json", "w") as f:
#             json.dump(report, f)
#         mlflow.log_artifact("classification_report_match_outcome.json")

#         # Log confusion matrix as figure
#         plt.figure(figsize=(8, 6))
#         sns.heatmap(cm, annot=True, fmt='d', cmap='Blues')
#         plt.title("Confusion Matrix")
#         plt.xlabel("Predicted")
#         plt.ylabel("True")
#         mlflow.log_figure(plt.gcf(), "confusion_matrix_match_outcome.png")
#         plt.close()

#         # Log probability distribution for first 5 classes (if many classes)
#         if proba.shape[1] <= 10:
#             plt.figure(figsize=(10, 6))
#             for i in range(proba.shape[1]):
#                 plt.hist(proba[:, i], bins=50, alpha=0.5, label=f'Class {i}')
#             plt.title("Predicted Probabilities Distribution")
#             plt.xlabel("Probability")
#             plt.ylabel("Frequency")
#             plt.legend()
#             mlflow.log_figure(plt.gcf(), "proba_distribution_match_outcome.png")
#             plt.close()

# def create_catboost_pipeline(trial):

#     cat = list(X_train_home.select_dtypes(include=['object']).columns)
#     l_cols = [col for col in X_train_home.columns if X_train_home[col].isna().sum() != 0]
#     used_cols = cat + l_cols
#     rest_cols = [col for col in X_train_home.columns if col not in used_cols]
    
#     params = {
#                 'learning_rate': trial.suggest_float('learning_rate', 1e-3, 0.3, log=True),
#                 'depth': trial.suggest_int('depth', 4, 10),
#                 'l2_leaf_reg': trial.suggest_float('l2_leaf_reg', 1e-2, 100.0, log=True),
#                 'random_strength': trial.suggest_float('random_strength', 1e-3, 10.0, log=True),
#                 'bagging_temperature': trial.suggest_float('bagging_temperature', 0.0, 1.0),
#                 'border_count': trial.suggest_int('border_count', 32, 255),
#                 'grow_policy': trial.suggest_categorical('grow_policy', ['SymmetricTree', 'Depthwise', 'Lossguide']),
#                 'loss_function': trial.suggest_categorical('loss_function', ['RMSE', 'MAE', 'Quantile']),
#                 'early_stopping_rounds': 50,
#                 'verbose': 0,
#                 'random_state': 42
#     }

#     preprocessor = ColumnTransformer(
#         transformers=[
#             ('rest', MedianFromPastImputer(), l_cols),
#             ('passthrough', 'passthrough', rest_cols)
#         ]
#     )

#     pipeline = Pipeline([   
#         ('bets_imputer', DHAImputer()),
#         ('preprocessor', preprocessor),
#         ('transformer', PowerTransformer()),
#         ('model', CatBoostRegressor(cat_features=cat, **params))
#     ])

#     return pipeline

# def objective_home(trial):
#     pipeline = create_catboost_pipeline(trial)
#     pipeline.fit(X_train_home, y_train_home)
#     preds = pipeline.predict(X_test_home)
#     mse = mean_squared_error(y_test_home, preds)
#     return mse

# def objective_away(trial):
#     pipeline = create_catboost_pipeline(trial)
#     pipeline.fit(X_train_away, y_train_away)
#     preds = pipeline.predict(X_test_away)
#     mse = mean_squared_error(y_test_away, preds)
#     return mse




# study = optuna.create_study(direction='maximize')
# study.optimize(objective_home, n_trials=20)

# best_trial = study.best_trial
# best_home_pipeline = create_catboost_pipeline(best_trial)
# best_home_pipeline.fit(X_train_home, y_train_home)
# previous_model = mlflow.pyfunc.load_model('gs://mlflow_gt/mlruns/17/4300496c21854a798c0b013cf3ec4785/artifacts/catboost_home')
# previous_pred = previous_model.predict(X_test_home)
# home_pred = best_home_pipeline.predict(X_test_home)
# p_mse = mean_squared_error(y_test_home, previous_pred)
# n_mse = mean_absolute_error(y_test_home, home_pred)
# if n_mse > p_mse * 1.05:
    
#     with mlflow.start_run(run_name="catboost_home"):
        
#         example_input = X_test_home[:5]
#         signature = infer_signature(X_test_home, home_pred)
        
#         mlflow.sklearn.log_model(best_home_pipeline, artifact_path=f"catboost_home_{datetime.now()}", signature=signature, input_example=example_input)
        
#         catboost_params = best_home_pipeline.named_steps['model'].get_params()
#         mlflow.log_params({f'cb_home_{k}': v for k, v in catboost_params.items()})
        
#         mae = mean_absolute_error(y_test_home, home_pred)
#         mse = mean_squared_error(y_test_home, home_pred)
#         rmse = np.sqrt(mse)
#         r2 = r2_score(y_test_home, home_pred)
#         adj_r2 = 1 - (1 - r2) * (len(y_test_home) - 1) / (len(y_test_home) - X_test_home.shape[1] - 1)
#         mape = mean_absolute_percentage_error(y_test_home, home_pred)
#         ev_score = explained_variance_score(y_test_home, home_pred)
#         abs_errors = np.abs(y_test_home - home_pred)
#         rel_errors = abs_errors / y_test_home
#         mlflow.log_metrics({
#             "MAE_cb_home": mae,
#             "MSE_cb_home": mse,
#             "RMSE_cb_home": rmse,
#             "R2_cb_home": r2,
#             "Adjusted_R2_cb_home": adj_r2,
#             "MAPE_cb_home": mape,
#             "Explained_Variance_cb_home": ev_score
#         })
        
#         for name, data, xlabel in zip(["error_distribution", "relative_error_distribution"],
#                                     [abs_errors, rel_errors],
#                                     ["Absolute Errors", "Relative Errors"]):
#             plt.figure()
#             sns.histplot(data, bins=50)
#             plt.xlabel(xlabel)
#             plt.title(xlabel)
#             mlflow.log_figure(plt.gcf(), f'{name}_cb_home.png')
#             plt.close()
        
#         # Boxplot графики
#         for name, data in zip(["abs_error_boxplot", "rel_error_boxplot"], [abs_errors, rel_errors]):
#             plt.figure()
#             sns.boxplot(y=data)
#             plt.title(name.replace("_", " ").title())
#             mlflow.log_figure(plt.gcf(), f'{name}_cb_home.png')
#             plt.close()
            
    
# study = optuna.create_study(direction='maximize')
# study.optimize(objective_away, n_trials=20)

# best_trial = study.best_trial
# best_away_pipeline = create_catboost_pipeline(best_trial)
# best_away_pipeline.fit(X_train_away, y_train_away)
# previous_model = mlflow.pyfunc.load_model('gs://mlflow_gt/mlruns/17/9e907798cf694ca4b17055b3f67fa052/artifacts/catboost_away')
# previous_pred = previous_model.predict(X_test_away)
# away_pred = best_away_pipeline.predict(X_test_away)
# p_mse = mean_squared_error(y_test_away, previous_pred)
# n_mse = mean_absolute_error(y_test_home, away_pred)
# if n_mse > p_mse * 1.05:
    
#     with mlflow.start_run(run_name="catboost_away"):
        
#         example_input = X_test_away[:5]
#         signature = infer_signature(X_test_away, away_pred)
        
#         mlflow.sklearn.log_model(best_away_pipeline, artifact_path=f"catboost_away_{datetime.now()}", signature=signature, input_example=example_input)
        
#         catboost_params = best_away_pipeline.named_steps['model'].get_params()
#         mlflow.log_params({f'cb_home_{k}': v for k, v in catboost_params.items()})
        
#         mae = mean_absolute_error(y_test_away, away_pred)
#         mse = mean_squared_error(y_test_away, away_pred)
#         rmse = np.sqrt(mse)
#         r2 = r2_score(y_test_away, away_pred)
#         adj_r2 = 1 - (1 - r2) * (len(y_test_home) - 1) / (len(y_test_away) - X_test_away.shape[1] - 1)
#         mape = mean_absolute_percentage_error(y_test_away, away_pred)
#         ev_score = explained_variance_score(y_test_away, away_pred)
#         abs_errors = np.abs(y_test_away - away_pred)
#         rel_errors = abs_errors / y_test_away
#         mlflow.log_metrics({
#             "MSE_cb_away": mse,
#             "MAE_cb_away": mae,
#             "RMSE_cb_away": rmse,
#             "R2_cb_away": r2,
#             "Adjusted_R2_cb_away": adj_r2,
#             "MAPE_cb_away": mape,
#             "Explained_Variance_cb_away": ev_score
#         })
#         for name, data, xlabel in zip(["error_distribution", "relative_error_distribution"],
#                                 [abs_errors, rel_errors],
#                                 ["Absolute Errors", "Relative Errors"]):
#             plt.figure()
#             sns.histplot(data, bins=50)
#             plt.xlabel(xlabel)
#             plt.title(xlabel)
#             mlflow.log_figure(plt.gcf(), f'{name}_cb_home.png')
#             plt.close()
    
#         for name, data in zip(["abs_error_boxplot", "rel_error_boxplot"], [abs_errors, rel_errors]):
#             plt.figure()
#             sns.boxplot(y=data)
#             plt.title(name.replace("_", " ").title())
#             mlflow.log_figure(plt.gcf(), f'{name}_cb_home.png')
#             plt.close()
