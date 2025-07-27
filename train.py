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
# from airflow import DAG
# from airflow.operators.python import PythonOperator
# from airflow.operators.trigger_dagrun import TriggerDagRunOperator
from datetime import datetime
from io import StringIO
from google.cloud import storage
import os

# 1. Дублирующиеся импорты:
#    - from sklearn.preprocessing import PowerTransformer — импортируется дважды.
#    - from category_encoders import CatBoostEncoder — импортируется дважды.
#    - from sklearn.metrics import accuracy_score, ... — импортируется дважды.
#
# 2. В SQL-запросе:
#    - В SELECT final_matches AS ... отсутствует запятая между "away_team_api_id" и "home_player_X1".
#
# 3. В функции create_catboost_pipeline(trial) для регрессии:
#    - Внутри objective_home и objective_away вызывается create_catboost_pipeline() без передачи trial, хотя функция требует trial.
#
# 4. В блоке с Optuna для регрессии:
#    - study = optuna.create_study(direction='maximize') — для задачи регрессии (MSE) нужно direction='minimize'.
#    - n_mse = mean_absolute_error(y_test_home, home_pred) — переменная названа n_mse, но считается MAE, а сравнивается с p_mse (MSE), что некорректно.
#    - В if n_mse > p_mse * 1.05: — сравниваются разные метрики (MAE и MSE).
#
# 5. В Optuna study.optimize:
#    - study.optimize(objective_home, n_trials=10) — вызывается дважды подряд для home, а потом best_away_pipeline берется из best_trial, который был получен на home.
#
# 6. В логировании моделей:
#    - mlflow.sklearn.log_model(best_away_pipeline, artifact_path="catboost_home", ...) — для away модели путь должен быть "catboost_away".
#    - mlflow.log_params({f'cb_home_{k}': v ...}) — для away модели ключи должны быть cb_away_...
#
# 7. В расчетах adjusted R2:
#    - adj_r2 = 1 - (1 - r2) * (len(y_test_home) - 1) / (len(y_test_home) - X_test_home.shape[1] - 1)
#      В away-блоке используется len(y_test_home) вместо len(y_test_away).
#
# 8. В функции rolling_stats:
#    - result.columns = [f"{stat}_{col}" for col, stat in result.columns] — порядок col/stat перепутан, должно быть f"{stat}_{col}" for stat, col in result.columns.
#
# 9. В функции MedianFromPastImputer:
#    - past_matches = X.loc[:idx, col] — это не "прошлые матчи", а все строки до текущей, включая текущую, что может быть некорректно.
#
# 10. В функции parse_xml:
#     - str_list = str(list_parsed); str_list = ast.literal_eval(str_list) — бессмысленная операция, можно сразу использовать list_parsed.
#
# 11. В merged7['del_possession'].value_counts() — результат не используется.
#
# 12. В merged7['shotoff_shotoff'] = merged7['shotoff_shotoff'].apply(lambda x: 1 if x == '1' else 0) — если x не '1', то всегда 0, возможно, нужно обработать NaN.
#
# 13. В некоторых местах используются магические индексы для выбора колонок (например, df_m.iloc[:, 58:69]), что может привести к ошибкам при изменении структуры данных.
#
# 14. В функции create_catboost_pipeline для классификации:
#     - model = CatBoostClassifier(cat_features=cat, **params) — если cat пустой, cat_features не нужен.
#
# 15. В функции WrapOneHot:
#     - self.feature_names строится вручную, но порядок может не совпадать с OneHotEncoder.get_feature_names_out().
#
# 16. В функции DHAImputer:
#     - X = X.set_index('match_date').sort_index().reset_index(drop=True) — теряется исходный индекс match_date.
#
# 17. В функции rolling_stats:
#     - rolling_obj = group[cols].rolling(window, min_periods=1) — window='90D' работает только если индекс — datetime, но groupby не всегда это гарантирует.
#
# 18. В функции parse_xml:
#     - Нет обработки ошибок при парсинге XML, возможен ValueError.
#
# 19. В Optuna для классификации:
#     - study.optimize(score_objective, n_trials=5) — очень мало итераций для поиска гиперпараметров.
#
# 20. В логике retrain:
#     - best_score_pipeline.fit(X_train_away, y_train_away) — pipeline обучается на других данных, но потом используется для классификации исхода матча.
#
# 21. В некоторых местах используются устаревшие параметры (например, sparse_output=False в OneHotEncoder, который появился только в новых версиях sklearn).
#
# 22. В некоторых местах не закрываются файлы после записи (лучше использовать with open ...).
#
# 23. В некоторых местах не обрабатываются возможные NaN при делении (например, rel_errors = abs_errors / y_test_home).
#
# 24. В некоторых местах используются одинаковые имена переменных для разных целей (например, best_trial).
#
# 25. В некоторых местах не хватает return None в функциях, если не выполняется основная логика.
#
# 26. В некоторых местах не хватает try/except для работы с внешними сервисами (mlflow, google.cloud.storage).
#
# 27. В некоторых местах не хватает проверки на существование колонок перед удалением (drop).
#
# 28. В некоторых местах используются устаревшие или неэффективные конструкции (например, str(ast.literal_eval(str(...)))).
#
# 29. В некоторых местах не хватает комментариев и документации к функциям.
#
# 30. В некоторых местах нарушена логика разделения train/test (например, X_train_away = train.drop(columns=['away_team_goal', 'home_team_goal', 'winner_binary']) — удаляется и home_team_goal, и away_team_goal).
#
# 31. В некоторых местах используются неявные side-effects (например, изменение df_m inplace).
#
# 32. В некоторых местах не хватает seed для воспроизводимости (например, в train_test_split, если бы он был).
#
# 33. В некоторых местах не хватает проверки на пустые DataFrame после фильтраций.
#
# 34. В некоторых местах не хватает обработки ошибок при чтении из базы данных.
#
# 35. В некоторых местах не хватает проверки на типы данных после преобразований.
#
# 36. В некоторых местах не хватает проверки на корректность входных данных в функции.
#
# 37. В некоторых местах не хватает логирования ошибок.
#
# 38. В некоторых местах не хватает проверки на корректность путей для сохранения моделей.
#
# 39. В некоторых местах не хватает проверки на корректность гиперпараметров.
#
# 40. В некоторых местах не хватает проверки на корректность размеров массивов при расчетах метрик.



def relearn():
    user = os.getenv("POSTGRES_USER")
    password = os.getenv("POSTGRES_PASSWORD")
    host = os.getenv("POSTGRES_HOST")
    port = os.getenv("POSTGRES_PORT")
    dbname = os.getenv("POSTGRES_DB")

    db_url = f"postgresql://{user}:{password}@{host}:{port}/{dbname}"
    engine = create_engine(db_url)
    query = """
        CREATE TEMP TABLE IF NOT EXISTS final_table AS (
                WITH stats_match_home AS
    (
    SELECT *
    FROM (
        SELECT 
            m.match_id AS match_id,
            m.home_team_api_id,
            ta.*,
            ABS(m_date - ta_date) AS timediff,
            ROW_NUMBER() OVER (
                PARTITION BY m.match_id
                ORDER BY ABS(m_date - ta_date)
            ) AS rn
        FROM (
            SELECT *, TO_DATE(date, 'YYYY-MM-DD') AS m_date
            FROM matches
        ) m
        JOIN (
            SELECT *, TO_DATE(stats_check_date, 'YYYY-MM-DD') AS ta_date
            FROM team_attributes
        ) ta
            ON m.home_team_api_id = ta.team_api_id
        WHERE m.date IS NOT NULL
        AND ta.stats_check_date IS NOT NULL
        AND m.home_team_api_id IS NOT NULL
    ) ranked
    WHERE rn = 1),
    stats_match_away AS 
    (
    SELECT *
    FROM (
        SELECT 
            m.match_id AS match_id,
            m.away_team_api_id,
            ta.*,
            ABS(m_date - ta_date) AS timediff,
            ROW_NUMBER() OVER (
                PARTITION BY m.match_id
                ORDER BY m_date - ta_date
            ) AS rn
        FROM (
            SELECT *, TO_DATE(date, 'YYYY-MM-DD') AS m_date
            FROM matches
        ) m
        JOIN (
            SELECT *, TO_DATE(stats_check_date, 'YYYY-MM-DD') AS ta_date
            FROM team_attributes
        ) ta
            ON m.away_team_api_id = ta.team_api_id
        WHERE m_date - ta_date > 0
            AND m.date IS NOT NULL
            AND ta.stats_check_date IS NOT NULL
    ) ranked
    WHERE rn = 1),
    away_team AS
    (
    SELECT match_id, away_team_api_id, team_attributes_id AS away_attributes_id, team_fifa_api_id AS away_fifa_api_id, 
    stats_check_date AS away_stats_check, "buildUpPlaySpeed" AS away_speed, "buildUpPlaySpeedClass" AS away_speed_class, 
    "buildUpPlayDribbling" AS away_dribbling, "buildUpPlayDribblingClass" AS away_dribbling_class, "buildUpPlayPassing" AS away_passing,
    "buildUpPlayPassingClass" AS away_passing_class, "buildUpPlayPositioningClass" AS away_positioning_class, 
    "chanceCreationPassing" AS away_chance_creation_passing, "chanceCreationPassingClass" AS away_chance_creation_passing_class,
    "chanceCreationCrossing" AS away_chance_creation_crossing, "chanceCreationCrossingClass" AS away_chance_creation_crossing_class,
    "chanceCreationShooting" AS away_chance_creation_shooting, "chanceCreationShootingClass" AS away_chance_creation_shooting_class,
    "chanceCreationPositioningClass" AS away_creation_position_class, "defencePressure" AS away_defence_pressure, 
    "defencePressureClass" AS away_defence_pressure_class, "defenceAggression" AS away_defence_aggression, 
    "defenceAggressionClass" AS away_defence_aggression_class, "defenceTeamWidth" AS away_defence_team_width,
    "defenceTeamWidthClass" AS away_defence_team_width_class, "defenceDefenderLineClass" AS away_defence_line_class
    FROM stats_match_away sma
    ),
    home_team AS
    (
    SELECT match_id AS match_id_ht, home_team_api_id, team_attributes_id AS home_attributes_id, team_fifa_api_id AS home_fifa_api_id, 
    stats_check_date AS home_stats_check, "buildUpPlaySpeed" AS home_speed, "buildUpPlaySpeedClass" AS home_speed_class, 
    "buildUpPlayDribbling" AS home_dribbling, "buildUpPlayDribblingClass" AS home_dribbling_class, "buildUpPlayPassing" AS home_passing,
    "buildUpPlayPassingClass" AS home_passing_class, "buildUpPlayPositioningClass" AS home_positioning_class, 
    "chanceCreationPassing" AS home_chance_creation_passing, "chanceCreationPassingClass" AS home_chance_creation_passing_class,
    "chanceCreationCrossing" AS home_chance_creation_crossing, "chanceCreationCrossingClass" AS home_chance_creation_crossing_class,
    "chanceCreationShooting" AS home_chance_creation_shooting, "chanceCreationShootingClass" AS home_chance_creation_shooting_class,
    "chanceCreationPositioningClass" AS home_creation_position_class, "defencePressure" AS home_defence_pressure, 
    "defencePressureClass" AS home_defence_pressure_class, "defenceAggression" AS home_defence_aggression, 
    "defenceAggressionClass" AS home_defence_aggression_class, "defenceTeamWidth" AS home_defence_team_width,
    "defenceTeamWidthClass" AS home_defence_team_width_class, "defenceDefenderLineClass" AS home_defence_line_class
    FROM stats_match_home sma

    ),
    match_prepped AS
    (
    SELECT * 
    FROM away_team awt
        JOIN home_team ht
            ON awt.match_id = ht.match_id_ht
    ),
    final_team_attributes AS
    (
    SELECT *
    FROM
        (
        SELECT * 
        FROM
            (
            SELECT *, ABS(TO_DATE(away_stats_check, 'YYYY-MM-DD') - TO_DATE(home_stats_check, 'YYYY-MM-DD')) AS stats_diff 
            FROM match_prepped
            ) AS z 
        ) AS l
    ),
    all_players AS (
        SELECT match_id, date AS match_date, home_player_1 AS player_api_id, 'home_player_1' AS role FROM matches WHERE home_player_1 IS NOT NULL
        UNION ALL SELECT match_id, date, home_player_2, 'home_player_2' FROM matches WHERE home_player_2 IS NOT NULL
        UNION ALL SELECT match_id, date, home_player_3, 'home_player_3' FROM matches WHERE home_player_3 IS NOT NULL
        UNION ALL SELECT match_id, date, home_player_4, 'home_player_4' FROM matches WHERE home_player_4 IS NOT NULL
        UNION ALL SELECT match_id, date, home_player_5, 'home_player_5' FROM matches WHERE home_player_5 IS NOT NULL
        UNION ALL SELECT match_id, date, home_player_6, 'home_player_6' FROM matches WHERE home_player_6 IS NOT NULL
        UNION ALL SELECT match_id, date, home_player_7, 'home_player_7' FROM matches WHERE home_player_7 IS NOT NULL
        UNION ALL SELECT match_id, date, home_player_8, 'home_player_8' FROM matches WHERE home_player_8 IS NOT NULL
        UNION ALL SELECT match_id, date, home_player_9, 'home_player_9' FROM matches WHERE home_player_9 IS NOT NULL
        UNION ALL SELECT match_id, date, home_player_10, 'home_player_10' FROM matches WHERE home_player_10 IS NOT NULL
        UNION ALL SELECT match_id, date, home_player_11, 'home_player_11' FROM matches WHERE home_player_11 IS NOT NULL
        UNION ALL SELECT match_id, date, away_player_1, 'away_player_1' FROM matches WHERE away_player_1 IS NOT NULL
        UNION ALL SELECT match_id, date, away_player_2, 'away_player_2' FROM matches WHERE away_player_2 IS NOT NULL
        UNION ALL SELECT match_id, date, away_player_3, 'away_player_3' FROM matches WHERE away_player_3 IS NOT NULL
        UNION ALL SELECT match_id, date, away_player_4, 'away_player_4' FROM matches WHERE away_player_4 IS NOT NULL
        UNION ALL SELECT match_id, date, away_player_5, 'away_player_5' FROM matches WHERE away_player_5 IS NOT NULL
        UNION ALL SELECT match_id, date, away_player_6, 'away_player_6' FROM matches WHERE away_player_6 IS NOT NULL
        UNION ALL SELECT match_id, date, away_player_7, 'away_player_7' FROM matches WHERE away_player_7 IS NOT NULL
        UNION ALL SELECT match_id, date, away_player_8, 'away_player_8' FROM matches WHERE away_player_8 IS NOT NULL
        UNION ALL SELECT match_id, date, away_player_9, 'away_player_9' FROM matches WHERE away_player_9 IS NOT NULL
        UNION ALL SELECT match_id, date, away_player_10, 'away_player_10' FROM matches WHERE away_player_10 IS NOT NULL
        UNION ALL SELECT match_id, date, away_player_11, 'away_player_11' FROM matches WHERE away_player_11 IS NOT NULL),

    all_players_rated AS (
    SELECT *, ROW_NUMBER() OVER (PARTITION BY match_id, role ORDER BY timediff) AS rn
    FROM
        (
        SELECT *, date_match - player_stats_update AS timediff
        FROM
        (
            SELECT 
                ap.match_id, 
                TO_DATE(ap.match_date, 'YYYY-MM-DD') AS date_match, 
                ap.player_api_id,
                TO_DATE(pa.date, 'YYYY-MM-DD') AS player_stats_update, 
                ap.role, 
                pa.overall_rating
            FROM all_players ap
            JOIN player_attributes pa
                ON ap.player_api_id = pa.player_api_id
        ) AS sl
        WHERE date_match >= player_stats_update
        ) AS asd
                        ),
    final_player_attributes AS
    (
    SELECT match_id, SUM(away_player_1_rating) AS away_1, SUM(away_player_2_rating) AS away_2, SUM(away_player_3_rating) AS away_3, 
    SUM(away_player_4_rating) AS away_4, SUM(away_player_5_rating) AS away_5,  SUM(away_player_6_rating) AS away_6, 
    SUM(away_player_7_rating) AS away_7, SUM(away_player_8_rating) AS away_8,  SUM(away_player_9_rating) AS away_9, 
    SUM(away_player_10_rating) AS away_10, SUM(away_player_11_rating) AS away_11,

    SUM(home_player_1_rating) AS home_1, SUM(home_player_2_rating) AS home_2, SUM(home_player_3_rating) AS home_3, 
    SUM(home_player_4_rating) AS home_4, SUM(home_player_5_rating) AS home_5,  SUM(home_player_6_rating) AS home_6, 
    SUM(home_player_7_rating) AS home_7, SUM(home_player_8_rating) AS home_8,  SUM(home_player_9_rating) AS home_9, 
    SUM(home_player_10_rating) AS home_10, SUM(home_player_11_rating) AS home_11
    FROM 
        (
        SELECT *, 
            CASE WHEN role = 'away_player_1' THEN overall_rating ELSE 0 END AS away_player_1_rating,
            CASE WHEN role = 'away_player_2' THEN overall_rating ELSE 0 END AS away_player_2_rating,
            CASE WHEN role = 'away_player_3' THEN overall_rating ELSE 0 END AS away_player_3_rating,
            CASE WHEN role = 'away_player_4' THEN overall_rating ELSE 0 END AS away_player_4_rating,
            CASE WHEN role = 'away_player_5' THEN overall_rating ELSE 0 END AS away_player_5_rating,
            CASE WHEN role = 'away_player_6' THEN overall_rating ELSE 0 END AS away_player_6_rating,
            CASE WHEN role = 'away_player_7' THEN overall_rating ELSE 0 END AS away_player_7_rating,
            CASE WHEN role = 'away_player_8' THEN overall_rating ELSE 0 END AS away_player_8_rating,
            CASE WHEN role = 'away_player_9' THEN overall_rating ELSE 0 END AS away_player_9_rating,
            CASE WHEN role = 'away_player_10' THEN overall_rating ELSE 0 END AS away_player_10_rating,
            CASE WHEN role = 'away_player_11' THEN overall_rating ELSE 0 END AS away_player_11_rating,
            CASE WHEN role = 'home_player_1' THEN overall_rating ELSE 0 END AS home_player_1_rating,
            CASE WHEN role = 'home_player_2' THEN overall_rating ELSE 0 END AS home_player_2_rating,
            CASE WHEN role = 'home_player_3' THEN overall_rating ELSE 0 END AS home_player_3_rating,
            CASE WHEN role = 'home_player_4' THEN overall_rating ELSE 0 END AS home_player_4_rating,
            CASE WHEN role = 'home_player_5' THEN overall_rating ELSE 0 END AS home_player_5_rating,
            CASE WHEN role = 'home_player_6' THEN overall_rating ELSE 0 END AS home_player_6_rating,
            CASE WHEN role = 'home_player_7' THEN overall_rating ELSE 0 END AS home_player_7_rating,
            CASE WHEN role = 'home_player_8' THEN overall_rating ELSE 0 END AS home_player_8_rating,
            CASE WHEN role = 'home_player_9' THEN overall_rating ELSE 0 END AS home_player_9_rating,
            CASE WHEN role = 'home_player_10' THEN overall_rating ELSE 0 END AS home_player_10_rating,
            CASE WHEN role = 'home_player_11' THEN overall_rating ELSE 0 END AS home_player_11_rating
        FROM (
            SELECT *
            FROM all_players_rated
            WHERE rn = 1
        ) AS ds
        ) AS de
    GROUP BY match_id
    ),
    final_matches AS
    (
    SELECT 
        "match_id", "stage", "match_api_id", "date", "home_team_api_id", "away_team_api_id", "home_team_goal", "away_team_goal",
        "winner", "country_id", "league_id", "home_team_api_id", "away_team_api_id",
        "home_player_X1", "home_player_X2", "home_player_X3", "home_player_X4", "home_player_X5", "home_player_X6", "home_player_X7", "home_player_X8", "home_player_X9", "home_player_X10", "home_player_X11", 
        "away_player_X1", "away_player_X2", "away_player_X3", "away_player_X4", "away_player_X5", "away_player_X6", "away_player_X7", "away_player_X8", "away_player_X9", "away_player_X10", "away_player_X11", 
        "home_player_Y1", "home_player_Y2", "home_player_Y3", "home_player_Y4", "home_player_Y5", "home_player_Y6", "home_player_Y7", "home_player_Y8", "home_player_Y9", "home_player_Y10", "home_player_Y11", 
        "away_player_Y1", "away_player_Y2", "away_player_Y3", "away_player_Y4", "away_player_Y5", "away_player_Y6", "away_player_Y7", "away_player_Y8", "away_player_Y9", "away_player_Y10", "away_player_Y11", 
        "B365H", "B365D", "B365A", "BWH", "BWD", "BWA", "IWH", "IWD", "IWA", "LBH", "LBD", "LBA", "PSH", "PSD", "PSA", "WHH", "WHD", "WHA", 
        "VCH", "VCD", "VCA", "GBH", "GBD", "GBA", "BSH", "BSD", "BSA", "SJH", "SJD", "SJA", "season", "goal", "shoton", "shotoff", "foulcommit", "card", "cross", "corner", "possession"
    FROM matches
    )
    SELECT 
    "match_id",
    "stage",
    "match_api_id",
    "date",
    fta.home_team_api_id,
    fm.away_team_api_id,
    home_team_goal,
    away_team_goal,
    "winner",
    "home_player_X1",
    "home_player_X2",
    "home_player_X3",
    "home_player_X4",
    "home_player_X5",
    "home_player_X6",
    "home_player_X7",
    "home_player_X8",
    "home_player_X9",
    "home_player_X10",
    "home_player_X11",
    "home_player_Y1",
    "home_player_Y2",
    "home_player_Y3",
    "home_player_Y4",
    "home_player_Y5",
    "home_player_Y6",
    "home_player_Y7",
    "home_player_Y8",
    "home_player_Y9",
    "home_player_Y10",
    "home_player_Y11",
    "away_player_X1",
    "away_player_X2",
    "away_player_X3",
    "away_player_X4",
    "away_player_X5",
    "away_player_X6",
    "away_player_X7",
    "away_player_X8",
    "away_player_X9",
    "away_player_X10",
    "away_player_X11",
    "away_player_Y1",
    "away_player_Y2",
    "away_player_Y3",
    "away_player_Y4",
    "away_player_Y5",
    "away_player_Y6",
    "away_player_Y7",
    "away_player_Y8",
    "away_player_Y9",
    "away_player_Y10",
    "away_player_Y11",
    "B365H",
    "B365D",
    "B365A",
    "BWH",
    "BWD",
    "BWA",
    "IWH",
    "IWD",
    "IWA",
    "LBH",
    "LBD",
    "LBA",
    "PSH",
    "PSD",
    "PSA",
    "WHH",
    "WHD",
    "WHA",
    "VCH",
    "VCD",
    "VCA",
    "GBH",
    "GBD",
    "GBA",
    "BSH",
    "BSD",
    "BSA",
    "SJH",
    "SJD",
    "SJA",
    "season",
    "goal",
    "shoton",
    "shotoff",
    "foulcommit",
    "card",
    "cross",
    "corner",
    "possession",
    "away_attributes_id",
    "away_fifa_api_id",
    "away_stats_check",
    "away_speed",
    "away_speed_class",
    "away_dribbling",
    "away_dribbling_class",
    "away_passing",
    "away_passing_class",
    "away_positioning_class",
    "away_chance_creation_passing",
    "away_chance_creation_passing_class",
    "away_chance_creation_crossing",
    "away_chance_creation_crossing_class",
    "away_chance_creation_shooting",
    "away_chance_creation_shooting_class",
    "away_creation_position_class",
    "away_defence_pressure",
    "away_defence_pressure_class",
    "away_defence_aggression",
    "away_defence_aggression_class",
    "away_defence_team_width",
    "away_defence_team_width_class",
    "away_defence_line_class",
    "match_id_ht",
    "home_attributes_id",
    "home_fifa_api_id",
    "home_stats_check",
    "home_speed",
    "home_speed_class",
    "home_dribbling",
    "home_dribbling_class",
    "home_passing",
    "home_passing_class",
    "home_positioning_class",
    "home_chance_creation_passing",
    "home_chance_creation_passing_class",
    "home_chance_creation_crossing",
    "home_chance_creation_crossing_class",
    "home_chance_creation_shooting",
    "home_chance_creation_shooting_class",
    "home_creation_position_class",
    "home_defence_pressure",
    "home_defence_pressure_class",
    "home_defence_aggression",
    "home_defence_aggression_class",
    "home_defence_team_width",
    "home_defence_team_width_class",
    "home_defence_line_class",
    "stats_diff",
    "away_1",
    "away_2",
    "away_3",
    "away_4",
    "away_5",
    "away_6",
    "away_7",
    "away_8",
    "away_9",
    "away_10",
    "away_11",
    "home_1",
    "home_2",
    "home_3",
    "home_4",
    "home_5",
    "home_6",
    "home_7",
    "home_8",
    "home_9",
    "home_10",
    "home_11"
    FROM final_matches fm
    JOIN final_team_attributes fta 
        USING(match_id)
    JOIN final_player_attributes fpa
        USING(match_id));
            """
    with engine.connect() as conn:
        conn.execute(text(query))
        conn.commit()
        df = pd.read_sql('SELECT * FROM final_table;', conn)


    df.drop(columns='match_id_ht', inplace=True)

    df = df.rename(columns={'date': 'match_date', 
                            'cross': 'match_cross'})
    df['match_date'] = pd.to_datetime(df['match_date'])

    df = df.set_index('match_date')


    positions_home = df.iloc[:, 8:30]
    positions_away = df.iloc[:, 30:52]
    unique_away = positions_away.drop_duplicates().reset_index(drop=True)
    unique_away = unique_away.dropna()
    ind_away = list(range(unique_away.shape[0]))
    unique_away['away_pos_type'] = ind_away

    unique_home = positions_home.drop_duplicates().reset_index(drop=True)
    unique_home = unique_home.dropna()
    ind_home = list(range(unique_home.shape[0]))
    unique_home['home_pos_type'] = ind_home

    df = df.reset_index()

    t = pd.merge(left=df, right=unique_home, how='left', on=list(positions_home.columns))

    t = pd.merge(left=t, right=unique_away, how='left', on=list(positions_away.columns))

    df = t.set_index('match_date') 

    df.drop(columns=list(df.iloc[:, 8:52].columns), inplace=True)

    obj = df.select_dtypes(include=['object'])
    l = []
    for i in obj.columns:
        nu = obj[i].nunique()
        l.append({'column_name': i, 'nunique': nu, 'total_samples': obj[i].shape[0], 'percent': nu / obj[i].shape[0] * 100})
    l = str(l)
    l = ast.literal_eval(l)
    n = pd.DataFrame(l)

    def parse_xml(list_cols, dfr):
        list_dfs = []
        for i in list_cols:
            list_parsed = []
            unique_xml = dfr.reset_index()[i].drop_duplicates()
            for xml_str in unique_xml:
                if isinstance(xml_str, str):
                    root = ET.fromstring(xml_str)
                    value = root.find("value")
                    if value is None:
                        continue
                    else:
                        parsed = {}
                        for child in value:
                            if len(child): 
                                for subchild in child:
                                    parsed[f'{subchild.tag}_{i}'] = subchild.text
                            else:
                                parsed[f'{child.tag}_{i}'] = child.text
                        parsed[f'xml_{i}'] = xml_str
                        list_parsed.append(parsed)
        
            str_list = str(list_parsed)
            str_list = ast.literal_eval(str_list)
            list_dfs.append(str_list)
        return list_dfs

    parsed = parse_xml(['goal', 'shoton', 'shotoff', 'foulcommit', 'card', 'match_cross', 'corner', 'possession'], df)

    goal = pd.DataFrame(parsed[0])
    shoton = pd.DataFrame(parsed[1])
    shotoff = pd.DataFrame(parsed[2])
    foulcommit = pd.DataFrame(parsed[3])
    card = pd.DataFrame(parsed[4])
    match_cross = pd.DataFrame(parsed[5])
    corner = pd.DataFrame(parsed[6])
    possession = pd.DataFrame(parsed[7])
    merged = df.reset_index().merge(goal, how='left', right_on='xml_goal', left_on='goal')
    merged1 = merged.merge(shoton, how='left', right_on='xml_shoton', left_on='shoton')
    merged2 = merged1.merge(shotoff, how='left', right_on='xml_shotoff', left_on='shotoff')
    merged3 = merged2.merge(foulcommit, how='left', right_on='xml_foulcommit', left_on='foulcommit')
    merged4 = merged3.merge(card, how='left', right_on='xml_card', left_on='card')
    merged5 = merged4.merge(match_cross, how='left', right_on='xml_match_cross', left_on='match_cross')
    merged6 = merged5.merge(corner, how='left', right_on='xml_corner', left_on='corner')
    merged7 = merged6.merge(possession, how='left', right_on='xml_possession', left_on='possession')
    merged7['shotoff_shotoff'] = merged7['shotoff_shotoff'].apply(lambda x: 1 if x == '1' else 0)
    merged7['del_possession'].value_counts()
    merged7.drop(columns='del_possession', inplace=True)

    col_list = [
        'goals_goal', 'shoton_goal', 'event_incident_typefk_goal', 'elapsed_goal', 'player2_goal',
        'player1_goal', 'sortorder_goal', 'team_goal', 'id_goal', 'n_goal', 'elapsed_plus_goal', 'value_goal',
        'event_incident_typefk_shoton', 'elapsed_shoton', 'player1_shoton', 'sortorder_shoton',
        'team_shoton', 'n_shoton', 'id_shoton', 'value_shoton',
        'event_incident_typefk_shotoff', 'elapsed_shotoff', 'player1_shotoff', 'sortorder_shotoff',
        'team_shotoff', 'n_shotoff', 'id_shotoff', 'value_shotoff',
        'foulscommitted_foulcommit', 'event_incident_typefk_foulcommit', 'elapsed_foulcommit',
        'player2_foulcommit', 'player1_foulcommit', 'sortorder_foulcommit', 'team_foulcommit',
        'n_foulcommit', 'id_foulcommit', 'value_foulcommit',
        'ycards_card', 'event_incident_typefk_card', 'elapsed_card', 'player1_card', 'sortorder_card',
        'team_card', 'n_card', 'id_card', 'rcards_card', 'elapsed_plus_card',
        'crosses_match_cross', 'event_incident_typefk_match_cross', 'elapsed_match_cross',
        'player1_match_cross', 'sortorder_match_cross', 'team_match_cross', 'n_match_cross',
        'id_match_cross', 'corners_match_cross', 'value_match_cross',
        'corners_corner', 'event_incident_typefk_corner', 'elapsed_corner', 'player1_corner',
        'sortorder_corner', 'team_corner', 'n_corner', 'id_corner', 'value_corner',
        'comment_possession', 'event_incident_typefk_possession', 'elapsed_possession',
        'sortorder_possession', 'awaypos_possession', 'homepos_possession', 'n_possession', 'id_possession'
    ]

    merged7[col_list] = merged7[col_list].apply(lambda col: col.astype(float))
    merged7.drop(columns=['goal', 'shoton', 'shotoff', 'foulcommit', 'card', 'match_cross', 'corner', 'possession'], inplace=True)
    df_m = merged7.set_index('match_date').sort_index(ascending=True)

    l = []
    for i in df_m.columns:
        nu = df_m[i].nunique()
        l.append({'column_name': i, 'nunique': nu, 'total_samples': df_m[i].shape[0], 'percent': nu / df_m[i].shape[0] * 100})
    l = str(l)
    l = ast.literal_eval(l)
    n = pd.DataFrame(l).sort_values(ascending=False, by='nunique')
    df_m.drop(columns=list(n[n['percent'] > 30]['column_name']), inplace=True)
    df_m.drop(columns=['away_attributes_id', 'away_fifa_api_id'], inplace=True)
    df_m.drop(columns=['season'], inplace=True)
    df_m['away_stats_check'] = pd.to_datetime(df_m['away_stats_check'])
    df_m['home_stats_check'] = pd.to_datetime(df_m['home_stats_check'])
    obj = df_m.select_dtypes(include=['object'])
    l_drop = []
    for i in obj.columns:
        nu = obj[i].nunique()
        if nu == 1:
            l_drop.append(i)
    df_m.drop(columns=l_drop, inplace=True)
    ld = []
    for i in df_m.columns:
        d = {'column_name': i,
        'percent_NaNs': df_m[i].isna().sum() / df_m[i].shape[0] * 100}
        ld.append(d)
    str_list = str(ld)
    str_list = ast.literal_eval(str_list)
    r = pd.DataFrame(str_list)
    df_m.drop(columns=list(r[r['percent_NaNs'] > 60].sort_values(by='percent_NaNs', ascending=False)['column_name']), inplace=True)
    df_m.drop(columns=['stats_diff'], inplace=True)
    list_drop = []
    for i in df_m.columns:
        if df_m[i].isna().sum() > 6000:
            list_drop.append(i)

    df_m.drop(columns=list_drop, inplace=True)
    df_m.drop(columns=['away_stats_check', 'home_stats_check'], inplace=True)
    df_m['winner_binary'] = np.where(df_m['winner'] == 0, 0, np.where(df_m['home_team_api_id'] == df_m['winner'], 1, 2))
    df_m.drop(columns=['winner'], inplace=True)
    df_m.drop(columns=['home_attributes_id', 'home_fifa_api_id'], inplace=True)
    d_cols = [col for col in df_m.columns if re.search(r'(D)$', col)]
    h_cols = [col for col in df_m.columns if re.search(r'(H)$', col)]
    a_cols = [col for col in df_m.columns if re.search(r'(A)$', col)]
    dha_cols = [col for col in df_m.columns if re.search(r'(D|H|A)$', col)]
    df_m['bets_mean_H'] = df_m[h_cols].mean(axis=1)
    df_m['bets_mean_D'] = df_m[d_cols].mean(axis=1)
    df_m['bets_mean_A'] = df_m[a_cols].mean(axis=1)
    df_m.drop(columns=dha_cols, inplace=True)

    def shift_stats(group, cols, periods):
        concat = group[cols].copy()

        for p in range(1, periods + 1):
            shifted = group[cols].shift(p)
            shifted.columns = [f"shift_{p}_{col}" for col in cols]
            concat = pd.concat([concat, shifted], axis=1)

        return concat

    df_shift_home = df_m.groupby('home_team_api_id').apply(
        shift_stats, cols=['home_team_goal'], periods=5
    ).reset_index().fillna(0)

    df_shift_away = df_m.groupby('away_team_api_id').apply(
        shift_stats, cols=['away_team_goal'], periods=5
    ).reset_index().fillna(0)

    shift_merge = pd.merge(df_m, df_shift_home.drop(columns=['home_team_goal']), on=['home_team_api_id','match_date'])
    df_m = pd.merge(shift_merge, df_shift_away.drop(columns=['away_team_goal']), on=['away_team_api_id','match_date'])

    df_m = df_m.set_index('match_date')

    home_players = list(df_m.iloc[:, 58:69].columns)
    away_players = list(df_m.iloc[:, 47:58].columns)

    df_m['home_players_mean'] = round(df_m[home_players].mean(axis=1), 2)
    df_m['away_players_mean'] = round(df_m[away_players].mean(axis=1), 2)

    def rolling_stats(group, cols, stat_funcs, window='90D'):
        rolling_obj = group[cols].rolling(window, min_periods=1)
        result = rolling_obj.agg(stat_funcs)

        # Переименуем столбцы в более читаемые имена
        result.columns = [
            f"{stat}_{col}" for col, stat in result.columns
        ]
        result = result.reset_index(drop=False)

        
        
        return result

    stats_home = df_m.groupby('home_team_api_id').apply(rolling_stats, stat_funcs=['max', 'min', 'mean'], cols=['home_players_mean']).reset_index()

    stats_away = df_m.groupby('away_team_api_id').apply(rolling_stats, stat_funcs=['max', 'min', 'mean'], cols=['away_players_mean']).reset_index()

    df_stats_home = pd.merge(df_m, stats_home.drop(columns=['level_1']), on=['home_team_api_id', 'match_date'])
    df_m = pd.merge(df_stats_home, stats_away.drop(columns=['level_1']), on=['away_team_api_id', 'match_date'])
    df_m = df_m.set_index('match_date').sort_index()
    df_m['year'] = df_m.index.year
    df_m['month'] = df_m.index.month
    df_m['day'] = df_m.index.day
    df_m['weekday'] = df_m.index.weekday
    # df_m = df_m.drop(columns=home_players).drop(columns=away_players)
    for col in df_m.columns[45:67]:
        df_m[col] = df_m[col].astype(int)
    train = df_m[df_m['year'] < 2016]
    test = df_m[df_m['year'] > 2015]

    X_train_home = train.drop(columns=['home_team_goal', 'away_team_goal', 'winner_binary'])
    y_train_home = train['home_team_goal'].reset_index(drop=True)
    X_test_home = test.drop(columns=['home_team_goal', 'away_team_goal', 'winner_binary'])
    y_test_home = test['home_team_goal'].reset_index(drop=True)

    X_train_away = train.drop(columns=['away_team_goal', 'home_team_goal', 'winner_binary'])
    y_train_away = train['away_team_goal'].reset_index(drop=True)
    X_test_away = test.drop(columns=['away_team_goal', 'home_team_goal', 'winner_binary'])
    y_test_away = test['away_team_goal'].reset_index(drop=True)

    X_train = train.drop(columns=['home_team_goal', 'away_team_goal', 'winner_binary'])
    y_train = train['winner_binary'].reset_index(drop=True)
    X_test = test.drop(columns=['home_team_goal', 'away_team_goal', 'winner_binary'])
    y_test = test['winner_binary'].reset_index(drop=True)

    class DHAImputer(BaseEstimator, TransformerMixin):
        def __init__(self):
            pass
        
        def fit(self, X, y=None):
            self.res_class = defaultdict(list)
            for col in list(X.columns):
                if re.search(r'D$', col):
                    self.res_class['draw'].append(col)
                elif re.search(r'H$', col):
                    self.res_class['home'].append(col)
                elif re.search(r'A$', col):
                    self.res_class['away'].append(col)
            return self

        def transform(self, X):
            X = X.reset_index().copy()
            
            # AWAY
            for col_a in self.res_class['away']:
                nans = X[X[col_a].isna()].index
                for idx in nans:
                    team_id = X.loc[idx, 'away_team_api_id']
                    m_date = X.loc[idx, 'match_date']
                    past_matches = X[
                        (X['away_team_api_id'] == team_id) &
                        (X['match_date'] < m_date)
                    ].sort_values('match_date')

                    if not past_matches.empty and not past_matches[col_a].dropna().empty:
                        past_matches = past_matches.set_index('match_date')
                        rolling_avg = past_matches[col_a].rolling(window=30, min_periods=1).mean()
                        if not rolling_avg.empty:
                            X.loc[idx, col_a] = rolling_avg.iloc[-1]
                            continue

                    team_median = X[X['away_team_api_id'] == team_id][col_a].median()
                    if not np.isnan(team_median):
                        X.loc[idx, col_a] = team_median
                    else:
                        X.loc[idx, col_a] = X[col_a].median()

            # HOME
            for col_h in self.res_class['home']:
                nans = X[X[col_h].isna()].index
                for idx in nans:
                    team_id = X.loc[idx, 'home_team_api_id']
                    m_date = X.loc[idx, 'match_date']
                    past_matches = X[
                        (X['home_team_api_id'] == team_id) &
                        (X['match_date'] < m_date)
                    ].sort_values('match_date')

                    if not past_matches.empty and not past_matches[col_h].dropna().empty:
                        past_matches = past_matches.set_index('match_date')
                        rolling_avg = past_matches[col_h].rolling(window=30, min_periods=1).mean()
                        if not rolling_avg.empty:
                            X.loc[idx, col_h] = rolling_avg.iloc[-1]
                            continue

                    team_median = X[X['home_team_api_id'] == team_id][col_h].median()
                    if not np.isnan(team_median):
                        X.loc[idx, col_h] = team_median
                    else:
                        X.loc[idx, col_h] = X[col_h].median()
            for col_d in self.res_class['draw']:
                nans = X[X[col_d].isna()].index
                for idx in nans:
                    X.loc[idx, col_d] = X[col_d].median()
            if 'match_date' in X.columns:
                X = X.set_index('match_date').sort_index().reset_index(drop=True)
                
            return X
        
    class WrapOneHot(BaseEstimator, TransformerMixin):
        def __init__(self):
            self.encoder = OneHotEncoder(sparse_output=False, handle_unknown='ignore')
        
        def fit(self, X, y=None):
            X = X.copy()
            self.cat_df = X.select_dtypes(include=['object'])
            self.cols = list(self.cat_df.columns)
            self.encoder.fit(X[self.cols])
            self.feature_names = []
            for i in self.cat_df.columns:
                for k in self.cat_df[i].unique():
                    k_no_space = k.replace(' ', '_')
                    self.feature_names.append(f'{k_no_space}_{i}')
            return self

        def transform(self, X):
            X = X.copy()
            ohe_data = self.encoder.transform(X[self.cols])
            ohe_df = pd.DataFrame(ohe_data, columns=self.feature_names, index=X.index)
            
            X = X.drop(columns=self.cols)
            X = pd.concat([X, ohe_df], axis=1)
            return X
        


    class MedianFromPastImputer(BaseEstimator, TransformerMixin):
        def __init__(self):
            pass
        def fit(self, X, y=None):
            return self 

        def transform(self, X):
            X = X.copy()
            for col in X.columns:
                nans = X[X[col].isna()].index
                for idx in nans:
                    past_matches = X.loc[:idx, col]
                    X.loc[idx, col] = past_matches.median()
            return X

    def create_catboost_pipeline(trial):
        cat = list(X_train.select_dtypes(include=['object']).columns)
        l_cols = [col for col in X_train.columns if X_train[col].isna().sum() != 0]
        used_cols = cat + l_cols
        rest_cols = [col for col in X_train.columns if col not in used_cols]
        
        params = {
                    'learning_rate': trial.suggest_float('learning_rate', 1e-3, 0.3, log=True),
                    'depth': trial.suggest_int('depth', 4, 10),
                    'l2_leaf_reg': trial.suggest_float('l2_leaf_reg', 1e-2, 100.0, log=True),
                    'border_count': trial.suggest_int('border_count', 32, 255),
                    'bagging_temperature': trial.suggest_float('bagging_temperature', 0.0, 1.0),
                    'random_strength': trial.suggest_float('random_strength', 1e-3, 10.0, log=True),
                    'grow_policy': trial.suggest_categorical('grow_policy', ['SymmetricTree', 'Depthwise', 'Lossguide']),
                    'random_state': 42
        }
        
        model = CatBoostClassifier(cat_features=cat, **params)
        preprocessor = ColumnTransformer(
            transformers=[
                ('rest', MedianFromPastImputer(), l_cols),
                ('passthrough', 'passthrough', rest_cols)
            ]
        )

        pipeline = Pipeline([
            ('bets_imputer', DHAImputer()),
            ('preprocessor', preprocessor),
            ('transformer', PowerTransformer()),
            ('model', model)
        ])

        return pipeline

    def score_objective(trial):
        pipeline = create_catboost_pipeline(trial)
        pipeline.fit(X_train, y_train)
        y_pred = pipeline.predict(X_test)
        fbeta = fbeta_score(y_test, y_pred, beta=0.5, average='macro')
        return fbeta

    study = optuna.create_study(direction='maximize')
    study.optimize(score_objective, n_trials=10)

    best_trial = study.best_trial
    best_score_pipeline = create_catboost_pipeline(best_trial)
    best_score_pipeline.fit(X_train, y_train)
    previous_model = mlflow.pyfunc.load_model('gs://mlflow_gt/mlruns/19/5c7489eb43a1464bb25d3422f51dbbc6/artifacts/catboost_home')
    previous_pred = previous_model.predict(X_test)
    score_pred = best_score_pipeline.predict(X_test)
    proba = best_score_pipeline.predict_proba(X_test)

    fbeta_new = fbeta_score(y_pred=score_pred, y_true=y_test, beta=0.5, average='macro')

    fbeta_old = fbeta_score(y_pred=previous_pred, y_true=y_test, beta=0.5, average='macro')

    if fbeta_new > fbeta_old + 0.2:
        with mlflow.start_run():
            
            mlflow.log_params(best_trial.params)
            
            best_score_pipeline.fit(X_train, y_train)
            predictions = best_score_pipeline.predict(X_test).round()
            
            example_input = X_test_away[:5]
            signature = infer_signature(X_test, predictions)
            mlflow.sklearn.log_model(best_score_pipeline, artifact_path=f"score {datetime.now()}", signature=signature, input_example=example_input)
            
            
            acc = accuracy_score(y_test, score_pred)
            f1 = f1_score(y_test, score_pred, average='weighted')
            report = classification_report(y_test, score_pred, output_dict=True)
            cm = confusion_matrix(y_test, score_pred)

            mlflow.log_metrics({
                "Accuracy_outcome_classification": acc,
                "F1_outcome_classification": f1,
            })

            # Log classification report as artifact
            import json
            with open("classification_report_match_outcome.json", "w") as f:
                json.dump(report, f)
            mlflow.log_artifact("classification_report_match_outcome.json")

            # Log confusion matrix as figure
            plt.figure(figsize=(8, 6))
            sns.heatmap(cm, annot=True, fmt='d', cmap='Blues')
            plt.title("Confusion Matrix")
            plt.xlabel("Predicted")
            plt.ylabel("True")
            mlflow.log_figure(plt.gcf(), "confusion_matrix_match_outcome.png")
            plt.close()

            # Log probability distribution for first 5 classes (if many classes)
            if proba.shape[1] <= 10:
                plt.figure(figsize=(10, 6))
                for i in range(proba.shape[1]):
                    plt.hist(proba[:, i], bins=50, alpha=0.5, label=f'Class {i}')
                plt.title("Predicted Probabilities Distribution")
                plt.xlabel("Probability")
                plt.ylabel("Frequency")
                plt.legend()
                mlflow.log_figure(plt.gcf(), "proba_distribution_match_outcome.png")
                plt.close()

    def create_catboost_pipeline(trial):
    
        cat = list(X_train_home.select_dtypes(include=['object']).columns)
        l_cols = [col for col in X_train_home.columns if X_train_home[col].isna().sum() != 0]
        used_cols = cat + l_cols
        rest_cols = [col for col in X_train_home.columns if col not in used_cols]
        
        params = {
                    'learning_rate': trial.suggest_float('learning_rate', 1e-3, 0.3, log=True),
                    'depth': trial.suggest_int('depth', 4, 10),
                    'l2_leaf_reg': trial.suggest_float('l2_leaf_reg', 1e-2, 100.0, log=True),
                    'random_strength': trial.suggest_float('random_strength', 1e-3, 10.0, log=True),
                    'bagging_temperature': trial.suggest_float('bagging_temperature', 0.0, 1.0),
                    'border_count': trial.suggest_int('border_count', 32, 255),
                    'grow_policy': trial.suggest_categorical('grow_policy', ['SymmetricTree', 'Depthwise', 'Lossguide']),
                    'loss_function': trial.suggest_categorical('loss_function', ['RMSE', 'MAE', 'Quantile']),
                    'early_stopping_rounds': 50,
                    'verbose': 0,
                    'random_state': 42
        }

        preprocessor = ColumnTransformer(
            transformers=[
                ('rest', MedianFromPastImputer(), l_cols),
                ('passthrough', 'passthrough', rest_cols)
            ]
        )

        pipeline = Pipeline([   
            ('bets_imputer', DHAImputer()),
            ('preprocessor', preprocessor),
            ('transformer', PowerTransformer()),
            ('model', CatBoostRegressor(cat_features=cat, **params))
        ])

        return pipeline

    def objective_home(trial):
        pipeline = create_catboost_pipeline(trial)
        pipeline.fit(X_train_home, y_train_home)
        preds = pipeline.predict(X_test_home)
        mse = mean_squared_error(y_test_home, preds)
        return mse

    def objective_away(trial):
        pipeline = create_catboost_pipeline(trial)
        pipeline.fit(X_train_away, y_train_away)
        preds = pipeline.predict(X_test_away)
        mse = mean_squared_error(y_test_away, preds)
        return mse



    
    study = optuna.create_study(direction='maximize')
    study.optimize(objective_home, n_trials=20)

    best_trial = study.best_trial
    best_home_pipeline = create_catboost_pipeline(best_trial)
    best_home_pipeline.fit(X_train_home, y_train_home)
    previous_model = mlflow.pyfunc.load_model('gs://mlflow_gt/mlruns/17/4300496c21854a798c0b013cf3ec4785/artifacts/catboost_home')
    previous_pred = previous_model.predict(X_test_home)
    home_pred = best_home_pipeline.predict(X_test_home)
    p_mse = mean_squared_error(y_test_home, previous_pred)
    n_mse = mean_absolute_error(y_test_home, home_pred)
    if n_mse > p_mse * 1.05:
        
        with mlflow.start_run(run_name="catboost_home"):
            
            example_input = X_test_home[:5]
            signature = infer_signature(X_test_home, home_pred)
            
            mlflow.sklearn.log_model(best_home_pipeline, artifact_path=f"catboost_home_{datetime.now()}", signature=signature, input_example=example_input)
            
            catboost_params = best_home_pipeline.named_steps['model'].get_params()
            mlflow.log_params({f'cb_home_{k}': v for k, v in catboost_params.items()})
            
            mae = mean_absolute_error(y_test_home, home_pred)
            mse = mean_squared_error(y_test_home, home_pred)
            rmse = np.sqrt(mse)
            r2 = r2_score(y_test_home, home_pred)
            adj_r2 = 1 - (1 - r2) * (len(y_test_home) - 1) / (len(y_test_home) - X_test_home.shape[1] - 1)
            mape = mean_absolute_percentage_error(y_test_home, home_pred)
            ev_score = explained_variance_score(y_test_home, home_pred)
            abs_errors = np.abs(y_test_home - home_pred)
            rel_errors = abs_errors / y_test_home
            mlflow.log_metrics({
                "MAE_cb_home": mae,
                "MSE_cb_home": mse,
                "RMSE_cb_home": rmse,
                "R2_cb_home": r2,
                "Adjusted_R2_cb_home": adj_r2,
                "MAPE_cb_home": mape,
                "Explained_Variance_cb_home": ev_score
            })
            
            for name, data, xlabel in zip(["error_distribution", "relative_error_distribution"],
                                        [abs_errors, rel_errors],
                                        ["Absolute Errors", "Relative Errors"]):
                plt.figure()
                sns.histplot(data, bins=50)
                plt.xlabel(xlabel)
                plt.title(xlabel)
                mlflow.log_figure(plt.gcf(), f'{name}_cb_home.png')
                plt.close()
            
            # Boxplot графики
            for name, data in zip(["abs_error_boxplot", "rel_error_boxplot"], [abs_errors, rel_errors]):
                plt.figure()
                sns.boxplot(y=data)
                plt.title(name.replace("_", " ").title())
                mlflow.log_figure(plt.gcf(), f'{name}_cb_home.png')
                plt.close()
                
        
    study = optuna.create_study(direction='maximize')
    study.optimize(objective_away, n_trials=20)

    best_trial = study.best_trial
    best_away_pipeline = create_catboost_pipeline(best_trial)
    best_away_pipeline.fit(X_train_away, y_train_away)
    previous_model = mlflow.pyfunc.load_model('gs://mlflow_gt/mlruns/17/9e907798cf694ca4b17055b3f67fa052/artifacts/catboost_away')
    previous_pred = previous_model.predict(X_test_away)
    away_pred = best_away_pipeline.predict(X_test_away)
    p_mse = mean_squared_error(y_test_away, previous_pred)
    n_mse = mean_absolute_error(y_test_home, away_pred)
    if n_mse > p_mse * 1.05:
        
        with mlflow.start_run(run_name="catboost_away"):
            
            example_input = X_test_away[:5]
            signature = infer_signature(X_test_away, away_pred)
            
            mlflow.sklearn.log_model(best_away_pipeline, artifact_path=f"catboost_away_{datetime.now()}", signature=signature, input_example=example_input)
            
            catboost_params = best_away_pipeline.named_steps['model'].get_params()
            mlflow.log_params({f'cb_home_{k}': v for k, v in catboost_params.items()})
            
            mae = mean_absolute_error(y_test_away, away_pred)
            mse = mean_squared_error(y_test_away, away_pred)
            rmse = np.sqrt(mse)
            r2 = r2_score(y_test_away, away_pred)
            adj_r2 = 1 - (1 - r2) * (len(y_test_home) - 1) / (len(y_test_away) - X_test_away.shape[1] - 1)
            mape = mean_absolute_percentage_error(y_test_away, away_pred)
            ev_score = explained_variance_score(y_test_away, away_pred)
            abs_errors = np.abs(y_test_away - away_pred)
            rel_errors = abs_errors / y_test_away
            mlflow.log_metrics({
                "MSE_cb_away": mse,
                "MAE_cb_away": mae,
                "RMSE_cb_away": rmse,
                "R2_cb_away": r2,
                "Adjusted_R2_cb_away": adj_r2,
                "MAPE_cb_away": mape,
                "Explained_Variance_cb_away": ev_score
            })
            for name, data, xlabel in zip(["error_distribution", "relative_error_distribution"],
                                    [abs_errors, rel_errors],
                                    ["Absolute Errors", "Relative Errors"]):
                plt.figure()
                sns.histplot(data, bins=50)
                plt.xlabel(xlabel)
                plt.title(xlabel)
                mlflow.log_figure(plt.gcf(), f'{name}_cb_home.png')
                plt.close()
        
            for name, data in zip(["abs_error_boxplot", "rel_error_boxplot"], [abs_errors, rel_errors]):
                plt.figure()
                sns.boxplot(y=data)
                plt.title(name.replace("_", " ").title())
                mlflow.log_figure(plt.gcf(), f'{name}_cb_home.png')
                plt.close()
    