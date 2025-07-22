import pandas as pd
import numpy as np
from sklearn.preprocessing import PowerTransformer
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
from category_encoders import CatBoostEncoder
from lightgbm import LGBMClassifier
from xgboost import XGBClassifier
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score
import json
from sqlalchemy import create_engine, text
# from airflow import DAG
# from airflow.operators.python import PythonOperator
# from airflow.operators.trigger_dagrun import TriggerDagRunOperator
from datetime import datetime


def preprocess(**kwargs):
    db_url = "postgresql://postgres:357821@34.45.58.65:5432/soccer"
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
            "match_id", "stage", "match_api_id", "date", "home_team_api_id", "away_team_api_id", 
            "winner", "country_id", "league_id", "home_team_api_id", "away_team_api_id"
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
        "winner",
        "country_id",
        "league_id",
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
            USING(match_id)
        );
        """
    with engine.connect() as conn:
        conn.execute(text(query))
        conn.commit()
        df = pd.read_sql('SELECT * FROM final_table;', conn)
    
    print(df['match_id'])

    # df.drop(columns='match_id_ht', inplace=True)

    # df = df.rename(columns={'date': 'match_date'})
    # df['match_date'] = pd.to_datetime(df['match_date'])


    # # df.drop(columns=['home_team_api_id_1', 'away_team_api_id_1', 'home_team_api_id_2', 'away_team_api_id_2'], inplace=True)

    # positions_home = df.iloc[:, 10:32]   
    # positions_away = df.iloc[:, 32:54]


    # unique_away = positions_away.drop_duplicates().reset_index(drop=True)
    # unique_away = unique_away.dropna()
    # ind_away = list(range(unique_away.shape[0]))
    # unique_away['away_pos_type'] = ind_away

    # unique_home = positions_home.drop_duplicates().reset_index(drop=True)
    # unique_home = unique_home.dropna()
    # ind_home = list(range(unique_home.shape[0]))
    # unique_home['home_pos_type'] = ind_home

    # df = df.reset_index()

    # t = pd.merge(left=df, right=unique_home, how='left', on=list(positions_home.columns))

    # t = pd.merge(left=t, right=unique_away, how='left', on=list(positions_away.columns))

    # df = t.set_index('match_date') 

    # df.drop(columns=list(df.iloc[:, 10:54].columns), inplace=True)

    # obj = df.select_dtypes(include=['object'])
    # l = []
    # for i in obj.columns:
    #     nu = obj[i].nunique()
    #     l.append({'column_name': i, 'nunique': nu, 'total_samples': obj[i].shape[0], 'percent': nu / obj[i].shape[0] * 100})
    # l = str(l)
    # l = ast.literal_eval(l)
    # n = pd.DataFrame(l).sort_values(ascending=False, by='nunique')

    # def parse_xml(list_cols, dfr):
    #     list_dfs = []
    #     for i in list_cols:
    #         list_parsed = []
    #         unique_xml = dfr.reset_index()[i].drop_duplicates()
    #         for xml_str in unique_xml:
    #             if isinstance(xml_str, str):
    #                 root = ET.fromstring(xml_str)
    #                 value = root.find("value")
    #                 if value is None:
    #                     continue
    #                 else:
    #                     parsed = {}
    #                     for child in value:
    #                         if len(child): 
    #                             for subchild in child:
    #                                 parsed[f'{subchild.tag}_{i}'] = subchild.text
    #                         else:
    #                             parsed[f'{child.tag}_{i}'] = child.text
    #                     parsed[f'xml_{i}'] = xml_str
    #                     list_parsed.append(parsed)
        
    #         str_list = str(list_parsed)
    #         str_list = ast.literal_eval(str_list)
    #         list_dfs.append(str_list)
    #     return list_dfs

    # parsed = parse_xml(['goal', 'shoton', 'shotoff', 'foulcommit', 'card', 'match_cross', 'corner', 'possession'], df)

    # goal = pd.DataFrame(parsed[0])
    # shoton = pd.DataFrame(parsed[1])
    # shotoff = pd.DataFrame(parsed[2])
    # foulcommit = pd.DataFrame(parsed[3])
    # card = pd.DataFrame(parsed[4])
    # match_cross = pd.DataFrame(parsed[5])
    # corner = pd.DataFrame(parsed[6])
    # possession = pd.DataFrame(parsed[7])
    # merged = df.reset_index().merge(goal, how='left', right_on='xml_goal', left_on='goal')
    # merged1 = merged.merge(shoton, how='left', right_on='xml_shoton', left_on='shoton')
    # merged2 = merged1.merge(shotoff, how='left', right_on='xml_shotoff', left_on='shotoff')
    # merged3 = merged2.merge(foulcommit, how='left', right_on='xml_foulcommit', left_on='foulcommit')
    # merged4 = merged3.merge(card, how='left', right_on='xml_card', left_on='card')
    # merged5 = merged4.merge(match_cross, how='left', right_on='xml_match_cross', left_on='match_cross')
    # merged6 = merged5.merge(corner, how='left', right_on='xml_corner', left_on='corner')
    # merged7 = merged6.merge(possession, how='left', right_on='xml_possession', left_on='possession')
    # merged7['shotoff_shotoff'] = merged7['shotoff_shotoff'].apply(lambda x: 1 if x == '1' else 0)
    # merged7['del_possession'].value_counts()
    # merged7.drop(columns='del_possession', inplace=True)

    # col_list = [
    #     'goals_goal', 'shoton_goal', 'event_incident_typefk_goal', 'elapsed_goal', 'player2_goal',
    #     'player1_goal', 'sortorder_goal', 'team_goal', 'id_goal', 'n_goal', 'elapsed_plus_goal', 'value_goal',
    #     'event_incident_typefk_shoton', 'elapsed_shoton', 'player1_shoton', 'sortorder_shoton',
    #     'team_shoton', 'n_shoton', 'id_shoton', 'value_shoton',
    #     'event_incident_typefk_shotoff', 'elapsed_shotoff', 'player1_shotoff', 'sortorder_shotoff',
    #     'team_shotoff', 'n_shotoff', 'id_shotoff', 'value_shotoff',
    #     'foulscommitted_foulcommit', 'event_incident_typefk_foulcommit', 'elapsed_foulcommit',
    #     'player2_foulcommit', 'player1_foulcommit', 'sortorder_foulcommit', 'team_foulcommit',
    #     'n_foulcommit', 'id_foulcommit', 'value_foulcommit',
    #     'ycards_card', 'event_incident_typefk_card', 'elapsed_card', 'player1_card', 'sortorder_card',
    #     'team_card', 'n_card', 'id_card', 'rcards_card', 'elapsed_plus_card',
    #     'crosses_match_cross', 'event_incident_typefk_match_cross', 'elapsed_match_cross',
    #     'player1_match_cross', 'sortorder_match_cross', 'team_match_cross', 'n_match_cross',
    #     'id_match_cross', 'corners_match_cross', 'value_match_cross',
    #     'corners_corner', 'event_incident_typefk_corner', 'elapsed_corner', 'player1_corner',
    #     'sortorder_corner', 'team_corner', 'n_corner', 'id_corner', 'value_corner',
    #     'comment_possession', 'event_incident_typefk_possession', 'elapsed_possession',
    #     'sortorder_possession', 'awaypos_possession', 'homepos_possession', 'n_possession', 'id_possession'
    # ]

    # merged7[col_list] = merged7[col_list].apply(lambda col: col.astype(float))
    # merged7.drop(columns=['goal', 'shoton', 'shotoff', 'foulcommit', 'card', 'match_cross', 'corner', 'possession'], inplace=True)
    # df_m = merged7.set_index('match_date').sort_index(ascending=True)

    # l = []
    # for i in df_m.columns:
    #     nu = df_m[i].nunique()
    #     l.append({'column_name': i, 'nunique': nu, 'total_samples': df_m[i].shape[0], 'percent': nu / df_m[i].shape[0] * 100})
    # l = str(l)
    # l = ast.literal_eval(l)
    # n = pd.DataFrame(l).sort_values(ascending=False, by='nunique')
    # df_m.drop(columns=list(n[n['percent'] > 30]['column_name']), inplace=True)
    # df_m.drop(columns=['away_attributes_id', 'away_fifa_api_id'], inplace=True)
    # df_m.drop(columns=['season'], inplace=True)
    # df_m['away_stats_check'] = pd.to_datetime(df_m['away_stats_check'])
    # df_m['home_stats_check'] = pd.to_datetime(df_m['home_stats_check'])
    # obj = df_m.select_dtypes(include=['object'])
    # l_drop = []
    # for i in obj.columns:
    #     nu = obj[i].nunique()
    #     if nu == 1:
    #         l_drop.append(i)
    # df_m.drop(columns=l_drop, inplace=True)

    # (df_m['country_id'] == df_m['league_id']).all()
    # df_m.drop(columns=['league_id'], inplace=True)
    # ld = []
    # for i in df_m.columns:
    #     d = {'column_name': i,
    #     'percent_NaNs': df_m[i].isna().sum() / df_m[i].shape[0] * 100}
    #     ld.append(d)
    # str_list = str(ld)
    # str_list = ast.literal_eval(str_list)
    # r = pd.DataFrame(str_list)
    # df_m.drop(columns=list(r[r['percent_NaNs'] > 60].sort_values(by='percent_NaNs', ascending=False)['column_name']), inplace=True)
    # df_m.drop(columns=['stats_diff'], inplace=True)
    # list_drop = []
    # for i in df_m.columns:
    #     if df_m[i].isna().sum() > 6000:
    #         list_drop.append(i)

    # df_m.drop(columns=list_drop, inplace=True)
    # df_m.drop(columns=['away_stats_check', 'home_stats_check'], inplace=True)
    # df_m['winner_binary'] = np.where(df_m['winner'] == 0, 0, np.where(df_m['home_team_api_id'] == df_m['winner'], 1, 2))
    # df_m.drop(columns=['winner', 'country_id'], inplace=True)
    # df_m.drop(columns=['home_attributes_id', 'home_fifa_api_id'], inplace=True)
    # d_cols = [col for col in df_m.columns if re.search(r'(D)$', col)]
    # h_cols = [col for col in df_m.columns if re.search(r'(H)$', col)]
    # a_cols = [col for col in df_m.columns if re.search(r'(A)$', col)]
    # dha_cols = [col for col in df_m.columns if re.search(r'(D|H|A)$', col)]
    # df_m['bets_mean_H'] = df_m[h_cols].mean(axis=1)
    # df_m['bets_mean_D'] = df_m[d_cols].mean(axis=1)
    # df_m['bets_mean_A'] = df_m[a_cols].mean(axis=1)
    # df_m.drop(columns=dha_cols, inplace=True)
    # df_m.drop(columns=['home_attributes_id', 'home_fifa_api_id'], inplace=True)

    # def shift_stats(group, cols, periods):
    #     concat = group[cols].copy()

    #     for p in range(1, periods + 1):
    #         shifted = group[cols].shift(p)
    #         shifted.columns = [f"shift_{p}_{col}" for col in cols]
    #         concat = pd.concat([concat, shifted], axis=1)

    #     return concat

    # df_shift_home = df_m.groupby('home_team_api_id').apply(
    #     shift_stats, cols=['home_team_goal'], periods=5
    # ).reset_index().fillna(0)

    # df_shift_away = df_m.groupby('away_team_api_id').apply(
    #     shift_stats, cols=['away_team_goal'], periods=5
    # ).reset_index().fillna(0)

    # shift_merge = pd.merge(df_m, df_shift_home.drop(columns=['home_team_goal']), on=['home_team_api_id','match_date'])
    # df_m = pd.merge(shift_merge, df_shift_away.drop(columns=['away_team_goal']), on=['away_team_api_id','match_date'])

    # df_m = df_m.set_index('match_date')

    # home_players = list(df_m.iloc[:, 56:67].columns)
    # away_players = list(df_m.iloc[:, 45:56].columns)

    # df_m['home_players_mean'] = round(df_m[home_players].mean(axis=1), 2)
    # df_m['away_players_mean'] = round(df_m[away_players].mean(axis=1), 2)

    # def rolling_stats(group, cols, stat_funcs, window='90D'):
    #     rolling_obj = group[cols].rolling(window, min_periods=1)
    #     result = rolling_obj.agg(stat_funcs)

    #     # Переименуем столбцы в более читаемые имена
    #     result.columns = [
    #         f"{stat}_{col}" for col, stat in result.columns
    #     ]
    #     result = result.reset_index(drop=False)

        
        
    #     return result

    # stats_home = df_m.groupby('home_team_api_id').apply(rolling_stats, stat_funcs=['max', 'min', 'mean'], cols=['home_players_mean']).reset_index()

    # stats_away = df_m.groupby('away_team_api_id').apply(rolling_stats, stat_funcs=['max', 'min', 'mean'], cols=['away_players_mean']).reset_index()

    # df_stats_home = pd.merge(df_m, stats_home.drop(columns=['level_1']), on=['home_team_api_id', 'match_date'])
    # df_m = pd.merge(df_stats_home, stats_away.drop(columns=['level_1']), on=['away_team_api_id', 'match_date'])
    # df_m = df_m.set_index('match_date').sort_index()
    
    # print(df_m)
    
preprocess()
    