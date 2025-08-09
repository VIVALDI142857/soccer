# ---
# jupyter:
#   jupytext:
#     text_representation:
#       extension: .py
#       format_name: percent
#       format_version: '1.3'
#       jupytext_version: 1.17.0
#   kernelspec:
#     display_name: soccer
#     language: python
#     name: python3
# ---

# %%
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


# %%
mlflow.set_tracking_uri('http://34.41.133.15:5000')
# mlflow.set_experiment('euro_soccer_goal_amount_prediction')

# %%
df = pd.read_csv('data/matches_final_table.csv')

    df = df.rename(columns={'date': 'match_date', 
                            'cross': 'match_cross'})
df['match_date'] = pd.to_datetime(df['match_date'])

positions_home = df.iloc[:, 10:32]   
positions_away = df.iloc[:, 32:54]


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

df.drop(columns=list(df.iloc[:, 10:54].columns), inplace=True)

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

home_players = list(df_m.iloc[:, 57:68].columns)
away_players = list(df_m.iloc[:, 46:57].columns)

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
df_m = df_m.drop(columns=home_players).drop(columns=away_players)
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



# %%
l = """match_id
stage
match_api_id
date
home_team_api_id
away_team_api_id
winner
country_id
league_id
home_player_X1
home_player_X2
home_player_X3
home_player_X4
home_player_X5
home_player_X6
home_player_X7
home_player_X8
home_player_X9
home_player_X10
home_player_X11
away_player_X1
away_player_X2
away_player_X3
away_player_X4
away_player_X5
away_player_X6
away_player_X7
away_player_X8
away_player_X9
away_player_X10
away_player_X11
home_player_Y1
home_player_Y2
home_player_Y3
home_player_Y4
home_player_Y5
home_player_Y6
home_player_Y7
home_player_Y8
home_player_Y9
home_player_Y10
home_player_Y11
away_player_Y1
away_player_Y2
away_player_Y3
away_player_Y4
away_player_Y5
away_player_Y6
away_player_Y7
away_player_Y8
away_player_Y9
away_player_Y10
away_player_Y11
B365H
B365D
B365A
BWH
BWD
BWA
IWH
IWD
IWA
LBH
LBD
LBA
PSH
PSD
PSA
WHH
WHD
WHA
VCH
VCD
VCA
GBH
GBD
GBA
BSH
BSD
BSA
SJH
SJD
SJA
season
goal
shoton
shotoff
foulcommit
card
cross
corner
possession
away_attributes_id
away_fifa_api_id
away_stats_check
away_speed
away_speed_class
away_dribbling
away_dribbling_class
away_passing
away_passing_class
away_positioning_class
away_chance_creation_passing
away_chance_creation_passing_class
away_chance_creation_crossing
away_chance_creation_crossing_class
away_chance_creation_shooting
away_chance_creation_shooting_class
away_creation_position_class
away_defence_pressure
away_defence_pressure_class
away_defence_aggression
away_defence_aggression_class
away_defence_team_width
away_defence_team_width_class
away_defence_line_class
match_id_ht
home_attributes_id
home_fifa_api_id
home_stats_check
home_speed
home_speed_class
home_dribbling
home_dribbling_class
home_passing
home_passing_class
home_positioning_class
home_chance_creation_passing
home_chance_creation_passing_class
home_chance_creation_crossing
home_chance_creation_crossing_class
home_chance_creation_shooting
home_chance_creation_shooting_class
home_creation_position_class
home_defence_pressure
home_defence_pressure_class
home_defence_aggression
home_defence_aggression_class
home_defence_team_width
home_defence_team_width_class
home_defence_line_class
stats_diff
away_1
away_2
away_3
away_4
away_5
away_6
away_7
away_8
away_9
away_10
away_11
home_1
home_2
home_3
home_4
home_5
home_6
home_7
home_8
home_9
home_10
home_11""".split("\n")

# %%
df['match_cross']

# %%
for i in df.columns:
    if i not in l:
        print(i)

# %%
df.drop(columns='match_id_ht', inplace=True)

# %%
df = df.rename(columns={'date': 'match_date'})
df['match_date'] = pd.to_datetime(df['match_date'])

# %%
df = df.set_index('match_date').sort_index()

# %%
df.drop(columns=['home_team_api_id_1', 'away_team_api_id_1', 'home_team_api_id_2', 'away_team_api_id_2'], inplace=True)

# %%
positions_home = df.iloc[:, 10:32]   
positions_away = df.iloc[:, 32:54]

# %%
positions_away

# %%
positions_home

# %%
unique_away = positions_away.drop_duplicates().reset_index(drop=True)
unique_away = unique_away.dropna()
ind_away = list(range(unique_away.shape[0]))
unique_away['away_pos_type'] = ind_away

# %%
unique_home = positions_home.drop_duplicates().reset_index(drop=True)
unique_home = unique_home.dropna()
ind_home = list(range(unique_home.shape[0]))
unique_home['home_pos_type'] = ind_home

# %%
unique_home

# %%
unique_away

# %%
df = df.reset_index()

# %%
t = pd.merge(left=df, right=unique_home, how='left', on=list(positions_home.columns))

# %%
t = pd.merge(left=t, right=unique_away, how='left', on=list(positions_away.columns))

# %%
df = t.set_index('match_date') 

# %%
df.drop(columns=list(df.iloc[:, 10:54].columns), inplace=True)

# %%
df

# %%
obj = df.select_dtypes(include=['object'])
l = []
for i in obj.columns:
    nu = obj[i].nunique()
    l.append({'column_name': i, 'nunique': nu, 'total_samples': obj[i].shape[0], 'percent': nu / obj[i].shape[0] * 100})
l = str(l)
l = ast.literal_eval(l)
n = pd.DataFrame(l).sort_values(ascending=False, by='nunique')
n

# %%
n = pd.DataFrame(l).sort_values(ascending=False, by='nunique')
n


# %%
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
            


# %%
parsed = parse_xml(['goal', 'shoton', 'shotoff', 'foulcommit', 'card', 'match_cross', 'corner', 'possession'], df)

# %%
parsed[0]

# %%
goal = pd.DataFrame(parsed[0])
shoton = pd.DataFrame(parsed[1])
shotoff = pd.DataFrame(parsed[2])
foulcommit = pd.DataFrame(parsed[3])
card = pd.DataFrame(parsed[4])
match_cross = pd.DataFrame(parsed[5])
corner = pd.DataFrame(parsed[6])
possession = pd.DataFrame(parsed[7])

# %%
merged = df.reset_index().merge(goal, how='left', right_on='xml_goal', left_on='goal')
merged1 = merged.merge(shoton, how='left', right_on='xml_shoton', left_on='shoton')
merged2 = merged1.merge(shotoff, how='left', right_on='xml_shotoff', left_on='shotoff')
merged3 = merged2.merge(foulcommit, how='left', right_on='xml_foulcommit', left_on='foulcommit')
merged4 = merged3.merge(card, how='left', right_on='xml_card', left_on='card')
merged5 = merged4.merge(match_cross, how='left', right_on='xml_match_cross', left_on='match_cross')
merged6 = merged5.merge(corner, how='left', right_on='xml_corner', left_on='corner')
merged7 = merged6.merge(possession, how='left', right_on='xml_possession', left_on='possession')

# %%
merged7

# %%
merged7['shotoff_shotoff'] = merged7['shotoff_shotoff'].apply(lambda x: 1 if x == '1' else 0)

# %%
merged7['del_possession'].value_counts()

# %%
merged7.drop(columns='del_possession', inplace=True)

# %%
merged7

# %%
list(merged7.columns)

# %%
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
(df_m['country_id'] == df_m['league_id']).all()
df_m.drop(columns=['league_id'], inplace=True)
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
for i in df_m.columns:
    if df_m[i].isna().sum() > 6000:
        list_drop.append(i)
df_m.drop(columns=list_drop, inplace=True)
num = df_m.select_dtypes(include='number').corr(method='spearman')
df_m.drop(columns=['away_stats_check', 'home_stats_check'], inplace=True)
df_m['winner_binary'] = np.where(df_m['winner'] == 0, 0, np.where(df_m['home_team_api_id'] == df_m['winner'], 1, 2))
df_m.drop(columns=['winner', 'country_id'], inplace=True)
df_m['winner_binary'].value_counts()
obj = df_m.select_dtypes(include=['object'])
summa = 0
for i in obj.columns:
    nu = df_m[i].nunique()
    print(f'{i}: {nu}')
    summa += nu
for i in df_m.columns:
    print(f'{i}: {df_m[i].isna().sum()}')
d_cols = [col for col in df_m.columns if re.search(r'(D)$', col)]
h_cols = [col for col in df_m.columns if re.search(r'(H)$', col)]
a_cols = [col for col in df_m.columns if re.search(r'(A)$', col)]
dha_cols = [col for col in df_m.columns if re.search(r'(D|H|A)$', col)]

# %%
df_m['bets_mean_H'] = df_m[h_cols].mean(axis=1)
df_m['bets_mean_D'] = df_m[d_cols].mean(axis=1)
df_m['bets_mean_A'] = df_m[a_cols].mean(axis=1)
sns.heatmap(df_m[d_cols].corr(), annot=True)
sns.heatmap(df_m[h_cols].corr(), annot=True)
sns.heatmap(df_m[a_cols].corr(), annot=True)
df_m.drop(columns=dha_cols, inplace=True)
df_m.drop(columns=['home_attributes_id', 'home_fifa_api_id'], inplace=True)
df_num = df_m.select_dtypes(include=['number'])

autocorr = []
for i in df_num.columns:
    autocorr.append(df_num[i].autocorr(lag=2))
df_num_g = df_num.groupby('home_team_api_id')['home_team_goal'].apply(lambda x: x.autocorr(lag=2))

df_num_g
df_num_g.plot()
plt.figure(figsize=(15, 8))
bars = plt.barh(df_num.columns, autocorr)
for bar, value in zip(bars, autocorr):
    plt.text(
        value, 
        bar.get_y() + bar.get_height() / 2, 
        f'{value:.2f}', 
        va='center', 
        ha='left' if value >= 0 else 'right'
    )
plt.figure(figsize=(12, 8))
plt.barh(df_num.columns, autocorr)
plt.figure(figsize=(8, 6))
df_m['bets_mean_A'].plot(kind='kde')
df_m['bets_mean_D'].plot(kind='kde')
df_m['bets_mean_H'].plot(kind='kde')
plt.legend()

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

df_shift_away
shift_merge = pd.merge(df_m, df_shift_home.drop(columns=['home_team_goal']), on=['home_team_api_id','match_date'])
df_m = pd.merge(shift_merge, df_shift_away.drop(columns=['away_team_goal']), on=['away_team_api_id','match_date'])
df_m = df_m.set_index('match_date')
df_m
for i, j in enumerate(df_m.columns):
    print(f'{i}: {j}')
home_players = list(df_m.iloc[:, 56:67].columns)
away_players = list(df_m.iloc[:, 45:56].columns)
df_m['home_players_mean'] = round(df_m[home_players].mean(axis=1), 2)
df_m['away_players_mean'] = round(df_m[away_players].mean(axis=1), 2)

def rolling_stats(group, cols, stat_funcs, window='90D'):
    group = group.sort_index(ascending=True)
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

stats_home
stats_away
df_stats_home = pd.merge(df_m, stats_home.drop(columns=['level_1']), on=['home_team_api_id', 'match_date'])
df_m = pd.merge(df_stats_home, stats_away.drop(columns=['level_1']), on=['away_team_api_id', 'match_date'])
df_m = df_m.set_index('match_date').sort_index()
df_m
pd.DataFrame(df_m.reset_index().groupby(['home_team_api_id','home_chance_creation_passing_class'])['home_chance_creation_passing'].mean()).reset_index()
# list_cols_r = ['away_speed', 'away_passing', 'B365H', 'BWH', 'IWH', 'LBH', 'WHH', 'VCH']
# list_cols_g = ['home_team_api_id', 'away_speed_class']
# def grouped_shift(df):
#     df['std_rollng_last_30_days'] = df.apply(lambda x: df[(df['match_date'] <= x['match_date']) & (df['match_date'] >= x['match_date'] - pd.Timedelta(days=30))]['away_chance_creation_crossing'].std(), axis=1)
#     return df

# g = df_m.reset_index().groupby(['home_team_api_id', 'away_speed_class']).apply(grouped_shift).reset_index(drop=True)


df_m['year'] = df_m.index.year
df_m['month'] = df_m.index.month
df_m['day'] = df_m.index.day
df_m['weekday'] = df_m.index.weekday
train = df_m[df_m['year'] < 2016]
test = df_m[df_m['year'] > 2015]
df_m = df_m.drop(columns=home_players).drop(columns=away_players)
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


# X_test.to_csv('prepared_data/X_test_winner_pred.csv', index=True)
# y_test.to_csv('prepared_data/y_test_winner_pred.csv', index=False)

# # %%
# X_test_home.to_csv('prepared_data/X_test_home.csv', index=True)
# X_test_home.dtypes.astype(str).to_json('prepared_data/X_test_home_dt.json')
# X_test_away.to_csv('prepared_data/X_test_away.csv', index=True)
# X_test_away.dtypes.astype(str).to_json('prepared_data/X_test_away_dt.json')
# y_test_away.to_csv('prepared_data/y_test_away.csv', index=False)
# y_test_home.to_csv('prepared_data/y_test_home.csv', index=False)
# X_test.to_csv('prepared_data/X_test_winner_pred.csv', index=True)
# y_test.to_csv('prepared_data/y_test_winner_pred.csv', index=False)

# pd.read_json('prepared_data/X_test_home_dt.json', typ="series")

# # %%
# import pandas as pd
# pd.read_csv('prepared_data/X_test_home.csv')

# # %%
# X_test_home.to_csv('data2/X_test_home.csv', index=True)
# X_test_home.dtypes.astype(str).to_json('data2/X_test_home_dt.json')
# X_test_away.to_csv('data2/X_test_away.csv', index=True)
# X_test_away.dtypes.astype(str).to_json('prepared_data/X_test_away_dt.json')
# y_test_away.to_csv('data2/y_test_away.csv', index=False)
# y_test_home.to_csv('data2/y_test_home.csv', index=False)
# X_test.to_csv('data2/X_test_winner_pred.csv', index=True)
# y_test.to_csv('data2/y_test_winner_pred.csv', index=False)

# %%

# %%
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



# %%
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
    


# %%
mlflow.set_experiment('soccer_multiclass_winner')


# %%
def create_catboost_pipeline():
    cat = list(X_train.select_dtypes(include=['object']).columns)
    l_cols = [col for col in X_train.columns if X_train[col].isna().sum() != 0]
    used_cols = cat + l_cols
    rest_cols = [col for col in X_train.columns if col not in used_cols]

    preprocessor = ColumnTransformer(
        transformers=[
            ('catboost_enc', CatBoostEncoder(random_state=42), cat),
            ('rest', MedianFromPastImputer(), l_cols),
            ('passthrough', 'passthrough', rest_cols)
        ]
    )

    pipeline = Pipeline([
        ('bets_imputer', DHAImputer()),
        ('preprocessor', preprocessor),
        ('transformer', PowerTransformer()),
        ('model', CatBoostClassifier(verbose=0, random_state=42))
    ])

    return pipeline


def evaluate_catboost_pipeline():

    with mlflow.start_run(run_name="catboost_home_classification"):

        pipeline_home = create_catboost_pipeline()
        pipeline_home.fit(X_train, y_train)
        predictions_home = pipeline_home.predict(X_test)
        proba_home = pipeline_home.predict_proba(X_test)

        example_input = X_test[:5]
        signature = infer_signature(X_test, predictions_home)

        mlflow.sklearn.log_model(pipeline_home, artifact_path="catboost_home", signature=signature, input_example=example_input)

        catboost_params = pipeline_home.named_steps['model'].get_params()
        mlflow.log_params({f'cb_home_{k}': v for k, v in catboost_params.items()})

        acc = accuracy_score(y_test, predictions_home)
        f1 = f1_score(y_test, predictions_home, average='weighted')
        report = classification_report(y_test, predictions_home, output_dict=True)
        cm = confusion_matrix(y_test, predictions_home)

        mlflow.log_metrics({
            "Accuracy_cb_home": acc,
            "F1_cb_home": f1,
        })

        # Log classification report as artifact
        import json
        with open("classification_report_cb_home.json", "w") as f:
            json.dump(report, f)
        mlflow.log_artifact("classification_report_cb_home.json")

        # Log confusion matrix as figure
        plt.figure(figsize=(8, 6))
        sns.heatmap(cm, annot=True, fmt='d', cmap='Blues')
        plt.title("Confusion Matrix (Home)")
        plt.xlabel("Predicted")
        plt.ylabel("True")
        mlflow.log_figure(plt.gcf(), "confusion_matrix_cb_home.png")
        plt.close()

        # Log probability distribution for first 5 classes (if many classes)
        if proba_home.shape[1] <= 10:
            plt.figure(figsize=(10, 6))
            for i in range(proba_home.shape[1]):
                plt.hist(proba_home[:, i], bins=50, alpha=0.5, label=f'Class {i}')
            plt.title("Predicted Probabilities Distribution (Home)")
            plt.xlabel("Probability")
            plt.ylabel("Frequency")
            plt.legend()
            mlflow.log_figure(plt.gcf(), "proba_distribution_cb_home.png")
            plt.close()

    return pipeline_home



# %%
from dotenv import load_dotenv
load_dotenv(override=True)

# %%
mlflow.set_experiment('match_outcome_prediction_with_classification')

# %%
# def create_catboost_pipeline():
#     cat = list(X_train.select_dtypes(include=['object']).columns)
#     l_cols = [col for col in X_train.columns if X_train[col].isna().sum() != 0]
#     used_cols = cat + l_cols
#     rest_cols = [col for col in X_train.columns if col not in used_cols]

#     preprocessor = ColumnTransformer(
#         transformers=[
#             ('catboost_enc', CatBoostEncoder(random_state=42), cat),
#             ('rest', MedianFromPastImputer(), l_cols),
#             ('passthrough', 'passthrough', rest_cols)
#         ]
#     )

#     pipeline = Pipeline([
#         ('bets_imputer', DHAImputer()),
#         ('preprocessor', preprocessor),
#         ('transformer', PowerTransformer()),
#         ('model', CatBoostClassifier(verbose=0, random_state=42))
#     ])

#     return pipeline


# def evaluate_catboost_pipeline():

#     with mlflow.start_run(run_name="catboost_home_classification"):
#         # HOME

#         pipeline_home = create_catboost_pipeline()
#         pipeline_home.fit(X_train, y_train)
#         predictions_home = pipeline_home.predict(X_test)
#         proba_home = pipeline_home.predict_proba(X_test)

#         example_input = X_test[:5]
#         signature = infer_signature(X_test, predictions_home)

#         mlflow.sklearn.log_model(pipeline_home, artifact_path="catboost_home", signature=signature, input_example=example_input)

#         catboost_params = pipeline_home.named_steps['model'].get_params()
#         mlflow.log_params({f'cb_home_{k}': v for k, v in catboost_params.items()})

#         acc = accuracy_score(y_test, predictions_home)
#         f1 = f1_score(y_test, predictions_home, average='weighted')
#         report = classification_report(y_test, predictions_home, output_dict=True)
#         cm = confusion_matrix(y_test, predictions_home)

#         mlflow.log_metrics({
#             "Accuracy_cb_home": acc,
#             "F1_cb_home": f1,
#         })

#         # Log classification report as artifact
#         import json
#         with open("classification_report_cb_home.json", "w") as f:
#             json.dump(report, f)
#         mlflow.log_artifact("classification_report_cb_home.json")

#         # Log confusion matrix as figure
#         plt.figure(figsize=(8, 6))
#         sns.heatmap(cm, annot=True, fmt='d', cmap='Blues')
#         plt.title("Confusion Matrix (Home)")
#         plt.xlabel("Predicted")
#         plt.ylabel("True")
#         mlflow.log_figure(plt.gcf(), "confusion_matrix_cb_home.png")
#         plt.close()

#         # Log probability distribution for first 5 classes (if many classes)
#         if proba_home.shape[1] <= 10:
#             plt.figure(figsize=(10, 6))
#             for i in range(proba_home.shape[1]):
#                 plt.hist(proba_home[:, i], bins=50, alpha=0.5, label=f'Class {i}')
#             plt.title("Predicted Probabilities Distribution (Home)")
#             plt.xlabel("Probability")
#             plt.ylabel("Frequency")
#             plt.legend()
#             mlflow.log_figure(plt.gcf(), "proba_distribution_cb_home.png")
#             plt.close()

#     return pipeline_home



def create_pipeline(trial):
    model = trial.suggest_categorical('model', ['lgbm', 'xgb', 'catboost'])

    if model == 'lgbm':
        classifier = LGBMClassifier(random_state=42)

    elif model == 'xgb':
        learning_rate = trial.suggest_float('learning_rate', 0.01, 0.1)
        min_child_weight = trial.suggest_float('min_child_weight', 1.0, 7.0)
        subsample = trial.suggest_float('subsample', 0.5, 1.0)
        colsample_bytree = trial.suggest_float('colsample_bytree', 0.5, 1.0)
        gamma = trial.suggest_float('gamma', 0, 5)
        reg_alpha = trial.suggest_float('reg_alpha', 0, 5)
        reg_lambda = trial.suggest_float('reg_lambda', 0, 5)
        classifier = XGBClassifier(
            learning_rate=learning_rate,
            min_child_weight=min_child_weight,
            subsample=subsample,
            colsample_bytree=colsample_bytree,
            gamma=gamma,
            reg_alpha=reg_alpha,
            reg_lambda=reg_lambda,
            use_label_encoder=False,
            eval_metric='mlogloss',
            random_state=42
        )
    else:
        classifier = CatBoostClassifier(random_state=42)

    cat = list(X_train.select_dtypes(include=['object']).columns)
    l_cols = [col for col in X_train.columns if X_train[col].isna().sum() != 0]
    used_cols = cat + l_cols
    rest_cols = [col for col in X_train.columns if col not in used_cols]

    preprocessor = ColumnTransformer(
        transformers=[
            ('catboost_enc', CatBoostEncoder(), cat),
            ('rest', MedianFromPastImputer(), l_cols),
            ('passthrough', 'passthrough', rest_cols)
        ]
    )

    pipeline = Pipeline([
        ('bets_imputer', DHAImputer()),
        ('preprocessor', preprocessor),
        ('transformer', PowerTransformer()),
        ('model', classifier)
        
    
    ])

    return pipeline


def objective(trial):
    pipeline = create_pipeline(trial)
    pipeline.fit(X_train, y_train)
    y_pred = pipeline.predict(X_test)
    acc = accuracy_score(y_test, y_pred)
    return acc


# def objective_away(trial):
#     pipeline = create_pipeline(trial)
#     pipeline.fit(X_train, y_train)
#     y_pred = pipeline.predict(X_test)
#     acc = accuracy_score(y_test, y_pred)
#     return acc


def run_optuna_pipeline():
    study = optuna.create_study(direction='maximize')
    study.optimize(objective, n_trials=30)

    best_trial = study.best_trial
    best_pipeline = create_pipeline(best_trial)


    with mlflow.start_run(run_name='optuna_pipeline_outcome_classification'):
        # HOME
        mlflow.log_params(best_trial.params)

        best_pipeline.fit(X_train, y_train)
        predictions = best_pipeline.predict(X_test)
        proba = best_pipeline.predict_proba(X_test)

        example_input = X_test[:5]
        signature = infer_signature(X_test, predictions)
        mlflow.sklearn.log_model(best_pipeline, artifact_path="outcome_classification", signature=signature, input_example=example_input)

        acc = accuracy_score(y_test, predictions)
        f1 = f1_score(y_test, predictions, average='weighted')
        report = classification_report(y_test, predictions, output_dict=True)
        cm = confusion_matrix(y_test, predictions)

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

   

    return best_pipeline


# %%
run_optuna_pipeline()

# %%
mlflow.set_experiment('score_prediction_regression')

# %%
# def create_catboost_pipeline():
    
#     cat = list(X_train_home.select_dtypes(include=['object']).columns)
#     l_cols = [col for col in X_train_home.columns if X_train_home[col].isna().sum() != 0]
#     used_cols = cat + l_cols
#     rest_cols = [col for col in X_train_home.columns if col not in used_cols]
        

#     preprocessor = ColumnTransformer(
#         transformers=[
#             ('catboost_enc', CatBoostEncoder(random_state=42), cat),
#             ('rest', MedianFromPastImputer(), l_cols),
#             ('passthrough', 'passthrough', rest_cols)
#         ]
#     )

#     pipeline = Pipeline([   
#         ('bets_imputer', DHAImputer()),
#         ('preprocessor', preprocessor),
#         ('transformer', PowerTransformer()),
#         ('model', CatBoostRegressor(verbose=0, random_state=42))
#     ])

#     return pipeline


# def evaluate_catboost_pipeline():
#     with mlflow.start_run(run_name="catboost_home"):
#         # HOME
        
#         pipeline_home = create_catboost_pipeline()
#         pipeline_home.fit(X_train_home, y_train_home)
#         predictions_home = pipeline_home.predict(X_test_home)
        
#         example_input = X_test_home[:5]
#         signature = infer_signature(X_test_home, predictions_home)
        
#         mlflow.sklearn.log_model(pipeline_home, artifact_path="catboost_home", signature=signature, input_example=example_input)
        
#         catboost_params = pipeline_home.named_steps['model'].get_params()
#         mlflow.log_params({f'cb_home_{k}': v for k, v in catboost_params.items()})
        
#         mae = mean_absolute_error(y_test_home, predictions_home)
#         mse = mean_squared_error(y_test_home, predictions_home)
#         rmse = np.sqrt(mse)
#         r2 = r2_score(y_test_home, predictions_home)
#         adj_r2 = 1 - (1 - r2) * (len(y_test_home) - 1) / (len(y_test_home) - X_test_home.shape[1] - 1)
#         mape = mean_absolute_percentage_error(y_test_home, predictions_home)
#         ev_score = explained_variance_score(y_test_home, predictions_home)
#         abs_errors = np.abs(y_test_home - predictions_home)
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
            
#     with mlflow.start_run(run_name="catboost_away"):
#         # AWAY
#         pipeline_away = create_catboost_pipeline()
#         pipeline_away.fit(X_train_away, y_train_away) 
#         predictions_away = pipeline_away.predict(X_test_away)
#         example_input = X_test_away[:5]
#         signature = infer_signature(X_test_away, predictions_away)
        
#         mlflow.sklearn.log_model(pipeline_away, artifact_path="catboost_away", signature=signature, input_example=example_input)
#         catboost_params = pipeline_away.named_steps['model'].get_params()
#         mlflow.log_params({f'cb_away_{k}': v for k, v in catboost_params.items()})
        
#         mae = mean_absolute_error(y_test_away, predictions_away)
#         mse = mean_squared_error(y_test_away, predictions_away)
#         rmse = np.sqrt(mse)
#         r2 = r2_score(y_test_away, predictions_away)
#         adj_r2 = 1 - (1 - r2) * (len(y_test_away) - 1) / (len(y_test_away) - X_test_away.shape[1] - 1)
#         mape = mean_absolute_percentage_error(y_test_away, predictions_away)
#         ev_score = explained_variance_score(y_test_away, predictions_away)
#         abs_errors = np.abs(y_test_away - predictions_away)
#         rel_errors = abs_errors / y_test_away
#         mlflow.log_metrics({
#             "MAE_cb_away": mae,
#             "MSE_cb_away": mse,
#             "RMSE_cb_away": rmse,
#             "R2_cb_away": r2,
#             "Adjusted_R2_cb_away": adj_r2,
#             "MAPE_cb_away": mape,
#             "Explained_Variance_cb_away": ev_score
#         })
        
#         for name, data, xlabel in zip(["error_distribution", "relative_error_distribution"],
#                                     [abs_errors, rel_errors],
#                                     ["Absolute Errors", "Relative Errors"]):
#             plt.figure()
#             sns.histplot(data, bins=50)
#             plt.xlabel(xlabel)
#             plt.title(xlabel)
#             mlflow.log_figure(plt.gcf(), f'{name}_cb_away.png')
#             plt.close()
        
#         # Boxplot графики
#         for name, data in zip(["abs_error_boxplot", "rel_error_boxplot"], [abs_errors, rel_errors]):
#             plt.figure()
#             sns.boxplot(y=data)
#             plt.title(name.replace("_", " ").title())
#             mlflow.log_figure(plt.gcf(), f'{name}_cb_away.png')
#             plt.close() 

#     return pipeline_home, pipeline_away


# Второй пайплайн: Optuna для LGBM и XGB, с CatBoostEncoder

def create_pipeline(trial):
    model = trial.suggest_categorical('model', ['lgbm', 'xgb', 'catboost'])

    if model == 'lgbm': 
        regressor = LGBMRegressor(random_state=42)

    elif model == 'xgb':
        learning_rate = trial.suggest_float('learning_rate', 0.01, 0.1)
        min_child_weight = trial.suggest_float('min_child_weight', 1.0, 7.0)
        subsample = trial.suggest_float('subsample', 0.5, 1.0)
        colsample_bytree = trial.suggest_float('colsample_bytree', 0.5, 1.0)
        gamma = trial.suggest_float('gamma', 0, 5)
        reg_alpha = trial.suggest_float('reg_alpha', 0, 5) 
        reg_lambda = trial.suggest_float('reg_lambda', 0, 5)
        regressor = XGBRegressor(
            learning_rate=learning_rate,
            min_child_weight=min_child_weight,
            subsample=subsample,
            colsample_bytree=colsample_bytree,
            gamma=gamma,
            reg_alpha=reg_alpha,
            reg_lambda=reg_lambda,
            use_label_encoder=False,
            eval_metric='logloss',
            random_state=42
        )
    else:
        regressor = CatBoostRegressor(random_state=42)
        
    cat = list(X_train_home.select_dtypes(include=['object']).columns)
    l_cols = [col for col in X_train_home.columns if X_train_home[col].isna().sum() != 0]
    used_cols = cat + l_cols
    rest_cols = [col for col in X_train_home.columns if col not in used_cols]

    preprocessor = ColumnTransformer(
        transformers=[
            ('catboost_enc', CatBoostEncoder(), cat),
            ('rest', MedianFromPastImputer(), l_cols),
            ('passthrough', 'passthrough', rest_cols)
        ]
    )

    pipeline = Pipeline([
        ('bets_imputer', DHAImputer()),
        ('preprocessor', preprocessor),
        ('transformer', PowerTransformer()),
        ('model', regressor)
    ])

    return pipeline


def objective_home(trial):
    pipeline = create_pipeline(trial)
    pipeline.fit(X_train_home, y_train_home)
    y_pred = pipeline.predict(X_test_home).round()
    mse = mean_squared_error(y_test_home, y_pred)
    return mse


def objective_away(trial):
    pipeline = create_pipeline(trial)
    pipeline.fit(X_train_away, y_train_away)
    y_pred = pipeline.predict(X_test_away).round()
    mse = mean_squared_error(y_test_away, y_pred)
    return mse


def run_optuna_pipeline():
    study_home = optuna.create_study(direction='minimize')
    study_home.optimize(objective_home, n_trials=30)

    study_away = optuna.create_study(direction='minimize')
    study_away.optimize(objective_away, n_trials=30)

    best_trial_home = study_home.best_trial
    best_pipeline_home = create_pipeline(best_trial_home)

    best_trial_away = study_away.best_trial
    best_pipeline_away = create_pipeline(best_trial_away)
    

    with mlflow.start_run(run_name='optuna_pipeline_home'):
        # HOME
        mlflow.log_params(best_trial_home.params)
        
        best_pipeline_home.fit(X_train_home, y_train_home)
        predictions = best_pipeline_home.predict(X_test_home).round()
        
        example_input = X_test_home[:5]
        signature = infer_signature(X_test_home, predictions)
        mlflow.sklearn.log_model(best_pipeline_home, artifact_path="optuna_home", signature=signature, input_example=example_input)
        
        mae = mean_absolute_error(y_test_home, predictions)
        mse = mean_squared_error(y_test_home, predictions)
        rmse = np.sqrt(mse)
        r2 = r2_score(y_test_home, predictions)
        adj_r2 = 1 - (1 - r2) * (len(y_test_home) - 1) / (len(y_test_home) - X_test_home.shape[1] - 1)
        mape = mean_absolute_percentage_error(y_test_home, predictions)
        ev_score = explained_variance_score(y_test_home, predictions)
        abs_errors = np.abs(y_test_home - predictions)
        rel_errors = abs_errors / y_test_home
        mlflow.log_metrics({
            "MAE_optuna_home": mae,
            "MSE_optuna_home": mse,
            "RMSE_optuna_home": rmse,
            "R2_optuna_home": r2,
            "Adjusted_R2_optuna_home": adj_r2,
            "MAPE_optuna_home": mape,
            "Explained_Variance_optuna_home": ev_score
        })
        
        for name, data, xlabel in zip(["error_distribution", "relative_error_distribution"],
                                    [abs_errors, rel_errors],
                                    ["Absolute Errors", "Relative Errors"]):
            plt.figure()
            sns.histplot(data, bins=50)
            plt.xlabel(xlabel)
            plt.title(xlabel)
            mlflow.log_figure(plt.gcf(), f'{name}_optuna_home.png')
            plt.close()
        
        # Boxplot графики
        for name, data in zip(["abs_error_boxplot", "rel_error_boxplot"], [abs_errors, rel_errors]):
            plt.figure()
            sns.boxplot(y=data)
            plt.title(name.replace("_", " ").title())
            mlflow.log_figure(plt.gcf(), f'{name}_optuna_home.png')
            plt.close()
            
    with mlflow.start_run(run_name='optuna_pipeline_away'):
        # AWAY
        mlflow.log_params(best_trial_away.params)
        
        best_pipeline_away.fit(X_train_away, y_train_away)
        predictions = best_pipeline_away.predict(X_test_away).round()
        
        example_input = X_test_away[:5]
        signature = infer_signature(X_test_away, predictions)
        mlflow.sklearn.log_model(best_pipeline_away, artifact_path="optuna_away", signature=signature, input_example=example_input)
        
        
        mae = mean_absolute_error(y_test_away, predictions)
        mse = mean_squared_error(y_test_away, predictions)
        rmse = np.sqrt(mse)
        r2 = r2_score(y_test_away, predictions)
        adj_r2 = 1 - (1 - r2) * (len(y_test_away) - 1) / (len(y_test_away) - X_test_away.shape[1] - 1)
        mape = mean_absolute_percentage_error(y_test_away, predictions)
        ev_score = explained_variance_score(y_test_away, predictions)
        abs_errors = np.abs(y_test_away - predictions)
        rel_errors = abs_errors / y_test_away
        mlflow.log_metrics({
            "MAE_optuna_away": mae,
            "MSE_optuna_away": mse,
            "RMSE_optuna_away": rmse,
            "R2_optuna_away": r2,
            "Adjusted_R2_optuna_away": adj_r2,
            "MAPE_optuna_away": mape,
            "Explained_Variance_optuna_away": ev_score
        })
        
        for name, data, xlabel in zip(["error_distribution", "relative_error_distribution"],
                                    [abs_errors, rel_errors],
                                    ["Absolute Errors", "Relative Errors"]):
            plt.figure()
            sns.histplot(data, bins=50)
            plt.xlabel(xlabel)
            plt.title(xlabel)
            mlflow.log_figure(plt.gcf(), f'{name}_optuna_away.png')
            plt.close()
        
        # Boxplot графики
        for name, data in zip(["abs_error_boxplot", "rel_error_boxplot"], [abs_errors, rel_errors]):
            plt.figure()
            sns.boxplot(y=data)
            plt.title(name.replace("_", " ").title())
            mlflow.log_figure(plt.gcf(), f'{name}_optuna_away.png')
            plt.close() 

    return best_pipeline_home, best_pipeline_away
