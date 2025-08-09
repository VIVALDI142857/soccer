# ---
# jupyter:
#   jupytext:
#     text_representation:
#       extension: .py
#       format_name: light
#       format_version: '1.5'
#       jupytext_version: 1.17.0
#   kernelspec:
#     display_name: soccer
#     language: python
#     name: python3
# ---

# +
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

# -

mlflow.set_tracking_uri('http://34.41.133.15:5000')
# mlflow.set_experiment('euro_soccer_goal_amount_prediction')

df = pd.read_csv('data/matches_final_table.csv')

df = df.rename(columns={'date': 'match_date'})
df['match_date'] = pd.to_datetime(df['match_date'])

df = df.set_index('match_date').sort_index()

df.drop(columns=['home_team_api_id_1', 'away_team_api_id_1', 'home_team_api_id_2', 'away_team_api_id_2'], inplace=True)

positions_home = df.iloc[:, 10:32]   
positions_away = df.iloc[:, 32:54]

positions_away

positions_home

unique_away = positions_away.drop_duplicates().reset_index(drop=True)
unique_away = unique_away.dropna()
ind_away = list(range(unique_away.shape[0]))
unique_away['away_pos_type'] = ind_away

unique_home = positions_home.drop_duplicates().reset_index(drop=True)
unique_home = unique_home.dropna()
ind_home = list(range(unique_home.shape[0]))
unique_home['home_pos_type'] = ind_home

unique_home

unique_away

df = df.reset_index()

t = pd.merge(left=df, right=unique_home, how='left', on=list(positions_home.columns))

t = pd.merge(left=t, right=unique_away, how='left', on=list(positions_away.columns))

df = t.set_index('match_date') 

df.drop(columns=list(df.iloc[:, 10:54].columns), inplace=True)

df

obj = df.select_dtypes(include=['object'])
l = []
for i in obj.columns:
    nu = obj[i].nunique()
    l.append({'column_name': i, 'nunique': nu, 'total_samples': obj[i].shape[0], 'percent': nu / obj[i].shape[0] * 100})
l = str(l)
l = ast.literal_eval(l)
n = pd.DataFrame(l).sort_values(ascending=False, by='nunique')
n

n = pd.DataFrame(l).sort_values(ascending=False, by='nunique')
n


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

parsed[0]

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

merged7

merged7['shotoff_shotoff'] = merged7['shotoff_shotoff'].apply(lambda x: 1 if x == '1' else 0)

merged7['del_possession'].value_counts()

merged7.drop(columns='del_possession', inplace=True)

merged7

list(merged7.columns)

# +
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
# -

merged7

merged7.drop(columns=['goal', 'shoton', 'shotoff', 'foulcommit', 'card', 'match_cross', 'corner', 'possession'], inplace=True)

df_m = merged7.set_index('match_date').sort_index(ascending=True)

df_m

# +
# df_m.drop(columns=['home_team_api_id_1', 'away_team_api_id_1', 'home_team_api_id_2', 'away_team_api_id_2'], inplace=True)
# -

l = []
for i in df_m.columns:
    nu = df_m[i].nunique()
    l.append({'column_name': i, 'nunique': nu, 'total_samples': df_m[i].shape[0], 'percent': nu / df_m[i].shape[0] * 100})
l = str(l)
l = ast.literal_eval(l)
n = pd.DataFrame(l).sort_values(ascending=False, by='nunique')
n

n[n['percent'] > 10]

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
r

df_m.drop(columns=list(r[r['percent_NaNs'] > 60].sort_values(by='percent_NaNs', ascending=False)['column_name']), inplace=True)
df_m.drop(columns=['stats_diff'], inplace=True)

df_m

# +
list_drop = []
for i in df_m.columns:
    if df_m[i].isna().sum() > 6000:
        list_drop.append(i)

df_m.drop(columns=list_drop, inplace=True)
# -

num = df_m.select_dtypes(include='number').corr(method='spearman')

df_m.drop(columns=['away_stats_check', 'home_stats_check'], inplace=True)

df_m['winner_binary'] = np.where(df_m['winner'] == 0, 0, np.where(df_m['home_team_api_id'] == df_m['winner'], 1, 2))

df_m.drop(columns=['winner', 'country_id'], inplace=True)

num

df_m['winner_binary'].value_counts()

obj = df_m.select_dtypes(include=['object'])
summa = 0
for i in obj.columns:
    nu = df_m[i].nunique()
    print(f'{i}: {nu}')
    summa += nu

df_m

for i in df_m.columns:
    print(f'{i}: {df_m[i].isna().sum()}')

# +
# num_cols = df_m.select_dtypes(include=[np.number]).columns

# for i in num_cols:
#     sns.boxplot(df_m[i])
#     plt.show()
# -

# df_m.groupby(['home_team_api_id', 'away_speed_class']).apply(grouped_shift).reset_index(drop=True)

d_cols = [col for col in df_m.columns if re.search(r'(D)$', col)]
h_cols = [col for col in df_m.columns if re.search(r'(H)$', col)]
a_cols = [col for col in df_m.columns if re.search(r'(A)$', col)]
dha_cols = [col for col in df_m.columns if re.search(r'(D|H|A)$', col)]

df_m['bets_mean_H'] = df_m[h_cols].mean(axis=1)
df_m['bets_mean_D'] = df_m[d_cols].mean(axis=1)
df_m['bets_mean_A'] = df_m[a_cols].mean(axis=1)

df_m.drop(columns=dha_cols, inplace=True)

df_m.drop(columns=['home_attributes_id', 'home_fifa_api_id'], inplace=True)

df_m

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



# +
df_shift_home = df_m.groupby('home_team_api_id').apply(
    shift_stats, cols=['home_team_goal'], periods=5
).reset_index().fillna(0)

df_shift_away = df_m.groupby('away_team_api_id').apply(
    shift_stats, cols=['away_team_goal'], periods=5
).reset_index().fillna(0)

# -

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

df_m


# +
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

# -

stats_home

stats_away

df_stats_home = pd.merge(df_m, stats_home.drop(columns=['level_1']), on=['home_team_api_id', 'match_date'])
df_m = pd.merge(df_stats_home, stats_away.drop(columns=['level_1']), on=['away_team_api_id', 'match_date'])

df_m = df_m.set_index('match_date').sort_index()

df_m

pd.DataFrame(df_m.reset_index().groupby(['home_team_api_id','home_chance_creation_passing_class'])['home_chance_creation_passing'].mean()).reset_index()

# +
# list_cols_r = ['away_speed', 'away_passing', 'B365H', 'BWH', 'IWH', 'LBH', 'WHH', 'VCH']
# list_cols_g = ['home_team_api_id', 'away_speed_class']
# def grouped_shift(df):
#     df['std_rollng_last_30_days'] = df.apply(lambda x: df[(df['match_date'] <= x['match_date']) & (df['match_date'] >= x['match_date'] - pd.Timedelta(days=30))]['away_chance_creation_crossing'].std(), axis=1)
#     return df

# g = df_m.reset_index().groupby(['home_team_api_id', 'away_speed_class']).apply(grouped_shift).reset_index(drop=True)


# -

df_m['year'] = df_m.index.year
df_m['month'] = df_m.index.month
df_m['day'] = df_m.index.day
df_m['weekday'] = df_m.index.weekday
train = df_m[df_m['year'] < 2016]
test = df_m[df_m['year'] > 2015]

df_m

# +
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
# -

X_train

X_test.to_csv('prepared_data/X_test_winner_pred.csv', index=True)
y_test.to_csv('prepared_data/y_test_winner_pred.csv', index=False)

X_test_home.to_csv('prepared_data/X_test_home.csv', index=True)
X_test_home.dtypes.astype(str).to_json('prepared_data/X_test_home_dt.json')
X_test_away.to_csv('prepared_data/X_test_away.csv', index=True)
X_test_away.dtypes.astype(str).to_json('prepared_data/X_test_away_dt.json')
y_test_away.to_csv('prepared_data/y_test_away.csv', index=False)
y_test_home.to_csv('prepared_data/y_test_home.csv', index=False)
X_test.to_csv('prepared_data/X_test_winner_pred.csv', index=True)
y_test.to_csv('prepared_data/y_test_winner_pred.csv', index=False)

pd.read_json('prepared_data/X_test_home_dt.json', typ="series")

import pandas as pd
pd.read_csv('prepared_data/X_test_home.csv')

X_test_home.to_csv('data2/X_test_home.csv', index=True)
X_test_home.dtypes.astype(str).to_json('data2/X_test_home_dt.json')
X_test_away.to_csv('data2/X_test_away.csv', index=True)
X_test_away.dtypes.astype(str).to_json('prepared_data/X_test_away_dt.json')
y_test_away.to_csv('data2/y_test_away.csv', index=False)
y_test_home.to_csv('data2/y_test_home.csv', index=False)
X_test.to_csv('data2/X_test_winner_pred.csv', index=True)
y_test.to_csv('data2/y_test_winner_pred.csv', index=False)

print(df_m.shape)