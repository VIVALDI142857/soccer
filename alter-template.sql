-- Active: 1752109240197@@34.45.58.65@5432@soccer

CREATE TABLE final_matches AS (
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
home_team_goal,
away_team_goal,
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
    USING(match_id);



SELECT * FROM final_matches;



-- CREATE DATABASE models;

-- CREATE TABLE models(
--     project_name VARCHAR(40),
--     metric_name VARCHAR(40),
--     metric_value INT,
--     registration_date DATE,
--     link VARCHAR(40)
-- );

-- SELECT * FROM matches;
