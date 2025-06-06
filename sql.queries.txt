


-- SELECT team_api_id, home_team_api_id, away_team_api_id, winner, match_date, stats_update_date, timediff, ranked
-- FROM
-- (
--     SELECT *, DENSE_RANK() OVER (PARTITION BY team_api_id ORDER BY timediff ASC) AS ranked
--     FROM
--     (
--         SELECT *, ABS(stats_update_date - match_date) AS timediff
--         FROM (
--             SELECT *, TO_DATE(stats_check_date, 'YYYY-MM-DD') AS stats_update_date
--             FROM team_attributes ta
--                 JOIN 
--                     (SELECT *, TO_DATE(date, 'YYYY-MM-DD') AS match_date FROM matches) m
--                     ON m.home_team_api_id = ta.team_api_id) k) AS d) AS a
-- WHERE ranked = 1

-- SELECT team_attributes_id, team_api_id, stats_check_date, buildUpPlaySpeed, buildUpPlaySpeedClass, buildUpPlayDribbling, buildUpPlayDribblingClass, buildUpPlayPassing, buildUpPlayPassingClass, buildUpPlayPositioningClass, chanceCreationPassing, chanceCreationPassingClass, chanceCreationCrossin, chanceCreationCrossingClass, chanceCreationShooting, chanceCreationShootingClass, chanceCreationPositioningClass, chanceCreationPositioningClass, defencePressure, defencePressureClass, defenceAggression, defenceAggressionClass, defenceTeamWidth, defenceTeamWidthClass, defenceDefenderLineClass, ta.date, m.date
-- FROM team_attributes ta
    -- JOIN matches m
    --     ON m.home_team_api_id = ta.team_api_id 
 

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
SELECT match_id, home_team_api_id, team_attributes_id AS home_attributes_id, team_fifa_api_id AS home_fifa_api_id, 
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
FROM away_team
    JOIN home_team
        USING(match_id)
)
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





WITH all_players AS (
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
                    )
SELECT match_id, COUNT(DISTINCT role) AS c
FROM all_players_rated
WHERE rn = 1
GROUP BY match_id