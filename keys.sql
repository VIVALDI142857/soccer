-- Active: 1752109240197@@34.45.58.65@5432@soccer


ALTER TABLE player ADD PRIMARY KEY (player_id);
ALTER TABLE matches ADD PRIMARY KEY (match_id);
ALTER TABLE player_attributes ADD PRIMARY KEY (player_attributes_id);
ALTER TABLE team ADD PRIMARY KEY (team_id);
ALTER TABLE team_attributes ADD PRIMARY KEY (team_attributes_id);
ALTER TABLE league ADD PRIMARY KEY (league_id);
ALTER TABLE country ADD PRIMARY KEY (country_id);

ALTER TABLE team ADD CONSTRAINT unique_team_api_id UNIQUE (team_api_id);
ALTER TABLE player ADD CONSTRAINT unique_player_api_id UNIQUE (player_api_id);
ALTER TABLE player ADD CONSTRAINT unique_player_fifa_api_id UNIQUE (player_fifa_api_id);


ALTER TABLE matches ADD CONSTRAINT matches_away_team_api_fkey FOREIGN KEY (away_team_api_id) REFERENCES team (team_api_id);
ALTER TABLE matches ADD CONSTRAINT matches_home_team_api_fkey FOREIGN KEY (home_team_api_id) REFERENCES team (team_api_id);
ALTER TABLE player_attributes ADD CONSTRAINT player_api_id_fkey FOREIGN KEY (player_api_id) REFERENCES player (player_api_id);
ALTER TABLE team_attributes ADD CONSTRAINT attributes_team_api_id_fkey FOREIGN KEY (team_api_id) REFERENCES team (team_api_id)


ALTER TABLE matches ADD CONSTRAINT matches_league_fkey FOREIGN KEY (league_id) REFERENCES league (league_id);


ALTER TABLE matches
  ALTER COLUMN home_player_1 TYPE bigint USING home_player_1::bigint,
  ALTER COLUMN home_player_2 TYPE bigint USING home_player_2::bigint,
  ALTER COLUMN home_player_3 TYPE bigint USING home_player_3::bigint,
  ALTER COLUMN home_player_4 TYPE bigint USING home_player_4::bigint,
  ALTER COLUMN home_player_5 TYPE bigint USING home_player_5::bigint,
  ALTER COLUMN home_player_6 TYPE bigint USING home_player_6::bigint,
  ALTER COLUMN home_player_7 TYPE bigint USING home_player_7::bigint,
  ALTER COLUMN home_player_8 TYPE bigint USING home_player_8::bigint,
  ALTER COLUMN home_player_9 TYPE bigint USING home_player_9::bigint,
  ALTER COLUMN home_player_10 TYPE bigint USING home_player_10::bigint,
  ALTER COLUMN home_player_11 TYPE bigint USING home_player_11::bigint,
  ALTER COLUMN away_player_1 TYPE bigint USING away_player_1::bigint,
  ALTER COLUMN away_player_2 TYPE bigint USING away_player_2::bigint,
  ALTER COLUMN away_player_3 TYPE bigint USING away_player_3::bigint,
  ALTER COLUMN away_player_4 TYPE bigint USING away_player_4::bigint,
  ALTER COLUMN away_player_5 TYPE bigint USING away_player_5::bigint,
  ALTER COLUMN away_player_6 TYPE bigint USING away_player_6::bigint,
  ALTER COLUMN away_player_7 TYPE bigint USING away_player_7::bigint,
  ALTER COLUMN away_player_8 TYPE bigint USING away_player_8::bigint,
  ALTER COLUMN away_player_9 TYPE bigint USING away_player_9::bigint,
  ALTER COLUMN away_player_10 TYPE bigint USING away_player_10::bigint,
  ALTER COLUMN away_player_11 TYPE bigint USING away_player_11::bigint;



-- -- Add foreign key constraints for home players
ALTER TABLE matches
  ADD CONSTRAINT fk_home_player_1 FOREIGN KEY (home_player_1) REFERENCES player (player_api_id),
  ADD CONSTRAINT fk_home_player_2 FOREIGN KEY (home_player_2) REFERENCES player (player_api_id),
  ADD CONSTRAINT fk_home_player_3 FOREIGN KEY (home_player_3) REFERENCES player (player_api_id),
  ADD CONSTRAINT fk_home_player_4 FOREIGN KEY (home_player_4) REFERENCES player (player_api_id),
  ADD CONSTRAINT fk_home_player_5 FOREIGN KEY (home_player_5) REFERENCES player (player_api_id),
  ADD CONSTRAINT fk_home_player_6 FOREIGN KEY (home_player_6) REFERENCES player (player_api_id),
  ADD CONSTRAINT fk_home_player_7 FOREIGN KEY (home_player_7) REFERENCES player (player_api_id),
  ADD CONSTRAINT fk_home_player_8 FOREIGN KEY (home_player_8) REFERENCES player (player_api_id),
  ADD CONSTRAINT fk_home_player_9 FOREIGN KEY (home_player_9) REFERENCES player (player_api_id),
  ADD CONSTRAINT fk_home_player_10 FOREIGN KEY (home_player_10) REFERENCES player (player_api_id),
  ADD CONSTRAINT fk_home_player_11 FOREIGN KEY (home_player_11) REFERENCES player (player_api_id);

-- Add foreign key constraints for away players
ALTER TABLE matches
  ADD CONSTRAINT fk_away_player_1 FOREIGN KEY (away_player_1) REFERENCES player(player_api_id),
  ADD CONSTRAINT fk_away_player_2 FOREIGN KEY (away_player_2) REFERENCES player(player_api_id),
  ADD CONSTRAINT fk_away_player_3 FOREIGN KEY (away_player_3) REFERENCES player(player_api_id),
  ADD CONSTRAINT fk_away_player_4 FOREIGN KEY (away_player_4) REFERENCES player(player_api_id),
  ADD CONSTRAINT fk_away_player_5 FOREIGN KEY (away_player_5) REFERENCES player(player_api_id),
  ADD CONSTRAINT fk_away_player_6 FOREIGN KEY (away_player_6) REFERENCES player(player_api_id),
  ADD CONSTRAINT fk_away_player_7 FOREIGN KEY (away_player_7) REFERENCES player(player_api_id),
  ADD CONSTRAINT fk_away_player_8 FOREIGN KEY (away_player_8) REFERENCES player(player_api_id),
  ADD CONSTRAINT fk_away_player_9 FOREIGN KEY (away_player_9) REFERENCES player(player_api_id),
  ADD CONSTRAINT fk_away_player_10 FOREIGN KEY (away_player_10) REFERENCES player(player_api_id),
  ADD CONSTRAINT fk_away_player_11 FOREIGN KEY (away_player_11) REFERENCES player(player_api_id);


ALTER TABLE league ADD CONSTRAINT league_country_fk FOREIGN KEY (country_id) REFERENCES country(country_id);
ALTER TABLE matches ADD CONSTRAINT match_league_fk FOREIGN KEY (league_id) REFERENCES league(league_id);
ALTER TABLE matches ADD CONSTRAINT match_country_fk FOREIGN KEY (country_id) REFERENCES country(country_id);

ALTER TABLE team_attributes
RENAME COLUMN date TO stats_check_date;

-- SELECT home_player_1, player_api_id
-- FROM matches m
--     LEFT JOIN 
--         player p
--             ON p.player_api_id = m.home_player_1
-- WHERE player_api_id IS NULL;


-- SELECT home_player_1
-- FROM matches m
-- WHERE home_player_1 IS NULL
