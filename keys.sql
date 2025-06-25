
-- ALTER TABLE matches ADD CONSTRAINT matches_away_team_api_fkey FOREIGN KEY (away_team_api_id) REFERENCES team (team_api_id);
ALTER TABLE player ADD CONSTRAINT unique_player_api_id UNIQUE (player_api_id);



-- ALTER TABLE player_attributes ADD CONSTRAINT matches_away_team_api_fkey FOREIGN KEY (player_api_id) REFERENCES player (player_api_id);


ALTER TABLE matches ADD CONSTRAINT matches_league_fkey FOREIGN KEY (league_id) REFERENCES league (league_id);

-- -- Add foreign key constraints for home players
-- ALTER TABLE matches
--   ADD CONSTRAINT fk_home_player_1 FOREIGN KEY (home_player_1) REFERENCES player (player_api_id),
--   ADD CONSTRAINT fk_home_player_2 FOREIGN KEY (home_player_2) REFERENCES player (player_api_id),
--   ADD CONSTRAINT fk_home_player_3 FOREIGN KEY (home_player_3) REFERENCES player (player_api_id),
--   ADD CONSTRAINT fk_home_player_4 FOREIGN KEY (home_player_4) REFERENCES player (player_api_id),
--   ADD CONSTRAINT fk_home_player_5 FOREIGN KEY (home_player_5) REFERENCES player (player_api_id),
--   ADD CONSTRAINT fk_home_player_6 FOREIGN KEY (home_player_6) REFERENCES player (player_api_id),
--   ADD CONSTRAINT fk_home_player_7 FOREIGN KEY (home_player_7) REFERENCES player (player_api_id),
--   ADD CONSTRAINT fk_home_player_8 FOREIGN KEY (home_player_8) REFERENCES player (player_api_id),
--   ADD CONSTRAINT fk_home_player_9 FOREIGN KEY (home_player_9) REFERENCES player (player_api_id),
--   ADD CONSTRAINT fk_home_player_10 FOREIGN KEY (home_player_10) REFERENCES player (player_api_id),
--   ADD CONSTRAINT fk_home_player_11 FOREIGN KEY (home_player_11) REFERENCES player (player_api_id);

-- -- Add foreign key constraints for away players
-- ALTER TABLE matches
--   ADD CONSTRAINT fk_away_player_1 FOREIGN KEY (away_player_1) REFERENCES player(player_api_id),
--   ADD CONSTRAINT fk_away_player_2 FOREIGN KEY (away_player_2) REFERENCES player(player_api_id),
--   ADD CONSTRAINT fk_away_player_3 FOREIGN KEY (away_player_3) REFERENCES player(player_api_id),
--   ADD CONSTRAINT fk_away_player_4 FOREIGN KEY (away_player_4) REFERENCES player(player_api_id),
--   ADD CONSTRAINT fk_away_player_5 FOREIGN KEY (away_player_5) REFERENCES player(player_api_id),
--   ADD CONSTRAINT fk_away_player_6 FOREIGN KEY (away_player_6) REFERENCES player(player_api_id),
--   ADD CONSTRAINT fk_away_player_7 FOREIGN KEY (away_player_7) REFERENCES player(player_api_id),
--   ADD CONSTRAINT fk_away_player_8 FOREIGN KEY (away_player_8) REFERENCES player(player_api_id),
--   ADD CONSTRAINT fk_away_player_9 FOREIGN KEY (away_player_9) REFERENCES player(player_api_id),
--   ADD CONSTRAINT fk_away_player_10 FOREIGN KEY (away_player_10) REFERENCES player(player_api_id),
--   ADD CONSTRAINT fk_away_player_11 FOREIGN KEY (away_player_11) REFERENCES player(player_api_id);


ALTER TABLE matches ADD FOREIGN KEY (home_player_1) REFERENCES player (player_api_id);

-- SELECT home_player_1, player_api_id
-- FROM matches m
--     LEFT JOIN 
--         player p
--             ON p.player_api_id = m.home_player_1
-- WHERE player_api_id IS NULL;


-- SELECT home_player_1
-- FROM matches m
-- WHERE home_player_1 IS NULL
