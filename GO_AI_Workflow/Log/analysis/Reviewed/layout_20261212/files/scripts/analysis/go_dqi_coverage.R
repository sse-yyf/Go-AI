# Run from the project root with Rscript scripts/analysis/go_dqi_coverage.R
# Input: Shin et al. (2023), https://osf.io/download/fxpwu/
# A player-game contributes if the player has at least one finite DQI.
load("data/raw/go_pro/Shin_2023/shin_2023_main.RData")
stopifnot(all(c("game_date", "game_id", "player_id", "move_number", "dqi") %in% names(dt)))
usable <- dt[is.finite(dt$dqi) & !is.na(dt$player_id), ]
games <- unique(usable[c("game_date", "game_id", "player_id")])
games$year <- as.integer(substr(games$game_date, 1, 4))

describe <- function(x) {
  counts <- table(x$player_id)
  c(games = length(unique(x$game_id)), players = length(counts),
    players_with_10_games = sum(counts >= 10))
}

print(c(rows = nrow(dt), finite_dqi = nrow(usable)))
print(range(games$game_date))
print(range(usable$move_number))
print(describe(games))
print(t(vapply(split(games, games$year), describe, numeric(3))))

pre <- subset(games, year >= 2010 & year <= 2015)
transition <- subset(games, year >= 2016 & year <= 2017)
post <- subset(games, year >= 2018 & year <= 2021)
print(rbind(pre = describe(pre), transition = describe(transition), post = describe(post)))
for (minimum in c(1L, 10L, 20L)) {
  eligible <- function(x) {
    counts <- table(x$player_id)
    names(counts)[counts >= minimum]
  }
  cat("Games required in each period:", minimum,
      "Players in both:", length(intersect(eligible(pre), eligible(post))), "\n")
}
