"""Run with: python -m pytest tests/"""
import pandas as pd

from nba_agent import data, features
from nba_agent.agent import Toolbox

SEASONS = ["2022-23", "2023-24"]


def test_no_leakage():
    """Changing a game's own result must not change that game's features."""
    games = data.make_synthetic_games(SEASONS, seed=1)
    before = features.build_game_features(games).set_index("GAME_ID")
    gid = before.index[len(before) // 2]
    flipped = games.copy()
    rows = flipped["GAME_ID"] == gid
    flipped.loc[rows, "WL"] = flipped.loc[rows, "WL"].map({"W": "L", "L": "W"})
    flipped.loc[rows, ["PTS", "PLUS_MINUS"]] *= -1
    after = features.build_game_features(flipped).set_index("GAME_ID")
    cols = features.feature_columns(before)
    assert (before.loc[gid, cols] == after.loc[gid, cols]).all()
    assert before.loc[gid, "HOME_WIN"] != after.loc[gid, "HOME_WIN"]


def test_tools_run():
    tb = Toolbox(synthetic=True)
    assert tb.load_data(SEASONS)["games_with_features"] > 500
    exp = tb.run_experiment(window=5)
    assert "comparison" in exp
    pred = tb.predict_game("T01", "T02", home_rest=2, away_rest=1)
    assert 0 < pred["home_win_probability"] < 1
    assert pred["rest"]["away"]["back_to_back"]
    assert "error" in tb.call("predict_game", {"home_team": "XXX", "away_team": "T02"})
    assert "error" in tb.call("predict_game", {"home_team": "T01", "away_team": "T02"})  # no date, no rest


def test_elo():
    """Elo is pre-game, zero-sum within a season, and tracks the hidden team strength."""
    games = data.make_synthetic_games(SEASONS, seed=4)
    pregame, ratings = features.compute_elo(games)
    first = pregame.iloc[0]
    assert first["HOME_ELO"] == first["AWAY_ELO"] == features.ELO_START  # nobody has played yet
    feats = features.build_game_features(games)
    assert "DIFF_ELO" in features.feature_columns(feats)
    # Teams that won more often should end with higher ratings.
    win_pct = (games.assign(W=games["WL"] == "W").groupby("TEAM_ABBREVIATION")["W"].mean())
    rated = pd.Series(ratings)
    assert rated.corr(win_pct.loc[rated.index]) > 0.7


def test_spread_models():
    """Margin target is not a feature, and ridge beats the average-margin baseline."""
    from nba_agent import model
    feats = features.build_game_features(data.make_synthetic_games(SEASONS, seed=5))
    assert "HOME_MARGIN" not in features.feature_columns(feats)
    assert ((feats["HOME_MARGIN"] > 0) == (feats["HOME_WIN"] == 1)).all()
    table, _ = model.holdout_spread(feats)
    assert table.loc["ridge_regression", "mae_points"] < table.loc["baseline_mean_margin", "mae_points"]
    tb = Toolbox(synthetic=True)
    tb.load_data(SEASONS)
    pred = tb.predict_game("T01", "T02", home_rest=2, away_rest=2)
    assert "predicted_home_margin" in pred and pred["margin_typical_error_points"] > 0
    assert 0 < pred["spread_implied_home_win_probability"] < 1


def test_schedule_tools():
    """Schedule lookups, home/away correction, unscheduled games, and a full day's slate."""
    assert data.season_for_date("2026-11-30") == "2026-27"
    assert data.season_for_date("2027-03-15") == "2026-27"
    assert data.season_for_date("2026-10-21") == "2026-27"

    tb = Toolbox(synthetic=True)
    tb.load_data(SEASONS)
    sched = data.schedule_from_games(tb.games)
    day = sched["GAME_DATE"].iloc[len(sched) // 2]
    first = sched[sched["GAME_DATE"] == day].iloc[0]

    listed = tb.get_schedule(day)
    assert listed["n_games"] == (sched["GAME_DATE"] == day).sum()

    right = tb.predict_game(first["HOME"], first["AWAY"], game_date=day)
    assert "schedule_note" not in right
    swapped = tb.predict_game(first["AWAY"], first["HOME"], game_date=day)  # home/away reversed
    assert swapped["home_team"] == first["HOME"] and "swapped" in swapped["schedule_note"]

    playing = set(sched.loc[sched["GAME_DATE"] == day, ["HOME", "AWAY"]].values.ravel())
    idle = [t for t in sorted(set(sched["HOME"])) if t not in playing][:2]
    hypo = tb.predict_game(idle[0], idle[1], game_date=day)
    assert "not on the schedule" in hypo["schedule_note"]

    slate = tb.predict_games_on_date(day)
    assert slate["n_games"] == listed["n_games"]
    assert "record_on_finished_games" in slate  # synthetic games are all finished
    assert all("model_correct" in p for p in slate["predictions"])


def test_parse_schedule():
    """Real NBA game IDs: keep regular season (002...), drop preseason, handle lost leading zeros."""
    raw = pd.DataFrame({
        "gameId": ["0012600010", "0022600123", 22600124],  # preseason, regular, regular as a number
        "gameDateEst": ["2026-10-10T00:00:00Z", "2026-11-30T00:00:00Z", "2026-11-30T00:00:00Z"],
        "gameDateTimeEst": ["2026-10-10T19:00:00Z", "2026-11-30T19:30:00Z", "2026-11-30T22:00:00Z"],
        "homeTeam_teamTricode": ["LAL", "GSW", "BOS"], "awayTeam_teamTricode": ["SAS", "LAC", "NYK"],
        "gameStatus": [3, 1, 1], "homeTeam_score": [110, 0, 0], "awayTeam_score": [100, 0, 0],
    })
    sched = data.parse_schedule(raw)
    assert list(sched["GAME_ID"]) == ["0022600123", "0022600124"]
    assert list(sched["GAME_DATE"]) == ["2026-11-30", "2026-11-30"]
    assert list(sched["HOME"]) == ["GSW", "BOS"] and list(sched["TIME_ET"]) == ["07:30 PM", "10:00 PM"]
    assert set(sched["STATUS"]) == {"scheduled"}


def test_paired_compare():
    """Identical setups must tie; removing every useful feature must lose clearly."""
    from nba_agent import model
    feats = features.build_game_features(data.make_synthetic_games(SEASONS, seed=3))
    same = model.paired_cv_compare(feats, feats.copy())
    assert (same["improvement"].abs() < 1e-9).all()
    assert (same.drop(index="baseline_home_rate")["verdict"] == "no clear difference").all()
    keep = ["GAME_ID", "GAME_DATE", "SEASON", "HOME_WIN", "HOME_REST", "AWAY_REST"]
    gutted = feats[keep]
    worse = model.paired_cv_compare(feats, gutted)
    assert worse.loc["logistic_regression", "verdict"] == "trial worse"


def test_rest_computed_from_schedule():
    """With a game date, rest = days since each team's last game before that date."""
    games = data.make_synthetic_games(SEASONS, seed=2)
    team = "T05"
    dates = sorted(games.loc[games["TEAM_ABBREVIATION"] == team, "GAME_DATE"].unique())
    last, target = pd.Timestamp(dates[-5]), pd.Timestamp(dates[-5]) + pd.Timedelta(days=1)
    games = games[~((games["GAME_DATE"] > last) & (games["GAME_DATE"] <= target))]  # nothing in between
    _, info = features.matchup_features(games, team, "T06", game_date=str(target.date()))
    assert info["home"]["rest_days"] == 1
    assert info["home"]["back_to_back"]
    assert info["home"]["source"] == "computed from schedule"
    # A user-provided value overrides the schedule.
    _, info = features.matchup_features(games, team, "T06", home_rest=3, game_date=str(target.date()))
    assert info["home"]["rest_days"] == 3 and info["home"]["source"] == "provided by user"