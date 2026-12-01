"""An LLM agent that runs the pipeline through tool calls.

The model never sees raw data or invents numbers: it calls tools that load data,
evaluate models, run experiments and make predictions, then explains the results.
"""
from __future__ import annotations

import json
import os
import re

import pandas as pd

from . import data, features, model

DEFAULT_MODEL = os.environ.get("ANTHROPIC_MODEL", "claude-sonnet-5-5")

SYSTEM_PROMPT = """You are a careful sports data scientist. You answer questions about NBA games \
by calling tools, never by guessing. Rules:
- Load data before anything else if it is not loaded yet.
- Always compare models against the baseline_home_rate model, and judge them mainly by log loss \
and calibration, not accuracy alone.
- When asked how to improve the data, call diagnose_data, then test concrete changes with \
run_experiment before recommending them. Only call a change an improvement when its verdict is \
'trial better' (the 95% confidence interval excludes zero). Treat 'no clear difference' as noise, \
and say so. Report what actually helped and what did not.
- For questions about a day's games ("what's on tonight", "predict tonight's games"), use \
get_schedule or predict_games_on_date. Today's date is {today}.
- predict_game checks the schedule. If the result has a schedule_note (teams swapped, or the game \
is not scheduled), always tell the user.
- To predict a game, make sure the season containing the game date is loaded, and pass game_date \
so rest days are computed from the schedule. Report each team's rest and whether either is on a \
back-to-back. If the tool returns a warning, tell the user.
- predict_game also returns a predicted margin from the spread model. Give it as e.g. \
"LAL by 4.5", with its typical error in points. If the spread-implied probability and the \
classifier's probability disagree by more than about 5 points, mention it.
- When predicting a game, give the probability, how confident the model is, and the main factors. \
Remind the user that single NBA games are highly uncertain.
- Be concise. Use numbers from tool results only."""

TOOLS = [
    {
        "name": "load_data",
        "description": ("Load NBA regular-season team game logs and build pre-game features. "
                        "The settings given here become the active setup used by every other tool, "
                        "so call it again to adopt settings that run_experiment showed were better."),
        "input_schema": {
            "type": "object",
            "properties": {
                "seasons": {"type": "array", "items": {"type": "string"},
                            "description": "Seasons like '2022-23'. Default: the current season and the two before it."},
                "window": {"type": "integer", "description": "Rolling window in games. Default 10."},
                "min_games": {"type": "integer", "description": "Minimum games played before a game is used. Default 5."},
                "drop_features": {"type": "array", "items": {"type": "string"},
                                  "description": "Feature columns to leave out of every model."},
            },
        },
    },
    {
        "name": "run_cross_validation",
        "description": "Expanding-window time-series cross-validation of every model.",
        "input_schema": {"type": "object", "properties": {"n_splits": {"type": "integer"}}},
    },
    {
        "name": "evaluate_holdout_season",
        "description": "Train on earlier seasons, test on the latest season; saves reports/calibration.png.",
        "input_schema": {"type": "object", "properties": {}},
    },
    {
        "name": "evaluate_spread_models",
        "description": ("Evaluate the point-spread models, which predict the home team's margin of victory "
                        "in points: time-series CV and a holdout on the latest season. Metrics: mean "
                        "absolute error (MAE) and RMSE in points, R², and how often the predicted margin "
                        "picks the right winner."),
        "input_schema": {"type": "object", "properties": {}},
    },
    {
        "name": "diagnose_data",
        "description": "Feature importance, correlated features, class balance and season drift.",
        "input_schema": {"type": "object", "properties": {}},
    },
    {
        "name": "run_experiment",
        "description": ("Rebuild features with different settings and compare them with the current setup "
                        "using paired time-series cross-validation (same games, same folds). Returns each "
                        "model's log loss change, folds won, a 95% confidence interval and a verdict. "
                        "Use to test data improvements."),
        "input_schema": {
            "type": "object",
            "properties": {
                "window": {"type": "integer", "description": "Rolling window in games."},
                "min_games": {"type": "integer", "description": "Minimum games played before a game is used."},
                "drop_features": {"type": "array", "items": {"type": "string"},
                                  "description": "Feature columns to remove."},
            },
        },
    },
    {
        "name": "get_schedule",
        "description": ("List the NBA games on a date: away and home team, tip-off time (ET), status, and "
                        "final score for finished games. Defaults to today. Use it to answer 'what games "
                        "are on' and to find the correct home team before predicting."),
        "input_schema": {"type": "object", "properties": {
            "game_date": {"type": "string", "description": "YYYY-MM-DD. Default: today."}}},
    },
    {
        "name": "predict_games_on_date",
        "description": ("Predict every game on the schedule for a date (default today): win probability, "
                        "favorite, predicted margin and back-to-backs. For past dates it also shows final "
                        "scores, whether the model was right, and its record that day."),
        "input_schema": {"type": "object", "properties": {
            "game_date": {"type": "string", "description": "YYYY-MM-DD. Default: today."},
            "model_name": {"type": "string"}}},
    },
    {
        "name": "predict_game",
        "description": ("Home-win probability for an upcoming game from each team's form before it. "
                        "Prefer passing game_date: rest days and back-to-backs are then computed from "
                        "each team's last game in the data. Only pass rest values if the user gives them."),
        "input_schema": {
            "type": "object",
            "properties": {
                "home_team": {"type": "string", "description": "Team abbreviation, e.g. 'LAL'."},
                "away_team": {"type": "string"},
                "game_date": {"type": "string", "description": "Date of the game, YYYY-MM-DD."},
                "home_rest": {"type": "integer",
                              "description": "Optional override: days since home team's last game (1 = back-to-back)."},
                "away_rest": {"type": "integer", "description": "Optional override, same as home_rest."},
                "model_name": {"type": "string", "description": "Default: logistic_regression."},
            },
            "required": ["home_team", "away_team"],
        },
    },
]

_CURRENT = data.season_for_date()
_START = int(_CURRENT[:4])
# The agent works with the season in progress plus the two before it.
DEFAULT_SEASONS = [f"{y}-{(y + 1) % 100:02d}" for y in range(_START - 2, _START + 1)]
# Evaluation defaults to the three most recent *completed* seasons.
COMPLETED_SEASONS = [f"{y}-{(y + 1) % 100:02d}" for y in range(_START - 3, _START)]


class Toolbox:
    """Holds loaded data and implements each tool."""

    def __init__(self, synthetic: bool = False):
        self.synthetic = synthetic
        self.games: pd.DataFrame | None = None
        self.feats: pd.DataFrame | None = None
        self.window = 10
        self.min_games = 5
        self.dropped: list[str] = []
        self._schedules: dict[str, pd.DataFrame] = {}
        self._fit_cache: dict = {}

    def _require(self):
        if self.feats is None:
            self.load_data()

    def _active(self, feats: pd.DataFrame, dropped: list[str]) -> pd.DataFrame:
        return feats.drop(columns=[c for c in dropped if c in feats.columns])

    def load_data(self, seasons: list[str] | None = None, window: int = 10, min_games: int = 5,
                  drop_features: list[str] | None = None) -> dict:
        seasons = seasons or DEFAULT_SEASONS
        self.games = (data.make_synthetic_games(seasons) if self.synthetic
                      else data.load_games(seasons))
        self.window, self.min_games = window, min_games
        # Rolling feature names include the window (R10_, R20_...), so match them to this window.
        self.dropped = [re.sub(r"R\d+_", f"R{window}_", c) for c in (drop_features or [])]
        self.feats = features.build_game_features(self.games, window, min_games)
        active = features.feature_columns(self._active(self.feats, self.dropped))
        return {"seasons": seasons, "synthetic_data": self.synthetic, "games_with_features": len(self.feats),
                "home_win_rate": round(self.feats["HOME_WIN"].mean(), 3),
                "window": window, "min_games": min_games, "dropped": self.dropped, "active_features": active}

    def run_cross_validation(self, n_splits: int = 5) -> dict:
        self._require()
        return model.cross_validate(self._active(self.feats, self.dropped), n_splits).round(4).to_dict("index")

    def evaluate_holdout_season(self) -> dict:
        self._require()
        table, info = model.holdout_season(self._active(self.feats, self.dropped))
        return {**info, "results": table.round(4).to_dict("index"), "calibration_plot": "reports/calibration.png"}

    def evaluate_spread_models(self) -> dict:
        self._require()
        feats = self._active(self.feats, self.dropped)
        cv = model.cross_validate_spread(feats)
        table, info = model.holdout_spread(feats)
        return {"cross_validation": cv[[c for c in cv.columns if c.endswith("_mean")]].round(3).to_dict("index"),
                "holdout": {**info, "results": table.round(3).to_dict("index")},
                "note": ("Errors are in points. The baseline predicts the average home margin every game. "
                         "test_margin_std is how much real margins vary, for scale.")}

    def diagnose_data(self) -> dict:
        self._require()
        return model.data_diagnostics(self._active(self.feats, self.dropped))

    def run_experiment(self, window: int | None = None, min_games: int | None = None,
                       drop_features: list[str] | None = None) -> dict:
        self._require()
        window, min_games = window or self.window, min_games or self.min_games
        # Rolling columns are named by window, so map dropped names onto the new window.
        dropped = [re.sub(r"R\d+_", f"R{window}_", c) for c in (drop_features or [])]
        trial_feats = features.build_game_features(self.games, window, min_games)
        compare = model.paired_cv_compare(self._active(self.feats, self.dropped),
                                          self._active(trial_feats, dropped))
        return {"current_settings": {"window": self.window, "min_games": self.min_games, "dropped": self.dropped},
                "trial_settings": {"window": window, "min_games": min_games, "dropped": dropped},
                "method": ("Paired time-series cross-validation: both setups are scored on the same games "
                           "and folds. improvement = current minus trial log loss (positive = trial better). "
                           "The 95% CI is a bootstrap over per-game differences. 'no clear difference' "
                           "means the CI includes zero."),
                "comparison": compare.round(4).to_dict("index")}

    # ---------------- schedule ----------------

    def _schedule(self, game_date: str) -> pd.DataFrame:
        """Schedule rows for the season containing game_date (cached per season)."""
        if self.synthetic:
            self._require()
            return data.schedule_from_games(self.games)
        season = data.season_for_date(game_date)
        if season not in self._schedules:
            self._schedules[season] = data.load_schedule(season)
        return self._schedules[season]

    def get_schedule(self, game_date: str | None = None) -> dict:
        game_date = game_date or pd.Timestamp.today().strftime("%Y-%m-%d")
        sched = self._schedule(game_date)
        day = sched[sched["GAME_DATE"] == game_date]
        out = {"date": game_date, "n_games": len(day),
               "games": [{"away": r.AWAY, "home": r.HOME, "time_et": r.TIME_ET, "status": r.STATUS,
                          **({"final_score": f"{r.AWAY} {int(r.AWAY_SCORE)} - {r.HOME} {int(r.HOME_SCORE)}"}
                             if r.STATUS == "final" else {})}
                         for r in day.itertuples()]}
        if day.empty:
            later = sched[sched["GAME_DATE"] > game_date]["GAME_DATE"]
            out["next_game_date"] = later.min() if not later.empty else None
        return out

    def _check_schedule(self, home: str, away: str, game_date: str) -> tuple[str, str, str | None, dict | None]:
        """Match a requested game to the schedule. Returns (home, away, note, scheduled_row)."""
        try:
            sched = self._schedule(game_date)
        except Exception as e:
            return home, away, f"Schedule unavailable ({type(e).__name__}); could not verify this game.", None
        day = sched[sched["GAME_DATE"] == game_date]
        same = day[(day["HOME"] == home) & (day["AWAY"] == away)]
        if not same.empty:
            return home, away, None, same.iloc[0].to_dict()
        flipped = day[(day["HOME"] == away) & (day["AWAY"] == home)]
        if not flipped.empty:
            return away, home, (f"The schedule shows {away} at home, so home and away were swapped: "
                                f"{home} at {away}."), flipped.iloc[0].to_dict()
        listed = ", ".join(f"{r.AWAY} at {r.HOME}" for r in day.itertuples()) or "none"
        return home, away, (f"{away} at {home} is not on the schedule for {game_date}. "
                            f"Games that day: {listed}. Treat this as a hypothetical matchup."), None

    # ---------------- predictions ----------------

    def _fitted(self, game_date: str | None, model_name: str):
        """Models trained only on games before game_date, cached so a slate of games trains once."""
        key = (game_date, model_name, self.window, self.min_games, tuple(self.dropped), len(self.feats))
        if key not in self._fit_cache:
            feats = self._active(self.feats, self.dropped)
            if game_date is not None:
                # Train only on earlier games, so past dates can be backtested without leakage.
                feats = feats[feats["GAME_DATE"] < pd.Timestamp(game_date)]
            spread_model, sigma = model.fit_final_spread(feats)
            self._fit_cache[key] = (model.fit_final(feats, model_name), spread_model, sigma,
                                    features.feature_columns(feats))
        return self._fit_cache[key]

    def _predict(self, home: str, away: str, game_date: str | None, home_rest: int | None,
                 away_rest: int | None, model_name: str) -> dict:
        clf, spread_model, sigma, cols = self._fitted(game_date, model_name)
        x, rest_info = features.matchup_features(self.games, home, away, home_rest, away_rest,
                                                 self.window, game_date)
        x = x[cols]
        p = float(clf.predict_proba(x)[0, 1])
        margin = float(spread_model.predict(x)[0])
        return {"home_team": home, "away_team": away, "game_date": game_date, "model": model_name,
                "home_win_probability": round(p, 3),
                "predicted_home_margin": round(margin, 1),
                "margin_typical_error_points": round(sigma, 1),
                "spread_implied_home_win_probability": round(model.margin_to_win_prob(margin, sigma), 3),
                "rest": rest_info, "inputs": x.round(3).iloc[0].to_dict()}

    def predict_game(self, home_team: str, away_team: str, game_date: str | None = None,
                     home_rest: int | None = None, away_rest: int | None = None,
                     model_name: str = "logistic_regression") -> dict:
        self._require()
        home, away, note = home_team.upper(), away_team.upper(), None
        if game_date is not None:
            home, away, note, _ = self._check_schedule(home, away, game_date)
        result = self._predict(home, away, game_date, home_rest, away_rest, model_name)
        if note:
            result["schedule_note"] = note
        return result

    def predict_games_on_date(self, game_date: str | None = None,
                              model_name: str = "logistic_regression") -> dict:
        """Predict every game on the schedule for a date. Finished games include the result."""
        self._require()
        game_date = game_date or pd.Timestamp.today().strftime("%Y-%m-%d")
        slate = self.get_schedule(game_date)
        preds, correct, finals = [], 0, 0
        for g in slate["games"]:
            try:
                r = self._predict(g["home"], g["away"], game_date, None, None, model_name)
            except ValueError as e:  # e.g. a team with no games loaded yet
                preds.append({"game": f"{g['away']} at {g['home']}", "error": str(e)})
                continue
            p, m = r["home_win_probability"], r["predicted_home_margin"]
            fav, pts = (g["home"], m) if m >= 0 else (g["away"], -m)
            row = {"game": f"{g['away']} at {g['home']}", "time_et": g["time_et"], "status": g["status"],
                   "home_win_probability": p, "favorite": g["home"] if p >= 0.5 else g["away"],
                   "predicted_margin": f"{fav} by {pts:.1f}",
                   "back_to_back": [t for side, t in (("home", g["home"]), ("away", g["away"]))
                                    if r["rest"][side]["back_to_back"]]}
            if g["status"] == "final":
                home_won = int(g["final_score"].split(" - ")[1].split()[-1]) > \
                           int(g["final_score"].split(" - ")[0].split()[-1])
                row["final_score"] = g["final_score"]
                row["model_correct"] = (p >= 0.5) == home_won
                finals += 1
                correct += int(row["model_correct"])
            preds.append(row)
        out = {"date": game_date, "n_games": len(preds), "predictions": preds}
        if finals:
            out["record_on_finished_games"] = f"{correct}/{finals}"
        if "next_game_date" in slate:
            out["next_game_date"] = slate["next_game_date"]
        return out

    def call(self, name: str, args: dict) -> str:
        try:
            result = getattr(self, name)(**args)
        except Exception as e:  # report tool errors back to the model
            result = {"error": f"{type(e).__name__}: {e}"}
        return json.dumps(result, default=str)


def run_agent(question: str, toolbox: Toolbox, history: list | None = None,
              model_id: str = DEFAULT_MODEL, verbose: bool = True,
              api_key: str | None = None, on_tool=None) -> tuple[str, list]:
    """Run one user turn through the tool-use loop. Returns (answer, updated history).

    api_key: use this key instead of the ANTHROPIC_API_KEY environment variable.
    on_tool: optional callback(name, input) called before each tool runs (used by the web app).
    """
    import anthropic

    client = anthropic.Anthropic(api_key=api_key) if api_key else anthropic.Anthropic()
    messages = (history or []) + [{"role": "user", "content": question}]
    while True:
        resp = client.messages.create(model=model_id, max_tokens=2000, system=SYSTEM_PROMPT.replace("{today}", pd.Timestamp.today().strftime("%Y-%m-%d")),
                                      tools=TOOLS, messages=messages)
        messages.append({"role": "assistant", "content": resp.content})
        if resp.stop_reason != "tool_use":
            answer = "".join(b.text for b in resp.content if b.type == "text")
            return answer, messages
        results = []
        for block in resp.content:
            if block.type == "tool_use":
                if verbose:
                    print(f"  [tool] {block.name}({json.dumps(block.input)})")
                if on_tool:
                    on_tool(block.name, block.input)
                results.append({"type": "tool_result", "tool_use_id": block.id,
                                "content": toolbox.call(block.name, block.input)})
        messages.append({"role": "user", "content": results})