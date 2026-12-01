"""Command-line entry point.

  python main.py evaluate              # run the full pipeline, no LLM needed
  python main.py agent                 # chat with the agent (needs ANTHROPIC_API_KEY)
  python main.py update                # re-download the seasons into data/ (for the web app)
  add --synthetic to either to test offline with fake data
"""
import argparse

import pandas as pd

from nba_agent import data
from nba_agent.agent import COMPLETED_SEASONS, DEFAULT_SEASONS, Toolbox, run_agent

pd.set_option("display.width", 160)
pd.set_option("display.max_columns", None)


def evaluate(tb: Toolbox, seasons):
    info = tb.load_data(seasons)
    print(f"Loaded {info['games_with_features']} games (synthetic={info['synthetic_data']}), "
          f"home win rate {info['home_win_rate']}\n")
    print("Time-series cross-validation (mean over folds):")
    cv = pd.DataFrame(tb.run_cross_validation()).T
    print(cv[[c for c in cv.columns if c.endswith("_mean")]].round(4), "\n")
    hold = tb.evaluate_holdout_season()
    print(f"Holdout: train {hold['n_train']} games, test {hold['n_test']} games ({hold['test_season']})")
    print(pd.DataFrame(hold["results"]).T.round(4), "\n")
    diag = tb.diagnose_data()
    print("Top features by permutation importance (log loss):")
    for k, v in list(diag["permutation_importance_logloss"].items())[:6]:
        print(f"  {k:28s} {v:.4f}")
    print(f"\nCalibration plot saved to {hold['calibration_plot']}")
    spread = tb.evaluate_spread_models()
    print("\nPoint-spread models (predicting home margin of victory, in points)")
    print("Time-series cross-validation (mean over folds):")
    print(pd.DataFrame(spread["cross_validation"]).T.round(3), "\n")
    h = spread["holdout"]
    print(f"Holdout ({h['test_season']}, real margins vary by about {h['test_margin_std']} points):")
    print(pd.DataFrame(h["results"]).T.round(3))


def chat(tb: Toolbox):
    print("NBA agent ready. Ask a question, or 'quit'.")
    history = []
    while True:
        q = input("\nYou: ").strip()
        if q.lower() in {"quit", "exit", ""}:
            break
        answer, history = run_agent(q, tb, history)
        print(f"\nAgent: {answer}")


def update(seasons):
    """Refresh the cached CSVs. Run locally, then commit data/ so the web app gets new games."""
    games = data.load_games(seasons, refresh=True)
    for season in seasons:
        data.load_schedule(season, refresh=True)
    print(f"Saved {len(games) // 2} games through {games['GAME_DATE'].max().date()} "
          f"and schedules for seasons {', '.join(seasons)} in data/")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("command", choices=["evaluate", "agent", "update"])
    ap.add_argument("--synthetic", action="store_true", help="use fake data (offline testing only)")
    ap.add_argument("--seasons", nargs="+", default=None,
                    help="default: last 3 completed seasons for evaluate, current + 2 previous otherwise")
    args = ap.parse_args()
    if args.command == "update":
        update(args.seasons or DEFAULT_SEASONS)
    else:
        tb = Toolbox(synthetic=args.synthetic)
        evaluate(tb, args.seasons or COMPLETED_SEASONS) if args.command == "evaluate" else chat(tb)