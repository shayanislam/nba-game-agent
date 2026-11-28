# NBA Game Agent

An AI agent that predicts NBA game outcomes by calling a real machine learning
pipeline as tools. It pulls game data from the NBA stats API, engineers pre-game
features, evaluates models with time-aware validation, tests its own ideas for
improving the training data, and explains each prediction along with its uncertainty.

## Why this project

Sports data makes it easy to fool yourself. A random train/test split lets a model
"see the future," and raw accuracy hides poorly calibrated probabilities. This project
is built around avoiding both:

- **No leakage:** every feature is computed from games played *before* tip-off
  (verified by a test in `tests/test_pipeline.py`).
- **Time-aware evaluation:** expanding-window time-series cross-validation, plus a
  holdout where models train on earlier seasons and are tested on an unseen season.
- **Honest metrics:** log loss, Brier score, AUC and a calibration plot, always
  compared against a baseline that simply predicts the home team's historical win rate.

## How it works

| Step | File | What happens |
|---|---|---|
| Data | `nba_agent/data.py` | Pulls regular-season team game logs with [`nba_api`](https://github.com/swar/nba_api), cached as CSV |
| Features | `nba_agent/features.py` | Rolling form over the last 10 games (points, points allowed, +/-, shooting, turnovers, rebounds, assists, wins), season win %, an Elo rating that accounts for strength of schedule, rest days and back-to-backs, as home-minus-away differences |
| Models | `nba_agent/model.py` | Baseline, logistic regression, random forest and XGBoost; time-series CV, season holdout, permutation importance, calibration plot |
| Agent | `nba_agent/agent.py` | LLM with tool calling (Claude API). Tools: `load_data`, `run_cross_validation`, `evaluate_holdout_season`, `diagnose_data`, `run_experiment`, `predict_game` |

The agent never invents numbers. It answers by calling tools, and its
`run_experiment` tool lets it test data changes (rolling window size, minimum games
played, dropping features) against the current setup before recommending them.

## Results

Holdout: trained on the 2022-23 and 2023-24 seasons (2,300 games), tested on the
unseen 2024-25 season (1,148 games).

| Model | Accuracy | Log loss | Brier | AUC |
|---|---|---|---|---|
| Baseline (home win rate) | 0.550 | 0.688 | 0.248 | 0.500 |
| **Logistic regression** | **0.670** | **0.600** | **0.207** | **0.733** |
| Random forest | 0.661 | 0.610 | 0.211 | 0.723 |
| XGBoost | 0.653 | 0.621 | 0.216 | 0.712 |

Time-series cross-validation gave the same ranking (logistic regression: 0.655
accuracy, 0.615 log loss, 0.714 AUC).

**Key findings**
- The best model beats the home-court baseline by about 12 points of accuracy,
  in line with published NBA prediction models.
- The simplest model performed best. With noisy outcomes and a few thousand games,
  the tree models gained nothing from their extra flexibility.
- Elo rating was by far the strongest predictor, followed by recent form
  (last-10 wins) and season win %. A back-to-back for either team was a measurable
  disadvantage.

### Calibration

![Calibration](images/calibration.png)

All three models are well calibrated on the unseen 2024-25 season: predicted
probabilities closely match observed home-win rates, and no model makes extreme
predictions, which is appropriate for a sport with frequent upsets.

### Agent-driven data experiments

Asked how to improve the training data, the agent diagnosed feature importance and
correlations, then ran 8 experiments (rolling windows of 5 to 30 games, minimum games
played, dropping low-value features). The best holdout result, a 20-game window with
5 features dropped, looked like an improvement. The agent then checked it with
time-series cross-validation and found the gain (about 0.004 log loss) was well within
fold-to-fold noise (±0.02 to 0.05).

**Conclusion:** the simpler 9-feature setup performs as well as the original 14
features, but is not measurably better. Choosing a winner on the same data used to test
it can overstate an improvement, so every apparent gain should be confirmed with
cross-validation.

Based on that finding, `run_experiment` now uses **paired time-series
cross-validation**: the current and trial setups are scored on the same games and the
same folds, so any difference comes from the features alone. For each model it reports
the log loss change, how many folds the trial won, and a 95% bootstrap confidence
interval over per-game differences. The agent only calls a change an improvement when
that interval excludes zero.

## Web app

`app.py` is a Streamlit web app with four tabs:

- **Predict a game:** pick two teams and a date to get win probabilities, each team's Elo,
  rest and back-to-back status, and a chart of the factors that drove the prediction.
- **Model performance:** results on the held-out season and the calibration plot.
- **Ask the agent:** chat with the agent using your own Anthropic API key (never stored).
- **How it works:** a short write-up of the pipeline.

Run it locally:

```bash
streamlit run app.py
```

### Deploying it (free)

1. Download the data and commit it, since NBA.com often blocks cloud servers:
   `python main.py update --seasons 2024-25 2025-26 2026-27`, then commit the `data/` folder.
2. Go to [share.streamlit.io](https://share.streamlit.io), sign in with GitHub, click
   **Create app**, pick this repo, and set the main file to `app.py`.
3. To show new games later, run `python main.py update` again and push. The app redeploys
   automatically.

## Setup

```bash
pip install -r requirements.txt
```

Run the full pipeline (no API key needed):

```bash
python main.py evaluate
```

Chat with the agent:

```bash
# macOS / Linux
export ANTHROPIC_API_KEY=your-key
# Windows PowerShell
$env:ANTHROPIC_API_KEY="your-key"

python main.py agent
```

Example questions:
- "Evaluate the models. Which one should I trust?"
- "How could the training data be improved? Test your ideas."
- "Load the 2024-25, 2025-26 and 2026-27 seasons, then predict LAL at SAS on November 27."

To predict current games, load the current season so each team's form is up to date.
Given a game date, the agent works out each team's rest and back-to-backs from its last
game in the data (rest counts days between games, so 1 means a back-to-back). You can
still give rest days yourself to override this. It also warns when the data looks stale,
for example if the current season isn't loaded. Predictions for past dates train only on
earlier games, so they can be used for backtesting without leakage.

`--synthetic` runs everything on generated fake data, for testing without network
access. Never report results from synthetic data.

## Tests

```bash
python -m pytest tests/
```

## Elo ratings

Each team carries an Elo rating that updates after every game: wins against strong teams
and wins by larger margins move it more, and ratings regress 25% toward the average
between seasons (following FiveThirtyEight's NBA method). Unlike win %, Elo accounts for
strength of schedule. Ratings are computed before each game, so they never leak a
game's own result.

**Result:** Elo became the most important feature, largely taking over from season
win %. A paired time-series cross-validation (same games, same folds) showed that
removing it makes predictions worse:

| Model | Log loss with Elo | Without Elo | 95% CI of the difference | Verdict |
|---|---|---|---|---|
| Logistic regression | 0.6153 | 0.6202 | −0.0099 to −0.0003 | Elo helps |
| Random forest | 0.6230 | 0.6311 | −0.0113 to −0.0050 | Elo helps |
| XGBoost | 0.6406 | 0.6464 | −0.0126 to +0.0010 | Inconclusive |

The gain is modest (about 0.005 log loss for the prediction model, whose interval only
just excludes zero), but Elo is the first change to pass the paired test, after the
window-size and feature-drop experiments showed no clear difference.

## Limitations

- No injury, lineup or betting-line data, which are among the strongest real predictors.
- Rolling averages reset each season, so the first few games of each season are dropped,
  and early-season predictions rest on few games.
- Single NBA games are noisy. Even a 65% favorite loses about one game in three.