# NBA Props

NBA Props is a computer program that studies basketball players and tells you how likely they are to reach certain numbers in tonight's games, such as how many points, rebounds, or assists they will get. It then compares its answers with the prices that betting websites are offering, and shows you which ones look worth a closer look.

This document explains everything the project contains and how it works. It uses plain words and avoids technical terms, so anyone can follow it.

---

## The Big Idea

A friend who watches every NBA game and writes everything down in a giant notebook. Before tonight's games, you ask him: "How many points will this player score?"

A careless friend would just say "about 25." A careful friend would think about much more:

- How many points does this player usually score in each minute he plays?
- How many minutes will he play tonight?
- Is he even going to play? Is he on the injury list?
- Are his teammates missing? If the team's best scorers are out, he might take more shots.
- Is the other team good at stopping people from scoring?
- What do the betting websites think?

Then the careful friend would not give one number. He would say: "Most likely he scores around 25, but there is a small chance of a very bad night with 10, and a small chance of a huge night with 40."

NBA Props is that careful friend. It gives you the full range of what could happen, with a chance for each outcome, and it keeps track of whether it was honest about those chances.

---

## A Few Words Explained First

You will see these words often, so here is what they mean.

- **Prop (short for proposition):** A bet on one player's number in one game. For example, "Will this player score more than 24.5 points?"
- **Line:** The number a betting website picks to split the outcomes in two. If the line is 24.5 points, then 25 or more is the "Over" and 24 or fewer is the "Under." The half point (the .5) makes sure there is never a tie.
- **Over and Under:** The two sides of a line. Over means more than the line. Under means less than the line.
- **Price (also called odds):** How much you would get back if you win. A price of 2.00 means you get back double your stake. A price of 1.50 means you get back one and a half times your stake.
- **Bookmaker:** The company that sets the lines and prices. This project looks at two of them, DraftKings and FanDuel.
- **PRA:** Points plus Rebounds plus Assists added together into one number. Some bets are on this combined number.
- **Safety ladder:** A list of lines for one player, from very safe to very risky, with the chance of each. You will find a full explanation further down.

---

## What Does the Project Produce?

For every player in tonight's games, the project works out:

1. **A full range of results** for points, rebounds, assists, and combined numbers (points plus rebounds, points plus assists, assists plus rebounds, and all three added together).
2. **A chance for any line.** If you ask "What is the chance he scores more than 22.5 points?", it can answer. If you ask about 26.5, it can answer that too.
3. **A fair price.** If the chance is 50 percent, the fair price is 2.00. The project tells you the lowest price that would still be worth taking, after leaving some room for error.
4. **A comparison with the bookmakers.** It shows what the bookmakers seem to believe, and how far apart the two opinions are.

For every game, it also works out:

- The expected score of each team.
- The expected winning margin and the expected total points.
- A chance for each team to win.
- A "safest builder" bundle for the game, which is a group of events that are likely to all happen together.
- A ladder of safe lines for each team's total points.

Two web pages show all of this. `index.html` shows the games, the bundles, and the team totals. `shortlist.html` shows the daily card of picks and the running record.

---

## How the Project Thinks, Step by Step

The project works like an assembly line. Each step makes something, and the next step uses it. Here is the whole line, in order.

### Step 1: Collect the facts

The project downloads box scores (the table of numbers every player had in each game), the game schedule, and the injury list from ESPN, a free public sports website. It saves everything in simple spreadsheet files inside the `data` folder.

It does not keep a database anywhere else. The files in the `data` folder are the memory of the project. Each time the project runs, it reads those files, adds new information, and saves them again.

When something goes wrong while downloading, the project does not hide it. It writes the problem into a health file and makes the run show up as failed, so you always know.

### Step 2: Read the official injury report

The NBA publishes an official injury report as a PDF document several times a day. It lists each player with one of five labels: Out, Doubtful, Questionable, Probable, or Available. ESPN only has two labels, so the official report gives much more detail.

The project reads these PDFs and keeps a history of every status change. Over time, this history allows something very useful: the project can measure how often players with each label really play. This is what it found:

| Official label | How often the player actually played |
|---|---|
| Out | about 1 in 100 |
| Doubtful | about 3 in 100 |
| Questionable | about 57 in 100 |
| Probable | about 94 in 100 |
| Available | about 76 in 100 |

It is a surprise that "Available" is only about 76 percent. The reason is that the report is often written a long time before the game, and plans change. The project uses the measured numbers instead of the number the label suggests.

### Step 3: Work out who really shows up

Many people assume that a player who is not on the injury report will play. The project checked three seasons of games and found that this is often wrong. A player who is not on the report still sits out some games, for rest or for coaching choices.

The project measured how often such players appear, by how many minutes they usually play:

| How many minutes the player usually plays | How often he appears when not on the report |
|---|---|
| 20 minutes or more | about 89 in 100 |
| 14 to 20 minutes | about 82 in 100 |
| 8 to 14 minutes | about 63 in 100 |
| Under 8 minutes | about 41 in 100 |

These numbers are saved and used so that players who are not guaranteed to play are not treated as if they were.

### Step 4: Give every player a "per-minute" score

The project looks at how much each player produces in every minute on the court. A star who scores 30 points in 36 minutes and a bench player who scores 8 points in 12 minutes can then be compared fairly, because both are measured per minute.

The way it builds this number is careful:

- It mixes together this season and the last two seasons. Older seasons get less weight.
- It gives a little extra weight to the last 10 games, because a player's current form matters.
- When a player has played very few minutes, the number could be unreliable. In that case the project pulls it toward the average for players like him, so a lucky game does not fool it.

It tests which method works best by pretending to be in the past. For every game of the 2025-26 season, it predicts using only what was known before that game, then checks the answer. It picks the simplest method that does well.

### Step 5: Guess how many minutes each player will play

More minutes mean more points, so this is one of the most important guesses. The project predicts minutes using:

- How many minutes the player played recently, over several different windows.
- How often he starts the game.
- Whether he is playing at home.
- Which of his teammates are out, because when important players are missing, the others usually play more.
- How many minutes the missing players normally play.
- Whether it is a playoff game.

It does not only predict one number. It also predicts how wide the range is, because some players have steady minutes and others have wild swings.

The project tested this guess on 15,243 player-games. Its average miss was about 4.9 minutes, compared with about 5.0 minutes for the best simple method (a running average of recent games). That may sound like a tiny gain, but the test shows it is real and not luck. The project also checked which ingredients were useful and dropped the ones that did not help.

### Step 6: Measure how hard each defense is

Some teams are very good at stopping players from scoring. Others are easy to score against. The project measures this for all 30 teams in a clever way:

For every past game, it compares what a player actually did with what his own per-minute score said he should have done in the minutes he played. It then adds up the gaps for each opponent. If players keep scoring less than expected against a team, that team is a strong defense. If players keep scoring more than expected, that team is a weak defense.

Because each player is compared with his own normal level, a team is not unfairly marked as bad just because it happened to play only stars.

The result is a percentage for each team, for points, rebounds, and assists. For example, a team might be +5 percent for points, meaning players score about 5 percent more against them. The project also:

- Pulls the number back toward zero when a team has played few games, so it does not overreact.
- Gives more weight to recent games.
- Blends in last season's numbers to help in the early weeks of a season.

The project only uses this defense measurement because the test showed it clearly helps. On the games it was checked on, it improved the points guess by about 1.3 percent. The project turns it on only when the test says so.

### Step 7: Play each game thousands of times in its head

This is the main step. For every player in every game, the project runs a pretend game 20,000 times. Each pretend game follows these steps:

1. It picks a number of minutes, using the range from Step 5.
2. It picks the points, rebounds, and assists, based on the per-minute scores from Step 4, adjusted for the opponent's defense from Step 6.
3. The numbers are allowed to be uneven, as in real life. Some nights a player has far more or far less than his average.

Two more details make it more realistic:

- **Points depend on minutes in a special way.** When a player plays far fewer minutes than expected, because of an early exit or a game that was decided early, he usually also produces less per minute. The project learned this from past games and uses it for points.
- **A few nights are "zero-point" nights.** A very small share of games are ones where a player scores nothing at all, for example after an early injury. The project measured this at about 1.5 percent of games and allows for it.

Points, rebounds, and assists share the same pretend minutes. This is what links them together. A player who plays a lot of minutes tends to have more of all three, so a player who has a big points night is also somewhat more likely to have a big rebounds night. The project checked that this link is strong enough and that almost no connection is left over.

After 20,000 pretend games, the project simply counts. If the player scored more than 24.5 points in 8,000 of the 20,000 pretend games, the chance of the Over is 40 percent.

One important rule: all the chances are given "if the player plays." Bookmakers normally cancel a bet if the player does not play at all, so mixing the chance of not playing into the numbers would be misleading. The chance of playing is shown next to the numbers instead.

### Step 8: Adjust when teammates are missing

The project noticed something while testing. When a team had all its regular players, the pretend games gave points that were about 5 percent too high. When a team was missing a lot of its scorers, the players who remained scored about 13 percent more than the project predicted.

So there is a small correction. It measures how many points per game the team is missing, by adding up the usual points of every regular player (anyone who plays 18 or more minutes) multiplied by the chance he does not play. The more points are missing, the more the remaining players' projections go up. In testing, this correction made the guess better by a clear margin.

### Step 9: Collect the real prices from the bookmakers

The project asks a free service called PropLine for the real lines and prices from DraftKings and FanDuel. It collects points and PRA lines for every player, plus rebounds, assists, and the other combined numbers when they are available. It asks once per game and remembers the answers it already has, so it stays inside the free limit of 1,000 requests a day.

You need a free key for this service. See the setup part below.

It also collects the bookmakers' own opinion of each game, meaning the total points, the point spread (how many points the favorite is expected to win by), and the moneyline (who will win). This is used in the game model.

Every price the project sees is saved with the time it was seen and with what the project itself believed at that moment. This growing history is used later to check how honest the project is.

### Step 10: Remove the bookmaker's cut

The prices include the bookmaker's profit. When both sides of a bet are priced at 1.91, the real chances are 50 percent each, not 52 percent each. The project removes the bookmaker's cut using a careful method (called de-vigging) to find out what the bookmaker truly believes. It does this so that it compares like with like.

### Step 11: Correct the project's own overconfidence

This step is what makes the numbers honest.

Early on, the project's pretend games were sometimes too sure of themselves. When it said "36 percent chance of Over," the Over actually happened about 46 percent of the time. When it said "63 percent," the Over happened only 51 percent of the time. In plain words, its extreme numbers were too extreme.

The project now measures this on real bookmaker lines, using real results, and builds a correction. It also works out how much to trust itself and how much to trust the bookmaker's price. At the time this was written, the best mix it found was about 27 percent project and 73 percent bookmaker.

The correction has a safety rule. A fancier correction is only used when it clearly beats a simpler one on games it has not seen. When there are not enough lines yet to be sure, the project falls back to the simple mix of its own number and the bookmaker's number. This is the mode it is in at the moment, because the line history is still growing.

When a bookmaker has not priced a line at all, for example an alternate line that exists only at your own bookmaker, the correction works alone.

### Step 12: Build the safety ladder

This is the part many people find most useful. It answers a question like this: "I want to be 90 percent sure. Which line should I pick for this player, and what price do I need?"

For each player and each kind of number, the project looks at its list of chances and finds the tightest line that is still safe enough, at several levels: 75, 85, 90, 95, and 98 percent. "Tightest" means the line closest to the player's average that still clears the safety level. A tighter line pays a better price, so the project finds the best price you can get at each level of safety.

For example, for a player who averages 25 points:

- A 75 percent safe Over might be 21.5 points.
- A 90 percent safe Over might be 17.5 points.
- A 98 percent safe Over might be 12.5 points.

The same is done for Unders, which are lines above the average.

Each row in the ladder (saved in `data/alt_lines.csv`) shows:

| Column | What it means |
|---|---|
| line | The tightest line that still clears the chosen safety level |
| our_p | The project's corrected chance for that side |
| fair_price | One divided by the chance. The price at which you would break even over time |
| min_price | The lowest price that is still worth taking, after leaving room for error (the default is a 2 percent edge) |
| book_price | The price the bookmaker has at exactly that line, when the project knows it |
| edge | How much the price beats the project's chance, at the bookmaker's real price |

How to use it: find your player, choose your safety level (90 percent is a sensible start), look at the line, and check your bookmaker's price. If the price is at or above `min_price`, it passes the project's test. If the project has no price for that line, the number is only the project's own opinion, and you compare it with whatever your bookmaker offers.

The ladder skips players who are not likely enough to play (below about 75 percent), players who play very few minutes, and numbers where the average is too small to be worth a ladder.

### Step 13: Build the daily card

The card is a short list of the best plays of the day. It has two lists made from the same corrected chances:

- **The value list.** For each player and each kind of number, the one line with the best advantage over the price on offer. The advantage is how much the corrected chance beats the price after the bookmaker's cut.
- **The safe list.** For each player and kind of number, the tightest line at a chosen safety level (88 percent by default), which is the best-paying bet that is still very likely to happen.

Every row shows the project's chance, the bookmaker's chance, the corrected chance actually used, the price, and what is left of the edge. The project does not tell you what to bet. It gives you the evidence, and you decide.

### Step 14: Model the whole game

On top of the player work, there is a separate game model. It works with teams.

It gives each team a rating for scoring and defending, and from these it works out the expected score of each team, the expected winning margin, the expected total points, and the chance of each team winning. It then blends its own opinion with the bookmakers' game total and spread, using about 35 percent of its own view and 65 percent of the market. The model knows about the bookmakers' view because that view includes information on lineups and rest, which team ratings cannot see.

It then plays each game thousands of times too, using the player projections together, to find the group of events that are most likely to all happen together. This is the "safest builder" for a game. It chooses at least a few player events and at most a few team events, and it never includes two events that are the same thing in different words. For each event it also shows what the chance of the whole group would be if that one event were left out, so you can see which events are pulling their weight.

For the bundle, the project counts how many of its pretend games had every event happen together. It does not multiply the separate chances, because events in the same game are connected. If a team scores a lot, its star probably scores a lot too, and multiplying would count that twice.

### Step 15: Team total points

This step gives a second opinion on how many points each team will score, and a ladder of safe lines for team totals.

The game model is based on team ratings over a long period, so it cannot react when a team's top scorer is ruled out an hour before the game. So this step adds a second number built from the bottom up: it adds together the projections of every player on the team, each weighted by his chance of showing up. If a star is out, this number drops, and the difference between the two numbers warns you that something has changed.

The step also saves every game line it sees into a history file. After a couple of hundred games, this history will make it possible to check how good the team totals really are. Until then, the team total ladder is based on the ratings model alone and has not been checked against real closing lines.

### Step 16: Check the results and keep a record

After the games finish, the project grades itself in two ways.

**Grading the numbers.** For each player and each kind of number, it takes the last price it saw before the game started (the closest thing to the "closing line") and checks what happened. It measures how often the Over won, how good the project's chances were, how good the bookmaker's chances were, and how good the best mix of the two was. It also checks what would have happened if you had bet on the sides the project liked.

**Grading the daily card.** When the card is made by a manual run, the picks are frozen into a log file, `data/picks_log.csv`, so nobody can change them later. Picks also freeze on their own once their game starts. After the games, the project grades each frozen pick and keeps a running record in `data/shortlist_grade.json`, with the win rate, the break-even rate for the prices taken, and the profit or loss.

Scheduled runs never freeze picks. Only a manual run does. This is on purpose, so that you choose when to lock the card.

---

## How Good Is It? An Honest Answer

The project is built to be honest, so here is the plain truth.

**What it does well.** On the 15,243 player-games checked, the project's guesses for points came out better than simple methods. The average miss on points was about 4.5 points, against about 4.7 for a player's last 10 games and about 4.8 for a player's season average. The test shows these gaps are real and not luck. The same is true for minutes and for the combined points, rebounds and assists number. The chances it gives for different lines were well matched to what really happened in the middle of the range, though somewhat off at the edges, which is why the correction exists.

**What it does not do.** It does not beat the bookmakers at guessing the numbers. On the 7,884 real closing lines graded so far, the project's own chances scored slightly worse than the bookmakers' chances (0.697 against 0.690, where lower is better). The best result came from mixing the two, giving the project about 30 percent of the weight. The project's value comes from the calibrated difference between its numbers and the prices on offer, not from being smarter than the market.

**The live record.** At the time this was written, the daily card had 93 graded bets. It won 50 and lost 43, a win rate of about 54 percent. The break-even rate for the prices taken was about 54 percent, and the result was a loss of about 0.4 of one unit. That is, in effect, break-even. With so few bets, this says almost nothing yet, as the range of results that could be luck is wide (from about 44 percent to 64 percent). The project says that a record needs at least 250 bets before it means anything, and the grading file says so as well.

**The team model.** Tested on 711 games, the model's average miss on the winning margin was about 15.2 points, almost the same as the simple baseline (15.25). Its win chances were mostly well matched to reality, except that it was somewhat too unsure about strong favorites and too hopeful for underdogs in the low ranges.

---

## How It Runs by Itself

The project uses GitHub's built-in helpers, called workflows, which run on a timer on a free computer in the cloud. Each one is a list of jobs. Here are all of them.

| Workflow | When it runs | What it does |
|---|---|---|
| Daily data update | Twice a day, at 07:20 and 12:20 UTC | Does everything: new box scores, injuries, projections, bookmaker lines, the card, and grading. A manual run also freezes the next slate's picks. |
| Pre-game refresh | Three times each evening (21:05, 23:20, and 00:20 UTC), about two hours before each group of games | Re-reads the injury report and starting news, gets fresh prices, remakes the projections and the safety ladder, and rebuilds the card. This is needed because the morning run cannot know tonight's news. |
| Smoke test | Every day at 14:00 UTC | Checks that every outside website the project depends on is still working. |
| Fetch sportsbook lines | By hand | Gets the current lines from DraftKings and FanDuel. |
| Rates backtest and re-tune | By hand | Tests and refreshes the per-minute scores. |
| Minutes backtest and re-fit | By hand | Tests and refreshes the minutes model. |
| Defense backtest and projection | By hand | Tests and refreshes the defense measurements, then remakes the projections. |
| Simulation backtest and projection | By hand | Tests the pretend-game method, then makes new projections. |
| Team model backtest | By hand | Tests the team and game model. |
| Backfill box scores | By hand | Downloads old box scores for a range of dates. Safe to run again, since games already saved are skipped. |
| Injury reports backfill | By hand | Downloads old official injury report PDFs and measures how often players with each status play. Safe to run again. |
| Shot zones fetch | By hand | Downloads play-by-play for every game and counts shots by area of the court. The first run can take up to two hours, and it can be run again to continue. |
| Shot zones probe | By hand | A quick test that the play-by-play data has shot positions. |

Only one job is allowed to save changes to the project at a time, so two jobs can never overwrite each other's work. Every step in the daily run keeps going even when an earlier one failed, so one broken source does not stop the rest, but the run still shows as failed so that you can see the problem.

---

## What Is Inside the Project

### Folders

| Folder | What is in it |
|---|---|
| `scripts/` | All the programs. Each one does one job in the assembly line. |
| `data/` | The memory of the project. Box scores, schedules, injuries, projections, lines, ladders, picks, records, and the test results. |
| `tests/` | Small checks that make sure the important maths still works. |
| `.github/workflows/` | The timers and jobs that make everything run by itself. |

### The programs in `scripts/`

| Program | What it does |
|---|---|
| `update_data.py` | Downloads box scores, the schedule, and injuries from ESPN. |
| `injury_report.py` | Reads the official NBA injury report PDFs and measures how often players with each status play. |
| `calibrate.py` | Learns how honest the project's chances are, and how often players off the injury report still appear. |
| `baseline_rates.py` | Works out each player's points, rebounds, and assists per minute. |
| `minutes_model.py` | Guesses how many minutes each player will play, and the range. |
| `defense_effects.py` | Measures how much easier or harder each team makes it to score, rebound, and assist. |
| `simulate_props.py` | Plays each player-game 20,000 times to build the full range of results. |
| `absence_adjust.py` | Raises or lowers projections depending on how much scoring the team is missing. |
| `lines.py` | Gets the player lines and prices from DraftKings and FanDuel. |
| `game_lines.py` | Gets the bookmakers' game totals, spreads, and moneylines. |
| `grade_lines.py` | Grades the project against real results and real bookmaker lines. Also holds the shared tools for matching names, converting prices, and removing the bookmaker's cut. |
| `alt_lines.py` | Builds the safety ladder. |
| `team_totals.py` | Builds the team total second opinion and ladder. |
| `game_model.py` | Models whole games, win chances, and the safest bundles. |
| `shortlist.py` | Builds, freezes, and grades the daily card. |
| `form.py` | Lists each player's last five games for the page. |
| `team_context.py` | Collects team form, ratings, schedule strength, rest, and who is out. |
| `player_context.py` | Marks whether a player is a starter, and shows how he did in his last meetings with tonight's opponent. |
| `pickswise.py` | Reads the free picks on pickswise.com/nba/picks, matches each to its game, and saves the pick plus Pickswise's short summary for the page. |
| `shot_zones.py` | Counts the shots each player takes and makes from each area of the court. |
| `zones_probe.py` | A quick test of the shot-position data. |
| `smoke_test.py` | Checks that the outside websites still work. |

### The important files in `data/`

| File | What it is |
|---|---|
| `player_games.csv` | Every player's box score, game by game. The biggest file and the base of everything. |
| `schedule.csv` | The upcoming games. |
| `injuries_latest.csv` and `injuries_official_latest.csv` | The newest injury information from ESPN and from the official report. |
| `play_probs.json` | How often players with each official status really play. |
| `appear_rates.json` | How often players not on the report still appear. |
| `player_rates.csv` | Each player's per-minute scores. |
| `minutes_projection.csv` | The guessed minutes for each player in each upcoming game. |
| `defense_effects.csv` | How tough each team is to score against. |
| `projections.csv` and `projections_latest.json` | The full range of results for each player in each game. |
| `lines_latest.json` and `lines_history.csv` | The newest bookmaker lines, and every line the project has ever seen. |
| `calibration.json` | The correction that makes the project's chances honest. |
| `alt_lines.csv` and `alt_lines_latest.json` | The safety ladder. |
| `games_latest.json` | The game model results and safest bundles. |
| `team_totals_latest.json` | The team totals and their ladders. |
| `shortlist_latest.json` | The daily card. |
| `picks_log.csv` | Every frozen pick. |
| `shortlist_grade.json` | The running record of the card. |
| `lines_grade.json` | How good the project's chances are against real results. |
| `sim_backtest.json`, `rates_backtest.json`, `minutes_backtest.json`, `defense_backtest.json`, `team_backtest.json` | The results of replaying old games to test each part. |
| `shot_zones.csv` | Shots by court area. It is collected but not used by any model yet. |
| `health.json` and other `*_health.json` files | Notes on what went wrong, if anything, in the last run of each step. |

---

## How to Run It Yourself

You need Python on your computer. Open a terminal inside the project folder and follow these steps.

**1. Install the tools it needs.**

```bash
pip install -r requirements.txt
```

**2. Get a free PropLine key.** Sign up at prop-line.com for the free plan. Then give the key to the project:

- On your own computer, set an environment variable named `PROPLINE_API_KEY` to your key.
- On GitHub, go to your repository, open Settings, then Secrets and variables, then Actions, and add a secret named `PROPLINE_API_KEY`.

Without a key, the project still builds projections, but it cannot get bookmaker prices, so the ladder and the card will have nothing to compare against.

**3. Run the assembly line in order.** All of these are run from the project's main folder:

```bash
python scripts/update_data.py --mode daily
python scripts/injury_report.py --mode fetch
python scripts/calibrate.py
python scripts/baseline_rates.py --mode estimate
python scripts/minutes_model.py --mode project
python scripts/defense_effects.py --mode estimate
python scripts/simulate_props.py --mode project
python scripts/lines.py
python scripts/grade_lines.py
python scripts/calibrate.py
python scripts/alt_lines.py
python scripts/team_totals.py
python scripts/game_model.py project
python scripts/shortlist.py
python scripts/shortlist.py --grade
```

The GitHub workflows run this whole line for you, so you only need to do it by hand if you want to run it on your own computer.

**4. Look at the results.** Open `index.html` and `shortlist.html` in a web browser. If the pages cannot read the data files when opened directly from your computer, run `python -m http.server` in the project folder and open `http://localhost:8000` instead.

**5. Test the models (slow, run only when you change something).**

```bash
python scripts/baseline_rates.py --mode backtest
python scripts/minutes_model.py --mode backtest
python scripts/defense_effects.py --mode both
python scripts/simulate_props.py --mode backtest
python scripts/game_model.py backtest
python scripts/team_totals.py --grade
```

The last one only becomes meaningful after a few weeks of recorded game lines.

**6. Run the safety checks.**

```bash
python -m pytest tests -q
```

These checks make sure that the price conversions, the bookmaker-cut removal, the ladder logic, and the correction maths all behave as they should.

---

## Where Does the Information Come From?

| Source | What it gives the project |
|---|---|
| ESPN (public, unofficial) | Box scores, the schedule, injuries, and play-by-play for shot areas. Because it is unofficial, it can change without warning. |
| Official NBA injury report | The five-level injury status for every player, published as PDF files. |
| PropLine (free plan) | Player lines and prices from DraftKings and FanDuel, and game totals, spreads, and moneylines. The free plan allows 1,000 requests a day. |

---

## What It Does Not Do

- It does not beat the bookmakers at guessing the numbers. Its value comes from comparing carefully corrected chances with the prices on offer.
- It does not yet use the shot-area information. The data is collected, but no model reads it. The obvious next step is to model points as the number of shots multiplied by how often they go in, area by area.
- It does not yet check the team total ladders against real closing lines. That needs a few more weeks of saved game lines.
- It does not know the starting lineup before it is announced, which is why the pre-game refresh exists.
- It does not place any bets for you. It only shows information, and you make the decisions.
- It does not promise that you will win anything. Even a well-built, honest model has losing days, losing weeks, and long stretches that look like bad luck or good luck. A record of fewer than 250 bets means almost nothing.

Please never risk money that you cannot afford to lose.

---

## Summary

NBA Props reads every box score, works out how much each player produces per minute, guesses how many minutes he will play and whether he will play at all, adjusts for the opponent's defense and for missing teammates, and then plays each game 20,000 times in its head to get the full range of what could happen. It corrects its own overconfidence using real bookmaker lines, turns the result into safe lines and fair prices, compares them with what DraftKings and FanDuel offer, and shows a daily card. It freezes its picks before the games and grades itself honestly afterwards, including the parts where it is not yet better than the bookmakers.
