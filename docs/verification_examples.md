# Worked forecast and scoring checks

**Result:** Both checks passed. The calculations below use the raw data downloaded for this project and separate arithmetic from the model pipeline. Published game statistics were also compared with official team records.

## Forecast: Christian McCaffrey, 2023 week 10

The official [49ers game log](https://www.49ers.com/team/players-roster/christian-mccaffrey/logs/2023/reg/) agrees with the raw rushing, receiving, touchdown, and lost-fumble values used here.

| Week | PPR reconstruction | PPR |
|---|---|---:|
| 6 | 43/10 + 9/10 + 3 receptions + 6 receiving-TD points | 14.2 |
| 7 | 45/10 + 51/10 + 3 receptions + 12 TD points − 2 for one lost fumble | 22.6 |
| 8 | 54/10 + 64/10 + 6 receptions + 12 TD points | 29.8 |

The 49ers had no week-9 game. These are the three most recent played games before week 10; no bye-week zero was inserted.

- Prior-game kickoffs: October 15 at 17:00 UTC, October 24 at 00:15 UTC, and October 29 at 20:25 UTC. The October 24 UTC kickoff corresponds to October 23 in US Eastern time.
- Week 9's latest scheduled completed game was Chargers–Jets on November 6. The project's cutoff rule gives a forecast origin of **November 7, 2023, at 18:00 UTC**.
- The target game against Jacksonville kicked off on **November 12 at 18:00 UTC**.
- All three input games occurred before the origin, which preceded the target kickoff. The origin rule is a conservative schedule-based cutoff; exact historical source-publication times are not established by this check.

The baseline is:

**(14.2 + 22.6 + 29.8) / 3 = 22.2 PPR points.**

The week-10 outcome reconstructs as **95/10 + 47/10 + 6 = 20.2**, so the absolute error is **|22.2 − 20.2| = 2.0** points. These values match the saved prediction and target. The target outcome is not an input to the baseline.

The six player features were independently averaged from the same three raw rows and matched the processed features. The prior team was SF. Team passing totals for weeks 6–8 were **762 yards, 88 attempts, and 3 passing touchdowns**, giving **762/88 = 8.6591 yards per attempt** and **3/88 = 0.03409 touchdowns per attempt**. Both match the saved team-passing features and exclude week-10 production.

## Scoring: Adrian Peterson, 2018 week 1

Game: Washington at Arizona, September 9, 2018 (`2018_01_WAS_ARI`). The raw record was compared with Washington's official statistics: [rushing, PDF page 69](https://static.clubs.nfl.com/image/upload/saints/xhuwrvhh9qiwrfjuugfs.pdf#page=69), [receiving, page 71](https://static.clubs.nfl.com/image/upload/saints/xhuwrvhh9qiwrfjuugfs.pdf#page=71), and [turnovers, page 83](https://static.clubs.nfl.com/image/upload/saints/xhuwrvhh9qiwrfjuugfs.pdf#page=83).

| Component | Raw statistic | PPR contribution |
|---|---:|---:|
| Rushing yards | 96 | 9.6 |
| Receiving yards | 70 | 7.0 |
| Receptions | 2 | 2.0 |
| Rushing touchdowns | 1 | 6.0 |
| Lost fumbles | 1 | −2.0 |
| **Total** | | **22.6** |

**96/10 + 70/10 + 2 + 6 − 2 = 22.6 PPR points**, matching `fantasy_points_ppr` in the raw table. Other scoring categories in this record are zero. The fumble occurred after a reception and appears in `receiving_fumbles_lost`, not `rushing_fumbles_lost`; omitting it would incorrectly produce 24.6 points.

## Reproduction and scope

```sh
uv run python scripts/check_examples.py
```

The script checks raw-source hashes, reconstructs these scores using decimal arithmetic, verifies schedule ordering and the bye, compares player/team features, and checks the saved forecast. Outputs are stored in `outputs/spot_checks/`. Tiny differences in stored floating-point values are accepted within 1e-10 points.

The official-record comparisons cover these examples, not every game. They do not establish historical publication timestamps, resolve missing records elsewhere, or validate the final-test seasons.
