# WTS IntraSoc Market Making Challenge: Final Bot

Our team's final submission for the Warwick Trading Society IntraSoc Market Making Challenge, which **won the challenge** against other teams' bots in head-to-head matches. Built as a two-person team. The bot quotes two-sided markets in three assets (**A**, **B** and **C**) every tick across a 10,000-tick match. It manages inventory within a ±50 position limit and protects itself against adverse selection, price jumps and a stale order book.

The full design write-up, including a worked example tick, is in [`docs/design-rationale.pdf`](docs/design-rationale.pdf).

## Results

All figures below are local backtests on the four public training packs, run with the organisers' matching engine. P&L is net of fees and marked at public reference prices, so it is not the official tournament score. Our first version priced spreads with the GLFT (Guéant–Lehalle–Fernandez-Tapia) optimal market-making formula.

### Out-of-sample

Rotating holdout: fitted constants are estimated on three packs and the bot is scored on the fourth, rotating through all four packs. The first version was refitted the same way. Feature selection used results from all four packs.

| Metric | Result |
|---|---|
| Mean P&L per match, solo | **12,614**, against 11,123 for the first version (**+13%**) |
| Max drawdown as a share of final P&L | **0.57%** solo, **0.77%** against five rival strategies |
| Per-match Sharpe ratio | **34.3** solo, **28.4** against five rival strategies |
| Head-to-head against five rival strategies | **60 of 60** matches won |
| Profitable 500-tick windows | **100%** solo, **99.8%** against rival strategies |

The five rival strategies are test bots we wrote to imitate different competitor styles: a pennying bot, a wide GLFT bot, a tight quoting bot, a jittered copy of an earlier version, and our previous version. Each played three matches per pack.

**How the metrics are calculated**

- **Sharpe ratio:** the mean of the tick-by-tick equity changes within one 10,000-tick match, divided by their standard deviation, multiplied by √10,000. It is averaged over the four held-out matches and is not annualised. It is high because market making earns the spread in many small, steady amounts.
- **Max drawdown:** the largest fall in equity below its running peak during a match, divided by the match's final P&L.
- **Profitable windows:** each match is split into 20 non-overlapping 500-tick windows, and the metric is the share of windows where equity ended higher than it started.

### In-sample comparison

Here both bots use constants fitted on all four packs and are scored on those same packs:

| Test | GLFT version | Final submission |
|---|---|---|
| Four public packs, solo | 47,414 | **51,437** (+8.5%, 4 of 4 packs) |
| Combined score (solo + five rival strategies, averaged) | 10,453 | **11,312** (+8%) |
| Worst result from a ±20% change to any one parameter | −17.8% | **−3.65%** |
| Prices × 1.5, all packs | 56,538 | **64,566** (+14%) |
| Prices × 2, packs 01 / 03 | 13,970 / 13,117 | **17,366 / 15,000** |
| Prices × 0.7, packs 01 / 03 | 8,089 / 7,809 | 7,655 / 8,203 (about level) |
| Against a pennying bot, packs 01 + 03 | 18,614 | **18,997** |

Latency: about **15 µs** median per decision, with 99.4–99.7% of decisions inside the first 0.1 ms queue-priority bucket.

## How it works

Each tick the bot makes one joint decision for all three assets.

1. **Fair value.** A and B use the latest valid public reference price. C also gets a lead–lag forecast built from the previous one-tick moves in A, B and C (≈ 0.111·ΔA + 0.082·ΔB − 0.017·ΔC ticks, capped at ±4).
2. **Base quotes.** A and B quote a fixed 13 ticks either side of fair value, plus 5. C blends a reference quote with a quote anchored to the visible book touch, plus 6. Bids round down and asks round up.
3. **Inventory skew.** Both prices shift by `round(−0.40 × q)` ticks, so a long position makes selling easier and buying harder. Order size is `min(20, 50 − q)` on the bid and `min(20, 50 + q)` on the ask, so the adding side switches off at the limit.
4. **Volatility widening.** Fast (α = 0.12) and slow (α = 0.005) EWMAs of squared moves track volatility. When the fast one runs above the slow baseline, the spread widens and the skew strengthens.
5. **Shield.** The bot scans the visible book and steps in front of the strongest nearby level. It can move up to 8 ticks on the inventory-reducing side and 5 on the adding side, and it never crosses its own quote or the opposite touch.
6. **Jump guard.** A move larger than 3σ starts a 5-tick buffer that decays from 10 ticks. The buffer pushes out the side that would add exposure in the direction of the jump and caps that side at 12 units.
7. **Dealer guard.** Inventory-adding quotes keep a padding of 2–9 ticks from fair value and the opposite touch. The padding scales with volatility and data staleness, because the visible book is one refresh old.
8. **Endgame (ticks 9,500–10,000).** A GLFT risk-aversion schedule, precomputed in the constructor, ramps the skew from 1× to 4× of its base risk parameter to push inventory towards flat before the close.

## Design decision: why a fixed spread instead of GLFT

The first version priced the half-spread with the GLFT formula `δ = (1/γ)·ln(1 + γ/k) + ω/2 + fee`. We replaced it with fixed depths for four reasons:

- **The formula was already almost constant.** With the small γ in this market, the half-spread is close to `1/k`. The volatility term was about 0.16 ticks, under 1% of the spread.
- **Less overfitting.** GLFT depends on a chain of fitted inputs (k, fill intensity, HMM volatility regimes, γ). Believing a k that was 30% too high cost 13% of P&L. A fixed depth has no fitted inputs to drift, and P&L is flat around it.
- **Lower latency.** Queue priority goes to the earliest 0.1 ms bucket. The fixed base quote is integer arithmetic, and the GLFT endgame becomes a single table lookup.
- **Protection matters more than the formula.** GLFT assumes uninformed fills, continuous prices, a single market maker and fresh information, and this market breaks all of them. After a customer trade, the reference moved 2.3–4.4 ticks against the filled market maker on average over the next 20 ticks. The complexity budget went into skew, the jump guard, the dealer guard and the shield instead.

## Repository structure

```
├── submission_bot.py          # Final submitted bot (BotV6)
└── docs/
    └── design-rationale.pdf   # Full write-up: mechanics, worked tick, GLFT comparison
```

## Running it

`submission_bot.py` plugs into the competition's provided framework. It imports `bots.base.BaseBot` and `models.models.QuoteAction`, which are not included here. The bot itself uses only the Python standard library.

The entry point is `BotV6.get_quotes(observation, memory)`, which returns a `QuoteAction` per asset. An empty `memory` dict marks the start of a new match.
