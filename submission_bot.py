"""V6 submission. Quotes use only public observations and this match's state.

Speed pass: same quotes as the original V6 on well-formed input, verified call-for-call. Helper calls are inlined,
constants are bound to locals, and min/max are written as comparisons that return the same objects.
Hardening: memory=None, a non-dict book, malformed book levels or tops no longer withdraw the asset's quote;
order sizes are floored at zero.
"""

from math import ceil, floor, isfinite, sqrt

from bots.base import BaseBot
from models.models import QuoteAction

# Configuration
ASSETS = ("A", "B", "C")
MATCH_TICKS = 10_000
TICK = 0.01
TICKS_PER_UNIT = round(1 / TICK)
POSITION_LIMIT = 50
ORDER_SIZE = 20
GRID_EPSILON = 1e-8
SHIELD_ADDING_TICKS = 5
SHIELD_REDUCING_TICKS = 8
INITIAL_VARIANCE = 25.0
MIN_VARIANCE = 1.0
FAST_ALPHA = 0.12
SLOW_ALPHA = 0.005
MAX_VOL_EXCESS = 0.75
VOL_SPREAD_GAIN = 6
VOL_SKEW_GAIN = 0.6
MIN_PRICE_TICK = 1

# Book offset, fallback depth, reference depth, reference weight,
# inventory skew in ticks per unit, and additional half-width.
POLICY = {
    "A": (6, 13, 13, 1.0, 0.40, 5),
    "B": (6, 13, 13, 1.0, 0.40, 5),
    "C": (4, 20, 10, 0.5, 0.40, 6),
}

# Low/high sigma, P(low→high), P(high→high), intensity decay, intensity level.
FITS = {
    "A": (3.108309989844493, 9.680000231863508, 0.020284630222762712, 0.962986831252833, 0.06734754897545099, 0.8422975074654416),
    "B": (2.7895302122316807, 7.967491889201821, 0.006323183411277456, 0.9936662988923893, 0.05469527266933608, 0.9765735008441463),
    "C": (2.4226715816948863, 6.819686363257556, 0.009108472890205273, 0.991834473564834, 0.05390990338508467, 0.753708892484594),
}
GAMMA_START = 9_500
GAMMA_MULTIPLIER = 4.0
SKEW_AT_LIMIT_TICKS = 16.0
GAMMA_BISECTION_STEPS = 200
GAMMA_BISECTION_BOUNDS = (1e-9, 1e3)

# Shrunk lag-one coefficients for returns in A, B and C.
LEAD_COEFFICIENTS = (0.11086787030780619, 0.08221376963460307, -0.017281743526047687)
LEAD_CAP_TICKS = 4.0

ERROR_SIGMAS = 3.0
ERROR_ALPHA = 0.05
JUMP_TICKS = 10
JUMP_DURATION = 5
JUMP_ORDER_SIZE = 12

DEALER_MIN_BUFFER = 2
DEALER_MAX_BUFFER = 9
DEALER_SIGMA_BUFFER = 0.5


def _omega(gamma, decay, intensity):
    return sqrt(gamma / (2.0 * decay * intensity) * (1.0 + gamma / decay) ** (1.0 + decay / gamma))


def _gamma_schedule(fit):
    """Convert the fitted GLFT risk coefficient into late skew multipliers."""
    low, high, enter, stay, decay, intensity = fit
    low, high = low * TICK, high * TICK
    decay /= TICK
    high_probability = enter / (enter + 1.0 - stay)
    typical_sigma = sqrt((1.0 - high_probability) * low * low + high_probability * high * high)
    target = SKEW_AT_LIMIT_TICKS * TICK / POSITION_LIMIT
    lo, hi = GAMMA_BISECTION_BOUNDS
    for _ in range(GAMMA_BISECTION_STEPS):
        mid = sqrt(lo * hi)
        if typical_sigma * _omega(mid, decay, intensity) < target:
            lo = mid
        else:
            hi = mid
    gamma = sqrt(lo * hi)
    base = _omega(gamma, decay, intensity)
    weights = [1.0]
    for tick in range(GAMMA_START + 1, MATCH_TICKS):
        ramp = 1.0 + (GAMMA_MULTIPLIER - 1.0) * (tick - GAMMA_START) / (MATCH_TICKS - GAMMA_START)
        weights.append(_omega(gamma * ramp, decay, intensity) / base)
    return tuple(weights)


class _AssetState:
    """Keep one asset's filters and prior quote for this bot instance."""

    __slots__ = ("reference", "fast", "slow", "bid", "ask", "bid_size", "ask_size",
                 "gamma_schedule", "error", "jump_until", "jump_direction", "age")

    def __init__(self):
        self.reference = None
        self.fast = self.slow = INITIAL_VARIANCE
        self.bid = self.ask = None
        self.bid_size = self.ask_size = 0
        self.error = INITIAL_VARIANCE
        self.jump_until = self.jump_direction = 0
        self.age = 0


def _pack(asset, policy, state):
    """Per-asset constants unpacked once per tick: policy fields plus derived values (computed exactly as before)."""
    offset, fallback, depth, weight, skew, extra = policy
    return (asset, state, asset == "C", offset, fallback, depth, weight, skew, extra,
            weight == 1.0, 1 - weight)


class BotV6(BaseBot):
    """Use the API memory to detect each new match, even when the instance is reused."""

    def __init__(self, *, policy=None, fits=None, lead=None):
        policy = POLICY if policy is None else policy
        self._assets = tuple((asset, policy[asset], _AssetState()) for asset in ASSETS)
        # Compile the deterministic endgame weights outside the quote path.
        fits = FITS if fits is None else fits
        for asset, _, state in self._assets:
            state.gamma_schedule = _gamma_schedule(fits[asset])
        self._packed = tuple(_pack(*x) for x in self._assets)
        self._lead = tuple(zip(ASSETS, LEAD_COEFFICIENTS if lead is None else lead))
        self._jump_widths = tuple(ceil(JUMP_TICKS * age / JUMP_DURATION)
                                  for age in range(JUMP_DURATION + 1))

    def get_quotes(self, observation, memory):
        if memory is None:
            memory = {}
        if not memory:
            assets = []
            for asset, policy, previous in self._assets:
                state = _AssetState()
                state.gamma_schedule = previous.gamma_schedule
                assets.append((asset, policy, state))
            self._assets = tuple(assets)
            self._packed = tuple(_pack(*x) for x in assets)
            memory["match_started"] = True

        tick = observation.tick
        markets = observation.markets
        quotes = {}
        tpu = TICKS_PER_UNIT
        # At decision t, the latest published reference is for interval t-1.
        # Use the latest paired moves to estimate C's next reference.
        adjustment = 0.0
        try:
            for source, beta in self._lead:
                source_market = markets.get(source)
                if source_market is None:
                    adjustment = 0.0
                    break
                source_history = source_market.price_history
                if len(source_history) < 2:
                    adjustment = 0.0
                    break
                previous, latest = source_history[-2], source_history[-1]
                if not (previous is not None and previous > 0 and isfinite(previous)
                        and latest is not None and latest > 0 and isfinite(latest)):
                    adjustment = 0.0
                    break
                adjustment += beta * (latest - previous) * tpu
            # min(CAP, max(-CAP, adjustment)) / TICKS_PER_UNIT
            v = adjustment if adjustment > -LEAD_CAP_TICKS else -LEAD_CAP_TICKS
            adjustment = (LEAD_CAP_TICKS if LEAD_CAP_TICKS < v else v) / tpu
        except Exception:
            adjustment = 0.0

        jump_widths = self._jump_widths
        late = tick > GAMMA_START
        if late:
            gidx = (tick if tick < MATCH_TICKS - 1 else MATCH_TICKS - 1) - GAMMA_START
        for (asset, state, is_c, offset, fallback, depth, weight, skew, extra,
             ref_only, book_weight) in self._packed:
            try:
                market = markets.get(asset)
                if market is None:
                    continue
                history = market.price_history
                current = history[-1] if history else None
                if current is not None and current > 0 and isfinite(current):
                    state.reference = current
                    state.age = 0
                else:
                    current = None
                    state.age += 1
                reference = state.reference
                if reference is None:
                    continue
                if is_c:
                    reference += adjustment
                q = market.position
                # Keep both sides at the default size when inventory headroom permits.
                bid_size = POSITION_LIMIT - q
                if ORDER_SIZE < bid_size:
                    bid_size = ORDER_SIZE
                ask_size = POSITION_LIMIT + q
                if ORDER_SIZE < ask_size:
                    ask_size = ORDER_SIZE
                if bid_size < 0:  # hardening: never send a negative size
                    bid_size = 0
                if ask_size < 0:
                    ask_size = 0

                # Missing references leave the last fair value usable and skip one-tick variance updates.
                move = None
                if current is not None and len(history) >= 2:
                    previous = history[-2]
                    if previous is not None and previous > 0 and isfinite(previous):
                        move = (current - previous) / TICK
                if move is not None:
                    square = move * move
                    state.fast += FAST_ALPHA * (square - state.fast)
                    state.slow += SLOW_ALPHA * (square - state.slow)
                fast = state.fast
                # Spread and skew respond only when fast volatility exceeds the slow baseline.
                slow = state.slow
                relative = sqrt(fast / (slow if slow > MIN_VARIANCE else MIN_VARIANCE))
                excess = relative - 1.0
                if MAX_VOL_EXCESS < excess:
                    excess = MAX_VOL_EXCESS
                if excess > 0.0:
                    extra += round(VOL_SPREAD_GAIN * excess)
                    skew *= 1 + VOL_SKEW_GAIN * excess
                # Compare this move to the prior error estimate before updating that estimate.
                jump = 0
                if move is not None:
                    err = state.error
                    threshold = ERROR_SIGMAS * sqrt(err if err > MIN_VARIANCE else MIN_VARIANCE)
                    if abs(move) > threshold:
                        state.jump_until = tick + JUMP_DURATION
                        state.jump_direction = 1 if move > 0 else -1
                    t2 = threshold * threshold
                    state.error += ERROR_ALPHA * ((t2 if t2 < square else square) - state.error)
                jump_until = state.jump_until
                if jump_until > tick:
                    jump = state.jump_direction * jump_widths[jump_until - tick]

                book = market.book
                if not isinstance(book, dict):  # hardening: unexpected book shape = no book
                    book = None
                best_bid = best_ask = None
                if book:
                    try:
                        raw = book.get("best_bid")
                        if raw is not None and raw > 0 and isfinite(raw):
                            best_bid = round(raw * tpu)
                        raw = book.get("best_ask")
                        if raw is not None and raw > 0 and isfinite(raw):
                            best_ask = round(raw * tpu)
                    except Exception:  # hardening: malformed top of book = no top
                        best_bid = best_ask = None

                # Late skew encourages exits while both sides can still trade.
                if late:
                    skew *= state.gamma_schedule[gidx]
                fair = reference / TICK
                shift = round(-skew * q)
                ref_bid = floor(fair - depth + GRID_EPSILON) + shift
                ref_ask = ceil(fair + depth - GRID_EPSILON) + shift
                if ref_only:
                    bid = ref_bid - extra
                    ask = ref_ask + extra
                else:
                    anchor_bid = (best_bid - offset + shift if best_bid is not None
                                  else floor(fair - fallback + GRID_EPSILON) + shift)
                    anchor_ask = (best_ask + offset + shift if best_ask is not None
                                  else ceil(fair + fallback - GRID_EPSILON) + shift)
                    # C blends the reference quote with the book; a missing touch uses fallback depth.
                    bid = floor(book_weight * anchor_bid + weight * ref_bid + GRID_EPSILON) - extra
                    ask = ceil(book_weight * anchor_ask + weight * ref_ask - GRID_EPSILON) + extra
                # Base quotes stay one tick on the passive side of an available opposite touch.
                if best_ask is not None and bid >= best_ask:
                    bid = best_ask - 1
                if best_bid is not None and ask <= best_bid:
                    ask = best_bid + 1

                if MIN_PRICE_TICK > bid:
                    bid = MIN_PRICE_TICK
                if bid_size:
                    b1 = bid + 1
                    if b1 > ask:
                        ask = b1
                elif MIN_PRICE_TICK > ask:
                    ask = MIN_PRICE_TICK

                # Scan visible levels inside the concession. Reject a crossed improvement.
                if book:
                    buy_left, sell_left = state.bid_size, state.ask_size
                    # At our old price, exclude only the quantity still attributable to us.
                    for fill in market.recent_fills:
                        if fill.side == "buy":
                            buy_left -= fill.quantity
                        else:
                            sell_left -= fill.quantity
                    new_bid = bid
                    if bid_size:
                        concession = SHIELD_REDUCING_TICKS if q < 0 else SHIELD_ADDING_TICKS
                        old_tick = state.bid
                        try:
                            levels = book.get("bids") or ()
                        except Exception:
                            levels = ()
                        for level in levels:
                            try:
                                price = level["price"]
                                if not (price is not None and price > 0 and isfinite(price)):
                                    continue
                                lt = int(price * tpu + 0.5)
                                distance = lt - bid
                                if 0 < distance <= concession and (lt != old_tick or level["quantity"] > buy_left):
                                    d1 = distance + 1
                                    new_bid = bid + (concession if d1 > concession else d1)
                                    break
                            except Exception:  # hardening: skip a malformed level
                                continue
                    new_ask = ask
                    if ask_size:
                        concession = SHIELD_REDUCING_TICKS if q > 0 else SHIELD_ADDING_TICKS
                        old_tick = state.ask
                        try:
                            levels = book.get("asks") or ()
                        except Exception:
                            levels = ()
                        for level in levels:
                            try:
                                price = level["price"]
                                if not (price is not None and price > 0 and isfinite(price)):
                                    continue
                                lt = int(price * tpu + 0.5)
                                distance = -(lt - ask)
                                if 0 < distance <= concession and (lt != old_tick or level["quantity"] > sell_left):
                                    d1 = distance + 1
                                    new_ask = ask - (concession if d1 > concession else d1)
                                    break
                            except Exception:
                                continue
                    if (not (bid_size and ask_size) or new_bid < new_ask) and (
                            best_ask is None or new_bid < best_ask or new_bid == bid) and (
                            best_bid is None or new_ask > best_bid or new_ask == ask):
                        bid, ask = new_bid, new_ask
                # Protect the side that would add exposure in the direction hurt by the jump.
                if jump < 0 and q >= 0:
                    bid += jump
                    if JUMP_ORDER_SIZE < bid_size:
                        bid_size = JUMP_ORDER_SIZE
                elif jump > 0 and q <= 0:
                    ask += jump
                    if JUMP_ORDER_SIZE < ask_size:
                        ask_size = JUMP_ORDER_SIZE

                # The visible touch can change at refresh. Pad the inventory-adding side
                # against both the public mark and the last visible opposite touch.
                sigma = sqrt(fast) / tpu
                padding = DEALER_MIN_BUFFER + round(sigma * (DEALER_SIGMA_BUFFER * tpu)) + state.age
                if DEALER_MAX_BUFFER < padding:
                    padding = DEALER_MAX_BUFFER
                ref_ticks = reference * tpu
                if q >= 0 and bid_size:
                    ceiling = floor(ref_ticks - padding)
                    if best_ask is not None:
                        c2 = best_ask - padding
                        if c2 < ceiling:
                            ceiling = c2
                    if ceiling < bid:
                        bid = ceiling
                if q <= 0 and ask_size:
                    floor_price = ceil(ref_ticks + padding)
                    if best_bid is not None:
                        f2 = best_bid + padding
                        if f2 > floor_price:
                            floor_price = f2
                    if floor_price > ask:
                        ask = floor_price

                if MIN_PRICE_TICK > bid:
                    bid = MIN_PRICE_TICK
                if MIN_PRICE_TICK > ask:
                    ask = MIN_PRICE_TICK
                if bid_size and ask_size:
                    b1 = bid + 1
                    if b1 > ask:
                        ask = b1
                # Save our outgoing prices and sizes for next tick's shield reconciliation.
                state.bid = bid if bid_size else None
                state.ask = ask if ask_size else None
                state.bid_size = bid_size
                state.ask_size = ask_size
                if bid_size or ask_size:
                    quotes[asset] = QuoteAction(
                        bid / tpu if bid_size else None, bid_size,
                        ask / tpu if ask_size else None, ask_size,
                    )
            except Exception:
                # The omitted quote withdraws both sides for this asset.
                state.bid = state.ask = None
                state.bid_size = state.ask_size = 0
        return quotes, memory
