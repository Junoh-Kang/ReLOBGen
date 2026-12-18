"""Repeated buy market-order intervention over the existing one-message inference boundary.

Time is exchange elapsed time, never inference wall time. External actions are
atomic batches of ordinary replay events; background attempts remain separate.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, replace
import hashlib

import jax
import jax.numpy as jnp
import numpy as np

from relobgen.data import preproc
from relobgen.inference.alphatrade.orderbook import copy_orderbook
from relobgen.inference.rollout.engine import _current_mid_price
from relobgen.inference.rollout.replay import observe_step_state, replay_accepted
from relobgen.inference.types import Accepted, Rejected
from relobgen.tokenization.decoding import SemanticMessage
from relobgen.tokenization.encoding import Vocab
from relobgen.tokenization.message_codec import decode_model_message
from relobgen.tokenization.message_schema import FIELD_NAMES

NANO = 1_000_000_000


@dataclass(frozen=True)
class ImpactConfig:
    child_volume: int
    direction: str = "buy"
    child_after_messages: tuple[int, ...] = (50,100,150,200,250,300)
    background_messages: int = 500
    max_candidate_attempts_per_message: int = 100
    max_external_events: int = 100000

    def __post_init__(self):
        if self.direction not in ("buy","sell"):
            raise ValueError("direction must be buy or sell")
        for name in ("child_volume", "background_messages", "max_candidate_attempts_per_message", "max_external_events"):
            value=getattr(self,name)
            if isinstance(value,bool) or not isinstance(value,int) or value<=0:
                raise ValueError(f"{name} must be a positive integer")
        if not self.child_after_messages or any(isinstance(n,bool) or not isinstance(n,int) or not 0<n<=self.background_messages for n in self.child_after_messages):
            raise ValueError("child indices must be positive and within background horizon")
        if tuple(sorted(set(self.child_after_messages))) != tuple(self.child_after_messages):
            raise ValueError("child indices must be unique and increasing")

    @property
    def target_volume(self):
        return self.child_volume*len(self.child_after_messages)


def array_digest(*arrays) -> str:
    digest = hashlib.sha256()
    for array in arrays:
        value = np.ascontiguousarray(np.asarray(array))
        digest.update(str(value.dtype).encode())
        digest.update(str(value.shape).encode())
        digest.update(value.tobytes())
    return digest.hexdigest()


def message_ns(message):
    return int(message.time_s) * NANO + int(message.time_ns)


def true_midpoint(simulator):
    ask = int(np.asarray(simulator.get_best_ask()))
    bid = int(np.asarray(simulator.get_best_bid()))
    return (ask + bid) / 2 if ask > 0 and bid > 0 else None


def fifo_slot(rows, side):
    rows = np.asarray(rows)
    active = np.flatnonzero(rows[:, 1] > 0)
    if not len(active):
        return None
    return min(active, key=lambda i: (
        int(rows[i, 0]) if side == 0 else -int(rows[i, 0]),
        int(rows[i, 4]), int(rows[i, 5]), int(i)))


def validate_external_message(message, encode, encoding, token_config):
    """Refuse silent codec clipping, sign loss, integer overflow, or time drift."""
    values = asdict(message)
    if any(not isinstance(v, (int, np.integer)) for v in values.values()):
        raise ValueError("external message fields must be integers")
    if any(v < -(2**31) or v >= 2**31 for v in values.values()):
        raise ValueError("external message exceeds simulator int32 range")
    if not 1 <= message.size <= 9999:
        raise ValueError("external message size must be in 1..9999")
    if not (0 <= message.time_s <= 999999 and 0 <= message.time_ns < NANO
            and 0 <= message.delta_t_s <= 999 and 0 <= message.delta_t_ns < NANO):
        raise ValueError("external time is outside token representation")
    for name in ("price", "price_ref"):
        value = getattr(message, name)
        if value != -9999 and abs(value) > 999:
            raise ValueError(f"external {name} is outside token representation")
    tokens = encode(message)
    decoded = decode_model_message(tokens, encoding, token_config)
    if any(getattr(decoded, name) != getattr(message, name) for name in FIELD_NAMES):
        raise ValueError("external message failed model-token round trip")
    return tokens


class _ImpactArm:
    def __init__(self, start, rng, *, config, attempt, encode, selector_factory,
                 tick_size, levels, encoding, token_config, session_end_ns):
        self.sim = copy_orderbook(start.simulator)
        self.message_context = start.message_context.copy()
        self.raw_context = start.raw_message_context.copy()
        self.book_context = start.book_context.copy()
        self.history = start.semantic_history
        self.rng = rng
        self.initial_rng = np.asarray(rng).tolist()
        self.config, self.attempt, self.encode = config, attempt, encode
        self.tick_size, self.levels = tick_size, levels
        self.encoding, self.token_config = encoding, token_config
        self.origin = int(np.asarray(self.raw_context[-1, 8])) * NANO + int(np.asarray(self.raw_context[-1, 9]))
        self.now = self.origin
        self.session_end_ns = session_end_ns
        self.mid = _current_mid_price(self.sim, -1, tick_size)
        ids = np.concatenate((np.asarray(self.sim.asks)[:, 2], np.asarray(self.sim.bids)[:, 2]))
        self.next_id = max(config.background_messages, int(ids.max())) + 1
        self.events, self.actions, self.attempts, self.trades = [], [], [], []
        self.filled = 0
        self.notional = 0
        self.background_events = 0
        self.external_events = 0
        self.selector = selector_factory().initialize(self.state())
        self.status, self.reason = "running", None

    def state(self):
        return observe_step_state(self.sim, mid_price=self.mid,
            new_order_id=self.next_id, tick_size=self.tick_size, history=self.history)

    def allocate(self):
        if self.next_id >= 2**31 - 1:
            raise ValueError("impact order ID range exhausted")
        value = self.next_id
        self.next_id += 1
        return value

    def record_state(self):
        return dict(midpoint=true_midpoint(self.sim),
            book_digest=array_digest(self.sim.asks, self.sim.bids),
            context_digest=array_digest(self.message_context, self.raw_context, self.book_context),
            history_digest=array_digest(np.asarray([np.asarray(m.to_raw_array()) for m in self.history], dtype=np.int32).reshape(-1, 14)))

    def commit(self, accepted, *, source, action_id=None, aggressive=False):
        message = accepted.message
        if message_ns(message) < self.now or message_ns(message) > self.session_end_ns:
            raise ValueError("event timestamp outside monotone session clock")
        if source == "external" and self.external_events >= self.config.max_external_events:
            self.status, self.reason = "incomplete", "external_event_limit"
            return False
        # Only injected events use codec range checks; background large deletes
        # retain the existing exact-size realization semantics.
        tokens = (validate_external_message(message, self.encode, self.encoding, self.token_config)
                  if source == "external" else self.encode(message))
        if message.event_type == 1:
            rows = self.sim.asks if message.direction == 0 else self.sim.bids
            if not np.any(np.asarray(rows)[:, 1] <= 0):
                self.status, self.reason = "incomplete", "simulator_capacity_exhausted"
                return False
        pre_mid = self.mid
        self.sim.trades = jnp.full_like(self.sim.trades, -1)
        replay = replay_accepted(accepted, self.sim, book_levels=self.levels)
        actual_trades = np.asarray(self.sim.trades)
        actual_trades = actual_trades[actual_trades[:, 1] > 0]
        # Every Execute references exactly one FIFO order, so at most one trade
        # can be emitted. Nonmarketable Adds and cancels emit none.
        expected_trade_count = 1 if message.event_type == 4 else 0
        if len(actual_trades) != expected_trade_count:
            raise ValueError("unexpected simulator trade count; event was not per-order FIFO")
        new_mid = _current_mid_price(self.sim, self.mid, self.tick_size)
        self.message_context = jnp.concatenate((self.message_context[22:], tokens))
        self.raw_context = jnp.concatenate((self.raw_context[1:], message.to_raw_array()[None, :]))
        book = jnp.concatenate((jnp.asarray([(new_mid - pre_mid) // self.tick_size]), replay.l2_book_state))[None, :]
        self.book_context = jnp.concatenate((self.book_context[1:],
            preproc.transform_L2_state(book, self.book_context.shape[-1] - 1, self.tick_size)))
        if self.history:
            self.history = (*self.history[1:], message)
        self.now, self.mid = message_ns(message), new_mid
        self.selector = self.selector.after_replay(event_type=message.event_type,
            direction=message.direction, changed_slot=replay.changed_slot,
            post_replay_state=self.state())
        event_index = len(self.events)
        for trade in actual_trades:
            price, quantity, passive_id, aggressor_id, seconds, nanos = map(int, trade)
            agent_fill = aggressive
            if agent_fill:
                self.filled += quantity
                self.notional += price * quantity
                if self.filled > self.config.target_volume:
                    raise ValueError("agent fills exceeded target")
            self.trades.append(dict(event_index=event_index, simulator_trade=trade.tolist(),
                agent_fill=agent_fill, aggressive=aggressive))
        self.events.append(dict(index=event_index, source=source, action_id=action_id,
            raw=np.asarray(message.to_raw_array()).tolist(), tokens=np.asarray(tokens).tolist(),
            simulator_message=np.asarray(replay.simulator_message).tolist(),
            replay_order_id=accepted.replay_order_id,
            trades=actual_trades.tolist(), l2=np.asarray(replay.l2_book_state).tolist(),
            elapsed_ns=self.now-self.origin, background_index=self.background_events+(source=="background"), filled=self.filled, **self.record_state()))
        self.sim.trades = jnp.full_like(self.sim.trades, -1)
        if source == "external":
            self.external_events += 1
        else:
            self.background_events += 1
        return True

    def external(self, event_type, side, price, size, *, row=None, action_id=None, aggressive=False):
        if not 0 < size <= 9999:
            raise ValueError("external child quantity must fit representation")
        seconds, nanos = divmod(self.now, NANO)
        relative, remainder = divmod(int(price)-self.mid, self.tick_size)
        if remainder:
            raise ValueError("external price must lie on tick grid")
        if event_type!=4 or side!=(0 if self.config.direction=="buy" else 1):
            raise ValueError("intervention Execute side differs from configured direction")
        order_id=int(row[2])
        ref=(relative,min(9999,int(row[1])),int(row[4]),int(row[5]))
        replay_id=self.allocate()
        message = SemanticMessage(order_id, event_type, side, int(price), relative,
            int(size), 0, 0, seconds, nanos, *ref)
        return self.commit(Accepted(message, replay_id), source="external",
            action_id=action_id, aggressive=aggressive)

    def act(self):
        action_id=len(self.actions)
        record=dict(index=action_id,kind=f"{self.config.direction}_market_sweep", background_index=self.background_events,
            elapsed_ns=self.now-self.origin, requested=self.config.child_volume,
            filled_before=self.filled,event_start=len(self.events),pre_midpoint=true_midpoint(self.sim))
        self.actions.append(record)
        side=0 if self.config.direction=="buy" else 1
        remaining=self.config.child_volume
        while remaining and self.status=="running":
            rows=self.sim.asks if side==0 else self.sim.bids
            slot=fifo_slot(rows,side)
            if slot is None:
                break
            row=np.asarray(rows)[slot].copy()
            quantity=min(remaining,int(row[1]),9999)
            if not self.external(4,side,int(row[0]),quantity,row=row,action_id=action_id,aggressive=True):
                break
            remaining-=quantity
        record.update(event_stop=len(self.events),filled_after=self.filled,post_midpoint=true_midpoint(self.sim),
            executed=self.filled-record["filled_before"],shortfall=remaining,
            shortfall_reason=None if not remaining else (self.reason or "materialized_book_side_exhausted"))

    def background(self):
        if self.background_events >= self.config.background_messages:
            self.status, self.reason = "incomplete", "background_event_limit"
            return False
        event_id=self.config.background_messages-self.background_events
        state=replace(self.state(),new_order_id=event_id)
        for _ in range(self.config.max_candidate_attempts_per_message):
            result = self.attempt(self.message_context, self.book_context, state, self.rng, self.selector)
            self.rng = result.next_rng
            outcome = result.outcome
            record = dict(index=len(self.attempts), candidate_tokens=np.asarray(result.candidate.encoded_message).tolist(),
                candidate_raw=np.asarray(result.candidate.semantic_message.to_raw_array()).tolist(),
                validity=asdict(result.validity), outcome="rejected" if isinstance(outcome, Rejected) else "accepted",
                event_index=None, pre_elapsed_ns=self.now-self.origin,
                next_rng=np.asarray(self.rng).tolist())
            self.attempts.append(record)
            if isinstance(outcome, Rejected):
                record["reason"] = outcome.reason
                self.message_context = jnp.concatenate((jnp.full((22,), Vocab.NA_TOK), self.message_context[22:]))
                continue
            timestamp = message_ns(outcome.message)
            if timestamp < self.now:
                self.status, self.reason = "incomplete", "invalid_background_clock"
                record["outcome"] = "invalid_clock"
                return False
            if timestamp > self.session_end_ns:
                self.status, self.reason = "incomplete", "invalid_background_clock"
                record["outcome"] = "invalid_clock"
                return False
            record["event_index"] = len(self.events)
            record["corrected"] = outcome.corrected
            if outcome.message.event_type in (1, 4) and outcome.replay_order_id != event_id:
                raise ValueError("background realization changed allocated order ID")
            committed = self.commit(outcome, source="background")
            if not committed:
                record["outcome"] = "capacity_limit"
                record["event_index"] = None
            return committed
        self.status, self.reason = "incomplete", "candidate_attempt_limit"
        return False

    def result(self):
        return dict(status=self.status, reason=self.reason, origin_ns=self.origin,
            filled=self.filled, notional=self.notional,
            initial_rng=self.initial_rng, next_rng=np.asarray(self.rng).tolist(),
            events=self.events, actions=self.actions, attempts=self.attempts, trades=self.trades,
            final_message_context=np.asarray(self.message_context),
            final_raw_context=np.asarray(self.raw_context), final_book_context=np.asarray(self.book_context),
            final_asks=np.asarray(self.sim.asks), final_bids=np.asarray(self.sim.bids),
            final_history=np.asarray([np.asarray(m.to_raw_array()) for m in self.history], dtype=np.int32).reshape(-1, 14))


def validate_baseline(start, rng, baseline, config, *, tick_size, rollout_l2_levels, token_config):
    """Require the exact completed buy pair used for this matched ON-only run."""
    if baseline["status"]!="complete" or baseline["off"]["status"]!="complete" or baseline["config"].get("direction","buy")!="buy":
        raise ValueError("baseline must be a completed buy pair with complete OFF")
    expected=asdict(config)
    for key,value in expected.items():
        if key=="direction": continue
        actual=baseline["config"].get(key)
        if (tuple(actual) if key=="child_after_messages" else actual)!=(tuple(value) if key=="child_after_messages" else value):
            raise ValueError(f"baseline protocol mismatch: {key}")
    if (baseline["tick_size"],baseline["rollout_l2_levels"],baseline["token_factorization"])!=(tick_size,rollout_l2_levels,token_config.factorization):
        raise ValueError("baseline representation mismatch")
    arrays=(("initial_asks",start.simulator.asks),("initial_bids",start.simulator.bids),
        ("initial_message_context",start.message_context),("initial_raw_context",start.raw_message_context),
        ("initial_book_context",start.book_context),("initial_history",np.asarray([np.asarray(m.to_raw_array()) for m in start.semantic_history],dtype=np.int32).reshape(-1,14)))
    if any(not np.array_equal(baseline[name],value) for name,value in arrays):
        raise ValueError("baseline initial state/context mismatch")
    off=baseline["off"]
    if not np.array_equal(rng,off["initial_rng"]): raise ValueError("baseline initial RNG mismatch")
    if off["actions"] or any(e["source"]!="background" for e in off["events"]) or len(off["events"])!=config.background_messages:
        raise ValueError("baseline OFF is not the exact background-only horizon")


def run_impact_pair(start, rng, *, config, attempt_one_step, encode_accepted,
                    reference_selector_factory, baseline_pair=None, tick_size=100,
                    rollout_l2_levels=10, encoding=None, token_config=None,
                    session_end_ns=86400*NANO):
    """Generate a paired ON path, optionally reusing a validated saved OFF."""
    kwargs=dict(config=config,attempt=attempt_one_step,encode=encode_accepted,
        selector_factory=reference_selector_factory,tick_size=tick_size,levels=rollout_l2_levels,
        encoding=encoding,token_config=token_config,session_end_ns=session_end_ns)
    if baseline_pair is not None:
        validate_baseline(start,rng,baseline_pair,config,tick_size=tick_size,
            rollout_l2_levels=rollout_l2_levels,token_config=token_config)
        off_result=baseline_pair["off"]
    else:
        off=_ImpactArm(start,rng,**kwargs)
        while off.status=="running" and off.background_events<config.background_messages:
            if not off.background(): break
        if off.status=="running": off.status="complete"
        off_result=off.result()
    on=_ImpactArm(start,rng,**kwargs)
    if off_result["status"]!="complete": on.status,on.reason="incomplete","paired_off_incomplete"
    while on.status=="running" and on.background_events<config.background_messages:
        if not on.background():
            break
        if baseline_pair is not None and on.background_events<=config.child_after_messages[0]:
            index=on.background_events-1
            expected=off_result["events"][index];actual=on.events[-1]
            fields=("raw","tokens","simulator_message","book_digest","context_digest","history_digest")
            if on.background_events==config.child_after_messages[0]:
                saved=next(a for a in off_result["attempts"] if a["event_index"]==index)
                if not np.array_equal(on.rng,saved["next_rng"]):
                    raise ValueError("reused OFF pre-intervention RNG continuation mismatch")
            if any(actual[key]!=expected[key] for key in fields):
                raise ValueError("reused OFF pre-intervention prefix mismatch; source/device numerical equivalence not established")
        if on.background_events in config.child_after_messages:
            on.act()
    if on.status=="running": on.status="complete"
    return dict(protocol="repeated_market_order_intervention",config=asdict(config),
        status="complete" if on.status==off_result["status"]=="complete" else "incomplete",
        initial_midpoint=true_midpoint(start.simulator),initial_asks=np.asarray(start.simulator.asks),initial_bids=np.asarray(start.simulator.bids),
        initial_message_context=np.asarray(start.message_context),initial_raw_context=np.asarray(start.raw_message_context),initial_book_context=np.asarray(start.book_context),
        initial_history=np.asarray([np.asarray(m.to_raw_array()) for m in start.semantic_history],dtype=np.int32).reshape(-1,14),
        on=on.result(),off=off_result,tick_size=tick_size,rollout_l2_levels=rollout_l2_levels,token_factorization=token_config.factorization)
