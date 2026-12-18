"""Immutable impact pair artifacts and independent simulator/history verification."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
import shutil
import tempfile

import jax.numpy as jnp
import numpy as np

from relobgen.configs.token import TokenConfig
from relobgen.data import preproc
from relobgen.inference.impact import array_digest, fifo_slot, true_midpoint
from relobgen.inference.rollout.engine import _current_mid_price
from relobgen.tokenization.decoding import semantic_message_from_raw
from relobgen.tokenization.encoding import Vocab
from relobgen.tokenization.message_codec import encode_model_message

SCHEMA_VERSION = 2


def _extract_arrays(value, arrays, path="pair"):
    if isinstance(value, np.ndarray):
        arrays[path] = value
        return {"array": path}
    if isinstance(value, dict):
        return {key: _extract_arrays(item, arrays, f"{path}.{key}") for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_extract_arrays(item, arrays, f"{path}.{index}") for index, item in enumerate(value)]
    if isinstance(value, np.generic):
        return value.item()
    return value


def _restore_arrays(value, arrays):
    if isinstance(value, dict):
        if set(value) == {"array"}:
            return arrays[value["array"]].copy()
        return {key: _restore_arrays(item, arrays) for key, item in value.items()}
    if isinstance(value, list):
        return [_restore_arrays(item, arrays) for item in value]
    return value


def save_impact_artifact(pair, destination, *, metadata):
    destination = Path(destination)
    if destination.exists():
        raise FileExistsError(destination)
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = Path(tempfile.mkdtemp(prefix=".impact-", dir=destination.parent))
    try:
        arrays = {}
        payload = _extract_arrays(pair, arrays)
        np.savez_compressed(temporary / "arrays.npz", **arrays)
        logs = {}
        for arm in ("on", "off"):
            for kind in ("events", "actions", "attempts", "trades"):
                name = f"{arm}.{kind}.jsonl"
                rows = payload[arm].pop(kind)
                with (temporary / name).open("w", encoding="utf-8") as stream:
                    for row in rows:
                        stream.write(json.dumps(row, allow_nan=False, sort_keys=True) + "\n")
                logs[name] = hashlib.sha256((temporary / name).read_bytes()).hexdigest()
        manifest = dict(schema_version=SCHEMA_VERSION, metadata=metadata, pair=payload,
            file_sha256={**logs, "arrays.npz": hashlib.sha256((temporary / "arrays.npz").read_bytes()).hexdigest()})
        (temporary / "manifest.json").write_text(json.dumps(manifest, indent=2, sort_keys=True, allow_nan=False)+"\n")
        # Renaming onto a preexisting nonempty leaf fails. Explicitly check empty
        # leaves too; publication never intentionally overwrites an artifact.
        if destination.exists():
            raise FileExistsError(destination)
        temporary.rename(destination)
    except BaseException:
        shutil.rmtree(temporary, ignore_errors=True)
        raise
    return destination


def load_impact_artifact(source):
    source = Path(source)
    manifest = json.loads((source / "manifest.json").read_text())
    if manifest.get("schema_version") != SCHEMA_VERSION:
        raise ValueError("unsupported impact artifact schema")
    for name, expected in manifest["file_sha256"].items():
        if Path(name).name != name or hashlib.sha256((source / name).read_bytes()).hexdigest() != expected:
            raise ValueError(f"impact artifact checksum mismatch: {name}")
    with np.load(source / "arrays.npz", allow_pickle=False) as arrays:
        pair = _restore_arrays(manifest["pair"], arrays)
    for arm in ("on", "off"):
        for kind in ("events", "actions", "attempts", "trades"):
            pair[arm][kind] = [json.loads(line) for line in (source / f"{arm}.{kind}.jsonl").read_text().splitlines()]
    return pair, manifest["metadata"]


def verify_impact_replay(pair):
    """Replay stored events afresh; verify physical FIFO, trades and all histories.

    This does not call the impact runner, its commit function, or the model.
    Rejections' existing oldest-row masking is independently reconstructed.
    """
    from relobgen.inference.alphatrade.path import import_alphatrade_module
    cls = import_alphatrade_module("gymnax_exchange.jaxob.jorderbook").OrderBook
    vocab = Vocab()
    token_config = TokenConfig(factorization=pair["token_factorization"])
    if pair["config"].get("direction","buy") not in ("buy","sell"):
        raise ValueError("unsupported intervention direction")
    checked_events = checked_trades = 0
    for arm_name in ("on", "off"):
        arm = pair[arm_name]
        simulator = cls(nOrders=len(pair["initial_asks"]), nTrades=100)
        simulator.asks = jnp.asarray(pair["initial_asks"])
        simulator.bids = jnp.asarray(pair["initial_bids"])
        simulator.trades = jnp.full_like(simulator.trades, -1)
        messages = jnp.asarray(pair["initial_message_context"])
        raw = jnp.asarray(pair["initial_raw_context"])
        books = jnp.asarray(pair["initial_book_context"])
        history = list(np.asarray(pair["initial_history"]))
        mid = _current_mid_price(simulator, -1, pair["tick_size"])
        attempts = iter(arm["attempts"])
        pending = next(attempts, None)
        ledger = []
        filled = notional = 0
        checked_ledger = []
        previous_time = arm["origin_ns"]
        background_count=0
        for index, event in enumerate(arm["events"]):
            if event["source"] not in ("background","external"): raise ValueError("unknown event source")
            if event["index"] != index:
                raise ValueError("nonsequential impact event index")
            if event["source"] == "background":
                while pending is not None and pending["outcome"] == "rejected":
                    messages = jnp.concatenate((jnp.full((22,), Vocab.NA_TOK), messages[22:]))
                    pending = next(attempts, None)
                if pending is None or pending["outcome"] != "accepted" or pending["event_index"] != index:
                    raise ValueError("background attempt/event linkage mismatch")
                pending = next(attempts, None)
            if event["source"]=="background": background_count+=1
            if event["background_index"]!=background_count: raise ValueError("background index mismatch")
            message = semantic_message_from_raw(event["raw"])
            timestamp = message.time_s*1_000_000_000 + message.time_ns
            if timestamp < previous_time or timestamp-arm["origin_ns"] != event["elapsed_ns"]:
                raise ValueError("event elapsed-time/clock mismatch")
            previous_time = timestamp
            if message.event_type in (2,3,4):
                rows=np.asarray(simulator.asks if message.direction==0 else simulator.bids)
                matches=np.flatnonzero((rows[:,2]==message.order_id)&(rows[:,1]>0))
                if len(matches)!=1:
                    raise ValueError("modify reference target is not one live order")
                slot=int(matches[0]);target=rows[slot]
                expected_ref=((int(target[0])-mid)//pair["tick_size"],min(int(target[1]),9999),
                    int(target[4]),int(target[5]))
                actual_ref=(message.price_ref,message.size_ref,message.time_s_ref,message.time_ns_ref)
                if actual_ref!=expected_ref or message.absolute_price!=int(target[0]) or message.price!=expected_ref[0]:
                    raise ValueError("stale pre-event reference fields")
                if message.event_type==4 and (slot!=fifo_slot(rows,message.direction) or not 0<message.size<=int(target[1])):
                    raise ValueError("Execute did not reference the actual FIFO head")
                if message.event_type==2 and not 0<message.size<int(target[1]):
                    raise ValueError("Cancel does not preserve positive remaining quantity")
                if message.event_type==3 and message.size!=int(target[1]):
                    raise ValueError("Delete is not exact remaining quantity")
            tokens = encode_model_message(message, vocab.ENCODING, token_config)
            if not np.array_equal(tokens, event["tokens"]):
                raise ValueError("event input token mismatch")
            if event.get("permutation") is not None:
                raise ValueError("market-only replay cannot permute simulator slots")
            expected_simulator = [message.event_type, message.direction*2-1,
                message.size, message.absolute_price, 0, event["replay_order_id"],
                message.time_s, message.time_ns]
            if expected_simulator != event["simulator_message"]:
                raise ValueError("semantic/simulator event mismatch")
            simulator.process_order_array(jnp.asarray(expected_simulator, dtype=jnp.int32))
            trades = np.asarray(simulator.trades)
            trades = trades[trades[:, 1] > 0]
            if trades.tolist() != event["trades"]:
                raise ValueError("simulator trades differ from recorded event")
            aggressive = event["source"] == "external" and message.event_type == 4
            for trade in trades:
                agent_fill = aggressive
                if agent_fill:
                    filled += int(trade[1])
                    notional += int(trade[0])*int(trade[1])
                checked_ledger.append(dict(event_index=index,simulator_trade=trade.tolist(),
                    agent_fill=agent_fill,aggressive=aggressive))
            if event["filled"] != filled or filled > pair["config"]["child_volume"]*len(pair["config"]["child_after_messages"]):
                raise ValueError("event fill accounting mismatch")
            ledger.extend((index, row.tolist()) for row in trades)
            simulator.trades = jnp.full_like(simulator.trades, -1)
            new_mid = _current_mid_price(simulator, mid, pair["tick_size"])
            l2 = simulator.get_L2_state(pair["rollout_l2_levels"])
            if np.asarray(l2).tolist() != event["l2"]:
                raise ValueError("post-event L2 mismatch")
            messages = jnp.concatenate((messages[22:], tokens))
            raw = jnp.concatenate((raw[1:], jnp.asarray(event["raw"])[None, :]))
            new_book = jnp.concatenate((jnp.asarray([(new_mid-mid)//pair["tick_size"]]), l2))[None, :]
            books = jnp.concatenate((books[1:], preproc.transform_L2_state(
                new_book, books.shape[-1]-1, pair["tick_size"])))
            if history:
                history = [*history[1:], np.asarray(event["raw"], dtype=np.int32)]
            mid = new_mid
            if array_digest(simulator.asks, simulator.bids) != event["book_digest"]:
                raise ValueError("post-event physical book mismatch")
            if array_digest(messages, raw, books) != event["context_digest"]:
                raise ValueError("post-event input histories mismatch")
            if array_digest(np.asarray(history, dtype=np.int32).reshape(-1,14)) != event["history_digest"]:
                raise ValueError("post-event semantic history mismatch")
            if true_midpoint(simulator) != event["midpoint"]:
                raise ValueError("recorded scientific midpoint mismatch")
            checked_events += 1
            checked_trades += len(trades)
        while pending is not None:
            if pending["outcome"] == "rejected":
                messages = jnp.concatenate((jnp.full((22,), Vocab.NA_TOK), messages[22:]))
            elif pending["outcome"] == "accepted":
                raise ValueError("accepted attempt lacks replay event")
            pending = next(attempts, None)
        if checked_ledger != arm["trades"] or filled != arm["filled"] or notional != arm["notional"]:
            raise ValueError("agent fill/notional accounting mismatch")
        external_indices={i for i,e in enumerate(arm["events"]) if e["source"]=="external"}
        if arm_name=="off" and (external_indices or arm["actions"]):
            raise ValueError("OFF cannot contain intervention events")
        covered=set()
        previous_stop = 0
        for action_id, action in enumerate(arm["actions"]):
            begin, end = action["event_start"], action["event_stop"]
            if action["index"] != action_id or not previous_stop <= begin <= end <= len(arm["events"]):
                raise ValueError("action event range mismatch")
            children = arm["events"][begin:end]
            if any(e["source"] != "external" or e["action_id"] != action_id for e in children):
                raise ValueError("background interleaved into atomic external action")
            if covered.intersection(range(begin,end)): raise ValueError("duplicate external action coverage")
            covered.update(range(begin,end))
            pre=arm["events"][begin-1] if begin else None
            if pre is None or pre["source"]!="background" or action["elapsed_ns"]!=pre["elapsed_ns"]:
                raise ValueError("intervention not at accepted background timestamp")
            if action["pre_midpoint"]!=pre["midpoint"] or action["post_midpoint"]!=(arm["events"][end-1]["midpoint"] if end>begin else pre["midpoint"]):
                raise ValueError("intervention pre/post midpoint mismatch")
            for event in children:
                external_raw=event["raw"]
                if external_raw[1]!=4 or external_raw[2]!=(0 if pair["config"].get("direction","buy")=="buy" else 1) or external_raw[6]!=0 or external_raw[7]!=0 or event["elapsed_ns"]!=action["elapsed_ns"]:
                    raise ValueError("intervention must be zero-delta configured-side Execute")
            before = arm["events"][begin-1]["filled"] if begin else 0
            after = arm["events"][end-1]["filled"] if end else 0
            if action["filled_before"] != before or action["filled_after"] != after:
                raise ValueError("action fill conservation mismatch")
            if action["background_index"] not in pair["config"]["child_after_messages"]:
                raise ValueError("unexpected intervention schedule")
            if not 0<=action["executed"]<=action["requested"] or action["shortfall"]<0:
                raise ValueError("invalid child execution/shortfall range")
            background_before=sum(e["source"]=="background" for e in arm["events"][:begin])
            if background_before!=action["background_index"] or action["executed"]!=after-before or action["requested"]!=pair["config"]["child_volume"] or action["shortfall"]!=action["requested"]-action["executed"]:
                raise ValueError("intervention schedule/volume mismatch")
            previous_stop = end
        if ledger != [(row["event_index"], row["simulator_trade"]) for row in arm["trades"]]:
            raise ValueError("full trade ledger mismatch")
        if covered!=external_indices: raise ValueError("external events lack exact action coverage")
        if arm_name=="on" and arm["status"]=="complete" and [a["background_index"] for a in arm["actions"]]!=list(pair["config"]["child_after_messages"]):
            raise ValueError("missing or duplicate intervention")
        if arm["status"]=="complete" and background_count!=pair["config"]["background_messages"]:
            raise ValueError("background horizon mismatch")
        for name, actual in (("asks",simulator.asks),("bids",simulator.bids),
                ("message_context",messages),("raw_context",raw),("book_context",books),
                ("history",np.asarray(history,dtype=np.int32).reshape(-1,14))):
            if not np.array_equal(actual, arm[f"final_{name}"]):
                raise ValueError(f"final {name} mismatch")
    return dict(status="verified", events=checked_events, trades=checked_trades,
                histories="encoded/raw/book/semantic", physical_fifo=True)
