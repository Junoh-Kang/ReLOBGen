"""Paired elapsed-time impact, with equal-window cluster uncertainty."""
from __future__ import annotations

import math
import numpy as np


def _price_at(pair, arm, background_index):
    price=pair["initial_midpoint"]
    for event in pair[arm]["events"]:
        if event["background_index"]>background_index: break
        price=event["midpoint"]
    return price


def pair_effect(pair, background_index):
    if pair["status"]!="complete" or not 0<=background_index<=pair["config"]["background_messages"]:
        return None
    on=_price_at(pair,"on",background_index);off=_price_at(pair,"off",background_index)
    return None if on is None or off is None else float(on-off)


def cluster_estimate(values, window_ids, *, replicates=1000, seed=42):
    """Average repeats within windows, then average independent windows equally."""
    if len(values) != len(window_ids):
        raise ValueError("cluster values and windows must align")
    if isinstance(replicates, bool) or not isinstance(replicates, int) or replicates <= 0:
        raise ValueError("bootstrap replicates must be a positive integer")
    groups = {}
    for value, window in zip(values, window_ids):
        if value is not None and math.isfinite(value):
            groups.setdefault(str(window), []).append(value)
    means = np.asarray([np.mean(values) for values in groups.values()], dtype=float)
    result = dict(mean=None if not len(means) else float(means.mean()),
        covered_windows=len(means), covered_pairs=sum(map(len,groups.values())),
        ci95=None, uncertainty_reason=None)
    if len(means) < 2:
        result["uncertainty_reason"] = "fewer_than_two_independent_windows"
    else:
        rng = np.random.default_rng(seed)
        draws = means[rng.integers(0,len(means),size=(replicates,len(means)))].mean(axis=1)
        result["ci95"] = np.quantile(draws,[0.025,0.975]).tolist()
    return result


def evaluate_impact(pairs, window_ids, *, bootstrap_replicates=1000, bootstrap_seed=42):
    if len(pairs)!=len(window_ids) or not pairs: raise ValueError("pairs and windows must align")
    protocol=pairs[0]["config"]
    if any(p["config"]!=protocol for p in pairs): raise ValueError("impact evaluation requires one common protocol")
    def estimate(values):
        return cluster_estimate(values,window_ids,replicates=bootstrap_replicates,seed=bootstrap_seed)
    horizon=protocol["background_messages"]
    curves=[dict(background_index=n,**estimate([pair_effect(p,n) for p in pairs])) for n in range(horizon+1)]
    diagnostics=[]
    for pair,window in zip(pairs,window_ids):
        filled=pair["on"]["filled"];target=protocol["child_volume"]*len(protocol["child_after_messages"])
        elapsed={arm:pair[arm]["events"][-1]["elapsed_ns"]/1e9 if pair[arm]["events"] else 0 for arm in ("on","off")}
        diagnostics.append(dict(window=str(window),status=pair["status"],filled=filled,target_volume=target,
            fill_rate=filled/target,shortfall=target-filled,
            execution_vwap=None if not filled else pair["on"]["notional"]/filled,
            on_reason=pair["on"]["reason"],off_reason=pair["off"]["reason"],elapsed_seconds=elapsed,
            actions=pair["on"]["actions"],observed_intervals=pair.get("observed_intervals",{})))
    replayability={}
    for arm in ("on","off"):
        replayability[arm]={}
        for event_type in ("add","cancel","delete","execute"):
            attempts=[a for p in pairs for a in p[arm]["attempts"] if a["outcome"] in ("accepted","rejected") and a["validity"]["event_type"]==event_type]
            row=dict(attempted=len(attempts))
            for indicator in ("invalid_field","invalid_reference","correction","rejection"):
                values=[a["validity"].get(indicator) if indicator.startswith("invalid") else (a.get("corrected",False) if indicator=="correction" else a["outcome"]=="rejected") for a in attempts]
                available=[v for v in values if v is not None]
                row[indicator]=dict(count=sum(map(bool,available)),rate=None if not available else sum(map(bool,available))/len(available))
            replayability[arm][event_type]=row
    child_effects=[]
    for n in protocol["child_after_messages"]:
        item=dict(background_index=n)
        for stage,key in (("before","pre_midpoint"),("after","post_midpoint")):
            values=[]
            for pair in pairs:
                action=next((a for a in pair["on"]["actions"] if a["background_index"]==n),None)
                off=_price_at(pair,"off",n)
                values.append(None if pair["status"]!="complete" or action is None or action[key] is None or off is None else action[key]-off)
            item[stage]=estimate(values)
        child_effects.append(item)
    completed=sum(p["status"]=="complete" for p in pairs)
    return dict(schema_version=2,protocol="repeated_market_order_intervention",
        requested_pairs=len(pairs),completed_pairs=completed,incomplete_pairs=len(pairs)-completed,
        requested_windows=len(set(map(str,window_ids))),exclusions=[d for d in diagnostics if d["status"]!="complete"],
        midpoint="(best_ask+best_bid)/2; undefined when either side absent",
        effect="ON minus OFF; same accepted background index, potentially different exchange elapsed times",
        curve=curves,child_effects=child_effects,endpoints={str(n):curves[n] for n in (*protocol["child_after_messages"],horizon)},
        uncertainty="conditional bootstrap of nonoverlapping selected windows; repeats averaged within window; no independent-day claim",
        bootstrap_replicates=bootstrap_replicates,bootstrap_seed=bootstrap_seed,pairs=diagnostics,replayability=replayability,
        execution={key:estimate([d[key] if d["status"]=="complete" else None for d in diagnostics]) for key in ("fill_rate","shortfall","execution_vwap")},
        interpretation="Both arms generated from the same current source, checkpoint, initial context and RNG. Pairing does not imply identical future shocks after intervention.")
