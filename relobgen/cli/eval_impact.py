"""Evaluate persisted impact pairs; optionally verify complete simulator replay."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import shutil
import tempfile


def build_parser():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-directory",type=Path,required=True)
    parser.add_argument("--output-directory",type=Path,required=True)
    parser.add_argument("--verify-replay",action="store_true")
    parser.add_argument("--pair-inventory",type=Path,help="explicit fixed subset mapping pair paths to manifest SHA256")
    parser.add_argument("--bootstrap-replicates",type=int,default=1000)
    parser.add_argument("--bootstrap-seed",type=int,default=42)
    return parser


def run_command(args):
    from relobgen.evaluation.impact import evaluate_impact
    from relobgen.inference.impact_artifact import load_impact_artifact,verify_impact_replay
    if args.output_directory.exists():
        raise FileExistsError(args.output_directory)
    subset_path=getattr(args,"pair_inventory",None)
    subset=json.loads(subset_path.read_text()) if subset_path else None
    if subset is not None:
        if not subset or any(Path(name).is_absolute() or ".." in Path(name).parts for name in subset):
            raise ValueError("invalid explicit pair inventory")
        leaves=[args.input_directory/name/"manifest.json" for name in sorted(subset)]
    else:
        leaves=sorted(args.input_directory.glob("*/*/pair_*/manifest.json"))
    if not leaves:
        raise ValueError("no impact pair artifacts found")
    pairs=[];windows=[];verification=[];provenance=[]
    cohort=None
    inventory=None
    actual_inventory=[str(leaf.parent.relative_to(args.input_directory)) for leaf in leaves]
    for leaf in leaves:
        if subset is not None and (not leaf.is_file() or hashlib.sha256(leaf.read_bytes()).hexdigest()!=subset[str(leaf.parent.relative_to(args.input_directory))]):
            raise ValueError("explicit pair inventory manifest missing or changed")
        pair,metadata=load_impact_artifact(leaf.parent)
        expected=metadata.get("collection_inventory")
        if expected is None or (subset is None and sorted(expected)!=actual_inventory) or (subset is not None and not set(actual_inventory)<=set(expected)):
            raise ValueError("impact collection inventory is missing, partial, or inconsistent")
        if inventory is not None and sorted(expected)!=inventory:
            raise ValueError("inconsistent original collection inventory")
        inventory=sorted(expected)
        identity={key:metadata.get(key) for key in (
            "source","alphatrade_commit","checkpoint_sha256","resolved_config_sha256",
            "selection_head_sha256","training_config","rollout_config","impact_config","calibration")}
        identity.update(tick_size=pair["tick_size"],token_factorization=pair["token_factorization"])
        if cohort is not None and identity != cohort:
            raise ValueError("incompatible impact evaluation cohort")
        cohort=identity
        pairs.append(pair)
        selected=metadata["selected_window"]
        windows.append(f"{selected['date']}/{selected['start_idx']}")
        provenance.append(dict(artifact=str(leaf.parent.resolve()),metadata=metadata))
        if args.verify_replay:
            verification.append(dict(artifact=str(leaf.parent),**verify_impact_replay(pair)))
    summary=evaluate_impact(pairs,windows,
        bootstrap_replicates=args.bootstrap_replicates,bootstrap_seed=args.bootstrap_seed)
    summary["collection_status"]=f"partial{len(pairs)}_of{len(inventory)}" if len(pairs)!=len(inventory) else "complete"
    summary["full_study_requested_pairs"]=len(inventory)
    summary["included_pairs"]=len(pairs)
    summary["not_included_pairs"]=len(inventory)-len(pairs)
    summary["direction"]=pairs[0]["config"].get("direction","buy")
    if subset_path:
        summary["fixed_pair_inventory_sha256"]=hashlib.sha256(subset_path.read_bytes()).hexdigest()
    summary["provenance"]=provenance
    summary["replay_verification"]=verification if args.verify_replay else {"status":"not_requested"}
    args.output_directory.parent.mkdir(parents=True,exist_ok=True)
    temporary=Path(tempfile.mkdtemp(prefix=".impact-eval-",dir=args.output_directory.parent))
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        tick=pairs[0]["tick_size"]
        figure,axis=plt.subplots(figsize=(10,5))
        x=[row["background_index"] for row in summary["curve"]]
        y=[float("nan") if row["mean"] is None else row["mean"]/tick for row in summary["curve"]]
        axis.plot(x,y,label="ON minus OFF")
        lower=[float("nan") if row["ci95"] is None else row["ci95"][0]/tick for row in summary["curve"]]
        upper=[float("nan") if row["ci95"] is None else row["ci95"][1]/tick for row in summary["curve"]]
        axis.fill_between(x,lower,upper,alpha=.2,label="Conditional window bootstrap 95% interval")
        for stage,marker in (("before","o"),("after","x")):
            children=summary["child_effects"]
            axis.scatter([c["background_index"] for c in children],[float("nan") if c[stage]["mean"] is None else c[stage]["mean"]/tick for c in children],marker=marker,label=f"Child {stage}",s=22)
        for n in pairs[0]["config"]["child_after_messages"]: axis.axvline(n,color="gray",alpha=.3,linewidth=1)
        axis.axhline(0,color="black",linewidth=.5)
        axis.set(xlabel="Accepted background messages (arms have separate exchange clocks)",ylabel="Midpoint difference (ticks)")
        axis.legend();figure.tight_layout()
        for extension in ("png","pdf"): figure.savefig(temporary/f"impact_curve.{extension}")
        plt.close(figure)
        summary["tick_size"]=tick
        (temporary/"summary.json").write_text(json.dumps(summary,indent=2,sort_keys=True,allow_nan=False)+"\n")
        if args.output_directory.exists():
            raise FileExistsError(args.output_directory)
        temporary.rename(args.output_directory)
    except BaseException:
        shutil.rmtree(temporary,ignore_errors=True)
        raise
    print(f"Impact evaluation: {args.output_directory}; complete={summary['completed_pairs']}/{len(pairs)}")
    return 0 if not summary["incomplete_pairs"] else 2


def main(argv=None):
    return run_command(build_parser().parse_args(argv))


if __name__=="__main__":
    raise SystemExit(main())
