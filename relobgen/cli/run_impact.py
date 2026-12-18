"""Generate fresh paired market-order interventions on fixed observed windows with replayable impact artifacts."""
from __future__ import annotations

import argparse
from dataclasses import asdict
import hashlib
import json
from pathlib import Path
import shlex
import subprocess
import sys

from relobgen.cli import run_rollout as rollout
from relobgen.configs import RolloutConfig
from relobgen.data.book_representation import prepare_model_book
from relobgen.data.resting_order_snapshots import RestingOrderSnapshots


def build_parser():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config",type=Path,required=True)
    parser.add_argument("--window-directory",type=Path)
    parser.add_argument("--baseline-directory",type=Path)
    parser.add_argument("--direction",choices=("buy","sell"),default="buy")
    parser.add_argument("--window-inventory",type=Path,required=True)
    parser.add_argument("--output-directory",type=Path,required=True)
    parser.add_argument("--date-from",required=True)
    parser.add_argument("--date-to",required=True)
    parser.add_argument("--simulator-capacity",type=int,default=2000)
    parser.add_argument("--child-volume",type=int,required=True)
    parser.add_argument("--calibration-message-file",type=Path,required=True)
    parser.add_argument("--observed-message-directory",type=Path,required=True)
    parser.add_argument("--max-candidate-attempts-per-message",type=int,default=100)
    parser.add_argument("--max-external-events",type=int,default=100000)
    return parser


def parse_args(argv=None):
    parser=build_parser();args=parser.parse_args(argv)
    import yaml
    try:
        if (args.window_directory is None)==(args.baseline_directory is None):
            raise ValueError("provide exactly one window-directory or baseline-directory")
        args.rollout_config=RolloutConfig.from_mapping(yaml.safe_load(args.config.read_text()))
        rollout._inclusive_dates(args.date_from,args.date_to)
        if args.simulator_capacity <= 0:
            raise ValueError("simulator capacity must be positive")
        if args.rollout_config.reference_selection not in ("uniform","selection_head") or args.rollout_config.baseline_init:
            raise ValueError("impact requires individual reference-first uniform/selection_head rollout")
        from relobgen.inference.impact import ImpactConfig
        args.impact_config=ImpactConfig(child_volume=args.child_volume,direction=args.direction,
            max_candidate_attempts_per_message=args.max_candidate_attempts_per_message,
            max_external_events=args.max_external_events)
        if args.rollout_config.num_messages_per_rollout!=500:
            raise ValueError("paired protocol requires 500 accepted messages")
    except (ValueError,TypeError,OSError) as error:
        parser.error(str(error))
    return args


def visible_executions(path, *, market_start_s=34200, market_end_s=57600):
    """Read uncapped visible executions, without treating fills as parent orders."""
    import csv
    from decimal import Decimal
    times=[];sizes=[]
    with Path(path).open() as stream:
        for row in csv.reader(stream):
            timestamp=int(Decimal(row[0])*1_000_000_000)
            if market_start_s*1_000_000_000<=timestamp<market_end_s*1_000_000_000 and int(row[1])==4:
                size=int(row[3])
                if size<=0: raise ValueError("nonpositive source execution size")
                times.append(timestamp);sizes.append(size)
    if times!=sorted(times): raise ValueError("source executions are not time ordered")
    return times,sizes


def calibration_evidence(path, child_volume):
    import statistics
    times,sizes=visible_executions(path)
    if not sizes: raise ValueError("calibration has no regular-session visible executions")
    median=statistics.median(sizes)
    if child_volume!=median:
        raise ValueError("child volume differs from explicitly selected visible-execution median proxy")
    return dict(path=str(Path(path).resolve()),sha256=_file_digest(path),
        definition="median individual visible execution size; parent market-order identity unavailable",
        session="[34200,57600)",count=len(sizes),median=median,child_volume=child_volume)


def observed_interval_volume(times,sizes,origin_ns,end_ns):
    import bisect
    if end_ns<origin_ns: raise ValueError("observed interval has negative duration")
    left=bisect.bisect_right(times,origin_ns);right=bisect.bisect_right(times,end_ns)
    return dict(volume=sum(sizes[left:right]),visible_executions=right-left,
        elapsed_seconds=(end_ns-origin_ns)/1e9,origin_ns=origin_ns,end_ns=end_ns,
        boundary="(conditioning endpoint, observed target endpoint]; equal-time rows cannot be individually aligned")


def exact_source_endpoints(path, targets):
    """Match source identity and supported Decimal/legacy float timestamp encodings."""
    import csv
    from decimal import Decimal
    wanted={}
    for target in targets:
        row=tuple(map(int,target)); key=(row[0],row[1],row[3] if row[1]==1 else None,row[2],row[5])
        
        if row not in wanted.setdefault(key,[]): wanted[key].append(row)
    matches={tuple(map(int,r)):[] for r in targets}
    with Path(path).open() as stream:
        for raw in csv.reader(stream):
            key=(int(raw[2]),int(raw[1]),int(raw[4]) if int(raw[1])==1 else None,(int(raw[5])+1)//2,min(9999,int(raw[3])))
            if key not in wanted: continue
            decimal=Decimal(raw[0]);exact=int(decimal*10**9)
            legacy=Decimal(float(raw[0]));legacy_ns=int(legacy)*10**9+int((legacy%1)*10**9)
            for row in wanted[key]:
                if row[8]*10**9+row[9] in (exact,legacy_ns): matches[row].append(exact)
    if any(len(set(values))!=1 for values in matches.values()):
        raise ValueError("source interval endpoint missing or ambiguous")
    return {key:values[0] for key,values in matches.items()}


def _file_digest(path):
    digest=hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda:stream.read(1024*1024),b""):
            digest.update(chunk)
    return digest.hexdigest()


def _source_provenance(root):
    def git(*arguments):
        return subprocess.run(["git",f"--git-dir={root / '.git'}",f"--work-tree={root}",*arguments],check=True,text=True,capture_output=True).stdout
    diff=git("diff","HEAD","--","relobgen")
    return dict(head=git("rev-parse","HEAD").strip(),snapshot_policy="live checkout; exact source hashes recorded before model load",
        dirty_diff_sha256=hashlib.sha256(diff.encode()).hexdigest(),
        source_sha256={str(path.relative_to(root)):_file_digest(path) for path in sorted((root/"relobgen").rglob("*.py"))})


def _validate_baseline_metadata(saved, current):
    for key in ("checkpoint_sha256","selection_head_sha256","resolved_config_sha256","training_config","rollout_config","calibration","alphatrade_commit"):
        if saved.get(key)!=current.get(key): raise ValueError(f"baseline provenance mismatch: {key}")
    old=saved.get("source",{});new=current["source"]
    policy_files={"relobgen/inference/impact.py","relobgen/inference/impact_artifact.py","relobgen/cli/run_impact.py","relobgen/cli/eval_impact.py"}
    if old.get("head")!=new["head"] or not old.get("source_sha256"):
        raise ValueError("baseline source provenance missing or different")
    if any(new["source_sha256"].get(name)!=digest for name,digest in old["source_sha256"].items() if name not in policy_files):
        raise ValueError("baseline model/replay source differs outside intervention changes")


def run_command(args, *, command):
    import jax
    import numpy as np
    from collections import Counter
    from relobgen.inference.impact import array_digest,run_impact_pair,validate_baseline
    from relobgen.inference.impact_artifact import save_impact_artifact,load_impact_artifact
    from relobgen.tokenization.encoding import Vocab
    from relobgen.training.init_train import load_train_config_from_checkpoint
    config=args.rollout_config
    train=load_train_config_from_checkpoint(str(config.checkpoint_directory),step=config.checkpoint_step)
    if train.token.factorization!="reference_first" or train.data.book_representation!="raw_l2":
        raise ValueError("impact requires reference-first raw_l2 checkpoint")
    root=Path(__file__).resolve().parents[2];source=_source_provenance(root)
    calibration=calibration_evidence(args.calibration_message_file,args.child_volume)
    calibration_date=rollout._date_from_stem(args.calibration_message_file)
    if not train.data.val_date_from<=calibration_date<=train.data.val_date_to:
        raise ValueError("calibration date is outside validation partition")
    input_root=args.baseline_directory or args.window_directory
    pattern="*/*/pair_*/manifest.json" if args.baseline_directory else "*/*/manifest.json"
    leaves=sorted(input_root.glob(pattern))
    leaves=[leaf for leaf in leaves if args.date_from<=(leaf.parent.parent.parent.name if args.baseline_directory else leaf.parent.parent.name)<=args.date_to]
    frozen_inventory=json.loads(args.window_inventory.read_text())
    actual_names=[str(leaf.parent.relative_to(input_root)) for leaf in leaves]
    if not leaves or sorted(frozen_inventory)!=actual_names: raise ValueError("window collection differs from frozen inventory")
    counts=Counter(leaf.parent.parent.parent.name if args.baseline_directory else leaf.parent.parent.name for leaf in leaves)
    if any(n!=config.num_windows_per_date for n in counts.values()): raise ValueError("windows per date differ from protocol")
    selected=[];inventory=[];selection_metadata=[];baselines=[]
    for leaf in leaves:
        digest=_file_digest(leaf)
        if digest!=frozen_inventory[str(leaf.parent.relative_to(input_root))]: raise ValueError("window metadata differs from frozen inventory")
        if args.baseline_directory:
            saved_pair,saved_metadata=load_impact_artifact(leaf.parent)
            baselines.append((saved_pair,saved_metadata))
            original=saved_metadata["selected_window"]
        else:
            original=json.loads(leaf.read_text())["metadata"]["selected_window"]
        window=rollout.SelectedWindow(**{k:Path(v) if k in ("message_file","book_file") else v for k,v in original.items()})
        if window.date==calibration_date: raise ValueError("calibration/evaluation dates overlap")
        selected.append(window);selection_metadata.append(dict(path=str(leaf.resolve()),sha256=digest))
        relative=f"{window.date}/{window.start_idx:08d}/pair_0000"
        if (args.output_directory/relative).exists(): raise FileExistsError(args.output_directory/relative)
        inventory.append(relative)
    preparation=rollout._prepare_method_configuration(args,train);config=args.rollout_config
    checkpoint_root=Path(config.checkpoint_directory)
    checkpoint_hashes={str(p.relative_to(checkpoint_root)):_file_digest(p) for p in sorted((checkpoint_root/f"checkpoint_{config.checkpoint_step}").rglob("*")) if p.is_file()}
    selector_root=Path(config.selection_head_checkpoint_directory) if config.reference_selection=="selection_head" else None
    selection_hashes={} if selector_root is None else {str(p.relative_to(selector_root)):_file_digest(p) for p in sorted((selector_root/f"checkpoint_{config.selection_head_checkpoint_step}").rglob("*")) if p.is_file()}
    if not checkpoint_hashes or (selector_root is not None and not selection_hashes): raise ValueError("checkpoint files unavailable")
    metadata=dict(command=command,collection_inventory=inventory,source=source,calibration=calibration,
        baseline_reused=bool(args.baseline_directory),checkpoint_sha256=checkpoint_hashes,selection_head_sha256=selection_hashes,
        resolved_config_sha256=_file_digest(checkpoint_root/"resolved_config.json"),alphatrade_commit=preparation["alphatrade_commit"],
        training_config=train.to_dict(),rollout_config=config.to_dict(),impact_config=asdict(args.impact_config),
        runtime=dict(backend=jax.default_backend(),devices=[str(d) for d in jax.devices()]),
        seed_policy="window_seed/generation_seed; fold_in(window RNG, repeat0); same initial RNG for ON and OFF, which may be reused")
    if args.baseline_directory:
        for _,saved_metadata in baselines: _validate_baseline_metadata(saved_metadata,metadata)
    # Verify initial states and observed source endpoints before restoring model.
    prepared=[];day_targets={};snapshots_cache={}
    for window in selected:
        if window.date not in snapshots_cache: snapshots_cache[window.date]=RestingOrderSnapshots(rollout._paired_resting_order_file(window.message_file))
        start,initial_l2,condition_raw,condition_l2,reference_raw,reference_l2=rollout._initialize_window(args,train,window,snapshots_cache[window.date],preparation["model_book_levels"])
        if len(reference_raw)<500: raise ValueError("window requires 500 observed future messages")
        if not args.baseline_directory:
            day_targets.setdefault(window.date,[]).extend((condition_raw[-1],reference_raw[299],reference_raw[499]))
        if args.baseline_directory:
            saved_pair,_=baselines[len(prepared)]
            rng=jax.random.fold_in(rollout._window_rng(jax,config.generation_seed,window),0)
            validate_baseline(start,rng,saved_pair,args.impact_config,tick_size=train.data.tick_size,
                rollout_l2_levels=config.rollout_l2_levels,token_config=train.token)
        prepared.append((start,reference_raw))
    observed={}
    for date,targets in day_targets.items():
        raw_file=args.observed_message_directory/f"xnas-itch-{date.replace('-','')}.mbo_message.csv"
        observed[date]=(visible_executions(raw_file),exact_source_endpoints(raw_file,targets),dict(path=str(raw_file.resolve()),sha256=_file_digest(raw_file)))
    model_book=prepare_model_book(rollout._load_window(selected[0])[1][:train.model.context_messages],book_grid_levels=preparation["model_book_levels"],tick_size=train.data.tick_size)
    attempt,encode,selector_factory=rollout._restore_rollout_model(args,train,model_book,preparation)
    completed=0
    for pair_index,(window,(start,reference_raw),selection) in enumerate(zip(selected,prepared,selection_metadata)):
        print(f"{args.direction} pair {window.date}/{window.start_idx}; reused OFF={bool(args.baseline_directory)}",flush=True)
        if args.baseline_directory:
            intervals=baselines[pair_index][0]["observed_intervals"]
            raw_identity=baselines[pair_index][1]["observed_source"]
        else:
            (times,sizes),endpoints,raw_identity=observed[window.date]
            origin=endpoints[tuple(map(int,start.raw_message_context[-1]))];intervals={}
            for n in (300,500):
                interval=observed_interval_volume(times,sizes,origin,endpoints[tuple(map(int,reference_raw[n-1]))])
                interval["parent_volume_fraction"]=None if not interval["volume"] else args.impact_config.target_volume/interval["volume"]
                intervals[str(n)]=interval
        rng=jax.random.fold_in(rollout._window_rng(jax,config.generation_seed,window),0)
        pair=run_impact_pair(start,rng,config=args.impact_config,attempt_one_step=attempt,encode_accepted=encode,
            reference_selector_factory=selector_factory,baseline_pair=baselines[pair_index][0] if args.baseline_directory else None,
            tick_size=train.data.tick_size,rollout_l2_levels=config.rollout_l2_levels,
            encoding=Vocab().ENCODING,token_config=train.token,session_end_ns=(train.data.market_end_s or 86400)*10**9)
        pair["observed_intervals"]=intervals
        destination=args.output_directory/window.date/f"{window.start_idx:08d}"/"pair_0000"
        save_impact_artifact(pair,destination,metadata={**metadata,"selected_window":{k:str(v) if isinstance(v,Path) else v for k,v in window._asdict().items()},
            "window_selection":selection,"baseline_source":selection if args.baseline_directory else None,
            "observed_source":raw_identity,"initial_context_sha256":array_digest(start.message_context,start.raw_message_context,start.book_context)})
        completed+=pair["status"]=="complete"
        print(f"Artifact: {destination}; status={pair['status']}",flush=True)
    if source!=_source_provenance(root): raise RuntimeError("source changed during paired generation")
    return 0 if completed==len(inventory) else 2


def main(argv=None):
    args=parse_args(argv)
    command=shlex.join([sys.executable,"-m","relobgen.cli.run_impact",*(sys.argv[1:] if argv is None else argv)])
    return run_command(args,command=command)


if __name__=="__main__":
    raise SystemExit(main())
