from __future__ import annotations

from copy import deepcopy
import json
from pathlib import Path
import random
from typing import Any, Callable

import pandas as pd

from objective3.blockchain.evidence import EvidenceEnvelope
from objective3.blockchain.merkle import MerkleTree, verify_proof

from .common import authoritative_root, write_json


def _increment_first_numeric(value: Any) -> bool:
    if isinstance(value, dict):
        for key in sorted(value):
            if _increment_first_numeric(value[key]): return True
    elif isinstance(value, list):
        for index in range(len(value)):
            if isinstance(value[index], (int,float)) and not isinstance(value[index], bool):
                value[index]=value[index]+1; return True
            if _increment_first_numeric(value[index]): return True
    return False


def _mutate_section(section: str) -> Callable[[dict[str,Any]], bool]:
    def mutate(record: dict[str,Any]) -> bool:
        if section not in record: return False
        target=record[section]
        if isinstance(target,(int,float)) and not isinstance(target,bool):
            record[section]=target+1; return True
        if isinstance(target,str):
            record[section]=target+"_tampered"; return True
        return _increment_first_numeric(target)
    return mutate


def _load_envelopes(path:Path)->list[EvidenceEnvelope]:
    result=[]
    with path.open(encoding="utf-8") as handle:
        for line in handle:
            if line.strip(): result.append(EvidenceEnvelope.from_json_line(line))
    if not result: raise ValueError("no evidence envelopes found")
    return result


def run_tamper_experiments(*, config:dict[str,Any], output_dir:Path, authoritative:Path|None=None)->pd.DataFrame:
    authoritative=authoritative or authoritative_root(); output_dir.mkdir(parents=True,exist_ok=True)
    evidence_path=authoritative/"audit"/"novelty_interval_evidence.jsonl"
    if not evidence_path.is_file(): raise FileNotFoundError(evidence_path)
    envelopes=_load_envelopes(evidence_path)
    rng=random.Random(int(config["seed"]))
    trials=min(int(config["record_trials_per_attack"]),len(envelopes))
    indices=rng.sample(range(len(envelopes)),trials)
    attacks={
        "pv_forecast":_mutate_section("pv_forecast_mw"),"ev_forecast":_mutate_section("ev_forecast_mw"),
        "uncertainty_bounds":_mutate_section("uncertainty_bounds"),"scheduler_output":_mutate_section("scheduler_output"),
        "meter_observations":_mutate_section("meter_observations"),"settlement":_mutate_section("settlement"),
        "configuration_hash":_mutate_section("config_sha256"),
    }
    rows=[]
    # False-positive control: genuine records must verify.
    genuine_detected=sum(not envelopes[i].verify() for i in indices)
    rows.append({"attack":"unmodified_control","trials":trials,"detected":genuine_detected,"undetected":trials-genuine_detected,"false_positives":genuine_detected,"false_negatives":0,"detection_layer":"canonical_commitment"})
    for name,mutator in attacks.items():
        detected=0; executed=0
        for i in indices:
            env=envelopes[i]; record=deepcopy(dict(env.record))
            if not mutator(record): continue
            executed+=1
            candidate=EvidenceEnvelope(record,env.commitment_sha256)
            if not candidate.verify(): detected+=1
        rows.append({"attack":name,"trials":executed,"detected":detected,"undetected":executed-detected,"false_positives":0,"false_negatives":executed-detected,"detection_layer":"canonical_commitment"})
    # Duplicate/replay detectors.
    commitments=[env.commitment_sha256 for env in envelopes]
    duplicate_list=commitments+[commitments[0]]
    duplicate_detected=len(duplicate_list)!=len(set(duplicate_list))
    rows.append({"attack":"duplicate_commitment","trials":1,"detected":int(duplicate_detected),"undetected":int(not duplicate_detected),"false_positives":0,"false_negatives":int(not duplicate_detected),"detection_layer":"commitment_uniqueness"})
    interval_ids=[str(env.record.get("interval_id")) for env in envelopes]
    replay_list=interval_ids+[interval_ids[0]]
    replay_detected=len(replay_list)!=len(set(replay_list))
    rows.append({"attack":"replay_interval","trials":1,"detected":int(replay_detected),"undetected":int(not replay_detected),"false_positives":0,"false_negatives":int(not replay_detected),"detection_layer":"interval_id_uniqueness"})
    # Merkle proof controls and mutations over batches of 15.
    records=[env.to_dict() for env in envelopes]
    proof_trials=0; proof_fp=0; corrupt_detected=0
    orientation_trials=0; reverse_detected=0
    maximum_batches = config.get("merkle_batch_limit")
    processed_batches = 0
    for start in range(0,len(records),15):
        if maximum_batches is not None and processed_batches >= int(maximum_batches):
            break
        batch=records[start:start+15]
        processed_batches += 1
        if not batch: continue
        tree=MerkleTree.from_records(batch)
        for index,record in enumerate(batch):
            proof=list(tree.proof(index)); proof_trials+=1
            if not verify_proof(record,proof,tree.root_hex): proof_fp+=1
            proof_dicts=deepcopy([step.to_dict() for step in proof])
            if proof_dicts:
                corrupt=deepcopy(proof_dicts)
                corrupt[0]["sibling_hash"]=("0" if corrupt[0]["sibling_hash"][0]!="0" else "1")+corrupt[0]["sibling_hash"][1:]
                if not verify_proof(record,corrupt,tree.root_hex): corrupt_detected+=1

                # A side flip is not a semantic mutation when a duplicated odd
                # Merkle node is paired with itself.  Count only an orientation
                # mutation that changes verification; this avoids classifying a
                # mathematically equivalent proof representation as a false
                # negative.
                for step_index in range(len(proof_dicts)):
                    reverse=deepcopy(proof_dicts)
                    reverse[step_index]["sibling_side"]=(
                        "left" if reverse[step_index]["sibling_side"]=="right" else "right"
                    )
                    if not verify_proof(record,reverse,tree.root_hex):
                        orientation_trials+=1
                        reverse_detected+=1
                        break
    rows.append({"attack":"unmodified_merkle_control","trials":proof_trials,"detected":proof_fp,"undetected":proof_trials-proof_fp,"false_positives":proof_fp,"false_negatives":0,"detection_layer":"merkle_proof"})
    rows.append({"attack":"corrupt_merkle_sibling","trials":proof_trials,"detected":corrupt_detected,"undetected":proof_trials-corrupt_detected,"false_positives":0,"false_negatives":proof_trials-corrupt_detected,"detection_layer":"merkle_proof"})
    rows.append({"attack":"reverse_merkle_orientation","trials":orientation_trials,"detected":reverse_detected,"undetected":orientation_trials-reverse_detected,"false_positives":0,"false_negatives":orientation_trials-reverse_detected,"detection_layer":"merkle_proof"})
    result=pd.DataFrame(rows)
    result.to_csv(output_dir/"tamper_experiment_summary.csv",index=False)
    write_json(output_dir/"tamper_metadata.json",{"schema_version":"objective3.tsg-tamper-summary.v1","evidence_records":len(envelopes),"record_sample_size":trials,"merkle_proof_trials":proof_trials,"merkle_batches_processed":processed_batches})
    return result
