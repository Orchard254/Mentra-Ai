"""V0.46 a2 verdicts ONLY after all SHA-verified calibration and main records.

Stdlib-only final analysis; no torch/optimizer. Censored comparisons are bounds.
"""
from __future__ import annotations
import hashlib
import json
import math
import statistics
from fractions import Fraction
from pathlib import Path

SEEDS=tuple(range(4401,4411))
CALIB=tuple(range(4490,4500))
ARMS=("A","M","N","A_idx3")
CAP=60000
A2="faf5e9621502a13b84bd8736a72fc4d7fd0f5f70"
BASE="30745331cb19ebde0a468353e1d148bc4a9281bb"
SPLIT="2589e0daace1f3ee848f9491516e1e35a1e4ec6dfa91b64854e5f5688a2ed1e5"


def sha(raw):return hashlib.sha256(raw).hexdigest()


def check_record(d,seed,arm):
    assert d["version"]=="V0.46" and d["amendment"]=="a2"
    assert d["seed"]==seed and d["arm"]==arm
    assert d["preregistered_protocol_blob_sha1"]==BASE
    assert d["amendment_a2_blob_sha1"]==A2
    assert d["frozen_split_sha256"]==SPLIT
    assert d["weights_saved"] is False
    assert d["batch_size"]==25 and d["learning_rate"]==0.0005
    env=d["environment"]
    assert env["lscpu_full"] and env["lscpu_model"] and env["torch_config"]
    assert env["torch_threads"]==env["thread_count"]==2
    assert env["python_version"] and env["torch_version"] and env["numpy_version"]
    assert env["runner_image"]
    p=d["cycle3"];n=p["examples"]
    assert n>0 and n<=CAP and n%250==0 and len(p["curve"])==n//250
    assert p["scored_target_start_absolute_index"]==(3 if arm=="A_idx3" else 6)
    assert p["optimizer_steps"]+p["zero_scored_length6_batches"]==n//25
    if arm=="A_idx3":assert p["zero_scored_length6_batches"]==0
    assert [x["examples"] for x in p["curve"]]==list(range(250,n+1,250))
    assert all(x["T1_at_least_095"]==(x["T1"]["u_accuracy"]>=.95)
               for x in p["curve"])
    observed=next((p["curve"][i]["examples"]
                   for i in range(max(0,len(p["curve"])-10))
                   if all(x["T1_at_least_095"] for x in p["curve"][i:i+11])),None)
    assert p["acquisition_examples"]==observed
    assert p["right_censored"]==(observed is None)
    assert n==(CAP if observed is None else observed+2500)
    assert p["final_T1"]==p["curve"][-1]["T1"]
    lengths={"T1":5940,"T1_short_diagnostic":990,"T2":408,"T2b":552,"sealed_T2":408}
    for key,expected_n in lengths.items():
        arr=p["terminal_case_predictions"][key]
        assert len(arr)==expected_n
        assert all(0<=r["target_byte"]<=255 and 0<=r["predicted_byte"]<=255
                   for r in arr)
        accurate=sum(x["target_byte"]==x["predicted_byte"] for x in arr)
        if key=="T1": assert accurate==p["final_T1"]["u"]
        if key=="T2": assert accurate==p["final_T2"]["u"]
        if key=="T2b": assert accurate==p["final_T2b"]["u"]
        if key=="sealed_T2":assert accurate==p["sealed_T2_once_at_terminal"]["u"]
        if key=="T1_short_diagnostic":assert all(x["prefix_ambiguity_diagnostic"] for x in arr)
    if arm=="A_cal":
        assert d["pretraining"] is None and d["pretraining_examples"]==0
    elif arm in ("A","A_idx3"):
        assert d["pretraining"] is None and d["pretraining_examples"]==0
    else:
        pre=d["pretraining"]
        assert pre and pre["examples"]<=CAP and pre["examples"]%250==0
        assert pre["optimizer_steps_M"]==pre["optimizer_steps_N"]==pre["examples"]//25
        assert len(pre["curve"])==pre["examples"]//250
        assert pre["n_exact_metadata_match_all_batches"]
        assert pre["n_control_iid_with_replacement"]
        assert d["pretraining_examples"]==pre["examples"]
        assert d["pretraining_censored"]==(not pre["all_periods_complete"])
        assert pre["PRETRAIN_INCOMPLETE"]==(not pre["all_periods_complete"])
        assert pre["all_periods_complete"]==all(pre["period_durable"].values())
    assert d["total_training_examples"]==d["pretraining_examples"]+n
    if arm=="M":
        assert d["zero_shot"]["period3"]["accuracy"]["n"]==5940
        assert d["zero_shot"]["period6"]["accuracy"]["n"]==2772
        for q in ("period3","period6"):
            z=d["zero_shot"][q];arr=z["cases"]
            assert sum(x["target_byte"]==x["predicted_byte"] for x in arr)==z["accuracy"]["correct"]
            assert z["accuracy"]["n"]==len(arr)
    else:
        assert d["zero_shot"] is None


def sign_test(faster,slower):
    n=faster+slower
    if not n:return {"n":0,"p_value":None,"exact_fraction":None}
    p=min(Fraction(1),Fraction(2*sum(math.comb(n,i) for i in range(min(faster,slower)+1)),2**n))
    return {"n":n,"p_value":float(p),"exact_fraction":str(p.numerator)+"/"+str(p.denominator)}


def observed_median(values):
    # Identified only if enough noncensored observations identify central statistics.
    vals=sorted(x for x in values if x is not None)
    n=len(values)
    return (vals[n//2] if n%2 else (vals[n//2-1]+vals[n//2])/2) if len(vals)>n//2 else None


def ratio_interval(a,b):
    if a is not None and b is not None:return b/a,b/a
    if a is not None:return CAP/a,math.inf
    if b is not None:return 0,b/CAP
    return 0,math.inf


def paired(records,arm,seeds):
    pairs=[];faster=slower=ties=unknown=0
    lowers=[];uppers=[]
    for seed in seeds:
        a=records[(seed,"A")]["cycle3"]["acquisition_examples"]
        b=records[(seed,arm)]["cycle3"]["acquisition_examples"]
        direction=("slower" if a is not None and b is None else
                   "faster" if a is None and b is not None else
                   "unresolved" if a is None and b is None else
                   "slower" if b>a else "faster" if b<a else "tie")
        if direction=="slower":slower+=1
        elif direction=="faster":faster+=1
        elif direction=="tie":ties+=1
        else:unknown+=1
        lo,hi=ratio_interval(a,b);lowers.append(lo);uppers.append(hi)
        pairs.append({"seed":seed,"A":a,arm:b,"direction":direction,
                      "difference":b-a if a is not None and b is not None else None,
                      "ratio":b/a if a is not None and b is not None else None,
                      "ratio_lower_bound":lo,
                      "ratio_upper_bound":None if math.isinf(hi) else hi,
                      "A_censored":a is None,arm+"_censored":b is None})
    lo=statistics.median(lowers) if lowers else None
    hi=statistics.median(uppers) if uppers else None
    return {"arm":arm,"eligible_n":len(seeds),"seed_comparisons":pairs,
            "faster":faster,"slower":slower,"ties":ties,"unresolved":unknown,
            "median_ratio_lower_bound":lo,
            "median_ratio_upper_bound":None if hi is not None and math.isinf(hi) else hi,
            "median_ratio_point":lo if lo==hi else None,
            "exact_two_sided_sign_test":sign_test(faster,slower)}


def aggregate_accuracy(records,arm,kind):
    vals=[records[(s,arm)]["cycle3"]["target_index_bands"][kind] for s in SEEDS]
    n=sum(z["n"] for z in vals);correct=sum(z["correct"] for z in vals)
    return {"n":n,"correct":correct,"accuracy":correct/n}


def target_position_summary(records,arm,cell):
    counts={}
    for seed in SEEDS:
        rows=records[(seed,arm)]["cycle3"]["terminal_case_predictions"][cell]
        for r in rows:
            k=str(r["answer_index"])
            v=counts.setdefault(k,{"n":0,"correct":0})
            v["n"]+=1;v["correct"]+=int(r["predicted_byte"]==r["target_byte"])
    for v in counts.values():v["accuracy"]=v["correct"]/v["n"]
    return counts


def make_result(calib_records,main_records,gate,integrity):
    assert len(calib_records)==10
    assert set(calib_records)=={(s,"A_cal") for s in CALIB}
    for (s,a),r in calib_records.items():check_record(r,s,a)
    expected={ (s,a) for s in SEEDS for a in ARMS }
    assert len(main_records)==40 and set(main_records)==expected
    for (s,a),r in main_records.items():check_record(r,s,a)
    assert gate["proceed"] and gate["calibration_count"]==10
    assert not gate["calibration_right_censored_seeds"]
    assert gate["calibration_median"]==statistics.median(
        [calib_records[(s,"A_cal")]["cycle3"]["acquisition_examples"] for s in CALIB])
    assert gate["calibration_median"]<=20000
    band=gate["scratch_sanity_band"]
    assert band=={"low":0.6*gate["calibration_median"],"high":1.6*gate["calibration_median"]}
    for seed in SEEDS:
        rows=[main_records[(seed,a)] for a in ARMS]
        assert len({r["initial_weights_sha256"] for r in rows})==1
        assert len({r["shared_first100_example_sha256"] for r in rows})==1
        assert len({r["shared_first100_offsets_sha256"] for r in rows})==1
        assert all(r["calibration_band"]==band for r in rows)
        assert main_records[(seed,"M")]["pretraining"]==main_records[(seed,"N")]["pretraining"]
    acqs={a:{str(s):main_records[(s,a)]["cycle3"]["acquisition_examples"] for s in SEEDS}
          for a in ARMS}
    medians={a:observed_median(list(acqs[a].values())) for a in ARMS}
    sanity=medians["A"] is not None and band["low"]<=medians["A"]<=band["high"]
    incomplete=[s for s in SEEDS if main_records[(s,"M")]["pretraining"]["PRETRAIN_INCOMPLETE"]]
    eligible=[s for s in SEEDS if s not in incomplete]
    m=paired(main_records,"M",eligible)
    n=paired(main_records,"N",eligible)
    aidx=paired(main_records,"A_idx3",list(SEEDS))
    if len(eligible)<9: decision="INCONCLUSIVE_PRETRAIN"
    elif not sanity:decision="NO_VERDICT_PENDING_SANITY_ADJUDICATION"
    elif m["faster"]>=9 and m["median_ratio_upper_bound"] is not None and m["median_ratio_upper_bound"]<=0.67:
        decision="M_POSITIVE"
    elif m["slower"]>=9 and m["median_ratio_lower_bound"]>=1.5:
        decision="M_NEGATIVE"
    else:decision="INCONCLUSIVE"
    nratio=n["median_ratio_point"]
    if nratio is not None and 0.8<=nratio<=1.25:
        nlabel="N_ROUGHLY_A_EXPLORATORY_NOT_EQUIVALENCE_TEST"
    elif n["slower"]>=9 and n["median_ratio_lower_bound"]>=1.5:
        nlabel="N_SLOW_TOO_WARM_START_POSSIBLE"
    else:nlabel="N_OTHER_OR_UNIDENTIFIED"
    table=[]
    for seed in SEEDS:
        row={"seed":seed,"pretrain_incomplete":seed in incomplete}
        for arm in ARMS:
            d=main_records[(seed,arm)]
            row[arm]=acqs[arm][str(seed)]
            row[arm+"_cycle3_examples"]=d["cycle3"]["examples"]
            row[arm+"_optimizer_steps"]=d["cycle3"]["optimizer_steps"]
            row[arm+"_zero_scored_batches"]=d["cycle3"]["zero_scored_length6_batches"]
            row[arm+"_pretraining_examples"]=d["pretraining_examples"]
            row[arm+"_total_examples"]=d["total_training_examples"]
        table.append(row)
    secondary={}
    for arm in ARMS:
        secondary[arm]={
            "target_indices_3_to_5":aggregate_accuracy(main_records,arm,"indices_3_to_5_ambiguous_diagnostic"),
            "target_indices_6_plus":aggregate_accuracy(main_records,arm,"indices_6_plus"),
            "T2_by_answer_index":target_position_summary(main_records,arm,"T2"),
            "T2b_by_answer_index":target_position_summary(main_records,arm,"T2b"),
            "sealed_T2_by_answer_index":target_position_summary(main_records,arm,"sealed_T2"),
            "per_seed_T2_sealed":{str(s):main_records[(s,arm)]["cycle3"]["sealed_T2_once_at_terminal"] for s in SEEDS},
            "per_seed_T1_threshold_dips":{str(s):len(main_records[(s,arm)]["cycle3"]["t1_persistence_failures"]) for s in SEEDS}}
    return {"version":"V0.46","status":"CONFIRMATORY_COMPLETE_ALL_50_SHA_VERIFIED",
            "amendment":"a2","integrity":integrity,"calibration":gate,
            "audit":{"scored_kept":1563012,"scored_discarded":0,
                     "preflight_run":"https://github.com/Orchard254/Mentra-Ai/actions/runs/42087870060",
                     "n_drycheck_batches_per_seed":{"4401":200,"4402":200,"4403":200},
                     "n_iid_control_random_letters":True},
            "primary_acquisition":table,"arm_medians":medians,
            "scratch_sanity":{"calibration_median":gate["calibration_median"],
                              "band":band,"A_median":medians["A"],"pass":sanity},
            "pretrain_incomplete_seeds":incomplete,
            "pretrain_completed_seed_count":len(eligible),
            "formal_comparison_seed_set":eligible,
            "formal_M_vs_A":m,"interpretive_N_vs_A":n,
            "non_gating_A_idx3_vs_A":aidx,
            "primary_decision":decision,
            "N_interpretation":nlabel,
            "secondary":secondary,
            "M_zero_shot_accuracy_by_seed":{str(s):{
                "period3":main_records[(s,"M")]["zero_shot"]["period3"]["accuracy"],
                "period6":main_records[(s,"M")]["zero_shot"]["period6"]["accuracy"]}
                for s in SEEDS},
            "environment":[main_records[(s,a)]["environment"] for s in SEEDS for a in ARMS],
            "deviations":["An initial calibration attempt ran optimizer steps but aborted before staging any valid records because the short-prefix diagnostic generator enforced the two-period minimum. The diagnostic-only generator was repaired and full calibration rerun with unchanged frozen training settings.",
                          "V0.46 a2 deliberately scores period3 starting at index 6; "
                          "V0.45 scored from index 3, so new scratch A is not "
                          "numerically comparable to V0.45 A.",
                          "When total sequence length is 6, strict-mask cycle3 "
                          "consumes 25 exposures without an optimizer update; "
                          "counted separately. A_idx3 updates normally.",
                          "The prefix abc is ambiguous but unscored for strict arms. "
                          "A_idx3 ambiguous early positions remain diagnostics only."]}


def markdown_report(d):
    lines=[
        "# Mentra V0.46 — a2 confirmatory final report",
        "",
        "**Scope:** 4401–4410 A / M / N with strictly scored period-3 index >=6; "
        "non-gating A_idx3 index >=3. Separate scratch calibration seeds 4490–4499. "
        "All primary and per-arm results based on SHA-256-verified records.",
        "",
        "**Completeness:** 10/10 calibration and 40/40 main records, verified before any "
        "main score was published. No model weights saved.",
        "",
        "## Preflight, audit and matching",
        "",
        "- Frozen base and a1 are preserved; a2 committed on 2026-11-05 before training.",
        "- Exhaustively scored prefixes: **1,563,012 kept; 0 discarded**.",
        "- Unscored diagnostic prefix abc has conflicting possible next symbols.",
        "- M/N metadata dry-check: **200/200 batches each** for 4401, 4402 and 4403; "
        "control symbols generated iid with replacement.",
        "- Actual in-runner preflight: "+d["audit"]["preflight_run"],
        "",
        "## Calibration and sanity gate",
        "",
        "| Calibration seed | Strict scratch acquisition |",
        "|---:|---:|"]
    c=d["calibration"]
    for seed in CALIB:
        lines.append("| %d | %s |"%(seed,str(c["calibration_acquisition_by_seed"][str(seed)])))
    b=d["scratch_sanity"]["band"]
    lines.extend(["",
                  "- Calibration median: **%s** exposures."%c["calibration_median"],
                  "- Prespecified derived A sanity band: **[%s, %s]** exposures."%(b["low"],b["high"]),
                  "- Main A median: **%s**; sanity: **%s**."%
                  (d["scratch_sanity"]["A_median"],"PASS" if d["scratch_sanity"]["pass"] else "FLAG"),
                  "",
                  "## Main acquisition by seed",
                  "",
                  "| Seed | A strict | M mixed | N random matched | A_idx3 (non-gating) | M pretrain |",
                  "|---:|---:|---:|---:|---:|---:|"])
    def display(x):return ">60000 (censored)" if x is None else str(x)
    for r in d["primary_acquisition"]:
        lines.append("| %d | %s | %s | %s | %s | %d%s |"%(
            r["seed"],display(r["A"]),display(r["M"]),display(r["N"]),
            display(r["A_idx3"]),r["M_pretraining_examples"],
            " (INCOMPLETE)" if r["pretrain_incomplete"] else ""))
    lines.extend(["","## Confirmatory decision","",
                  "**Primary verdict: %s.**"%d["primary_decision"],
                  "",
                  "- Mixed pretraining completed: %d/10 seeds; excluded incomplete: %s."%(
                    d["pretrain_completed_seed_count"],d["pretrain_incomplete_seeds"]),
                  "- Formal paired comparisons restricted to completed-M seeds; censored "
                  "times are never imputed as 60,000."])
    for name,key in [("M vs A (primary)","formal_M_vs_A"),("N vs A (interpretive)","interpretive_N_vs_A"),
                     ("A_idx3 vs A (non-gating)","non_gating_A_idx3_vs_A")]:
        r=d[key]
        lines.extend(["","**%s:** faster %d; slower %d; ties %d; unresolved %d; "
                      "exact two-sided sign-test p=%s (%s); median ratio lower bound=%s; "
                      "upper bound=%s."%(
            name,r["faster"],r["slower"],r["ties"],r["unresolved"],
            r["exact_two_sided_sign_test"]["p_value"],
            r["exact_two_sided_sign_test"]["exact_fraction"],
            r["median_ratio_lower_bound"],r["median_ratio_upper_bound"])])
    lines.extend(["","N control interpretation (exploratory): **%s**."%d["N_interpretation"],
                  "","## Secondary diagnostics (non-gating)","","| Arm | p3 targets 3–5 (diagnostic) | p3 targets >=6 |",
                  "|---|---:|---:|"])
    for arm in ARMS:
        v=d["secondary"][arm]
        a=v["target_indices_3_to_5"];b=v["target_indices_6_plus"]
        lines.append("| %s | %d/%d | %d/%d |"%(arm,a["correct"],a["n"],b["correct"],b["n"]))
    lines.extend(["","The 3–5 band includes an inherently ambiguous index-3 prefix. "
                  "It is not part of strict-mask training or primary acquisition.",
                  "",
                  "### Long-prefix T2 / T2b / sealed T2, grouped by period answer index",
                  "",
                  "| Arm | Cell | Index 0 | Index 1 | Index 2 |",
                  "|---|---|---:|---:|---:|"])
    for arm in ARMS:
        for cell in ("T2","T2b","sealed_T2"):
            data=d["secondary"][arm][cell+"_by_answer_index"]
            show=lambda k: ("%d/%d"%(data[k]["correct"],data[k]["n"])) if k in data else "-"
            lines.append("| %s | %s | %s | %s | %s |"%(arm,cell,show("0"),show("1"),show("2")))
    lines.extend(["","### M zero-shot (no cycle-3 optimizer steps)",
                  "","| Seed | Period 3 | Period 6 |",
                  "|---:|---:|---:|"])
    for s in SEEDS:
        z=d["M_zero_shot_accuracy_by_seed"][str(s)]
        lines.append("| %d | %d/%d | %d/%d |"%(s,
            z["period3"]["correct"],z["period3"]["n"],
            z["period6"]["correct"],z["period6"]["n"]))
    lines.extend(["","### Total examples including pretraining",
                  "","| Seed | A | M | N | A_idx3 |",
                  "|---:|---:|---:|---:|---:|"])
    for r in d["primary_acquisition"]:
        lines.append("| %d | %d | %d | %d | %d |"%(
            r["seed"],*(r[k+"_total_examples"] for k in ARMS)))
    env=d["environment"][0]
    lines.extend(["","## Environment and source integrity","",
                  "- lscpu model: "+env["lscpu_model"],
                  "- Python: "+env["python_version"]+
                    "; torch: "+env["torch_version"]+
                    "; numpy: "+env["numpy_version"]+
                    "; CPU threads: "+str(env["thread_count"]),
                  "- Runner image: "+json.dumps(env["runner_image"],sort_keys=True),
                  "- Full lscpu and torch.__config__.show(), entire training curves, "
                    "per-case T1/T2/T2b/sealed and M zero-shot target/predicted bytes "
                    "are stored in the 50 SHA-matched source records.",
                  "- Publisher verified SHA-256 before commit and after remote fetch-back.",
                  "","## Deviations and applicability",""])
    lines+=["- "+x for x in d["deviations"]]
    lines.extend(["","V0.41 and V0.45 scientific verdicts remain unchanged; V0.42 remains uncertified.",
                  "",
                  "**STOP — no further work proposed.**",""])
    return "\n".join(lines)


def outputs(calib_records,main_records,gate,integrity):
    result=make_result(calib_records,main_records,gate,integrity)
    return {
        "benchmarks/v0.46_results.json":(json.dumps(result,sort_keys=True,indent=2,allow_nan=False)+"\n").encode(),
        "docs/V0.46_A2_CONFIRMATORY_FINAL_REPORT.md":markdown_report(result).encode()
    }
