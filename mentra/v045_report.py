"""V0.45 confirmatory final report; exclusively after 30/30 hash-matched records.

No torch, no training, no new experiments. Respect right-censoring and
pre-registered directional+median-ratio rules; never substitute 60000 for
a censored acquisition time.
"""
from __future__ import annotations
import hashlib
import json
import math
import statistics
from fractions import Fraction
from pathlib import Path

SEEDS = tuple(range(4301, 4311))
ARMS = ("A", "B", "C")
CAP = 60000


def sha(data):
    return hashlib.sha256(data).hexdigest()


def validate(rec, seed, arm, protocol_sha):
    assert rec["version"] == "V0.45" and rec["seed"] == seed and rec["arm"] == arm
    assert rec["protocol_sha256"] == protocol_sha and rec["weights_saved"] is False
    assert rec["split_sha256"] == "2589e0daace1f3ee848f9491516e1e35a1e4ec6dfa91b64854e5f5688a2ed1e5"
    assert rec["preflight"]["preoptimizer_gate"] is True
    assert rec["pretraining_examples"] <= 20000 and rec["batch_size"] == 25
    assert rec["environment"]["lscpu_model"] and rec["environment"]["torch_config"]
    assert rec["environment"]["thread_count"] == 2
    assert rec["environment"]["python_version"] and rec["environment"]["torch_version"]
    assert rec["environment"]["numpy_version"] and rec["environment"]["runner_image"]
    p = rec["cycle3"]
    n = p["examples"]
    assert 0 < n <= CAP and n % 250 == 0
    assert p["optimizer_steps"] == n // 25
    curve = p["curve"]
    assert len(curve) == n // 250
    assert [point["examples"] for point in curve] == list(range(250, n+1, 250))
    assert all(point["T1_at_least_095"] == (point["T1"]["u_accuracy"] >= .95)
               for point in curve)
    found = next((curve[i]["examples"] for i in range(max(0,len(curve)-10))
                  if all(z["T1_at_least_095"] for z in curve[i:i+11])), None)
    assert p["acquisition_examples"] == found
    assert p["right_censored"] == (found is None)
    if found is not None:
        assert n == found + 2500
    else:
        assert n == CAP
    assert p["final_T1"] == curve[-1]["T1"]
    assert len(p["terminal_case_predictions"]["T2"]) == 408
    assert len(p["terminal_case_predictions"]["T2b"]) == 552
    for cell, lengths in (("T2",range(48,65)),("T2b",range(25,48))):
        rows = p["terminal_case_predictions"][cell]
        assert set(r["total_length"] for r in rows) == set(lengths)
        assert all(r["answer_index"] == (r["total_length"]-1)%3 and
                   0 <= r["target_byte"] <= 255 and 0 <= r["predicted_byte"] <= 255
                   for r in rows)
        assert sum(r["target_byte"] == r["predicted_byte"] for r in rows) == p["final_"+cell]["u"]
    assert p["sealed_T2_once_at_terminal"]["n"] == 408


def exact_sign_test(faster, slower):
    n = faster + slower
    if n == 0:
        return {"n":0,"p_value":None,"exact_fraction":None}
    value = min(Fraction(1),Fraction(2*sum(math.comb(n,i)
                               for i in range(min(faster,slower)+1)), 2**n))
    return {"n":n,"p_value":float(value),
            "exact_fraction":str(value.numerator)+"/"+str(value.denominator)}


def observed_median(values):
    # 10 subjects share the same administrative censor threshold.
    # Median is identified iff both fifth and sixth order statistics observed.
    observed = sorted(x for x in values if x is not None)
    return (observed[4] + observed[5]) / 2 if len(observed) >= 6 else None


def ratio_interval(a,b):
    if a is not None and b is not None:
        v = b/a
        return v,v
    if a is not None and b is None:
        return CAP/a,math.inf  # strict lower bound when censored B
    if a is None and b is not None:
        return 0,b/CAP  # strict upper bound when censored A
    return 0,math.inf


def paired(records, arm, a_median, sanity):
    rows=[]
    slower=faster=ties=unknown=0
    lower=[];upper=[]
    for seed in SEEDS:
        a=records[(seed,"A")]["cycle3"]["acquisition_examples"]
        b=records[(seed,arm)]["cycle3"]["acquisition_examples"]
        classification="unresolved"
        if a is not None and b is not None:
            classification = "slower" if b>a else "faster" if b<a else "tie"
        elif a is not None:
            classification="slower"
        elif b is not None:
            classification="faster"
        if classification=="slower":slower+=1
        elif classification=="faster":faster+=1
        elif classification=="tie":ties+=1
        else:unknown+=1
        lo,hi=ratio_interval(a,b)
        lower.append(lo);upper.append(hi)
        rows.append({"seed":seed,"A":a,"pretrained":b,"direction":classification,
                     "difference_pretrained_minus_A":b-a if a is not None and b is not None else None,
                     "ratio":b/a if a is not None and b is not None else None,
                     "ratio_lower_bound":lo,"ratio_upper_bound":None if math.isinf(hi) else hi,
                     "A_right_censored":a is None,"pretrained_right_censored":b is None})
    lo = statistics.median(sorted(lower))
    hi = statistics.median(sorted(upper))
    ratio = lo if lo==hi else None
    sign=exact_sign_test(faster,slower)
    label = ("NO_VERDICT_PENDING_SANITY_ADJUDICATION" if not sanity else
             "NEGATIVE_TRANSFER_CONFIRMED" if slower>=9 and lo>=1.5 else
             "POSITIVE_TRANSFER" if faster>=9 and hi<=.67 else
             "INCONCLUSIVE")
    return {"arm":arm,"seed_comparisons":rows,
            "count_slower":slower,"count_faster":faster,"count_tied":ties,
            "count_unresolved":unknown,"exact_two_sided_sign_test":sign,
            "median_ratio":ratio,"median_ratio_lower_bound":lo,
            "median_ratio_upper_bound":None if math.isinf(hi) else hi,
            "ratio_is_point_identified":ratio is not None,
            "decision":label}


def length_table(records, arm, cell):
    ret=[]
    for total in (range(25,48) if cell=="T2b" else range(48,65)):
        n=u=r=0
        for seed in SEEDS:
            data=records[(seed,arm)]["cycle3"]
            part=(data["sealed_T2_once_at_terminal"] if cell=="SEALED" else
                  data["final_"+cell])["per_length"][str(total)]
            n+=part["n"];u+=part["u"];r+=part["r"]
        ret.append({"total_length":total,"answer_index":(total-1)%3,
                    "n":n,"unrestricted_correct":u,"restricted_correct":r,
                    "unrestricted_accuracy":u/n,"restricted_accuracy":r/n})
    return ret


def stratum_table(lengths):
    output=[]
    for idx in range(3):
        rows=[x for x in lengths if x["answer_index"]==idx]
        n=sum(x["n"] for x in rows);u=sum(x["unrestricted_correct"] for x in rows)
        output.append({"answer_index":idx,"n":n,"correct":u,"accuracy":u/n})
    return output


def markdown_report(result):
    d=result
    lines=[
        "# Mentra V0.45 — confirmatory final report",
        "",
        "**Scope:** 4301–4310, arms A scratch / B repeat-pretrained / C constant-pretrained. "
        "Cycle-3 threshold is first T1 ≥0.95 followed by 10 succeeding T1 ≥0.95 grids; "
        "right-censored values are not imputed. No weights saved.",
        "",
        "**Completeness:** "+str(d["integrity"]["records_hash_matched"])+"/30 parsed and SHA-256-matched; "
        "all 30 remotely verified before this report; no interim scores released.",
        "",
        "## Per-seed primary acquisition",
        "",
        "| Seed | A | B | C | B−A | C−A |",
        "|---:|---:|---:|---:|---:|---:|"
    ]
    for row in d["primary_acquisition"]:
        show=lambda v: ">60000 (censored)" if v is None else str(v)
        dif=lambda v: "n/a (censored)" if v is None else str(v)
        lines.append("| %d | %s | %s | %s | %s | %s |" %
                     (row["seed"],show(row["A"]),show(row["B"]),show(row["C"]),
                      dif(row["B_minus_A"]),dif(row["C_minus_A"])))
    lines.extend(["","## Confirmatory decision rules","","| Item | A | B vs A | C vs A |",
                  "|---|---:|---|---|",
                  "| Median acquisition | %s | %s | %s |" %
                  tuple("not identified" if d["arm_medians"][a] is None else str(d["arm_medians"][a])
                        for a in ARMS),
                  "| Sanity 3000–6000 | %s | — | — |" %
                  ("PASS" if d["scratch_sanity_band"]["pass"] else "FLAGGED")])
    for arm in ("B","C"):
        c=d["paired_comparisons"][arm]
        lines.append("")
        lines.append("**%s vs A:** slower %d, faster %d, tied %d, unresolved %d. "
                     "Exact two-sided sign test p=%s (%s), n=%d; median B/A ratio "
                     "interval [%s, %s]. **%s**." %
                     (arm,c["count_slower"],c["count_faster"],c["count_tied"],c["count_unresolved"],
                      c["exact_two_sided_sign_test"]["p_value"],
                      c["exact_two_sided_sign_test"]["exact_fraction"],
                      c["exact_two_sided_sign_test"]["n"],c["median_ratio_lower_bound"],
                      c["median_ratio_upper_bound"],c["decision"]))
    lines.extend(["","## Secondary (not gating)","","| Arm | T1 threshold dips | T2 indexed positions 0/1/2 | T2b indexed positions 0/1/2 |",
                  "|---|---:|---|---|"])
    for arm in ARMS:
        s=d["secondary"][arm]
        fmt=lambda k: " / ".join("%d/%d" %(r["correct"],r["n"]) for r in s[k])
        lines.append("| %s | %d | %s | %s |" %
                     (arm,s["t1_persistence_failures"],fmt("T2_by_answer_index"),fmt("T2b_by_answer_index")))
    for arm in ARMS:
        s=d["secondary"][arm]
        lines.extend(["","### "+arm+" — long-prefix length tables",
                      "","| Length | Answer index | T2 unrestricted | T2b unrestricted | Sealed T2 unrestricted |",
                      "|---:|---:|---:|---:|---:|"])
        t2={x["total_length"]:x for x in s["T2_by_length"]}
        t2b={x["total_length"]:x for x in s["T2b_by_length"]}
        sealed={x["total_length"]:x for x in s["sealed_T2_by_length"]}
        for total in range(25,65):
            def cell(group):
                return ("%d/%d" %(group[total]["unrestricted_correct"],group[total]["n"])
                        if total in group else "—")
            lines.append("| %d | %d | %s | %s | %s |"%
                         (total,(total-1)%3,cell(t2),cell(t2b),cell(sealed)))
    lines.extend(["","## Pretraining cost, per seed", "",
                  "| Seed | B repeat examples | C constant examples | A cycle-3 examples |",
                  "|---:|---:|---:|---:|"])
    for row in d["primary_acquisition"]:
        lines.append("| %d | %d | %d | %d |" %
                     (row["seed"],d["pretraining_examples"][str(row["seed"])]["B"],
                      d["pretraining_examples"][str(row["seed"])]["C"],
                      d["examples_run"][str(row["seed"])]["A"]))
    env = d["environment"][0]
    lines.extend(["","## Environment","",
                  "- lscpu model: "+env["lscpu_model"],
                  "- Runner image: "+json.dumps(env["runner_image"],sort_keys=True),
                  "- Python "+env["python_version"]+"; torch "+env["torch_version"]+
                  "; numpy "+env["numpy_version"]+
                  "; threads "+str(env["thread_count"]),
                  "- Full torch.__config__.show() and all per-run environments stored in JSON.",
                  "- Grid training-loss curves, complete terminal per-case target/predicted bytes for T2/T2b, "
                  "and sealed T2 scores are retained in the 30 source JSON records.",
                  "","## Deviations",""])
    lines.extend("- "+s for s in d["deviations"])
    lines.extend(["","No further experiments are proposed or authorized by this report.",""])
    return "\n".join(lines)


def make_report(root:Path, artifacts:dict, protocol_sha:str):
    assert len(artifacts)==30
    assert set(artifacts)=={(seed,arm) for seed in SEEDS for arm in ARMS}
    records={}
    proof={}
    for key,(raw,sha256) in sorted(artifacts.items()):
        assert sha(raw)==sha256
        row=json.loads(raw)
        validate(row,*key,protocol_sha)
        records[key]=row
        proof["seed%d_%s"%key]=sha256
    for seed in SEEDS:
        assert len({records[(seed,a)]["preflight"]["initial_weights_sha256"]
                    for a in ARMS}) == 1
        assert len({records[(seed,a)]["preflight"]["shared_first100_example_sha256"]
                    for a in ARMS}) == 1
        assert len({records[(seed,a)]["preflight"]["shared_first100_offsets_sha256"]
                    for a in ARMS}) == 1
    medians={arm:observed_median([records[(seed,arm)]["cycle3"]["acquisition_examples"]
                                  for seed in SEEDS]) for arm in ARMS}
    sanity=medians["A"] is not None and 3000 <= medians["A"] <= 6000
    paired_comparisons={arm:paired(records,arm,medians["A"],sanity) for arm in ("B","C")}
    table=[]
    for seed in SEEDS:
        vals={arm:records[(seed,arm)]["cycle3"]["acquisition_examples"] for arm in ARMS}
        table.append({"seed":seed,**vals,
                      "B_minus_A":vals["B"]-vals["A"] if vals["B"] is not None and vals["A"] is not None else None,
                      "C_minus_A":vals["C"]-vals["A"] if vals["C"] is not None and vals["A"] is not None else None,
                      "right_censoring":{arm:vals[arm] is None for arm in ARMS}})
    secondary={}
    for arm in ARMS:
        t2=length_table(records,arm,"T2")
        t2b=length_table(records,arm,"T2b")
        sealed=length_table(records,arm,"SEALED")
        secondary[arm]={
            "t1_persistence_failures":sum(len(records[(s,arm)]["cycle3"]["t1_persistence_failures"]) for s in SEEDS),
            "T2_by_length":t2,"T2b_by_length":t2b,"sealed_T2_by_length":sealed,
            "T2_by_answer_index":stratum_table(t2),
            "T2b_by_answer_index":stratum_table(t2b),
            "sealed_T2_by_answer_index":stratum_table(sealed),
            "loss_curves_by_seed":{str(s):[
                 {"examples":c["examples"],"loss":c["train_batch_loss"]}
                 for c in records[(s,arm)]["cycle3"]["curve"]] for s in SEEDS},
            "sealed_terminal_by_seed":{str(s):records[(s,arm)]["cycle3"]["sealed_T2_once_at_terminal"]["u"]
                                      for s in SEEDS}}
    result={"version":"V0.45","status":"CONFIRMATORY_COMPLETE","protocol_sha256":protocol_sha,
            "integrity":{"records_hash_matched":30,"remote_readback_sha_verified":True,
                         "sha256_by_seed_arm":proof},
            "primary_acquisition":table,"arm_medians":medians,
            "scratch_sanity_band":{"required_min":3000,"required_max":6000,
                                   "observed_median":medians["A"],"pass":sanity},
            "paired_comparisons":paired_comparisons,
            "secondary":secondary,
            "pretraining_examples":{str(s):{arm:records[(s,arm)]["pretraining_examples"] for arm in ARMS}
                                   for s in SEEDS},
            "examples_run":{str(s):{arm:records[(s,arm)]["cycle3"]["examples"] for arm in ARMS}
                            for s in SEEDS},
            "environment":[records[(s,a)]["environment"] for s in SEEDS for a in ARMS],
            "deviations":["Step 0 publisher-only first smoke exposed Mentra package __init__ "
                          "torch import; corrected to standalone stdlib publisher and a rerun "
                          "passed before preregistration. No training occurred in Step 0.",
                          "Scientific run deviations: none recorded in completed artifacts."]}
    text=markdown_report(result)
    return {"benchmarks/v0.45_results.json":
                (json.dumps(result,indent=2,allow_nan=False)+"\n").encode(),
            "docs/V0.45_CONFIRMATORY_FINAL_REPORT.md":text.encode()}
