"""Reject incomplete/mismatched runs; summarize paired ABBA full-model times."""
import argparse
import collections
import statistics
from pathlib import Path

from common import digest, finite_positive, read_json, validate_plan, write_json

METRICS = ["prefill_latency", "prefill_throughput", "median_decode_latency",
           "median_decode_throughput", "total_latency", "overall_throughput"]


def common_contract(records, plan):
    first = records[0]
    for record in records:
        if record["state"] != "complete" or record["base_sha"] != plan["base_sha"]:
            raise ValueError("Incomplete run or wrong base")
        if record["model_revision"] != plan["model_revision"]:
            raise ValueError("Model revision mismatch")
        if record["inputs"] != first["inputs"]:
            raise ValueError("Input identities differ")
        if set(record["inputs"]) != set(map(str, plan["batch_sizes"])):
            raise ValueError("Missing input case")
        if record["runtime"] != first["runtime"]:
            raise ValueError("Runtime fingerprint differs")
        if record["resolved"] != first["resolved"]:
            raise ValueError("Resolved model/graph/budget configuration differs")
        if record["resolved"]["graph"]["decode"]["backend"] != "full":
            raise ValueError("Decode graph disabled")
        if not record["resolved"]["decode_graph_captured"]:
            raise ValueError("No decode graphs captured")


def check_probes(records, plan):
    if len(records) != 2 or {x["arm"] for x in records} != {"A", "B"}:
        raise ValueError("Need independent A and B probes")
    common_contract(records, plan)
    by_arm = {x["arm"]: x for x in records}
    grouped = {}
    for arm, record in by_arm.items():
        if record["mode"] != "probe" or record["samples"]:
            raise ValueError("Probe timing must not enter performance samples")
        forwards = record["forwards"]
        for bs in plan["batch_sizes"]:
            decodes = [f for f in forwards if f["batch_size"] == bs and f["is_decode"]]
            if len(decodes) != plan["output_len"]-1 or not all(f["used_graph"] for f in decodes):
                raise ValueError(f"Missing/eager decode forwards in {arm}, batch {bs}")
        groups = collections.defaultdict(list)
        for value in record["outputs"]:
            groups[(value["batch_size"], value["phase"])].append(
                {"tokens": value["tokens"], "logits_sha256": value["logits_sha256"]}
            )
        for bs in plan["batch_sizes"]:
            if len(groups[(bs, "prefill")]) != 1 or len(groups[(bs, "decode")]) != plan["output_len"]-1:
                raise ValueError("Incomplete independent model-output comparison")
        grouped[arm] = dict(groups)
    whole_model_equal = grouped["A"] == grouped["B"]
    checks = by_arm["B"].get("hc_same_input_checks", [])
    if not checks or not all(row["equal_bytes"] for row in checks):
        raise ValueError("Missing or failed same-input candidate HC checks")
    selected_replays = []
    b = by_arm["B"]
    for bs in (64, 80, 112):
        forwards = [f for f in b["forwards"] if f["batch_size"] == bs and f["is_decode"]]
        buckets = {f["replay_bucket"] for f in forwards}
        matching = [c for c in b["hc_captures"] if c["graph_capture"]
                    and c.get("capture_bs") in buckets and any(c["selected"])]
        if not matching:
            raise ValueError(f"No selected HC schedule in replayed graph for batch {bs}")
        selected_replays.append({"requested_batch": bs, "replay_buckets": sorted(buckets),
                                 "captured_selected_hc_cases": matching,
                                 "decode_forwards_using_graph": len(forwards)})
    return {"whole_model_bitwise_equal": whole_model_equal, "hc_same_input_checks": len(checks), "numerical_scope": "HC same-input parity; whole-model historical bitwise gate remains inconclusive", "state": "passed", "independent_tokens_and_logits": "bitwise_equal" if whole_model_equal else "inconclusive_due_to_main_repeatability",
            "selected_graph_replays": selected_replays,
            "scope": "Python HC observations describe graph capture; forward records demonstrate graph reuse. Capture counts are not counts of replayed HC calls."}


def summarize(records, plan):
    for block in range(plan["rounds"]):
        common_contract([r for r in records if r["round"]==block], plan)
    slots = {(r, p, arm) for r in range(plan["rounds"]) for p, arm in enumerate(plan["order"])}
    observed = [(r["round"], r["position"], r["arm"]) for r in records]
    if set(observed) != slots or len(observed) != len(slots):
        raise ValueError("Missing/duplicated ABBA process")
    medians = {}
    expected_cases = {(bs, repeat) for bs in plan["batch_sizes"] for repeat in range(plan["case_repeats"])}
    for record in records:
        if record["mode"] != "performance" or record["outputs"] or record["forwards"] or record["hc_captures"]:
            raise ValueError("Instrumented data in a performance run")
        cases = [(s["batch_size"], s["repeat"]) for s in record["samples"]]
        if set(cases) != expected_cases or len(cases) != len(expected_cases):
            raise ValueError("Skipped/duplicated benchmark case")
        for s in record["samples"]:
            if (s["input_len"], s["output_len"]) != (plan["input_len"], plan["output_len"]):
                raise ValueError("Workload mismatch")
            if s["compiled_before"] != s["compiled_after"]:
                raise ValueError("Late compilation during timing")
            if not all(finite_positive(s[m]) for m in METRICS):
                raise ValueError("Invalid benchmark metric")
        for bs in plan["batch_sizes"]:
            for metric in METRICS:
                values = [s[metric] for s in record["samples"] if s["batch_size"] == bs]
                medians[(record["round"], record["position"], bs, metric)] = statistics.median(values)
    rows = []
    for bs in plan["batch_sizes"]:
        for metric in METRICS:
            blocks = []
            for block in range(plan["rounds"]):
                a1, b1, b2, a2 = [medians[(block, pos, bs, metric)] for pos in range(4)]
                a, b = (a1+a2)/2, (b1+b2)/2
                benefit = 100*(a-b)/a if metric.endswith("latency") else 100*(b/a-1)
                blocks.append({"round": block, "A": a, "B": b, "benefit_percent": benefit,
                               "A2_vs_A1_percent": 100*(a2/a1-1), "B2_vs_B1_percent": 100*(b2/b1-1)})
            benefits = [v["benefit_percent"] for v in blocks]
            rows.append({"batch_size": bs, "metric": metric, "blocks": blocks,
                         "median_benefit_percent": statistics.median(benefits),
                         "min_benefit_percent": min(benefits), "max_benefit_percent": max(benefits),
                         "all_blocks_positive": all(v > 0 for v in benefits)})
    return {"state": "complete", "rows": rows,
            "interpretation": "Positive benefit = less time for latency or more throughput. Ranges are observed block ranges, not confidence intervals. A/A and B/B variation is reported; no automatic merge or performance acceptance threshold.",
            "scope": plan["scope"]}


def main(args):
    package = Path(__file__).resolve().parent
    plan = validate_plan(read_json(package / "plan.json"))
    root = Path(args.results)
    files = list(root.glob("*/result.json"))
    records = [read_json(p) for p in files]
    if any(r["plan_sha256"] != digest(package / "plan.json") for r in records):
        raise ValueError("Results belong to a different plan revision")
    probe = check_probes([r for r in records if r["mode"] == "probe"], plan)
    perf = summarize([r for r in records if r["mode"] == "performance"], plan)
    write_json(root / "summary.json", {"probe": probe, "performance": perf,
               "raw_file_hashes": {str(p.relative_to(root)): digest(p) for p in files}})
    lines = ["# PR-15 â€” risultati E2E A/B", "", "Prove del modello con batch statici; grafi decode attivi, prefill eager. Nessun claim HTTP o SA CI.", "",
             "Percentuali positive: meno tempo / piÃ¹ throughput. Intervalli fra blocchi osservati, non intervalli di confidenza.", "",
             "| Batch | Metrica | Beneficio mediano % | Min % | Max % | Tutti i blocchi positivi |", "|---:|---|---:|---:|---:|---|"]
    for row in perf["rows"]:
        lines.append(f"| {row['batch_size']} | {row['metric']} | {row['median_benefit_percent']:.3f} | {row['min_benefit_percent']:.3f} | {row['max_benefit_percent']:.3f} | {row['all_blocks_positive']} |")
    lines += ["", "Vedere summary.json per drift A/A e B/B e il collegamento tra cattura HC e grafi effettivamente riusati.",
              "Questi dati non misurano separatamente la quota HC del tempo totale; eventuale profiling va eseguito in una prova distinta."]
    (root / "REPORT.md").write_text("\n".join(lines)+"\n", encoding="utf-8")
    print(root / "REPORT.md")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", required=True)
    main(parser.parse_args())


def analyze_campaign(root):
    package=Path(__file__).resolve().parent
    plan=read_json(package/'plan.json')
    probes=[read_json(root/'stages'/('probe-B-v2' if arm=='B' else 'probe-A')/'results/result.json') for arm in ('A','B')]
    proof=check_probes(probes,read_json(package/'plan-gpu0.json'))
    records=[]
    files=[]
    for block in range(3):
        expected_plan=digest(package/('plan-gpu'+str(block)+'.json'))
        for position,arm in enumerate(plan['order']):
            path=root/'stages'/f'gpu{block}-r{block}-p{position}-{arm}'/'results/result.json'
            record=read_json(path)
            assert record['plan_sha256']==expected_plan
            records.append(record);files.append(path)
    result=summarize(records,plan)
    count=sum(len(r['samples']) for r in records)
    assert count==3*4*14*3==504
    return {'state':'complete','probe':proof,'performance':result,'performance_samples':count,
            'base_sha':plan['base_sha'],'candidate_commit':plan['candidate_commit'],
            'raw_file_hashes':{str(p.relative_to(root)):digest(p) for p in files},
            'scope':plan['scope']}
