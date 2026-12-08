"""Correct scope descriptions while preserving every recorded timing value."""
import os as _release_os
from env import *
from metrics_core import write_csv
def main():
    path=ROOT/'reports/fusion_latency.json';rows=json.loads(path.read_text());before=[(r['gate_only_mean_ms'],r['gate_only_median_ms'],r['cached_branches_feature_preparation_and_gate_mean_ms']) for r in rows]
    for r in rows:
        r.pop('excludes',None);r['gate_only_scope']='Prebuilt input tensor; excludes feature preparation, branch inference, flow estimation and all IO';r['feature_plus_gate_scope']='File-backed branch caches and cached flow; includes feature preparation, registration and possible cache IO/page faults; excludes branch/flow inference and PNG saving';r['comparison_limit']='Feature-plus-gate timings depend on cache state and order; do not use as a method speed ranking or end-to-end FPS'
    assert before==[(r['gate_only_mean_ms'],r['gate_only_median_ms'],r['cached_branches_feature_preparation_and_gate_mean_ms']) for r in rows]
    write_json(path,rows);write_csv(ROOT/'reports/fusion_latency.csv',rows);print('Timing values preserved; scope labels clarified')
if __name__=='__main__':main()
