"""Prepare read-only assets and verify manuscript claims; never rerun final tests."""
from pathlib import Path
import hashlib
import json
import platform
import sys
import pandas as pd
from phase2.dashboard.backend import service
from phase2.experiments.e05_conformal import load_permitted_data
from phase2.src.final_evaluation import verify_freeze


def prepare():
    root=Path(__file__).resolve().parents[2];p2=root/'phase2';out=p2/'dashboard/artifacts'
    out.mkdir(parents=True,exist_ok=True)
    freeze=verify_freeze(p2/'results/final/freeze_manifest.json',root)
    fit,dev,split,_=load_permitted_data(p2)
    fit.to_csv(out/'fitting.csv',index_label='row_id');dev.to_csv(out/'development.csv',index_label='row_id')
    replays=service.replay_catalog()
    (out/'research_replays.json').write_text(json.dumps(replays,indent=2)+'\n')
    replay_results={k:service.replay_verify(k) for k in replays}
    assert all(x['matches'] for x in replay_results.values())
    (out/'replay_verification.json').write_text(json.dumps(replay_results,indent=2)+'\n')
    a,b,c=[pd.read_csv(p2/'results/final'/name) for name in ['Table_A_robust_classification.csv','Table_B_conformal_reliability.csv','Table_C_adaptive_acquisition.csv']]
    m4=b[(b.model=='M4_GNB_marginal')&(b.method=='global')].iloc[0]
    m8=b[(b.model=='M8_noise_aware')&(b.method=='global')].iloc[0]
    a8=c[c.policy=='A8'].iloc[0];a6=c[c.policy=='A6'].iloc[0];a1=c[c.policy=='A1'].iloc[0]
    claims={'M8_noisy_macro_f1':float(a[a.model=='M8_noise_aware'].noisy_input_f1.iloc[0]),
        'M8_global_coverage':float(m8.final_coverage),'M8_global_mean_set_size':float(m8.mean_set_size),
        'M8_vs_M4_set_size_reduction_percent':float(100*(1-m8.mean_set_size/m4.mean_set_size)),
        'A8_accuracy':float(a8.accuracy),'A6_accuracy':float(a6.accuracy),'A1_accuracy':float(a1.accuracy),
        'A8_mean_cost':float(a8.mean_cost),'A6_mean_cost':float(a6.mean_cost),
        'A8_minus_A1_accuracy_pp':float(100*(a8.accuracy-a1.accuracy)),
        'A8_minus_A6_accuracy_pp':float(100*(a8.accuracy-a6.accuracy)),
        'source_tables':['Table_A_robust_classification.csv','Table_B_conformal_reliability.csv','Table_C_adaptive_acquisition.csv'],
        'unique_test_records':440,'final_calibration_records':528,'repeated_seeds_not_independent_farms':True,
        'historical_Phase1_test_inspection_disclosed':True,'no_post_test_policy_changes':True}
    (out/'claim_verification.json').write_text(json.dumps(claims,indent=2)+'\n')
    # Only presentation assets and fitting/development rows enter the executable.
    paths=[p2/'results/gaussian/fitted_models.joblib']
    paths+=list((p2/'results/acquisition/provisional').glob('*.json'))
    paths+=[p2/'results/acquisition'/f for f in ['resolved_config.json','noise_scales.json','static_choices.json','confidence_selection.json']]
    paths+=list((p2/'results/conformal/provisional').glob('M[478]*_clean_unscaled_*.json'))
    paths+=list((p2/'results/final/figures').glob('*.png'))
    paths+=[p2/'results/final'/f for f in ['completion.json','verification.json','freeze_manifest.json','freeze_manifest.sha256',
        'Table_A_robust_classification.csv','Table_B_conformal_reliability.csv','Table_C_adaptive_acquisition.csv',
        'final_acquisition_intervals.csv','final_reliability_intervals.csv','final_ablation_table.csv','accuracy_coverage_cost_frontiers.csv']]
    paths+=list((p2/'dashboard/frontend/dist').glob('*'))
    paths+=[out/f for f in ['fitting.csv','development.csv','research_replays.json','claim_verification.json','replay_verification.json']]
    pdf=p2/'manuscript/Crop_Research_Manuscript.pdf'
    if pdf.exists():paths.append(pdf)
    hashes={str(p.relative_to(root)).replace('\\','/'):hashlib.sha256(p.read_bytes()).hexdigest() for p in paths if p.is_file()}
    value={'hashes':hashes,'original_frozen_input_count':len(freeze['hashes']),'reserved_raw_records_packaged':False,
        'python':sys.version,'platform':platform.platform()}
    (out/'bundle_integrity.json').write_text(json.dumps(value,indent=2)+'\n')
    print(json.dumps({'verified_replays':len(replays),'packaged_assets':len(hashes),'claims':claims},indent=2))


if __name__=='__main__':prepare()
