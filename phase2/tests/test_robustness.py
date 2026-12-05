import json
from pathlib import Path

import numpy as np
import pandas as pd

from phase2.experiments.e04_robustness import (
    _holm, _make_heterogeneous_noise, _obs_hash, _paired_bootstrap_for_comparison,
    _set_assumed_noise,
)
from phase2.src.corruption import FEATURES, apply_noise, fit_noise_scales


def test_assumption_variants_share_identical_corruption_and_separate_variance():
    rng=np.random.default_rng(11)
    frame=pd.DataFrame(rng.normal(size=(30,7)),columns=FEATURES)
    scales=fit_noise_scales(frame)
    ids=np.arange(100,130)
    base=apply_noise(frame,scales,.2,31,ids,assumed_multiplier=.2)
    under=_set_assumed_noise(base,scales,.1)
    over=_set_assumed_noise(base,scales,.4)
    assert _obs_hash(base)==_obs_hash(under)==_obs_hash(over)
    np.testing.assert_allclose(base.injected_noise_variance,under.injected_noise_variance)
    assert not np.allclose(base.assumed_noise_variance,under.assumed_noise_variance)
    assert not np.allclose(under.assumed_noise_variance,over.assumed_noise_variance)


def test_heterogeneous_noise_is_seeded_and_feature_level():
    rng=np.random.default_rng(12)
    frame=pd.DataFrame(rng.normal(size=(30,7)),columns=FEATURES)
    scales=fit_noise_scales(frame);ids=np.arange(30)
    args=(frame,scales,ids,81,.2,[.5,1.5,.75,1.25,2,.8,1.7])
    a=_make_heterogeneous_noise(*args);b=_make_heterogeneous_noise(*args)
    assert _obs_hash(a)==_obs_hash(b)
    assert a.observation_mask.to_numpy().all()
    assert a.injected_noise_variance.nunique()==7
    assert np.all(a.injected_noise_variance.to_numpy()==a.assumed_noise_variance.to_numpy())


def test_cluster_bootstrap_comparison_is_paired_and_deterministic():
    rng=np.random.default_rng(10);n=80;k=4
    y=rng.integers(0,k,size=n)
    pred_a=[y.copy(),y.copy()]
    pred_b=[y.copy(),y.copy()]
    pred_b[0][::7]=(pred_b[0][::7]+1)%k
    a=_paired_bootstrap_for_comparison(pred_a,pred_b,y,k,np.random.default_rng(99),100)
    b=_paired_bootstrap_for_comparison(pred_a,pred_b,y,k,np.random.default_rng(99),100)
    assert a==b
    assert a[0]>0 and a[1]>0
    exact=_paired_bootstrap_for_comparison(pred_a,pred_a,y,k,np.random.default_rng(99),100)
    assert exact[0]==0 and exact[1]==0 and exact[2]==0 and exact[5]==1


def test_holm_adjustment_is_monotonic_in_sorted_p_values():
    p=np.array([.04,.001,.02,.5])
    corrected=_holm(p)
    order=np.argsort(p)
    assert np.all(corrected[order][1:]>=corrected[order][:-1])
    assert np.all(corrected>=p)


def test_robustness_configuration_locks_development_only_and_seeds():
    p=Path(__file__).resolve().parents[1]/"configs/robustness.yaml"
    cfg=__import__("yaml").safe_load(p.read_text())
    assert cfg["seed_list"][:3]==[42,43,44]
    assert len(cfg["seed_list"])==10
    assert cfg["prediction_partitions_prohibited"]==["final_calibration","locked_test"]
    assert cfg["resampling_unit"]=="original_row_id_cluster_across_seeds"

