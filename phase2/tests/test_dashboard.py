"""Presentation integration: actual models, read-only results, strict live roles."""
import copy
import json
from pathlib import Path
import numpy as np
import pytest
from fastapi import HTTPException
from pydantic import ValidationError
from phase2.dashboard.backend import service
from phase2.dashboard.backend.app import create_app, request_rejection, Episode


def endpoint(path):
    app=create_app()
    return next(route.endpoint for route in app.routes if getattr(route,'path',None)==path)


def test_five_main_sections_and_development_only_metadata():
    m=endpoint('/api/meta')()
    assert len(m['tabs'])==5 and len(m['classes'])==22 and len(m['features'])==7
    split=service.read_json(service.P2/'data/splits/foundation.json')['partitions']
    assert set(m['records'])==set(split['policy'])
    assert not set(m['records']) & set(split['calibration']+split['test'])


@pytest.mark.parametrize('model',service.MODELS)
def test_actual_posterior_and_all_four_targets(model):
    row=service.metadata()['records'][0]
    for target in [80,90,95,99]:
        p=service.infer(row,model,service.FEATURES,target=target)
        assert np.isclose(sum(p['probabilities'].values()),1)
        assert set(p['set'])<=set(p['probabilities'])
        assert p['stage']=='provisional'
        assert p['provenance']['partition']=='development'


def test_empty_masks_and_mismatched_controls_retained():
    row=service.metadata()['records'][0]
    p=service.infer(row,service.MODELS[2],[],noise=.2,shift='temperature_plus_2C',method='mondrian')
    assert p['mask']==[False]*7
    assert 'mismatched' in p['calibration_condition']
    assert p['set_size']==len(p['set'])


def test_reserved_live_record_rejected():
    split=service.read_json(service.P2/'data/splits/foundation.json')['partitions']
    for role in ['calibration','test']:
        with pytest.raises(ValueError,match='development'):
            service.infer(split[role][0],service.MODELS[2],service.FEATURES)


def test_episode_determinism_budget_and_no_oracle():
    row=service.metadata()['records'][0]
    a=service.episode(row,budget=1);b=service.episode(row,budget=1)
    assert a['canonical_sha256']==b['canonical_sha256']
    assert a['trace']['cost']<=1
    assert not a['trace']['privileged']
    with pytest.raises(ValueError):service.episode(row,policy='A9')


@pytest.mark.parametrize('key',['clean_A8','noisy_A8','noisy_A6'])
def test_saved_research_replay(key):
    assert service.replay_verify(key)['matches']


def test_cost_bundle_and_zero_budget():
    row=service.metadata()['records'][0]
    z=service.episode(row,policy='A0',cost_name='C',budget=0)['trace']
    f=service.episode(row,policy='A0',cost_name='C',budget=8)['trace']
    assert z['cost']==0 and f['cost']==8 and f['purchased_measurements']==4


def test_frozen_tables_exact_and_no_source_edits():
    assert len(service.tables()['A'])==5 and len(service.tables()['B'])==6 and len(service.tables()['C'])==9
    result=service.audit();assert result['verified_artifacts']==67


def test_api_token_origin_and_schema():
    assert request_rejection('127.0.0.1:8766','POST',None,'http://127.0.0.1:8766/','','secret')=='Launch token required'
    assert request_rejection('127.0.0.1:8766','POST','https://example.com','http://127.0.0.1:8766/','secret','secret')=='Same origin required'
    assert request_rejection('127.0.0.1:8766','POST','http://127.0.0.1:8766','http://127.0.0.1:8766/','secret','secret') is None
    with pytest.raises(ValidationError): Episode(row_id=1,true_label='rice')
    row=service.metadata()['records'][0]
    assert endpoint('/api/episode')(Episode(row_id=row,budget=0))['trace']['cost']==0


def test_api_read_only_files_allowlist_and_missing():
    assert len(endpoint('/api/tables')()['C'])==9
    for path,arg in [('/api/results/{kind}','unknown'),('/api/figure/{name}','not-a-figure.png')]:
        with pytest.raises(HTTPException) as exc: endpoint(path)(arg)
        assert exc.value.status_code==404
    assert request_rejection('attacker.example','GET',None,'http://attacker.example/','','secret')=='Loopback host required'


def test_frontend_build_and_reduced_motion():
    root=service.P2/'dashboard/frontend'
    assert (root/'dist/main.js').stat().st_size>100000
    source=(root/'src/main.jsx').read_text(encoding='utf-8')
    assert all(tab in source for tab in service.TABS)
    assert 'prefers-reduced-motion' in (root/'src/Field.jsx').read_text()
    assert 'dispose()' in (root/'src/Field.jsx').read_text()
