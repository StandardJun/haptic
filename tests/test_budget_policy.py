"""예산 인식 정책의 초기화, 가중치 선택, 공정한 예산별 실행을 검증한다."""
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import yaml

from explore.budget_policy import BudgetUCBPolicy
from explore.dynamic_beta_study import build_config, choose_candidate
from explore.policies import BudgetStraddlePolicy, UCBPolicy
from explore.run_experiment import run_experiment
from haptic import registry
from haptic.contracts import StiffnessMap

ROOT=Path(__file__).resolve().parents[1]


def smap(p=(.9,.1,0),sd=(.05,.5,.01),observed=()):
    return StiffnessMap('m',np.full(3,3.3),np.array(sd),np.array(p),
                        (3.3,.1),len(observed),list(observed))


def test_schedule_endpoints_reset_and_one_contact():
    p=BudgetUCBPolicy(2,.5)
    p.reset(None,None)
    bs=[p.beta_for(left) for left in range(10,0,-1)]
    assert bs[0]==2 and bs[-1]==.5
    assert np.all(np.diff(bs)<0)
    with pytest.raises(ValueError): p.beta_for(11)
    p.reset(None,None)
    assert p.beta_for(5)==2 and p.beta_for(1)==.5
    p.reset(None,None)
    assert p.beta_for(1)==2


@pytest.mark.parametrize('left',[0,-1,1.5,True])
def test_invalid_budget_is_rejected(left):
    with pytest.raises(ValueError): BudgetUCBPolicy().beta_for(left)


@pytest.mark.parametrize('kwargs',[{'beta_start':-1},{'beta_end':np.nan},
                                  {'beta_start':np.inf},{'min_spacing_m':-0.1}])
def test_invalid_parameters_are_rejected(kwargs):
    with pytest.raises(ValueError): BudgetUCBPolicy(**kwargs)


def test_schedule_changes_exploration_to_exploitation():
    p=BudgetUCBPolicy(2,.5)
    p.reset(None,None)
    mesh=SimpleNamespace(n_vertices=3)
    assert p.select(smap(),mesh,None,10)==1  # 정보가 부족한 점
    assert p.select(smap(),mesh,None,1)==0   # 이상 확률이 높은 점


def test_budget_straddle_stays_inside_allowed_vertices_when_spacing_is_too_large():
    mesh = SimpleNamespace(n_vertices=3, vertices=np.array([[0., 0., 0.], [.1, 0., 0.], [3., 0., 0.]]))
    prior = SimpleNamespace(abnormal_ratio=2.)
    policy = BudgetStraddlePolicy(min_spacing_m=1., allowed_vertex_ids=[0, 1])
    policy.reset(mesh, prior)
    scores = (.05, .5, 1.)
    assert policy.select(smap(sd=scores), mesh, prior, 2) == 1
    assert policy.select(smap(sd=scores, observed=[1]), mesh, prior, 1) == 0
    with pytest.raises(ValueError, match="No unobserved allowed contact vertices"):
        policy.select(smap(sd=scores, observed=[1, 0]), mesh, prior, 1)


def test_budget_straddle_rejects_allowed_vertices_from_outside_mesh():
    policy = BudgetStraddlePolicy(allowed_vertex_ids=[0, 3])
    with pytest.raises(ValueError, match="outside the mesh"):
        policy.reset(SimpleNamespace(n_vertices=3), None)


def test_budget_straddle_rejections_end_at_scene_reset():
    mesh = SimpleNamespace(n_vertices=3)
    prior = SimpleNamespace(abnormal_ratio=2.)
    policy = BudgetStraddlePolicy()
    policy.reset(mesh, prior)
    state = smap(sd=(.05, .5, 1.))
    for vertex in (2, 1, 0):
        assert policy.select(state, mesh, prior, 1) == vertex
        policy.reject_vertex(vertex)
    with pytest.raises(ValueError, match="No unobserved allowed contact vertices"):
        policy.select(state, mesh, prior, 1)
    policy.reset(mesh, prior)
    assert policy.select(state, mesh, prior, 1) == 2


def test_constant_schedule_matches_fixed_policy_across_episode_resets():
    fixed=UCBPolicy(beta=1,seed=7)
    scheduled=BudgetUCBPolicy(1,1,seed=7)
    mesh=SimpleNamespace(n_vertices=3)
    for _ in range(3):
        fixed.reset(mesh,None); scheduled.reset(mesh,None)
        observed=[]
        for left in (3,2,1):
            state=smap(p=(0.,0.,0.),sd=(1.,1.,1.),observed=observed)
            a=fixed.select(state,mesh,None,left)
            b=scheduled.select(state,mesh,None,left)
            assert a==b and b not in observed
            observed.append(b)


def test_experiment_uses_independent_budget_settings():
    p=yaml.safe_load((ROOT/'configs/d_dynamic_beta_protocol.yaml').read_text())
    for b in p['budgets']:
        c=build_config(ROOT,p,'dev',b)
        assert c['budgets']==[b]
        assert c['name'].endswith(f'_b{b}')
    c=build_config(ROOT,p,'confirm',10,[p['baseline_method'],p['candidates'][0],p['reference_method']])
    assert c['scene_seed'] not in (p['dev_scene_seed'],20261121)
    assert [x['name'] for x in c['priors']]==p['priors']


def test_selection_uses_only_primary_budget_and_filters_clean_false_positives():
    p=yaml.safe_load((ROOT/'configs/d_dynamic_beta_protocol.yaml').read_text())
    p['seeds']=[0]
    scores={p['baseline_method']:.30,p['candidates'][0]:.35,p['candidates'][1]:.32,p['reference_method']:.40}
    d={}
    for name,score in scores.items():
        for prior in p['priors']:
            d[name,prior,0,10]=dict(dice_abn=score,detect_rate=.5,clean_fp=0.,false_alarm_rate=0.,felt_rmse=.1)
            d[name,prior,0,40]=dict(dice_abn=1.,detect_rate=1.,clean_fp=0.,false_alarm_rate=0.,felt_rmse=0.)
    a=choose_candidate(p,d)
    assert a['selected_method']==p['candidates'][0] and a['development_gate']
    d[p['candidates'][0],'prior',0,10]['clean_fp']=.1
    a=choose_candidate(p,d)
    assert a['selected_method']==p['candidates'][1] and a['development_gate']
    d[p['candidates'][1],'no_prior',0,10]['clean_fp']=.1
    assert not choose_candidate(p,d)['development_gate']


def test_registered_policy_runs_in_existing_pipeline(tmp_path):
    p=yaml.safe_load((ROOT/'configs/d_dynamic_beta_protocol.yaml').read_text())
    c=build_config(ROOT,p,'dev',5)
    c['base']['n_scenes']=3
    c['base']['mesh']['params']['n']=11
    c['base']['validate']=True
    c['seeds']=[0]
    assert isinstance(registry.build('policy','gp_ucb_budget'),BudgetUCBPolicy)
    out=run_experiment(c,tmp_path,workers=1)
    import csv
    rows=list(csv.DictReader((out/'metrics.csv').open()))
    assert len(rows)==4*2*3*2  # 정책 × 사전 × 장면 × step{0,5}
    assert {int(r['step']) for r in rows}=={0,5}
