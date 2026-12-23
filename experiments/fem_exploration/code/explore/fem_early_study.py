"""Four-outcome early FEM report with scene-disjoint, multi-model provenance.

Raw rows and traces are streamed into numeric arrays; no 328k-row dictionary
or full trace dictionary is retained. Learned outputs may intentionally change
at early contacts. Equal physical paths are audited only for declared groups.
"""
from __future__ import annotations

import argparse
from collections import Counter
import csv
from dataclasses import dataclass
import hashlib
from itertools import combinations, product
import json
from pathlib import Path

import numpy as np
import yaml

from explore.ab_study import CORE, DIRECTIONS, paired_scene_interval, population, seed_curves

CONTACTS=(1,3,5,10,20,40)
BOOTSTRAP_SEED=2026112907
OBS=('vertex_id','logE_hat','obs_sd_logE')
LABELS=dict(dice='Dice on abnormal scenes',false_alarm_rate='Normal-vertex false alarm fraction',
    logE_rmse='True RMSE [log10(E/Pa)]',clean_scene_false_positive='Clean-scene false positive fraction')


def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def integer(value,label):
    try:
        n=int(value)
        if isinstance(value,bool) or float(value)!=n:raise ValueError
    except (ValueError,TypeError,OverflowError) as exc:raise ValueError(f'Invalid integer {label}') from exc
    return n


def unique(values,label):
    if not values or len(set(values))!=len(values):raise ValueError(f'Nonempty unique {label} required')
    return values


def resolve(value,out):
    path=Path(value)
    if path.is_absolute():return path
    local=out/path
    return local if local.exists() else Path(__file__).resolve().parents[1]/path


def csv_rows(path,required):
    with path.open(newline='') as stream:
        reader=csv.DictReader(stream);fields=reader.fieldnames or []
        if len(fields)!=len(set(fields)) or not set(required)<=set(fields):
            raise ValueError(f'Missing/duplicate {path.name} columns')
        for row in reader:
            if None in row or any(value is None for value in row.values()):raise ValueError('Malformed CSV row')
            yield row


def identities(spec):
    if isinstance(spec,list):folds=spec
    elif 'folds' in spec:folds=spec['folds']
    else:folds=[spec]
    result=set()
    for fold in folds:
        seed=integer(fold['scene_seed'],'split seed')
        ids=[integer(sid,'split scene ID') for sid in fold['scene_ids']]
        if len(set(ids))!=len(ids) or any(sid<0 for sid in ids):raise ValueError('Invalid split scene IDs')
        part={(seed,sid) for sid in ids}
        if part&result:raise ValueError('Duplicate training fold identities')
        result|=part
    return result


def _training_asset_binding(data,train,label):
    """Validate training declarations in a model or embedded calibration."""
    checks=[];train_ids={sid for _,sid in train}
    blocks=[(label,data)]
    if data.get('training_provenance') is not None:
        if not isinstance(data['training_provenance'],dict):raise ValueError('Invalid training provenance object')
        blocks.append((label+'.training_provenance',data['training_provenance']))
    for location,block in blocks:
        declarations=[]
        if block.get('training_folds') is not None:declarations.append(identities({'folds':block['training_folds']}))
        if block.get('training_scene_seed') is not None and block.get('training_scene_ids') is not None:
            declarations.append(identities(dict(scene_seed=block['training_scene_seed'],scene_ids=block['training_scene_ids'])))
        if location.endswith('.training_provenance') and block.get('source_records') is not None:
            declarations.append(identities(block['source_records']))
        origins=set().union(*declarations) if declarations else None
        if origins is not None and not origins<=train:
            raise ValueError(f'Model training origins leak outside training split: {location}')
        checked_ids=set()
        names=['training_scene_ids','clean_scene_ids','single_inclusion_scene_ids','fit_scene_ids','calibration_scene_ids']
        if location.endswith('.training_provenance'):names.append('scene_ids')
        for name in names:
            if block.get(name) is None:continue
            values=[integer(value,'asset training scene ID') for value in block[name]]
            if len(set(values))!=len(values) or not set(values)<=train_ids:
                raise ValueError(f'Model training IDs leak outside training split: {location}.{name}')
            checked_ids.update(values)
        if block.get('fresh_holdout_read') is True or block.get('fresh_metrics_read') is True:
            raise ValueError(f'Training asset declares access to fresh outcomes: {location}')
        if origins is not None or checked_ids:
            checks.append(dict(location=location,training_origins_verified=origins is not None,
                training_scene_count=len(origins) if origins is not None else len(checked_ids),
                training_scene_ids=sorted(checked_ids or {sid for _,sid in origins})))
    return checks


def _asset_feature_mode(data,kind):
    if kind!='model':return None
    if data.get('support_mode') is not None:
        modes={'observed_all':3,'observed_early_then_old':3,'observed_at5_memory_then_old':5}
        mode=data['support_mode']
        if data.get('schema')!='haptic-fem-supported-head-v1' or mode not in modes:
            raise ValueError('Unknown supported descriptor schema or support mode')
        for key in ('min_contacts','minimum_contacts'):
            if key in data and integer(data[key],key)!=modes[mode]:raise ValueError('Supported descriptor minimum contacts differ')
        if 'base_model_path' not in data and 'base_model' not in data:
            raise ValueError('Supported descriptor needs a SHA-bound base model')
        if mode!='observed_all' and 'reference_model_path' not in data and 'reference_model' not in data:
            raise ValueError('Staged supported descriptor needs a SHA-bound reference model')
        return 'supported:'+mode
    if data.get('schema')=='haptic-fem-template-head-v1':return 'template:radial'
    return data.get('feature_mode')


def _asset_graph(path,digest,train,kind='model',ancestors=()):
    """Resolve descriptor-relative references and reject cycles before reading."""
    path=Path(path).resolve()
    if path in ancestors:raise ValueError('Model asset reference cycle detected')
    if not isinstance(digest,str) or len(digest)!=64 or not path.is_file() or sha(path)!=digest.lower():
        raise ValueError(f'Nested asset SHA mismatch or missing file: {path}')
    data=json.loads(path.read_text())
    if not isinstance(data,dict):raise ValueError('Model asset must contain a JSON object')
    return data,_embedded_asset_graph(data,train,kind,str(path),digest.lower(),path.parent,(*ancestors,path))


def _embedded_asset_graph(data,train,kind,label,digest,parent,ancestors):
    mode=_asset_feature_mode(data,kind)
    node=dict(kind=kind,path=label if isinstance(label,str) and not label.startswith('embedded:') else None,
        sha256=digest,embedded=str(label).startswith('embedded:'),schema=data.get('schema'),
        feature_mode=mode,support_mode=data.get('support_mode'),model_name=data.get('name'),
        training_checks=_training_asset_binding(data,train,str(label)),children={})
    for stem in ('base_model','reference_model','calibration'):
        child_kind='calibration' if stem=='calibration' else 'model'
        external=data.get(stem+'_path');expected=data.get(stem+'_sha256');embedded=data.get(stem)
        if external is None and embedded is None and expected is not None:
            raise ValueError(f'Missing path or embedded payload for SHA-bound {stem}')
        external_data=None
        if external is not None:
            if not isinstance(external,str) or not external:raise ValueError('Invalid nested asset path')
            child=Path(external);child=child if child.is_absolute() else parent/child
            external_data,child_node=_asset_graph(child,expected,train,child_kind,ancestors)
            node['children'][stem+'_file' if embedded is not None else stem]=child_node
        if embedded is None:continue
        if isinstance(embedded,str):
            child=Path(embedded);child=child if child.is_absolute() else parent/child
            embedded_data,child_node=_asset_graph(child,expected,train,child_kind,ancestors)
        elif isinstance(embedded,dict) and 'path' in embedded and 'sha256' in embedded:
            child=Path(embedded['path']);child=child if child.is_absolute() else parent/child
            if expected is not None and embedded['sha256']!=expected:raise ValueError('Nested reference SHA declarations differ')
            embedded_data,child_node=_asset_graph(child,embedded['sha256'],train,child_kind,ancestors)
        elif isinstance(embedded,dict):
            embedded_data=embedded
            canonical=json.dumps(embedded,sort_keys=True,separators=(',',':'),allow_nan=False).encode()
            child_node=_embedded_asset_graph(embedded,train,child_kind,'embedded:'+stem,
                hashlib.sha256(canonical).hexdigest(),parent,ancestors)
        else:raise ValueError('Invalid embedded model/calibration asset')
        if external_data is not None and embedded_data!=external_data:raise ValueError('Embedded and referenced asset payloads differ')
        node['children'][stem]=child_node
    return node


def _flatten_assets(node):
    return [dict(kind=node['kind'],path=node['path'],sha256=node['sha256'],embedded=node['embedded'],
        schema=node['schema'],feature_mode=node['feature_mode'],training_checks=node['training_checks'])]+[
            item for child in node['children'].values() for item in _flatten_assets(child)]


def provenance(out,cfg,manifest,methods,recommended):
    roles={'development':'historical_validation','historical_validation':'historical_validation',
        'validation':'historical_validation','fresh_holdout':'fresh_holdout','holdout':'fresh_holdout',
        'confirmation':'fresh_holdout','confirmatory':'fresh_holdout','train':'train'}
    role=roles.get(str(manifest.get('phase',cfg.get('phase',''))).lower())
    cfg_role=roles.get(str(cfg.get('phase','')).lower())
    if role is None or (cfg_role is not None and cfg_role!=role):raise ValueError('Explicit consistent evaluation phase required')
    splits={name:identities(spec) for name,spec in manifest.get('splits',{}).items()}
    if set(splits)!={'train','historical_validation','fresh_holdout'}:
        raise ValueError('Declare train, historical_validation and fresh_holdout splits')
    for a,b in combinations(splits,2):
        if splits[a]&splits[b]:raise ValueError(f'Scene split overlap: {a}/{b}')
    if manifest.get('scene_seed') is None:
        current=identities(manifest.get('source_records',[]))
        if {sid for _,sid in current}!=set(manifest['scene_ids']):raise ValueError('Source-fold/evaluation identities differ')
    else:current={(integer(manifest['scene_seed'],'scene_seed'),integer(sid,'scene_id')) for sid in manifest['scene_ids']}
    if splits[role]!=current:raise ValueError('Evaluated identities do not match the declared split')
    if 'scene_seed' in cfg and integer(cfg['scene_seed'],'config scene_seed')!=manifest['scene_seed']:
        raise ValueError('Config/manifest generation seeds differ')
    artifacts={}
    for record in manifest.get('model_artifacts',[]):
        name=record['method']
        if name not in methods or name in artifacts:raise ValueError('Unknown/duplicate model artifact method')
        path=resolve(record.get('path',record.get('model_path')),out)
        digest=record.get('sha256',record.get('model_sha256'))
        if sha(path)!=digest:raise ValueError(f'Model artifact SHA mismatch: {name}')
        model,asset_graph=_asset_graph(path,digest,splits['train'])
        feature_mode=record.get('feature_mode');minimum=integer(record.get('min_contacts',record.get('minimum_contacts')),'model minimum contacts')
        if not isinstance(feature_mode,str) or not feature_mode or minimum<1:
            raise ValueError('Explicit model feature mode and minimum contacts required')
        if model.get('feature_mode') is not None and model['feature_mode']!=feature_mode:
            raise ValueError('Declared/model feature modes differ')
        expected_mode=asset_graph['feature_mode']
        if expected_mode is not None and (feature_mode!=expected_mode if not expected_mode.startswith('template:') else not feature_mode.startswith('template')):
            raise ValueError('Descriptor/model feature mode is mislabeled')
        if model.get('min_contacts') is not None and integer(model['min_contacts'],'model min_contacts')!=minimum:
            raise ValueError('Declared/model minimum contacts differ')
        if model.get('support_mode') is not None and minimum!=(5 if model['support_mode']=='observed_at5_memory_then_old' else 3):
            raise ValueError('Declared/supported minimum contacts differ')
        training_checks=asset_graph['training_checks']
        calibration=asset_graph['children'].get('calibration') or asset_graph['children'].get('calibration_file')
        artifacts[name]=dict(path=str(path.resolve()),sha256=digest,feature_mode=feature_mode,min_contacts=minimum,
            model_name=model.get('name'),
            feature_names=model.get('feature_names'),training_origins_verified=any(c['training_origins_verified'] for c in training_checks),
            training_scene_count=max((c['training_scene_count'] for c in training_checks),default=None),
            calibration=calibration,
            asset_graph=asset_graph,all_bound_assets=_flatten_assets(asset_graph),
            training_metadata={key:value for key,value in model.items() if key.startswith('training_')})
    for item in cfg['methods']:
        configured=item.get('model_path') or item.get('prediction_head')
        if configured:
            if item['name'] not in artifacts or sha(resolve(configured,out))!=artifacts[item['name']]['sha256']:
                raise ValueError('Configured learned model lacks matching per-method artifact binding')
    selection=manifest.get('selection_provenance')
    selection_binding=None
    if selection:
        path=resolve(selection['path'],out)
        if sha(path)!=selection['sha256']:raise ValueError('Selection provenance SHA mismatch')
        selected=json.loads(path.read_text())
        if selected.get('selected_method')!=recommended or selection.get('selected_method',recommended)!=recommended:
            raise ValueError('Locked recommendation differs from reported method')
        if role=='fresh_holdout' and selection.get('phase')!='locked_before_fresh_holdout':
            raise ValueError('Fresh evaluation requires a pre-evaluation selection lock')
        fresh_flags=[selected[key] for key in ('fresh_holdout_read','fresh_metrics_read') if key in selected]
        if role=='fresh_holdout' and (not fresh_flags or any(value is not False for value in fresh_flags)):
            raise ValueError('Selection provenance must explicitly exclude fresh metric reads')
        selection_binding=dict(path=str(path.resolve()),sha256=selection['sha256'],selected_method=recommended,
            selected_candidate=selected.get('selected_model'),phase=selection.get('phase'))
        if recommended in artifacts and selected.get('selected_model') is not None and artifacts[recommended]['model_name']!=selected['selected_model']:
            raise ValueError('Selected candidate name differs from recommended model artifact')
    elif role=='fresh_holdout':raise ValueError('Fresh evaluation requires selection provenance')
    protocol_value=manifest.get('protocol_path',cfg.get('protocol_path'))
    protocol_binding=None
    if protocol_value:
        path=resolve(protocol_value,out);digest=manifest.get('protocol_sha256',cfg.get('protocol_sha256'))
        if digest is None or sha(path)!=digest:raise ValueError('Evaluation protocol SHA mismatch')
        protocol=json.loads(path.read_text())
        if 'splits' in protocol and protocol['splits']!=manifest['splits']:raise ValueError('Protocol/evaluation scene splits differ')
        reference=manifest.get('guard_reference',cfg.get('guard_reference','old_head'))
        if reference not in methods:raise ValueError('Protocol guard reference missing from methods')
        if protocol.get('reference_model_sha256') is not None and (reference not in artifacts or artifacts[reference]['sha256']!=protocol['reference_model_sha256']):
            raise ValueError('Guard reference model differs from frozen prior reference')
        protocol_binding=dict(path=str(path.resolve()),sha256=digest,
            selection_guards=protocol['selection_guards'],reference=reference)
    elif role=='fresh_holdout':raise ValueError('Fresh evaluation requires a bound evaluation protocol')
    return dict(evaluated_role=role,scene_seed=manifest['scene_seed'],
        split_sizes={name:len(values) for name,values in splits.items()},split_overlap=False,
        reused_historical_validation=role=='historical_validation',model_artifacts=artifacts,
        selection=selection_binding,protocol=protocol_binding,note='Previously inspected100 scenes; development/selection only.' if role=='historical_validation' else
            'Fresh scene identities evaluated after model selection.' if role=='fresh_holdout' else 'Training fit diagnostics, not generalization evidence.')


@dataclass
class Study:
    out:Path;cfg:dict;manifest:dict;methods:list;priors:list;seeds:list;scene_ids:list;horizon:int
    abnormal:np.ndarray;arrays:dict;pred:dict;tp:dict;actual:dict;guardrails:dict;recommended:str;contacts:list


def read_study(out):
    out=Path(out);cfg=yaml.safe_load((out/'config.yaml').read_text());manifest=json.loads((out/'study_manifest.json').read_text())
    methods=unique([row['name'] for row in cfg['methods']],'methods');priors=unique([row['name'] for row in cfg['priors']],'priors')
    seeds=unique([integer(value,'seed') for value in cfg['seeds']],'seeds')
    sids=unique([integer(value,'scene ID') for value in manifest['scene_ids']],'scene IDs')
    horizon=integer(max(cfg.get('budgets',[cfg.get('horizon',40)])),'horizon')
    if horizon<1:raise ValueError('Positive horizon required')
    recommended=manifest.get('recommended_method',cfg.get('recommended_method'))
    if recommended not in methods:raise ValueError('Declare a configured recommended_method before reading results')
    contacts=list(cfg.get('report_contacts',[step for step in CONTACTS if step<=horizon]))
    if not contacts:contacts=[horizon]
    contacts=unique([integer(value,'report contact') for value in contacts],'report contacts')
    if min(contacts)<0 or max(contacts)>horizon:raise ValueError('Report budget outside horizon')
    prov=provenance(out,cfg,manifest,methods,recommended)
    with np.load(out/'dataset.npz',allow_pickle=False) as ds:
        ids=[int(value) for value in ds['scene_id']]
        raw_truth=ds['gt_abnormal'];loge_truth=ds['gt_logE']
        if len(set(ids))!=len(ids) or set(ids)!=set(sids):raise ValueError('Dataset scene identity mismatch')
        if raw_truth.shape!=loge_truth.shape or raw_truth.ndim!=2 or len(raw_truth)!=len(sids) or not np.isin(raw_truth,[0,1]).all() or not np.isfinite(loge_truth).all():
            raise ValueError('Invalid full-surface truth arrays')
        counts_by_id=dict(zip(ids,raw_truth.astype(bool).sum(axis=1)))
        n_vertices=raw_truth.shape[1]
    if manifest.get('dataset_sha256') is not None and sha(out/'dataset.npz')!=manifest['dataset_sha256']:
        raise ValueError('Full-surface dataset SHA mismatch')
    source_arrays_checked=0
    dataset_index={sid:i for i,sid in enumerate(ids)}
    for record in manifest.get('source_records',[]):
        source_path=resolve(record['data_path'],out)
        if record.get('data_manifest_sha256') and sha(source_path/'manifest.json')!=record['data_manifest_sha256']:
            raise ValueError('Source data manifest SHA mismatch')
        with np.load(source_path/'scenes.npz',allow_pickle=False) as original:
            for i,sid in enumerate(original['scene_ids']):
                if int(sid) not in dataset_index:raise ValueError('Unexpected original source scene')
                j=dataset_index[int(sid)]
                if not np.array_equal(original['gt_abnormal'][i],raw_truth[j]) or not np.array_equal(original['gt_logE'][i],loge_truth[j]):
                    raise ValueError('Evaluation truth differs from original full-surface source')
                source_arrays_checked+=1
    if manifest.get('source_records') and source_arrays_checked!=len(sids):raise ValueError('Incomplete original truth source binding')
    if integer(manifest['n_vertices'],'n_vertices')!=n_vertices:raise ValueError('Full-mesh vertex count mismatch')
    truth_counts=np.array([counts_by_id[sid] for sid in sids]);abnormal=truth_counts>0
    if not abnormal.any() or abnormal.all():raise ValueError('Four-metric comparison requires both abnormal and clean scenes')
    allowed=[integer(value,'allowed vertex') for value in manifest['allowed_vertex_ids']]
    if len(set(allowed))!=len(allowed) or any(value<0 or value>=n_vertices for value in allowed):raise ValueError('Invalid allowed vertices')
    allowed_set=set(allowed);capacity=len(allowed)
    mi,pi,si,di=({value:i for i,value in enumerate(items)} for items in (methods,priors,seeds,sids))
    shape=(len(methods),len(priors),len(seeds),len(sids),horizon+1)
    values=np.full((*shape,len(CORE)),np.nan);pred=np.full(shape,-1,dtype=np.int32);tp=np.full(shape,-1,dtype=np.int32)
    actual=np.full(shape,-1,dtype=np.int32);vertices=np.full(shape,-1,dtype=np.int32)
    measured=np.full((*shape,2),np.nan);seen=np.zeros(shape,bool);organs={}
    n_raw=carried=0
    required={'method','prior','seed','scene_id','step','organ','n_gt_abnormal','n_pred_abnormal','actual_contacts','exhausted','termination_reason',*CORE,*OBS}
    for row in csv_rows(out/'metrics.csv',required):
        try:
            m,p,s,d,t=mi[row['method']],pi[row['prior']],si[integer(row['seed'],'seed')],di[integer(row['scene_id'],'scene ID')],integer(row['step'],'step')
        except KeyError as exc:raise ValueError('Unexpected raw metric tag') from exc
        key=m,p,s,d,t
        if not 0<=t<=horizon or seen[key]:raise ValueError('Unexpected/duplicate raw metric row')
        if integer(row['n_gt_abnormal'],'n_gt_abnormal')!=truth_counts[d]:raise ValueError('Raw truth differs from full225-vertex dataset')
        if d in organs and organs[d]!=row['organ']:raise ValueError('Scene organ differs between paired jobs')
        organs[d]=row['organ'];seen[key]=True
        try:q=np.array([float(row[metric]) for metric in CORE])
        except ValueError as exc:raise ValueError('Invalid raw metric value') from exc
        for j,metric in enumerate(CORE):
            if metric=='clean_scene_false_positive' and abnormal[d]:
                if not np.isnan(q[j]):raise ValueError('Clean-scene FP must be undefined on abnormal scenes')
            elif not np.isfinite(q[j]) or q[j]<0 or (metric!='logE_rmse' and q[j]>1):raise ValueError('Invalid evaluated primary metric')
        values[key]=q;pred[key]=integer(row['n_pred_abnormal'],'n_pred_abnormal')
        if not 0<=pred[key]<=n_vertices:raise ValueError('Predicted area outside full mesh')
        overlap=q[0]*(truth_counts[d]+pred[key])/2 if truth_counts[d]+pred[key] else 0.
        if abs(overlap-round(overlap))>1e-9 or not 0<=round(overlap)<=min(truth_counts[d],pred[key]):raise ValueError('Dice/count algebra disagrees')
        tp[key]=round(overlap)
        if not np.isclose(q[1],(pred[key]-tp[key])/max(n_vertices-truth_counts[d],1),rtol=0,atol=1e-12):raise ValueError('FAR/count algebra disagrees')
        if not abnormal[d] and q[3]!=float(pred[key]>0):raise ValueError('Clean-scene FP/count algebra disagrees')
        actual[key]=integer(row['actual_contacts'],'actual_contacts')
        if actual[key]!=min(t,capacity):raise ValueError('Actual/offered contact counts disagree')
        flag=str(row['exhausted']).lower()
        if flag not in ('0','1','false','true'):raise ValueError('Invalid exhausted flag')
        exhausted=flag in ('1','true')
        if (t>capacity and not exhausted) or (t<capacity and exhausted):raise ValueError('Candidate exhaustion flag disagrees')
        if exhausted and not row['termination_reason']:raise ValueError('Exhaustion reason missing')
        if not exhausted and row['termination_reason'] not in ('','running',*(['budget_complete'] if t==horizon else [])):
            raise ValueError('Invalid runtime status')
        if 0<t<=capacity:
            vertices[key]=integer(row['vertex_id'],'vertex_id')
            try:measured[key]=[float(row[field]) for field in OBS[1:]]
            except ValueError as exc:raise ValueError('Invalid physical observation') from exc
            if vertices[key] not in allowed_set or not np.isfinite(measured[key]).all() or measured[key][1]<=0:raise ValueError('Invalid/forbidden physical observation')
        elif any(row[field]!='' for field in OBS):raise ValueError('Prior/padded row contains fake observation')
        if t>capacity:carried+=1
        n_raw+=1
    if not seen.all():raise ValueError('Incomplete raw offered-budget trajectories')
    for t in range(capacity+1,horizon+1):
        if not np.array_equal(values[...,t,:],values[...,t-1,:],equal_nan=True) or not np.array_equal(pred[...,t],pred[...,t-1]):
            raise ValueError('Output changed without a new contact after exhaustion')
    trace_seen=np.zeros(shape,bool);chosen={};modes=Counter();n_trace=0
    for row in csv_rows(out/'decisions.csv',{'method','prior','seed','scene_id','step','selected_vertex'}):
        try:key=mi[row['method']],pi[row['prior']],si[integer(row['seed'],'seed')],di[integer(row['scene_id'],'scene ID')],integer(row['step'],'step')
        except KeyError as exc:raise ValueError('Unexpected trace tag') from exc
        t=key[-1]
        if not 1<=t<=min(horizon,capacity) or trace_seen[key]:raise ValueError('Unexpected/duplicate/padded trace action')
        vertex=integer(row['selected_vertex'],'selected_vertex')
        if vertex!=vertices[key] or vertex not in allowed_set:raise ValueError('Trace/measurement/region disagreement')
        mask=chosen.get(key[:-1],0)
        if mask&(1<<vertex):raise ValueError('Repeated physical contact')
        chosen[key[:-1]]=mask|(1<<vertex);trace_seen[key]=True;n_trace+=1
        mode=row.get('mode') or row.get('expert') or 'unspecified';proposal=row.get(mode+'_vertex','')
        if proposal!='' and integer(proposal,'selected expert proposal')!=vertex:raise ValueError('Selected expert proposal differs')
        if row.get('diagnostic_json'):
            diagnostic=json.loads(row['diagnostic_json'])
            if not isinstance(diagnostic,dict):raise ValueError('Invalid diagnostic JSON')
            if diagnostic.get('selected_vertex') is not None and integer(diagnostic['selected_vertex'],'diagnostic vertex')!=vertex:
                raise ValueError('Diagnostic selected vertex differs from actual contact')
            proposal=diagnostic.get(mode+'_vertex')
            if proposal is not None and integer(proposal,'diagnostic expert proposal')!=vertex:
                raise ValueError('Diagnostic expert proposal differs from actual contact')
        modes[mode]+=1
    expected=np.zeros(shape,bool);expected[...,1:min(horizon,capacity)+1]=True
    if not np.array_equal(trace_seen,expected):raise ValueError('Incomplete actual-contact trace')
    groups=[]
    for group in manifest.get('path_preservation_groups',[]):
        if len(group)<2 or len(set(group))!=len(group) or not set(group)<=set(methods):raise ValueError('Invalid path-preservation group')
        base=mi[group[0]]
        for name in group[1:]:
            other=mi[name]
            if not np.array_equal(vertices[base],vertices[other]) or not np.array_equal(measured[base],measured[other],equal_nan=True):
                raise ValueError('Declared same-policy group changed contact paths/observations')
            if not np.array_equal(values[base,...,2],values[other,...,2]):raise ValueError('Declared output-only group changed true RMSE')
        groups.append(dict(methods=group,paired_contacts_per_comparison=int(expected[base].sum()),observations_and_true_rmse_equal=True))
    guard=dict(provenance=prov,raw_rows=n_raw,actual_contact_rows=n_trace,carried_scene_steps=carried,
        n_vertices=n_vertices,allowed_candidates=capacity,n_scenes=len(sids),n_abnormal=int(abnormal.sum()),n_clean=int((~abnormal).sum()),
        n_seeds=len(seeds),horizon=horizon,full_surface_truth_checked=True,
        original_truth_scene_arrays_checked=source_arrays_checked,
        no_repeats=True,all_contacts_in_region=True,path_preservation_groups=groups,mode_usage=dict(modes),
        no_automatic_first10_equality=True,numeric_array_bytes=int(values.nbytes+pred.nbytes+tp.nbytes+actual.nbytes+vertices.nbytes+measured.nbytes+seen.nbytes+trace_seen.nbytes))
    return Study(out,cfg,manifest,methods,priors,seeds,sids,horizon,abnormal,
        {(m,p):values[mi[m],pi[p]] for m,p in product(methods,priors)},
        {(m,p):pred[mi[m],pi[p]] for m,p in product(methods,priors)},
        {(m,p):tp[mi[m],pi[p]] for m,p in product(methods,priors)},
        {(m,p):actual[mi[m],pi[p]] for m,p in product(methods,priors)},guard,recommended,contacts)


def metric_records(study):
    result=[]
    for method,prior,contact,metric in product(study.methods,study.priors,study.contacts,CORE):
        means=seed_curves(study.arrays[method,prior],metric,study.abnormal)[:,contact]
        result.append(dict(method=method,prior=prior,offered_budget=contact,metric=metric,
            mean=float(means.mean()),seed_sd=float(means.std(ddof=0)),
            n_scenes=len(population(metric,study.abnormal)),n_seeds=len(study.seeds),seed_sd_ddof=0))
    return result


def comparisons(study,draws):
    if draws<1:raise ValueError('Positive bootstrap draws required')
    pairs=study.manifest.get('comparisons') or [[study.recommended,method] for method in study.methods if method!=study.recommended]
    if any(len(pair)!=2 or pair[0]==pair[1] or not set(pair)<=set(study.methods) for pair in pairs) or len({tuple(pair) for pair in pairs})!=len(pairs):
        raise ValueError('Invalid declared comparison pairs')
    rng=np.random.default_rng(BOOTSTRAP_SEED);result=[]
    for (method,reference),prior,contact,metric in product(pairs,study.priors,study.contacts,CORE):
        interval=paired_scene_interval(study.arrays[method,prior],study.arrays[reference,prior],metric,study.abnormal,contact,rng,draws)
        signed=interval['delta']*DIRECTIONS[metric]
        result.append(dict(method=method,reference=reference,prior=prior,offered_budget=contact,metric=metric,**interval,
            observed_direction='better' if signed>1e-12 else 'worse' if signed< -1e-12 else 'tie',
            interval_contains_zero=interval['ci_low']<=0<=interval['ci_high']))
    return result


def secondary_records(study):
    result=[];abn=np.flatnonzero(study.abnormal);clean=np.flatnonzero(~study.abnormal)
    for method,prior in product(study.methods,study.priors):
        tp,pred=study.tp[method,prior],study.pred[method,prior]
        end=min(5,study.horizon)
        result.append(dict(method=method,prior=prior,early_through=end,
            early_true_positive_by5=float((tp[:,abn,1:end+1]>0).any(axis=2).mean()),
            clean_ever_false_positive_by5=float((pred[:,clean,1:end+1]>0).any(axis=2).mean()),
            detected_at5=float((tp[:,abn,end]>0).mean()),detected_at40=float((tp[:,abn,-1]>0).mean()),
            predicted_vertex_mean_at5=float(pred[:,:,end].mean()),predicted_vertex_mean_at40=float(pred[:,:,-1].mean()),
            false_only_abnormal_at5=float(((pred[:,abn,end]>0)&(tp[:,abn,end]==0)).mean()),
            n_abnormal_scenes=len(abn),n_clean_scenes=len(clean),n_seeds=len(study.seeds)))
    return result


def research_guards(study,records):
    """Display the bound protocol's separate guards, without selecting again."""
    binding=study.guardrails['provenance']['protocol']
    if binding is None:return dict(applicable=False,note='No protocol guards supplied.'),[]
    rules=binding['selection_guards'];reference=binding['reference'];method=study.recommended
    supported={'per_prior','dice5_min_gain_vs_oldhead','detected5_min_gain','far5_mean_max',
        'far5_nonworse_vs_oldhead','true_rmse5_nonworse_vs_oldhead','clean_fp5_nonincrease',
        'dice40_nonworse_vs_oldhead','far40_nonworse_vs_oldhead','true_rmse40_nonworse_vs_oldhead','clean_fp40_nonincrease'}
    if set(rules)-supported:raise ValueError('Unsupported protocol guard; refusing to silently skip a condition')
    means={(r['method'],r['prior'],r['offered_budget'],r['metric']):r['mean'] for r in records}
    specifications=[]
    for key,step,metric,relation,value_kind in [
        ('dice5_min_gain_vs_oldhead',5,'dice','>=','delta'),
        ('detected5_min_gain',5,'detected','>=','delta'),
        ('far5_mean_max',5,'false_alarm_rate','<=','value')]:
        if key in rules:specifications.append((key,step,metric,relation,float(rules[key]),value_kind))
    for key,step,metric,relation in [
        ('far5_nonworse_vs_oldhead',5,'false_alarm_rate','<='),
        ('true_rmse5_nonworse_vs_oldhead',5,'logE_rmse','<='),
        ('clean_fp5_nonincrease',5,'clean_scene_false_positive','<='),
        ('dice40_nonworse_vs_oldhead',40,'dice','>='),
        ('far40_nonworse_vs_oldhead',40,'false_alarm_rate','<='),
        ('true_rmse40_nonworse_vs_oldhead',40,'logE_rmse','<='),
        ('clean_fp40_nonincrease',40,'clean_scene_false_positive','<=')]:
        if rules.get(key):specifications.append((key,step,metric,relation,0.,'delta'))
    rows=[]
    for prior,(name,step,metric,relation,limit,kind) in product(study.priors,specifications):
        if step>study.horizon:raise ValueError('Protocol guard budget exceeds evaluated horizon')
        if metric=='detected':
            idx=np.flatnonzero(study.abnormal)
            candidate=float((study.tp[method,prior][:,idx,step]>0).mean())
            baseline=float((study.tp[reference,prior][:,idx,step]>0).mean())
        else:
            try:candidate,baseline=means[method,prior,step,metric],means[reference,prior,step,metric]
            except KeyError as exc:raise ValueError('Protocol guard budget missing from report contacts') from exc
        delta=candidate-baseline;value=delta if kind=='delta' else candidate
        passes=value>=limit-1e-12 if relation=='>=' else value<=limit+1e-12
        rows.append(dict(method=method,reference=reference,prior=prior,guard=name,offered_budget=step,
            metric=metric,candidate_mean=candidate,reference_mean=baseline,delta=delta,
            tested=kind,tested_value=value,relation=relation,limit=limit,passes=bool(passes)))
    return dict(applicable=True,protocol_sha256=binding['sha256'],reference=reference,
        no_reselection=True,all_guards_passed=all(row['passes'] for row in rows),
        interpretation='Separate observed-mean research guards; not a clinical criterion or statistical noninferiority claim.'),rows


def write_csv(path,rows):
    with path.open('w',newline='') as stream:
        if not rows:return
        writer=csv.DictWriter(stream,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)


def plot(study):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig,axes=plt.subplots(4,len(study.priors),figsize=(6*len(study.priors),13),squeeze=False)
    colors=plt.get_cmap('tab10');x=np.arange(study.horizon+1)
    for col,prior in enumerate(study.priors):
        for row,metric in enumerate(CORE):
            ax=axes[row,col]
            for i,method in enumerate(study.methods):
                curves=seed_curves(study.arrays[method,prior],metric,study.abnormal);mean=curves.mean(axis=0);sd=curves.std(axis=0,ddof=0)
                ax.plot(x,mean,label=method,color=colors(i%10));ax.fill_between(x,mean-sd,mean+sd,color=colors(i%10),alpha=.1)
            ax.set_title(f'{prior}; {len(population(metric,study.abnormal))} scenes')
            ax.set_xlabel('Offered contact budget');ax.set_ylabel(LABELS[metric]+'\n'+('(higher is better)' if metric=='dice' else '(lower is better)'),fontsize=9)
            ax.grid(alpha=.25)
            if row==0:ax.legend(fontsize=8)
    role=study.guardrails['provenance']['evaluated_role']
    fig.suptitle(f'{role} | FEM | {len(study.scene_ids)} scenes x {len(study.seeds)} repeated seeds\nFull225-vertex targets; band = SD of seed means, not scene-bootstrap CI')
    fig.tight_layout(rect=(0,0,1,.95));fig.savefig(study.out/'figfour.png',dpi=160);plt.close(fig)


def write_report(study,records,paired,secondary,checks):
    role=study.guardrails['provenance']['evaluated_role'];g=study.guardrails
    lines=['FEM 첫5회 탐지: 네 지표 보고서','',f'자료 역할: {role}. {g["provenance"]["note"]}',
        f'장면{g["n_scenes"]}개(이상{g["n_abnormal"]}, 정상{g["n_clean"]}), 반복시드{g["n_seeds"]}, 허용후보{g["allowed_candidates"]}, 전체평가점{g["n_vertices"]}.',
        f'사전 선언된 비교 대상: {study.recommended}. 이 보고서에서 모델을 새로 선택하지 않는다.',
        'Dice는 이상 장면만, FAR는 모든 장면의 정상 꼭짓점 비율, 실제 logE RMSE는 전체 장면, 정상FP는 정상 장면만 평균한다.',
        '같은 장면의 시드를 먼저 평균하고 장면을 짝지어 재표집한95%구간을 보고한다. 시드를 독립 환자로 세지 않는다.',
        '초기 출력 변경은 새 실험의 의도다. 모든 방법이 첫10회 같다고 가정하지 않는다. 같은 정책 경로의 보존은 명시된 그룹에서만 검사한다.',
        '학습 판별 점수와 물리 GP 확률은 구분한다. Dice 개선과 FAR 증가가 동시에 있으면 그 절충을 그대로 읽는다. 임상 안전성이나 단일 종합 우위를 주장하지 않는다.','',
        '방법 | 사전 | 예산 | 지표 | 평균 ± 시드SD | 장면수']
    for r in records:lines.append(f"{r['method']} | {r['prior']} | {r['offered_budget']} | {r['metric']} | {r['mean']:.6f} ± {r['seed_sd']:.6f} | {r['n_scenes']}")
    lines+=['','후보 − 기준: 후보 | 기준 | 사전 | 예산 | 지표 | 차이 [짝지은95%구간]']
    for r in paired:lines.append(f"{r['method']} | {r['reference']} | {r['prior']} | {r['offered_budget']} | {r['metric']} | {r['delta']:.6f} [{r['ci_low']:.6f}, {r['ci_high']:.6f}]")
    lines+=['','보조 지표: 첫5회 내 진짜양성 경험률 / 정상장면 첫5회 내 오경보 경험률 / 5회 평균 양성점 수']
    for r in secondary:lines.append(f"{r['method']} | {r['prior']} | {r['early_true_positive_by5']:.6f} / {r['clean_ever_false_positive_by5']:.6f} / {r['predicted_vertex_mean_at5']:.3f}")
    if checks:
        lines+=['','현재 고정 규약의 조건별 검사: 사전 | 조건 | 접촉 | 시험값 | 관계 | 제한값 | 결과',
            '실제 결합된 protocol.selection_guards를 읽는다. 과거의 잠정 FAR 허용치를 대신 적용하지 않는다.']
        for r in checks:lines.append(f"{r['prior']} | {r['guard']} | {r['offered_budget']} | {r['tested_value']:.9g} | {r['relation']} | {r['limit']:.9g} | {'통과' if r['passes'] else '실패'}")
        lines+=['이 검사는 지정된 후보를 다른 모델로 재선택하지 않으며, 실패 조건도 그대로 공개한다.']
    lines+=['','보조 경험률은 오프라인 평가 사건이며 정답을 보고 과거 최고 지도를 온라인 선택하는 방식이 아니다.',
        '낮은 FAR만으로 성공이라고 하지 않는다. 전체를 이상으로 칠하는 효과는 FAR·정상FP·예측영역 크기를 함께 검사한다.',
        '0으로 관찰된 정상FP는 새 정상 환자의 무오탐 보장이 아니다. 실제 조직·새 형상·측정 잡음은 별도 범위다.','',
        f"실제접촉{g['actual_contact_rows']}건, 중복/허용영역/관측기록 일치 확인. 정답 전체표면 결합 확인.",
        f"선언된 같은경로 그룹: {g['path_preservation_groups']}",
        '그림 figfour.png, 표 four_metrics.csv, paired_comparison.csv, 보조 secondary_metrics.csv, 검사 guardrails.json.','']
    (study.out/'REPORT_KO.txt').write_text('\n'.join(lines))


def analyze(out,bootstrap_draws=5000):
    study=read_study(out);records=metric_records(study);paired=comparisons(study,bootstrap_draws);secondary=secondary_records(study)
    guard_summary,checks=research_guards(study,records)
    study.guardrails.update(bootstrap_draws=bootstrap_draws,bootstrap_seed=BOOTSTRAP_SEED,
        bootstrap_unit='paired scene after averaging repeated seeds',recommended_method=study.recommended,no_reselection=True,
        research_guards=guard_summary)
    write_csv(study.out/'four_metrics.csv',records);write_csv(study.out/'paired_comparison.csv',paired);write_csv(study.out/'secondary_metrics.csv',secondary)
    write_csv(study.out/'research_guardrails.csv',checks)
    (study.out/'guardrails.json').write_text(json.dumps(study.guardrails,indent=2,ensure_ascii=False,allow_nan=False)+'\n')
    plot(study);write_report(study,records,paired,secondary,checks)
    return dict(guardrails=study.guardrails,records=records,paired_comparisons=paired,secondary=secondary,research_guards=checks)


def main(argv=None):
    ap=argparse.ArgumentParser(description=__doc__.splitlines()[0]);ap.add_argument('--out',required=True)
    result=analyze(ap.parse_args(argv).out);print(json.dumps(result['guardrails'],indent=2,ensure_ascii=False,allow_nan=False))


if __name__=='__main__':main()
