"""Offline supervised features from raw baseline maps; no head feedback.

Scene identities split training/validation. Vertex sampling is uniform and its
random seed is independent of labels. Every job still runs all raw scenes in
order so baseline policy/noise streams are not changed by the split.
"""
from __future__ import annotations
import os
os.environ.setdefault('OMP_NUM_THREADS','1')
os.environ.setdefault('OPENBLAS_NUM_THREADS','1')

import argparse
import copy
from concurrent.futures import ProcessPoolExecutor
import hashlib
import json
from pathlib import Path

import numpy as np
import yaml

from explore import dataset
from explore.metrics import logE_rmse
from explore.prediction_episode import run_rows

TAG_COLUMNS=['scene_id','prior_index','seed','step']
ARRAY_KEYS=('train_X','train_y','train_tags','train_node_ids','val_X','val_y',
            'val_raw_p','val_tags','val_logE_rmse')


def validate_config(cfg):
    train=list(map(int,cfg['train_scene_ids']));val=list(map(int,cfg['validation_scene_ids']))
    if not train or not val:raise ValueError('Training and validation scene lists must be nonempty')
    if len(set(train))!=len(train) or len(set(val))!=len(val):raise ValueError('Duplicated scene identity')
    if set(train)&set(val):raise ValueError('Training and validation scenes overlap')
    capture=list(map(int,cfg['capture_steps']));steps=list(map(int,cfg['train_steps']))
    if not capture or len(set(capture))!=len(capture) or not steps or len(set(steps))!=len(steps):
        raise ValueError('Capture/train steps must be nonempty and unique')
    horizon=max(cfg['budgets'])
    if not set(steps)<=set(capture) or min(capture)<0 or max(capture)>horizon:
        raise ValueError('Capture/train steps outside episode')
    if min(steps)<=10:raise ValueError('Training frames must follow protected contact10')
    samples=cfg['train_nodes_per_frame']
    if isinstance(samples,bool) or not isinstance(samples,int) or samples<1:
        raise ValueError('train_nodes_per_frame must be a positive integer')
    if not isinstance(cfg.get('train_active_only',False),bool):raise ValueError('train_active_only must be boolean')
    if len(set(cfg['seeds']))!=len(cfg['seeds']) or not cfg['seeds']:
        raise ValueError('Seeds must be nonempty and unique')
    if not cfg['priors'] or len({p['name'] for p in cfg['priors']})!=len(cfg['priors']):
        raise ValueError('Prior conditions must be nonempty and unique')


def policy_spec(cfg):
    if 'training_policy' in cfg:return copy.deepcopy(cfg['training_policy'])
    matches=[m['policy'] for m in cfg.get('methods',[]) if m['name']=='early_router']
    if len(matches)!=1:raise ValueError('Provide training_policy or exactly one early_router method')
    return copy.deepcopy(matches[0])


def _job(payload):
    cfg,prior,index,seed,out_path,felt=payload
    from explore.anomaly_head import FEATURE_NAMES,MapFeatures
    capture=set(map(int,cfg['capture_steps']));train_steps=set(map(int,cfg['train_steps']))
    train_ids=set(map(int,cfg['train_scene_ids']));val_ids=set(map(int,cfg['validation_scene_ids']))
    data={key:[] for key in ARRAY_KEYS};builder=None;names=list(FEATURE_NAMES)
    train_frames=0;val_frames=0;candidate_train_frames=0;skipped_inactive=0
    vertices=None;seen_train=set();seen_val=set()
    def capture_frame(smap,mesh,oprior,scene,step):
        nonlocal builder,train_frames,val_frames,vertices,candidate_train_frames,skipped_inactive
        sid=int(scene.scene_id)
        if step not in capture or not (sid in train_ids or sid in val_ids):return
        training=sid in train_ids and step in train_steps
        validating=sid in val_ids
        if training:
            seen_train.add(sid);candidate_train_frames+=1
            if cfg.get('train_active_only',False) and float(np.max(smap.p_abnormal))<=.5:
                skipped_inactive+=1;training=False
        if not training and not validating:return
        if builder is None:builder=MapFeatures(mesh)
        vertices=mesh.n_vertices
        features=np.asarray(builder.transform(smap,oprior))
        if features.shape!=(vertices,len(names)) or not np.isfinite(features).all():
            raise ValueError('Invalid public map feature shape or nonfinite value')
        y=np.asarray(scene.gt_abnormal,dtype=np.uint8)
        tag=np.array([sid,index,int(seed),int(step)],dtype=np.int32)
        if training:
            n=int(cfg['train_nodes_per_frame'])
            if n>vertices:raise ValueError('Training sample exceeds number of vertices')
            rng=np.random.default_rng(np.random.SeedSequence([int(cfg['sample_seed']),int(index),int(seed),sid,int(step)]))
            picked=rng.choice(vertices,size=n,replace=False)
            data['train_X'].append(features[picked].astype(np.float32,copy=True))
            data['train_y'].append(y[picked].copy())
            data['train_tags'].append(np.repeat(tag[None,:],n,axis=0))
            data['train_node_ids'].append(picked.astype(np.int32))
            train_frames+=1
        if validating:
            data['val_X'].append(features.astype(np.float32,copy=True))
            data['val_y'].append(y.copy())
            # Preserve exact raw probabilities near p=.5 for baseline metrics.
            data['val_raw_p'].append(np.asarray(smap.p_abnormal,dtype=np.float64).copy())
            data['val_tags'].append(tag)
            data['val_logE_rmse'].append(float(logE_rmse(smap,scene)))
            seen_val.add(sid);val_frames+=1
    c=copy.deepcopy(cfg['base']);c.update(copy.deepcopy(prior.get('override',{})))
    c.update(policy=policy_spec(cfg),seed=int(seed),scene_seed=int(cfg['scene_seed']),budget=max(cfg['budgets']),
             name=f'training_{index}_{seed}')
    c.pop('prediction_head',None)
    run_rows(c,felt,frame_callback=capture_frame)
    if seen_train!=train_ids or seen_val!=val_ids:
        raise ValueError('Not all requested scene identities were captured')
    if candidate_train_frames!=len(train_ids)*len(train_steps) or val_frames!=len(val_ids)*len(capture):
        raise ValueError('Missing or duplicate captured frames')
    empty={'train_X':np.empty((0,len(names)),dtype=np.float32),'train_y':np.empty(0,dtype=np.uint8),
           'train_tags':np.empty((0,4),dtype=np.int32),'train_node_ids':np.empty(0,dtype=np.int32)}
    arrays={k:((np.concatenate(v,axis=0) if v else empty[k]) if k.startswith('train_') else np.stack(v,axis=0)) for k,v in data.items()}
    arrays['train_y']=arrays['train_y'].astype(np.uint8,copy=False)
    arrays['val_y']=arrays['val_y'].astype(np.uint8,copy=False)
    arrays['val_logE_rmse']=arrays['val_logE_rmse'].astype(np.float64,copy=False)
    out_path=Path(out_path);out_path.parent.mkdir(parents=True,exist_ok=True)
    np.savez_compressed(out_path,**arrays)
    return dict(path=str(out_path),prior_index=int(index),prior=prior['name'],seed=int(seed),
        n_train_rows=len(arrays['train_X']),n_train_frames=train_frames,n_train_candidate_frames=candidate_train_frames,
        n_skipped_inactive_frames=skipped_inactive,n_validation_frames=val_frames,
        n_vertices=int(vertices),feature_names=names)


def collect(cfg,out_dir,workers=None):
    validate_config(cfg);out=Path(out_dir);out.mkdir(parents=True,exist_ok=True)
    ds=dataset.build(cfg);scene_ids={int(s.scene_id) for s in ds['scenes']}
    if not (set(cfg['train_scene_ids'])|set(cfg['validation_scene_ids']))<=scene_ids:
        raise ValueError('Requested training/validation scene is not generated')
    n=ds['mesh'].n_vertices
    if cfg['train_nodes_per_frame']>n:raise ValueError('Training sample exceeds number of vertices')
    dataset.save(ds,out/'dataset.npz');(out/'dataset_card.md').write_text(dataset.card(ds,cfg))
    (out/'config.yaml').write_text(yaml.safe_dump(cfg,allow_unicode=True,sort_keys=False))
    jobs=[(cfg,p,i,int(seed),str(out/'shards'/f'prior{i}_seed{seed}.npz'),ds['felt'])
          for i,p in enumerate(cfg['priors']) for seed in cfg['seeds']]
    workers=int(cfg.get('workers',6)) if workers is None else int(workers)
    results=[]
    if workers<=1:
        for job in jobs:
            results.append(_job(job));print(f'Collected {len(results)}/{len(jobs)}',flush=True)
    else:
        with ProcessPoolExecutor(max_workers=workers) as ex:
            for result in ex.map(_job,jobs):
                results.append(result);print(f'Collected {len(results)}/{len(jobs)}',flush=True)
    names=results[0]['feature_names']
    if any(r['feature_names']!=names or r['n_vertices']!=n for r in results):raise ValueError('Inconsistent feature schema across jobs')
    # Pool closes before loading shards, bounding peak memory during merge.
    merged={}
    for key in ARRAY_KEYS:
        pieces=[]
        for result in results:
            with np.load(result['path'],allow_pickle=False) as shard:pieces.append(shard[key])
        merged[key]=np.concatenate(pieces,axis=0)
    train_tags=merged['train_tags'];val_tags=merged['val_tags']
    if set(map(int,train_tags[:,0]))&set(map(int,val_tags[:,0])):raise ValueError('Merged scene split leakage')
    expected_candidates=len(cfg['train_scene_ids'])*len(cfg['train_steps'])*len(jobs)
    if sum(r['n_train_candidate_frames'] for r in results)!=expected_candidates:raise ValueError('Merged candidate frame count mismatch')
    expected_frames=sum(r['n_train_frames'] for r in results)
    expected_validation=len(cfg['validation_scene_ids'])*len(cfg['capture_steps'])*len(jobs)
    if len(merged['train_X'])!=expected_frames*cfg['train_nodes_per_frame'] or len(merged['val_X'])!=expected_validation:
        raise ValueError('Merged frame count mismatch')
    np.savez_compressed(out/'training_data.npz',**merged)
    metadata=dict(scene_seed=int(cfg['scene_seed']),feature_names=names,n_features=len(names),n_vertices=n,
        tag_columns=TAG_COLUMNS,train_scene_ids=list(map(int,cfg['train_scene_ids'])),validation_scene_ids=list(map(int,cfg['validation_scene_ids'])),
        prior_names=[p['name'] for p in cfg['priors']],seeds=list(map(int,cfg['seeds'])),
        capture_steps=list(map(int,cfg['capture_steps'])),train_steps=list(map(int,cfg['train_steps'])),
        training_nodes_per_frame=int(cfg['train_nodes_per_frame']),sample_seed=int(cfg['sample_seed']),
        sampling='Uniform vertices without replacement; SeedSequence(sample_seed,prior_index,seed,scene_id,step); independent of truth',
        labels='Projected scene.gt_abnormal; offline supervision only, never features or policy input',
        trajectory='Raw GP + early policy, all scenes in original order; no prediction head',
        train_active_only=bool(cfg.get('train_active_only',False)),active_gate='Raw GP max p_abnormal>.5, no ground truth filter',
        n_train_rows=int(len(merged['train_X'])),n_train_frames=expected_frames,n_train_candidate_frames=expected_candidates,
        n_skipped_inactive_frames=sum(r['n_skipped_inactive_frames'] for r in results),
        actual_train_scene_ids=sorted(set(map(int,train_tags[:,0]))),n_validation_frames=expected_validation,
        shapes={k:list(v.shape) for k,v in merged.items()},dtypes={k:str(v.dtype) for k,v in merged.items()},shards=results,
        data_path='training_data.npz')
    (out/'metadata.json').write_text(json.dumps(metadata,indent=2,ensure_ascii=False)+'\n')
    print(json.dumps({k:v for k,v in metadata.items() if k in ('n_features','n_vertices','n_train_rows','n_train_frames','n_validation_frames','shapes')},indent=2))
    return out


def main():
    ap=argparse.ArgumentParser(description=__doc__.splitlines()[0]);ap.add_argument('--config',required=True);ap.add_argument('--out',required=True);ap.add_argument('--workers',type=int,default=None)
    args=ap.parse_args();collect(yaml.safe_load(Path(args.config).read_text()),args.out,args.workers)

if __name__=='__main__':main()
