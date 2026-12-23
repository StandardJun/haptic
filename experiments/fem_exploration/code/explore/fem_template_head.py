"""TRAIN-fitted radial FEM response decoder with an unknown background offset.

The forward model approximates geometry-corrected log apparent stiffness. At
inference the constant patient background is fitted separately for every latent
sphere hypothesis; only actually selected LocalStiffnessObs values are used.
The returned probability is conditional on this approximate forward library,
not a calibrated clinical posterior. C's physical map fields remain unchanged.
"""
from __future__ import annotations

import argparse
from dataclasses import replace
import hashlib
import json
from numbers import Integral
from pathlib import Path

import numpy as np
from scipy.interpolate import RegularGridInterpolator
from scipy.special import logsumexp

from contact.mock import ray_hits_inclusion
from explore.ab_fem_cache import mesh_fingerprint
from haptic.contracts import Inclusion, LocalStiffnessObs

SCHEMA = 'haptic-fem-template-head-v1'
QUIET_RANGE = 1e-5


def _sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _parameters(radius, top_depth, contrast):
    return np.array([1., np.log(radius/.007), np.log((radius+top_depth)/.012), np.log(contrast-1.)])


def _calibration(value, mesh):
    data = json.loads(Path(value).read_text()) if isinstance(value, (str, Path)) else value
    if data.get('schema') != 'haptic-fem-geometry-calibration-v1' or data['mesh_fingerprint'] != mesh_fingerprint(mesh):
        raise ValueError('Template geometry calibration differs from the full mesh')
    ids = np.asarray(data['vertex_ids'])
    bias = np.asarray(data['bias_logE'], float)
    if (ids.ndim != 1 or ids.dtype.kind not in 'iu' or len(set(ids)) != len(ids)
            or bias.shape != ids.shape or not np.isfinite(bias).all()
            or np.any(ids < 0) or np.any(ids >= mesh.n_vertices)):
        raise ValueError('Invalid template calibration arrays')
    return data, ids.astype(int), bias


def fit_forward_model(mesh, profiles):
    """Select shape only by leave-one-TRAIN-profile-out forward errors."""
    features = np.stack([_parameters(p['radius_m'], p['top_depth_m'], p['contrast']) for p in profiles])
    observed = np.stack([p['response_logE'] for p in profiles])
    distance = np.stack([p['distance_m'] for p in profiles])
    widths = np.linspace(.002, .035, 300)
    candidates = []
    for exponent in (1., 1.5, 2.):
        amplitudes, fitted_widths, direct_errors = [], [], []
        for y, dist in zip(observed, distance):
            kernel = np.exp(-.5*(dist[None]/widths[:, None])**exponent)
            amplitude = np.maximum((kernel@y)/(kernel*kernel).sum(axis=1), 1e-9)
            error = ((kernel*amplitude[:, None]-y)**2).mean(axis=1)
            best = int(error.argmin())
            amplitudes.append(amplitude[best]); fitted_widths.append(widths[best])
            direct_errors.append(float(np.sqrt(error[best])))
        amplitude_coef = np.linalg.lstsq(features, np.log(amplitudes), rcond=None)[0]
        width_coef = np.linalg.lstsq(features, np.log(fitted_widths), rcond=None)[0]
        heldout_errors = []
        for i in range(len(features)):
            keep = np.arange(len(features)) != i
            ac = np.linalg.lstsq(features[keep], np.log(amplitudes)[keep], rcond=None)[0]
            wc = np.linalg.lstsq(features[keep], np.log(fitted_widths)[keep], rcond=None)[0]
            predicted = np.exp(features[i]@ac)*np.exp(-.5*(distance[i]/np.exp(features[i]@wc))**exponent)
            heldout_errors.append(float(np.sqrt(np.mean((predicted-observed[i])**2))))
        candidates.append(dict(exponent=exponent, amplitude_coefficients=amplitude_coef.tolist(),
            width_coefficients=width_coef.tolist(), direct_profile_RMSE=direct_errors,
            leave_one_training_profile_out_RMSE=heldout_errors,
            pooled_LOO_RMSE=float(np.sqrt(np.mean(np.square(heldout_errors))))))
    best = min(candidates, key=lambda c:c['pooled_LOO_RMSE'])
    return best, candidates


class FEMTemplateHead:
    """Approximate single-sphere inverse model; output covers the full mesh."""

    def __init__(self, model_path, mesh):
        self.model_path = Path(model_path)
        self.model = json.loads(self.model_path.read_text())
        model = self.model
        mesh.validate()
        if model.get('schema') != SCHEMA or model['mesh_fingerprint'] != mesh_fingerprint(mesh):
            raise ValueError('Template model schema/full mesh differs')
        if model.get('min_contacts') != 3 or model.get('quiet_range_logE') != QUIET_RANGE:
            raise ValueError('Template prefix/constant-background rule differs')
        calibration = Path(model['calibration_path'])
        if not calibration.is_absolute(): calibration = self.model_path.parent/calibration
        if _sha(calibration) != model['calibration_sha256']:
            raise ValueError('Template calibration SHA differs')
        self.calibration, self.vertex_ids, self.bias = _calibration(calibration, mesh)
        self.mesh, self.min_contacts = mesh, 3
        self.lookup = {int(vertex):i for i,vertex in enumerate(self.vertex_ids)}
        self.amplitude_coef = np.asarray(model['forward']['amplitude_coefficients'], float)
        self.width_coef = np.asarray(model['forward']['width_coefficients'], float)
        self.exponent = float(model['forward']['exponent'])
        self.sigma = float(model['sigma_logE'])*float(model.get('noise_multiplier', 1.))
        if (self.amplitude_coef.shape != (4,) or self.width_coef.shape != (4,)
                or not np.isfinite(self.amplitude_coef).all() or not np.isfinite(self.width_coef).all()
                or not np.isfinite(self.sigma) or self.sigma <= 0 or self.exponent <= 0):
            raise ValueError('Invalid radial forward coefficients/noise')
        clean_prior = float(model['clean_scene_prior'])
        if not 0 < clean_prior < 1: raise ValueError('Invalid null prior')
        self.clean_prior = clean_prior
        self._build_library()
        self.last_diagnostics = {}

    def _build_library(self):
        mesh, model = self.mesh, self.model
        xs, ys = np.unique(mesh.vertices[:, 0]), np.unique(mesh.vertices[:, 1])
        if len(xs)*len(ys) != mesh.n_vertices:
            raise ValueError('Template inverse model currently supports heightfields only')
        ix, iy = np.searchsorted(xs, mesh.vertices[:,0]), np.searchsorted(ys, mesh.vertices[:,1])
        z = np.empty((len(xs),len(ys))); z[ix,iy] = mesh.vertices[:,2]
        height = RegularGridInterpolator((xs,ys),z,bounds_error=True)
        base = float(z.max()-model['thickness_m'])
        kernels, masks, parameters = [], [], []
        for anchor, surface in enumerate(mesh.vertices):
            dist = np.linalg.norm(mesh.vertices[self.vertex_ids]-surface,axis=1)
            for radius in model['grid']['radius_m']:
                for depth in model['grid']['top_depth_m']:
                    center = surface-mesh.normals[anchor]*(radius+depth)
                    if (center[0]-radius<=xs[0] or center[0]+radius>=xs[-1]
                            or center[1]-radius<=ys[0] or center[1]+radius>=ys[-1]
                            or center[2]-radius<=base): continue
                    a = np.linspace(-radius,radius,17)
                    xx,yy=np.meshgrid(a,a,indexing='ij');inside=xx**2+yy**2<=radius**2
                    xy=np.column_stack((center[0]+xx[inside],center[1]+yy[inside]))
                    top=center[2]+np.sqrt(np.maximum(radius*radius-xx[inside]**2-yy[inside]**2,0))
                    if np.any(top>=height(xy)):continue
                    # This is a predicted latent sphere, not a supplied truth mask.
                    target=ray_hits_inclusion(mesh,Inclusion(center,float(radius),4.),.025)
                    if not target.any():continue
                    for contrast in model['grid']['contrast']:
                        f=_parameters(radius,depth,contrast)
                        amplitude=float(np.clip(np.exp(f@self.amplitude_coef),1e-7,.8))
                        width=float(np.clip(np.exp(f@self.width_coef),.001,.05))
                        kernels.append(amplitude*np.exp(-.5*(dist/width)**self.exponent))
                        masks.append(target)
                        parameters.append([anchor,radius,depth,contrast])
        if not kernels:raise ValueError('No physically contained latent templates')
        self.profiles=np.asarray(kernels,dtype=float)
        self.target_masks=np.asarray(masks,dtype=float)
        self.parameters=np.asarray(parameters)
        self.log_model_prior=np.log((1.-self.clean_prior)/len(kernels))

    def _observations(self, raw, observations):
        raw.validate(self.mesh.n_vertices)
        if raw.mesh_id != self.mesh.mesh_id:raise ValueError('Map mesh differs')
        obs=list(observations)
        if len(obs)!=raw.n_obs:raise ValueError('Observation count differs from actual contacts')
        ids=[]
        for item in obs:
            if not isinstance(item,LocalStiffnessObs):raise TypeError('Only selected public stiffness observations are accepted')
            item.validate()
            if isinstance(item.vertex_id,bool) or not isinstance(item.vertex_id,Integral):raise ValueError('Invalid original vertex ID')
            ids.append(int(item.vertex_id))
        if ids!=raw.observed_vertices or len(set(ids))!=len(ids):raise ValueError('Observation IDs/order differ or repeat')
        if any(vertex not in self.lookup for vertex in ids):raise ValueError('Selected contact has no geometry calibration')
        return obs,np.asarray([self.lookup[vertex] for vertex in ids],int)

    def predict_map(self, raw, prior, observations):
        obs,indices=self._observations(raw,observations)
        if raw.n_obs<self.min_contacts:return raw
        corrected=np.asarray([item.logE_hat for item in obs])-self.bias[indices]
        if np.ptp(corrected)<=QUIET_RANGE:
            self.last_diagnostics=dict(n_contacts=len(obs),quiet=True,posterior_clean=1.)
            return replace(raw,p_abnormal=np.zeros(self.mesh.n_vertices))
        y=corrected-corrected.mean()
        response=self.profiles[:,indices]
        centered=response-response.mean(axis=1)[:,None]
        sse=np.sum((centered-y[None])**2,axis=1)
        null_sse=float(y@y)
        logw=np.r_[np.log(self.clean_prior)-null_sse/(2*self.sigma**2),
                   self.log_model_prior-sse/(2*self.sigma**2)]
        weights=np.exp(logw-logsumexp(logw))
        probability=weights[1:]@self.target_masks
        fitted_background=corrected.mean()-response.mean(axis=1)
        best=int(np.argmax(weights[1:]))
        self.last_diagnostics=dict(n_contacts=len(obs),quiet=False,posterior_clean=float(weights[0]),
            posterior_entropy=float(-np.sum(weights*np.log(np.maximum(weights,1e-300)))),
            best_template=self.parameters[best].tolist(),best_template_SSE=float(sse[best]),
            null_SSE=null_sse,posterior_background_logE=float(weights[0]*corrected.mean()+weights[1:]@fitted_background),
            conditional_sigma_logE=self.sigma,n_latent_templates=len(self.profiles))
        return replace(raw,p_abnormal=np.clip(probability,0.,1.))


def fit_training_sources(sources,calibration_path,out_dir):
    """Fit only the54declared TRAIN scenes, then freeze candidates before scoring."""
    from explore.ab_data import load_bundle
    from explore.ab_fem_cache import load_scene_cache
    out=Path(out_dir)
    if out.exists() and any(out.iterdir()):raise FileExistsError('Choose a new template output')
    out.mkdir(parents=True)
    calibration=json.loads(Path(calibration_path).read_text())
    profiles=[];seen=[];source_records=[];clean=0;all_count=0
    for data_path,cache_path in sources:
        mesh,scenes,_,manifest=load_bundle(data_path)
        _,ids,bias=_calibration(calibration,mesh)
        source_records.append(dict(data_path=str(Path(data_path).resolve()),cache_path=str(Path(cache_path).resolve()),
            manifest_sha256=_sha(Path(data_path)/'manifest.json'),
            cache_manifest_sha256=_sha(Path(cache_path)/'manifest.json'),scene_ids=[s.scene_id for s in scenes]))
        for scene in scenes:
            seen.append(scene.scene_id);all_count+=1
            clean+=not bool(scene.inclusions)
            if len(scene.inclusions)!=1:continue
            inc=scene.inclusions[0]
            anchor=int(np.linalg.norm(mesh.vertices-inc.center,axis=1).argmin())
            depth=float((mesh.vertices[anchor]-inc.center)@mesh.normals[anchor]-inc.radius)
            saved=load_scene_cache(cache_path,scene.scene_id)
            if not np.array_equal(saved['vertex_ids'],ids):raise ValueError('Calibration and bank IDs differ')
            profiles.append(dict(scene_id=scene.scene_id,anchor_vertex=anchor,radius_m=float(inc.radius),
                top_depth_m=depth,contrast=float(10.**(inc.logE-scene.background_logE)),
                response_logE=saved['logE_hat']-bias-scene.background_logE,
                distance_m=np.linalg.norm(mesh.vertices[ids]-mesh.vertices[anchor],axis=1)))
    declared=calibration['training_provenance']['training_scene_ids']
    if len(seen)!=54 or len(set(seen))!=54 or set(seen)!=set(declared) or len(profiles)!=18:
        raise ValueError('Template forward fit must use exactly TRAIN54 and18single-inclusion profiles')
    best,diagnostics=fit_forward_model(mesh,profiles)
    sigma=max(best['pooled_LOO_RMSE'],.001)
    common=dict(schema=SCHEMA,mesh_fingerprint=mesh_fingerprint(mesh),
        calibration_path=str(Path(calibration_path).resolve()),calibration_sha256=_sha(calibration_path),
        min_contacts=3,quiet_range_logE=QUIET_RANGE,thickness_m=.04,
        clean_scene_prior=clean/all_count,sigma_logE=sigma,
        forward={k:best[k] for k in ('exponent','amplitude_coefficients','width_coefficients')},
        grid=dict(radius_m=[.005,.007,.009],top_depth_m=[.002,.005,.008],contrast=[3.,6.5,10.]),
        training_provenance=dict(training_scene_ids=sorted(seen),single_inclusion_scene_ids=[p['scene_id'] for p in profiles],
            source_records=source_records,template_source_sha256=_sha(__file__),
            B_source_sha256=_sha(Path(__file__).resolve().parents[1]/'contact/fem.py'),
            historical_validation_read=False,fresh_holdout_read=False),
        classifier_semantics='Approximate radial forward-library inverse score with fitted unknown background; not Cphysicalposterior.',
        limitations=['Single-sphere library approximates two-inclusion scenes.','Geometry/width/amplitude approximation and coarse latent grids may bias localization.',
                     'Conditional likelihood weights do not prove empirical posterior calibration.','Deterministic homogeneous FEMquietgate is not validated with sensor noise.'])
    files=[]
    for multiplier in (.5,1.,2.):
        name=f'template_single_noise_{multiplier:g}'.replace('.','p')
        model={**common,'name':name,'noise_multiplier':multiplier}
        path=out/(name+'.json');path.write_text(json.dumps(model,indent=2)+'\n')
        files.append(dict(name=name,path=str(path.resolve()),sha256=_sha(path)))
    serial=[]
    for p in profiles:
        serial.append({k:v.tolist() if isinstance(v,np.ndarray) else v for k,v in p.items()})
    (out/'template_forward_fit.json').write_text(json.dumps(dict(selected_exponent=best['exponent'],
        candidates=diagnostics,profiles=serial,model_source_sha256=_sha(__file__)),indent=2)+'\n')
    protocol=dict(schema='haptic-fem-template-prototype-protocol-v1',stage='Frozen before historical validation scoring',
        candidates=files,training_only_shape_selection='Minimum pooled leave-one-training-profile-out forward RMSE over exponents1/1.5/2',
        unknown_online_background='Fitted nuisance offset per latent sphere; never supplied patient truth',
        source_sha256=_sha(__file__),no_new_PDE_solves=True,historical_validation_scored=False,fresh_holdout_read=False)
    (out/'template_candidates_frozen.json').write_text(json.dumps(protocol,indent=2)+'\n')
    return protocol


def main():
    parser=argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument('--calibration',required=True);parser.add_argument('--out',required=True)
    parser.add_argument('--source',nargs=2,action='append',required=True,metavar=('DATA','CACHE'))
    args=parser.parse_args()
    print(json.dumps(fit_training_sources(args.source,args.calibration,args.out),indent=2))


if __name__=='__main__':main()
