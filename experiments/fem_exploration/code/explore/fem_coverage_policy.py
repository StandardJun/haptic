"""Geometry-derived first-five probe coverage, followed by the existing router."""
from pathlib import Path
import json,hashlib
from explore.regions import RegionAwarePolicy
from explore.ab_policies import RegionEarlyPolicy
from explore.ab_fem_cache import mesh_fingerprint

class FEMCoveragePolicy(RegionAwarePolicy):
 def __init__(self,descriptor_path,seed=0):
  self.descriptor=json.loads(Path(descriptor_path).read_text());d=self.descriptor
  if d['schema']!='haptic-latent-coverage-prefix-v1' or len(d['first5'])!=5 or len(set(d['first5']))!=5:raise ValueError('Invalid geometric coverage prefix')
  if hashlib.sha256(Path(d['template_path']).read_bytes()).hexdigest()!=d['template_sha256']:raise ValueError('Coverage design source SHA differs')
  self.tail=RegionEarlyPolicy(seed=seed,variant='probe',early_steps=6,early_enter=.1,early_exit=.05,max_uncertainty_run=1,probe_boundary_low=.05)
 def set_contact_region(self,region):
  super().set_contact_region(region);self.tail.set_contact_region(region)
 def reset(self,mesh,prior):
  if self.descriptor['mesh_fingerprint']!=mesh_fingerprint(mesh):raise ValueError('Coverage prefix geometry differs')
  if not self.has_contact_region or not all(self._contact_region.allowed_vertices[v] for v in self.descriptor['first5']):raise ValueError('Prefix includes forbidden contact')
  self.tail.reset(mesh,prior);self.last_decision={}
 def select(self,smap,mesh,prior,budget_left):
  pool=self.contact_candidates(smap,mesh)
  if smap.n_obs<5:
   v=int(self.descriptor['first5'][smap.n_obs])
   if v not in pool:raise ValueError('Coverage prefix does not match actual history')
   self.last_decision=dict(mode='latent_geometry_coverage',selected_vertex=v,actual_contacts=smap.n_obs);return v
  v=self.tail.select(smap,mesh,prior,budget_left);self.last_decision=dict(self.tail.last_decision);return v
