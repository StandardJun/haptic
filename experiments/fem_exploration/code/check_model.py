"""모델, 보정 자료, 수치 계수가 누락 없이 포함됐는지 확인합니다."""
from pathlib import Path
import os,json,hashlib
root=Path(__file__).resolve().parent
os.chdir(root)
from haptic import registry
from explore.fem_residual_curve_head import FEMResidualCurveHead
from explore.fem_calibrated_reconstruction import FEMCalibratedReconstruction
from explore.fem_coverage_policy import FEMCoveragePolicy
paths=json.loads((root/'bundle_paths.json').read_text())
integrity=root/'bundle_integrity.json'
if integrity.exists():
 for file,digest in json.loads(integrity.read_text())['files'].items():
  assert hashlib.sha256((root/file).read_bytes()).hexdigest()==digest, file
mesh=registry.build('mesh',{'name':'dome','params':{'n':15,'size_m':.06,'curvature_radius_m':.06}})
for model in paths['models'].values():FEMResidualCurveHead(model,mesh)
FEMCalibratedReconstruction(paths['reconstruction'],mesh)
FEMCoveragePolicy(paths['coverage'])
print('모델과 보정 자료 로딩 성공')
