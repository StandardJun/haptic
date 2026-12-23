"""Reconstruct stiffness from FEM observations corrected for local geometry."""

from dataclasses import replace

from contact.verification import homogeneous_scene
from haptic import registry
from haptic.contracts import PressCommand


class FEMReferenceMap:
    """Maintain a second GP from position-matched homogeneous FEM references."""

    uses_selected_curves = True

    def __init__(self, mesh, tissue_spec, mapper_spec, estimator):
        self.estimator = estimator
        self.mapper = registry.build("mapper", mapper_spec)
        self.tissue = registry.build("tissue", tissue_spec)
        self.mesh = mesh
        self.reference = homogeneous_scene(mesh)
        self.tissue.reset(self.reference, mesh)
        self.stiffness_map = None

    def report(self, raw, prior, observations, presses):
        if self.stiffness_map is None or raw.n_obs < self.stiffness_map.n_obs:
            self.stiffness_map = self.mapper.reset(self.mesh, prior)
        start = self.stiffness_map.n_obs
        for obs, measured in zip(observations[start:], presses[start:], strict=True):
            command = PressCommand(self.reference.scene_id, obs.vertex_id, float(measured.depth_m[-1]),
                                   measured.command.max_force_N)
            reference_press = self.tissue.press(command)
            bias = self.estimator(reference_press).logE_hat - self.reference.background_logE
            corrected = replace(obs, logE_hat=obs.logE_hat - bias)
            self.stiffness_map = self.mapper.update(corrected)
        return self.stiffness_map
