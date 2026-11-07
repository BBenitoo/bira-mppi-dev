"""Declarative experiment variants over the existing SocNavGym planners."""

from __future__ import annotations

from dataclasses import asdict, dataclass, replace
import re
from typing import TYPE_CHECKING, Any, Literal, Mapping

from bira_mppi.core.config import StructuredModeMPPIConfig

if TYPE_CHECKING:
    from bira_mppi.core.mppi.risk import PedestrianRiskConfig
    from bira_mppi.core.belief.observer import ResponsivenessInferenceConfig


@dataclass(frozen=True)
class EvaluationVariant:
    """An explicit predictor/inference/risk choice; no algorithm is implemented here.

    ``gaussian_bayes`` identifies the existing scalar Gaussian Bayesian/FEP
    update; ``saturation_ekf`` uses the speed-saturated observation likelihood.
    Observation-only inference is external to deterministic planning.
    All variants use env_seed + the evaluation's shared planner_seed_offset.
    """

    id: str
    predictor: Literal["constant_velocity", "vrc"]
    experiment_mode: str
    inference_application: Literal["disabled", "observation_only", "online"]
    inference_config: ResponsivenessInferenceConfig | None
    risk_config: PedestrianRiskConfig | None
    uncertainty_seed_policy: Literal["unused", "planner_seed", "fixed"]
    uncertainty_seed: int | None
    stochastic_backend: Literal["eager", "compiled"]

    def __post_init__(self) -> None:
        if not isinstance(self.id, str) or not re.fullmatch(r"[a-z0-9][a-z0-9_-]*", self.id):
            raise ValueError("variant id must be a safe lowercase identifier")
        if self.predictor not in ("constant_velocity", "vrc"):
            raise ValueError("variant predictor must be constant_velocity or vrc")
        if self.inference_application not in ("disabled", "observation_only", "online"):
            raise ValueError("invalid inference application")
        if self.inference_application == "disabled":
            if self.inference_config is not None:
                raise ValueError("disabled inference requires a null configuration")
        else:
            from bira_mppi.core.belief.observer import ResponsivenessInferenceConfig
            if not isinstance(self.inference_config, ResponsivenessInferenceConfig):
                raise ValueError("enabled inference requires a responsiveness configuration")
            if self.predictor != "vrc":
                raise ValueError("responsiveness inference requires the VRC predictor")
        online = self.inference_application == "online"
        if online != (self.experiment_mode != "deterministic_vrc"):
            raise ValueError("online inference must use an explicit belief experiment mode")
        if not online and self.risk_config is not None:
            raise ValueError("deterministic/observation-only variants require null risk")
        if self.uncertainty_seed_policy not in ("unused", "planner_seed", "fixed"):
            raise ValueError("invalid uncertainty seed policy")
        if online == (self.uncertainty_seed_policy == "unused"):
            raise ValueError("only online belief variants may use an uncertainty RNG")
        if self.uncertainty_seed_policy == "fixed":
            if (isinstance(self.uncertainty_seed, bool)
                or not isinstance(self.uncertainty_seed, int)
                or not 0 <= self.uncertainty_seed < 2**63):
                raise ValueError("fixed uncertainty seed must be an integer in [0, 2**63)")
        elif self.uncertainty_seed is not None:
            raise ValueError("non-fixed uncertainty seed policy requires fixed_seed=null")
        # Reuse production validation for matched risk modes and backend choices.
        self.planner_config(StructuredModeMPPIConfig())

    def planner_config(self, shared: StructuredModeMPPIConfig) -> StructuredModeMPPIConfig:
        return replace(
            shared, experiment_mode=self.experiment_mode,
            responsiveness_inference=(self.inference_config if self.inference_application == "online" else None),
            pedestrian_risk=self.risk_config, uncertainty_seed=self.uncertainty_seed,
            stochastic_backend=self.stochastic_backend,
        )

    def resolved_uncertainty_seed(self, planner_seed: int) -> int | None:
        if self.uncertainty_seed_policy == "unused":
            return None
        return planner_seed if self.uncertainty_seed_policy == "planner_seed" else self.uncertainty_seed

    def to_dict(self) -> dict[str, Any]:
        # JSON-normalize covariance tuples for strict persisted contract equality.
        import json
        return json.loads(json.dumps({
            "id": self.id, "predictor": self.predictor,
            "experiment_mode": self.experiment_mode,
            "inference": None if self.inference_config is None else {
                "method": ("gaussian_bayes" if self.inference_config.update_method == "linear_gaussian"
                           else "saturation_ekf"), "application": self.inference_application,
                "config": asdict(self.inference_config),
            },
            "risk": None if self.risk_config is None else asdict(self.risk_config),
            "rng": {
                "planner_seed": "env_seed_plus_offset",
                "uncertainty_seed": self.uncertainty_seed_policy,
                "fixed_seed": self.uncertainty_seed,
            },
            "stochastic_backend": self.stochastic_backend,
        }))

    @classmethod
    def from_dict(cls, raw: Mapping[str, Any]) -> EvaluationVariant:
        def exact(value, keys, label):
            if not isinstance(value, Mapping) or set(value) != set(keys):
                raise ValueError(f"{label} fields differ from schema")
        exact(raw, ("id", "predictor", "experiment_mode", "inference", "risk", "rng", "stochastic_backend"), "variant")
        inference = raw["inference"]
        config = None
        application = "disabled"
        if inference is not None:
            from bira_mppi.core.belief.observer import ResponsivenessInferenceConfig
            exact(inference, ("method", "application", "config"), "variant inference")
            methods = {"gaussian_bayes": "linear_gaussian", "saturation_ekf": "saturation_ekf"}
            if inference["method"] not in methods:
                raise ValueError("unsupported inference method; available: gaussian_bayes, saturation_ekf")
            if inference["application"] not in ("observation_only", "online"):
                raise ValueError("inference application must be observation_only or online")
            # Historical manifests explicitly name gaussian_bayes. Preserve
            # that baseline even though standalone inference now defaults to EKF.
            parameters = inference["config"]
            required = set(ResponsivenessInferenceConfig.__dataclass_fields__) - {"update_method"}
            if not isinstance(parameters, Mapping) or set(parameters) not in (required, required | {"update_method"}):
                raise ValueError("inference config fields differ from schema")
            if any(isinstance(v, bool) for k, v in parameters.items() if k != "noise_covariance"):
                raise ValueError("inference parameters must be numeric, not boolean")
            update_method = methods[inference["method"]]
            if parameters.get("update_method", update_method) != update_method:
                raise ValueError("inference method and config.update_method must agree")
            config = ResponsivenessInferenceConfig(**(dict(parameters) | {"update_method": update_method}))
            application = inference["application"]
        risk = None
        if raw["risk"] is not None:
            from bira_mppi.core.mppi.risk import PedestrianRiskConfig
            exact(raw["risk"], PedestrianRiskConfig.__dataclass_fields__, "risk config")
            if any(isinstance(raw["risk"][k], bool) for k in ("alpha", "beta", "S")):
                raise ValueError("risk parameters must be numeric, not boolean")
            risk = PedestrianRiskConfig(**raw["risk"])
        rng = raw["rng"]
        exact(rng, ("planner_seed", "uncertainty_seed", "fixed_seed"), "variant RNG")
        if rng["planner_seed"] != "env_seed_plus_offset":
            raise ValueError("all variants require the shared env_seed_plus_offset planner RNG policy")
        return cls(raw["id"], raw["predictor"], raw["experiment_mode"], application,
                   config, risk, rng["uncertainty_seed"], rng["fixed_seed"], raw["stochastic_backend"])
