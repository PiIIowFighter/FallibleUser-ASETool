"""
Configuration management for ReqElicitGym environments.
"""

from dataclasses import dataclass
from typing import Optional, Dict, Any, Tuple
import os

# Parent of the ReqElicitGym package == FallibleUser repo root (prompt/unclear resolution).
_REQ_ELICIT_GYM_DIR = os.path.dirname(os.path.abspath(__file__))
_DEFAULT_PROJECT_ROOT = os.path.dirname(_REQ_ELICIT_GYM_DIR)

# TrueSim2-style unclear error types (order fixed for weight tuple)
UNCLEAR_ERROR_TYPES: Tuple[str, ...] = (
    "slot_omission",
    "specificity_reduction",
    "referential_ambiguity",
)

# Per-level: master trigger p when is_relevant_to_implied_requirements, then weights for the three types
UNCLEAR_PRESETS: Dict[str, Dict[str, Any]] = {
    "low": {
        "p_trigger": 0.2,
        "weights": (0.34, 0.33, 0.33),
    },
    "medium": {
        "p_trigger": 0.45,
        "weights": (0.35, 0.35, 0.30),
    },
    "high": {
        "p_trigger": 0.7,
        "weights": (0.40, 0.35, 0.25),
    },
}


def _supplement_filename(error_type: str) -> str:
    return f"unclear_supplement_{error_type}.txt"


def build_fallible_params(config: "ReqElicitGymConfig") -> Dict[str, Any]:
    """
    Build parameters for per-turn unclear injection. Used by the environment + evaluate_action.
    """
    if not config.unclear_injection_enabled:
        return {"enabled": False}

    if config.unclear_error_level not in UNCLEAR_PRESETS:
        raise ValueError(
            f"unclear_error_level must be one of {list(UNCLEAR_PRESETS.keys())}, "
            f"got {config.unclear_error_level!r}"
        )
    preset = UNCLEAR_PRESETS[config.unclear_error_level]
    p_trigger = config.unclear_p_trigger if config.unclear_p_trigger is not None else preset["p_trigger"]
    w_def = preset["weights"]
    w1 = config.unclear_w_slot if config.unclear_w_slot is not None else w_def[0]
    w2 = config.unclear_w_spec if config.unclear_w_spec is not None else w_def[1]
    w3 = config.unclear_w_ref if config.unclear_w_ref is not None else w_def[2]
    s = float(w1) + float(w2) + float(w3)
    if s <= 0:
        raise ValueError("unclear type weights must sum to a positive value")
    weights = (w1 / s, w2 / s, w3 / s)
    p_dir = config.get_resolved_unclear_prompt_dir()
    return {
        "enabled": True,
        "p_trigger": float(p_trigger),
        "weights": weights,
        "error_types": UNCLEAR_ERROR_TYPES,
        "prompt_dir": p_dir,
    }


@dataclass
class ReqElicitGymConfig:
    """Configuration class for ReqElicitGym environments."""

    # Data source (json list of tasks or single object)
    data_path: str = "data/test.json"  # Corpus path

    # Model configuration for judge
    judge_api_key: Optional[str] = None
    judge_base_url: Optional[str] = None
    judge_model_name: str = "gpt-5.1"
    judge_temperature: float = 0
    judge_max_tokens: int = 1024
    judge_timeout: float = 50.0
    
    # Model configuration for simulated user (GPT-5.1)
    user_api_key: Optional[str] = None
    user_base_url: Optional[str] = None
    user_model_name: str = "gpt-5.1"
    user_temperature: float = 0.7
    user_max_tokens: int = 1024
    user_timeout: float = 50.0

    # User answer quality levels: "high", "medium", "low"
    user_answer_quality: str = "high"

    # --- Fallible / unclear user (TrueSim2-style) ---
    # When True: on turns with is_relevant_to_implied_requirements, sample p_trigger then rewrite with one error class.
    unclear_injection_enabled: bool = True
    unclear_error_level: str = "medium"  # "low" | "medium" | "high" — uses UNCLEAR_PRESETS
    # Relative paths resolve against project_root; absolute paths are used as-is.
    project_root: Optional[str] = None
    unclear_prompt_dir: str = "prompt/unclear"
    # Optional overrides (None = use preset for current unclear_error_level)
    unclear_p_trigger: Optional[float] = None
    unclear_w_slot: Optional[float] = None
    unclear_w_spec: Optional[float] = None
    unclear_w_ref: Optional[float] = None

    # Environment configuration
    max_steps: int = 20
    max_turns: int = 40  # Maximum conversation turns

    # Tracking configuration  
    track_conversation_history: bool = True
    track_elicit_state: bool = True

    # Environment behavior
    verbose: bool = False
    # Default 42: shares random.Random draws with unclear sampling for reproducibility. Set None for nondeterministic _step_rng.
    seed: Optional[int] = 42
    
    # Output file paths (optional, if None, must be provided when calling save methods)
    evaluation_result_path: Optional[str] = None  # Path for evaluation results JSON file
    conversation_result_path: Optional[str] = None  # Path for conversation results JSON file

    def get_resolved_unclear_prompt_dir(self) -> str:
        p = (self.unclear_prompt_dir or "").strip()
        if not p:
            raise ValueError("unclear_prompt_dir must be non-empty when unclear_injection_enabled")
        if os.path.isabs(p):
            return p
        if self.project_root:
            return os.path.normpath(os.path.join(self.project_root, p))
        return p

    def __post_init__(self):
        """Post-initialization validation and setup."""
        if not (self.project_root and str(self.project_root).strip()):
            self.project_root = _DEFAULT_PROJECT_ROOT
        if self.judge_api_key is None:
            raise ValueError("judge_api_key must be provided")
        if self.user_api_key is None:
            raise ValueError("user_api_key must be provided")
        if self.user_answer_quality not in ["high", "medium", "low"]:
            raise ValueError(f"user_answer_quality must be one of ['high', 'medium', 'low'], got {self.user_answer_quality}")
        if not self.data_path:
            raise ValueError("data_path must be provided")
        if self.unclear_injection_enabled:
            if self.unclear_error_level not in UNCLEAR_PRESETS:
                raise ValueError(
                    f"unclear_error_level must be one of {list(UNCLEAR_PRESETS.keys())}, "
                    f"got {self.unclear_error_level!r}"
                )
            pt = self.unclear_p_trigger
            if pt is not None and not (0.0 <= float(pt) <= 1.0):
                raise ValueError("unclear_p_trigger must be in [0, 1]")

    def validate(self):
        """Validate configuration parameters."""
        if self.max_steps != -1 and self.max_steps <= 0:
            raise ValueError("max_steps must be positive, or -1 for unlimited turns")
        if self.judge_temperature < 0:
            raise ValueError("judge_temperature must be non-negative")
        if self.user_temperature < 0:
            raise ValueError("user_temperature must be non-negative")
        if self.judge_max_tokens <= 0:
            raise ValueError("judge_max_tokens must be positive")
        if self.user_max_tokens <= 0:
            raise ValueError("user_max_tokens must be positive")
        if self.judge_timeout <= 0:
            raise ValueError("judge_timeout must be positive")
        if self.user_timeout <= 0:
            raise ValueError("user_timeout must be positive")
        
        # Ensure corpus file exists locally
        if not os.path.exists(self.data_path):
            raise FileNotFoundError(f"Data file not found: {self.data_path}")

        if self.unclear_injection_enabled:
            p_dir = self.get_resolved_unclear_prompt_dir()
            if not os.path.isdir(p_dir):
                raise FileNotFoundError(
                    f"unclear prompt directory not found: {p_dir} "
                    f"(set project_root or use an absolute unclear_prompt_dir)"
                )
            gen = os.path.join(p_dir, "unclear_general.txt")
            if not os.path.isfile(gen):
                raise FileNotFoundError(f"Missing {gen}")
            for err in UNCLEAR_ERROR_TYPES:
                sup = _supplement_filename(err)
                sp = os.path.join(p_dir, sup)
                if not os.path.isfile(sp):
                    raise FileNotFoundError(f"Missing {sp}")

    def to_dict(self) -> Dict[str, Any]:
        """Convert configuration to dictionary."""
        return {
            field.name: getattr(self, field.name)
            for field in self.__dataclass_fields__.values()
        }
    
    @classmethod
    def from_dict(cls, config_dict: Dict[str, Any]) -> 'ReqElicitGymConfig':
        """Create configuration from dictionary."""
        return cls(**config_dict)

def get_default_config() -> ReqElicitGymConfig:
    """Get the default ReqElicitGym configuration."""
    return ReqElicitGymConfig()
