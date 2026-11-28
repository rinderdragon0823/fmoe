"""dense2moe - convert a dense HuggingFace transformer into a Mixtral-style MoE.

Stage 1 (lossless surgery):
    from dense2moe import convert, verify_dir, build_budget

Stage 2 (強制MoE変換器 / fmoe — lossless-then-squeeze):
    from dense2moe import load_layer, oracle_assign, fit_router
    from dense2moe import quantize, allocate_bits, squeeze_curve, pack_dir

GGUF export (runs llama.cpp's own converter):
    from dense2moe import export_gguf, export_mixtral, export_native, check_gguf
    from dense2moe import collapse, capability_matrix
"""

from __future__ import annotations

__version__ = "1.1.0"
__fmoe_name__ = "強制MoE変換器 / fmoe"

from .config import ModelConfig
from .estimate import Budget, TargetAnalysis, analyze_active, analyze_total, build_budget, parse_size
from .plan import Plan
from .surgery import ConvertResult, ConversionError, convert
from .verify import VerifyReport, verify_dir
from . import allocate, archmap, auto, layers, oracle, pack, place, quant, refmlp, router_fit, squeeze
from .archmap import DetectionError, detect_mlp_convention, canonical_layer
from .oracle import LayerBundle, OracleResult, load_layer, oracle_assign, prove_dir
from .router_fit import FitResult, fit_router
from .quant import QuantTensor, dequantize, quantize
from .allocate import Allocation, allocate_bits, distortion_table
from .squeeze import SqueezePoint, squeeze_curve
from .pack import dequant_check, dequantize_dir, pack_dir
from .auto import auto_pipeline, discover_layers, parse_bytes
from .place import assign_tiers, detect_hardware, parse_bandwidth, place_plan
from . import collapse, gguf_export, hf_native, mixtral_hf, verify_gguf
from .gguf_export import GGUFExportError, export_gguf
from .mixtral_hf import MixtralExportError, MixtralExportResult, export_dir as export_mixtral
from .collapse import CollapseError, Grouping
from .hf_native import NativeExportError, NativeExportResult, export_dir as export_native
from .verify_gguf import GGUFCheckError, check as check_gguf


def capability_matrix() -> list:
    """Per-family GGUF capability rows (family -> moe_gguf, mode, reason)."""
    return gguf_export.matrix_rows()

__all__ = [
    "__version__",
    "__fmoe_name__",
    "ModelConfig",
    "Plan",
    "Budget",
    "TargetAnalysis",
    "ConvertResult",
    "ConversionError",
    "VerifyReport",
    "build_budget",
    "analyze_active",
    "analyze_total",
    "parse_size",
    "convert",
    "archmap",
    "layers",
    "DetectionError",
    "detect_mlp_convention",
    "canonical_layer",
    "verify_dir",
    # stage 2
    "refmlp",
    "oracle",
    "router_fit",
    "quant",
    "allocate",
    "squeeze",
    "pack",
    "LayerBundle",
    "OracleResult",
    "load_layer",
    "oracle_assign",
    "prove_dir",
    "FitResult",
    "fit_router",
    "QuantTensor",
    "quantize",
    "dequantize",
    "Allocation",
    "distortion_table",
    "allocate_bits",
    "SqueezePoint",
    "squeeze_curve",
    "pack_dir",
    "dequantize_dir",
    "dequant_check",
    # stage 2: whole-model automatic pipeline
    "auto",
    "auto_pipeline",
    "discover_layers",
    "parse_bytes",
    # stage 2: memory-tier placement
    "place",
    "place_plan",
    "assign_tiers",
    "parse_bandwidth",
    "detect_hardware",
    # gguf export
    "collapse",
    "hf_native",
    "gguf_export",
    "mixtral_hf",
    "verify_gguf",
    "export_gguf",
    "export_mixtral",
    "export_native",
    "check_gguf",
    "capability_matrix",
    "CollapseError",
    "Grouping",
    "NativeExportError",
    "NativeExportResult",
    "GGUFExportError",
    "MixtralExportError",
    "MixtralExportResult",
    "GGUFCheckError",
]
