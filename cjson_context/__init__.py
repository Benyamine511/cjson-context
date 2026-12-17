"""CJSON 5.4 - compact dual-channel incremental context transport."""

from .auth import HmacKey, session_tag
from .compact import CompactFrameDecoder
from .contracts import DataContract, PipelineContract, ReasoningContract
from .delta import DeltaDecoder, DeltaEncoder, DeltaError
from .embedding import EmbeddingEngine
from .evaluator import EvalLevel, EvalResult, Evaluator
from .pipeline import CJSONPipeline, PipelineHop, PipelineResult
from .projection import ContextProjector, ContextSpec, ProjectedContext
from .protocol import ProtocolOffer, negotiate
from .reasoning import ReasoningChannel
from .shared import SharedCJSONPipeline
from .similarity import LexicalSimilarity
from .state_store import StateStore
from .token_optimizer import OptimizationResult, TokenCostOptimizer, TokenizerUnavailableError, TokenMeasurement
from .types import (
    CJSONFrame,
    CoAdaptSignal,
    CrossCheckResult,
    DataFrame,
    EvalStatus,
    FrameType,
    ReasoningEval,
    ReasoningFrame,
    ToleranceSpec,
)

__version__ = "0.2.0"
__all__ = [
    "CJSONFrame",
    "CJSONPipeline",
    "CoAdaptSignal",
    "CompactFrameDecoder",
    "ContextProjector",
    "ContextSpec",
    "CrossCheckResult",
    "DataContract",
    "DataFrame",
    "DeltaDecoder",
    "DeltaEncoder",
    "DeltaError",
    "EmbeddingEngine",
    "EvalLevel",
    "EvalResult",
    "EvalStatus",
    "Evaluator",
    "FrameType",
    "HmacKey",
    "LexicalSimilarity",
    "OptimizationResult",
    "PipelineContract",
    "PipelineHop",
    "PipelineResult",
    "ProjectedContext",
    "ProtocolOffer",
    "ReasoningChannel",
    "ReasoningContract",
    "ReasoningEval",
    "ReasoningFrame",
    "SharedCJSONPipeline",
    "StateStore",
    "TokenCostOptimizer",
    "TokenMeasurement",
    "TokenizerUnavailableError",
    "ToleranceSpec",
    "negotiate",
    "session_tag",
]
