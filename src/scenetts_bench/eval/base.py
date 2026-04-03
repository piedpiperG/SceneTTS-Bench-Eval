from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any, Dict


@dataclass
class EvaluationRequest:
    task: str
    input_paths: Dict[str, Any] = field(default_factory=dict)
    output_paths: Dict[str, Any] = field(default_factory=dict)
    options: Dict[str, Any] = field(default_factory=dict)


@dataclass
class EvaluationResult:
    evaluator: str
    task: str
    outputs: Dict[str, Any] = field(default_factory=dict)
    metrics: Dict[str, Any] = field(default_factory=dict)
    summary: Dict[str, Any] = field(default_factory=dict)


class BaseEvaluator(ABC):
    evaluator_name: str = "base"

    @abstractmethod
    def evaluate(self, request: EvaluationRequest) -> EvaluationResult:
        raise NotImplementedError

