from __future__ import annotations
from abc import ABC, abstractmethod
from typing import Dict
from ..models import AnchorModel
from .types import KGArtifacts, ParseArtifacts

class ResponseParsingStage(ABC):
    @abstractmethod
    def parse(self, answer_text: str, turn: int, schema) -> ParseArtifacts:
        raise NotImplementedError

class KGMaintenanceStage(ABC):
    @abstractmethod
    def update(self, parsed: ParseArtifacts, anchor: AnchorModel) -> KGArtifacts:
        raise NotImplementedError

    @abstractmethod
    def get_context_summary(self) -> str:
        raise NotImplementedError

    @abstractmethod
    def get_graph_stats(self) -> Dict[str, int]:
        raise NotImplementedError

    @abstractmethod
    def export_snapshot(self, path: str) -> None:
        raise NotImplementedError
