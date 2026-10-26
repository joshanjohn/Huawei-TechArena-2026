"""
Controller managing HTTP API endpoints for submission processing and evaluation scoring.
Strictly adheres to INSTRUCTIONS.md rules and zero underscore naming convention.
Follows Clean Code principles and Controller-Service separation.
"""

from dataclasses import asdict
from pathlib import Path
from typing import Any, Dict, Optional

from comparisonService import ComparisonService


class ComparisonController:
    """
    Handles API requests for the Competition Submission & Scoring Portal.
    Provides REST handlers for submission processing and score evaluation.
    """

    def __init__(self, service: ComparisonService, projectRoot: Path):
        self.service = service
        self.projectRoot = projectRoot.resolve()

    def getSubmissionsList(self) -> Dict[str, Any]:
        """Returns the list of processed submissions."""
        return self.service.listSubmissions()

    def submitFile(self, fileName: str, fileBytes: bytes) -> Dict[str, Any]:
        """Processes, validates, and scores an uploaded submission file."""
        report = self.service.processUploadedFile(fileName, fileBytes)
        return {
            "success": report.status == "Scored",
            "submission": asdict(report)
        }

    def getDownloadPath(self, submissionId: str) -> Optional[Path]:
        """Resolves file path for downloading submission archive."""
        return self.service.getSubmissionFilePath(submissionId)
