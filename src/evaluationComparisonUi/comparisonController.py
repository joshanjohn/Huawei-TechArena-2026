"""
Controller class managing HTTP API endpoints for submissions and scoring.
Follows Clean Code principles, Controller-Service separation, and zero underscore naming convention.
"""

from dataclasses import asdict
from pathlib import Path
from typing import Any, Dict, Optional, Tuple

from comparisonService import ComparisonService, SubmissionEvaluationResult


class ComparisonController:
    """
    Handles API requests for the Competition Submission & Scoring Portal.
    """

    def __init__(self, service: ComparisonService, projectRoot: Path):
        self.service = service
        self.projectRoot = projectRoot.resolve()

    def getSubmissionsList(self) -> Dict[str, Any]:
        """Returns the list of all scored and historical submissions."""
        return self.service.listSubmissions()

    def submitFile(self, fileName: str, fileBytes: bytes) -> Dict[str, Any]:
        """Processes and scores an uploaded submission file."""
        report = self.service.processUploadedFile(fileName, fileBytes)
        return {
            "success": report.status == "Scored",
            "submission": asdict(report),
            "submissionsRemainingToday": self.service.submissionsRemaining
        }

    def getDownloadPath(self, submissionId: str) -> Optional[Path]:
        """Resolves file path for downloading submission archive."""
        return self.service.getSubmissionFilePath(submissionId)
