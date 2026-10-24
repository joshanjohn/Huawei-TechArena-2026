"""
Controller class managing HTTP API endpoints for submissions, evaluation, and scoring.
Follows Clean Code principles, Controller-Service separation, and zero underscore naming convention.
"""

from dataclasses import asdict
from pathlib import Path
from typing import Any, Dict, List, Optional

from comparisonService import ComparisonService, SubmissionEvaluationResult


class ComparisonController:
    """
    Handles API requests for the Submission Evaluator & Scoring Portal.
    Provides REST handlers for submission validation against INSTRUCTIONS.md and ROC AUC scoring.
    """

    def __init__(self, service: ComparisonService, projectRoot: Path):
        self.service = service
        self.projectRoot = projectRoot.resolve()

    def getSubmissionsList(self) -> Dict[str, Any]:
        """Returns the list of all evaluated submissions."""
        return self.service.listSubmissions()

    def submitFile(self, fileName: str, fileBytes: bytes) -> Dict[str, Any]:
        """Processes, validates, and scores an uploaded submission file."""
        report = self.service.processUploadedFile(fileName, fileBytes)
        return {
            "success": report.status == "Scored",
            "submission": asdict(report)
        }

    def loadPresetSubmission(self, presetKey: str) -> Dict[str, Any]:
        """Loads and evaluates an existing workspace model preset."""
        report = self.service.loadPresetSubmission(presetKey)
        return {
            "success": report.status == "Scored",
            "submission": asdict(report)
        }

    def getPresetSolutionsList(self) -> Dict[str, Any]:
        """Returns metadata for all available workspace model solution files."""
        presets = self.service.getPresetSolutions()
        return {
            "success": True,
            "presets": presets
        }

    def getDownloadPath(self, submissionId: str) -> Optional[Path]:
        """Resolves file path for downloading submission archive."""
        return self.service.getSubmissionFilePath(submissionId)
