"""
Controller class mediating API requests for the Submission Comparison Suite.
Translates HTTP actions into domain calls to ComparisonService and formats JSON responses.
Follows Clean Code principles and zero underscore naming convention.
"""

import json
from dataclasses import asdict
from pathlib import Path
from typing import Any, Dict, List, Optional

from comparisonService import ComparisonService, ComparisonSummaryReport


class ComparisonController:
    """
    Handles API endpoints and orchestrates requests between HTTP server and ComparisonService.
    """

    def __init__(self, service: ComparisonService, projectRoot: Path):
        self.service = service
        self.projectRoot = projectRoot.resolve()
        self.uploadDirectory = self.projectRoot / "src" / "evaluationComparisonUi" / "uploads"
        self.uploadDirectory.mkdir(parents=True, exist_ok=True)

    def getDatasetOverview(self) -> Dict[str, Any]:
        """Returns metadata overview of data/evaluation.csv."""
        overview = self.service.getDatasetOverview()
        return {
            "success": True,
            "data": overview
        }

    def listAvailableSubmissions(self) -> Dict[str, Any]:
        """Lists pre-built and uploaded submission files across the project."""
        submissionsList: List[Dict[str, Any]] = []

        candidatePaths = [
            ("Choice-Aware Ensemble Submission", self.projectRoot / "src" / "ChoiceAwareEnsembleSolution" / "submission.csv"),
            ("Two-Stage Hybrid GBDT Submission", self.projectRoot / "src" / "TwoStageHybridSolution" / "submission.csv"),
            ("Root Default Submission", self.projectRoot / "submission.csv")
        ]

        # Scan upload directory
        if self.uploadDirectory.exists():
            for uploadedFile in sorted(self.uploadDirectory.glob("*.csv")):
                candidatePaths.append((f"Uploaded: {uploadedFile.name}", uploadedFile))

        for label, p in candidatePaths:
            if p.exists() and p.is_file():
                submissionsList.append({
                    "label": label,
                    "fileName": p.name,
                    "absolutePath": str(p.resolve()),
                    "fileSizeBytes": p.stat().st_size,
                    "lastModified": p.stat().st_mtime
                })

        return {
            "success": True,
            "count": len(submissionsList),
            "submissions": submissionsList
        }

    def compareSubmission(self, targetPathStr: str, numSampleSlates: int = 30) -> Dict[str, Any]:
        """Compares a specific submission file path against evaluation.csv."""
        targetPath = Path(targetPathStr)
        if not targetPath.is_absolute():
            targetPath = (self.projectRoot / targetPathStr).resolve()

        if not targetPath.exists():
            return {
                "success": False,
                "error": f"Submission file not found at: {targetPath}"
            }

        report = self.service.generateFullComparison(targetPath, numSampleSlates=numSampleSlates)
        return {
            "success": True,
            "report": asdict(report)
        }

    def saveAndCompareUploadedCsv(self, fileName: str, fileContentBytes: bytes) -> Dict[str, Any]:
        """Saves uploaded CSV bytes and performs immediate comparison against evaluation.csv."""
        safeFileName = fileName.replace("/", "").replace("\\", "").replace("..", "")
        if not safeFileName.endswith(".csv"):
            safeFileName += ".csv"

        destPath = self.uploadDirectory / safeFileName
        with open(destPath, "wb") as handle:
            handle.write(fileContentBytes)

        report = self.service.generateFullComparison(destPath, numSampleSlates=30)
        return {
            "success": True,
            "uploadedPath": str(destPath.resolve()),
            "report": asdict(report)
        }
