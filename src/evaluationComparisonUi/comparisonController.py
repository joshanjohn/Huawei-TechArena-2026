"""
Controller class routing requests to ComparisonService for evaluation accuracy calculation.
Strictly follows Clean Code principles and zero underscore naming convention.
"""

from dataclasses import asdict
from pathlib import Path
from typing import Any, Dict, List

from comparisonService import ComparisonService


class ComparisonController:
    """
    Handles API endpoints for the simple Evaluation Accuracy Checker UI.
    """

    def __init__(self, service: ComparisonService, projectRoot: Path):
        self.service = service
        self.projectRoot = projectRoot.resolve()
        self.uploadDirectory = self.projectRoot / "src" / "evaluationComparisonUi" / "uploads"
        self.uploadDirectory.mkdir(parents=True, exist_ok=True)

    def listAvailablePresets(self) -> Dict[str, Any]:
        """Lists preset solution submission files."""
        presets: List[Dict[str, Any]] = [
            {
                "id": "choiceAware",
                "label": "Choice-Aware Ensemble Submission",
                "path": str(self.projectRoot / "src" / "ChoiceAwareEnsembleSolution" / "submission.csv")
            },
            {
                "id": "twoStage",
                "label": "Two-Stage Hybrid GBDT Submission",
                "path": str(self.projectRoot / "src" / "TwoStageHybridSolution" / "submission.csv")
            }
        ]
        return {
            "success": True,
            "presets": presets
        }

    def evaluateFileAccuracy(self, filePathStr: str) -> Dict[str, Any]:
        """Calculates evaluation accuracy metrics for a given file path."""
        p = Path(filePathStr)
        if not p.is_absolute():
            p = (self.projectRoot / filePathStr).resolve()

        report = self.service.evaluateAccuracyForFile(p)
        return {
            "success": True,
            "report": asdict(report)
        }

    def uploadAndEvaluate(self, fileName: str, fileBytes: bytes) -> Dict[str, Any]:
        """Saves uploaded CSV file and returns its evaluation accuracy."""
        cleanFileName = fileName.replace("/", "").replace("\\", "").replace("..", "")
        if not cleanFileName.endswith(".csv"):
            cleanFileName += ".csv"

        destPath = self.uploadDirectory / cleanFileName
        with open(destPath, "wb") as handle:
            handle.write(fileBytes)

        report = self.service.evaluateAccuracyForFile(destPath)
        return {
            "success": True,
            "report": asdict(report)
        }
