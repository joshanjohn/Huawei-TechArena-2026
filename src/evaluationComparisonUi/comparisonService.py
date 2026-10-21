"""
Service class for evaluating and comparing submission CSV files against data/evaluation.csv.
Follows Clean Code principles, zero underscore naming convention, and high modularity.
"""

import math
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import polars as pl


@dataclass
class ComplianceAuditResult:
    """Encapsulates the 5-point submission compliance audit."""
    passed: bool
    totalRows: int
    expectedRows: int
    validHeader: bool
    detectedHeader: str
    nullCount: int
    nanCount: int
    minProbability: float
    maxProbability: float
    strictlyBounded: bool
    uniqueRowIds: bool
    duplicateCount: int
    statusMessage: str


@dataclass
class DistributionMetrics:
    """Summary statistics and histogram bins for predicted probabilities."""
    minVal: float
    maxVal: float
    meanVal: float
    medianVal: float
    stdVal: float
    iqrVal: float
    p10Val: float
    p25Val: float
    p75Val: float
    p90Val: float
    histogramBins: List[float]
    histogramCounts: List[int]


@dataclass
class RepeatConsumptionMetrics:
    """Evaluates score lift on items previously consumed in user history."""
    totalRepeatCandidates: int
    totalNovelCandidates: int
    repeatCandidatePercentage: float
    averageRepeatProbability: float
    averageNovelProbability: float
    repeatScoreLiftPercentage: float


@dataclass
class CandidateSlateItem:
    """Represents a single candidate item within an event slate."""
    positionIndex: int
    rankInSlate: int
    rowId: str
    itemId: str
    predictedProbability: float
    isRepeatItem: bool
    scoreMarginFromTop: float


@dataclass
class EventSlateDetail:
    """Detailed candidate slate with 10 items and intra-event metrics."""
    eventId: str
    userId: str
    timestamp: int
    maxProbability: float
    minProbability: float
    spreadMargin: float
    topCandidateMargin: float
    candidates: List[CandidateSlateItem]


@dataclass
class ComparisonSummaryReport:
    """Complete comparison report between an uploaded submission and evaluation dataset."""
    fileName: str
    fileSizeBytes: int
    complianceAudit: ComplianceAuditResult
    distribution: DistributionMetrics
    repeatMetrics: RepeatConsumptionMetrics
    sampleSlates: List[EventSlateDetail]


class ComparisonService:
    """
    Core business logic for inspecting, validating, and comparing submission CSVs
    against data/evaluation.csv using high-speed Polars operations.
    """

    def __init__(self, evaluationCsvPath: Path):
        self.evaluationCsvPath = evaluationCsvPath.resolve()
        if not self.evaluationCsvPath.exists():
            raise FileNotFoundError(f"Evaluation dataset not found at: {self.evaluationCsvPath}")

        print(f"ComparisonService initializing: scanning {self.evaluationCsvPath.name} ...")
        self.expectedRowCount = 529390
        self.candidatesPerEvent = 10
        self.expectedHeader = "rowid,predicted_probability"

        # Lazy scan evaluation dataset for fast joining and slate queries
        self.evaluationLazy = pl.scan_csv(
            self.evaluationCsvPath
        ).select(["rowid", "event_id", "user_id", "item_id", "timestamp", "history_item_ids"])

        # Precompute evaluation entity totals
        metaDf = (
            self.evaluationLazy
            .select([
                pl.len().alias("totalRows"),
                pl.col("event_id").n_unique().alias("totalEvents"),
                pl.col("user_id").n_unique().alias("totalUsers"),
                pl.col("item_id").n_unique().alias("totalItems")
            ])
            .collect()
        )
        self.totalEvaluationRows = metaDf["totalRows"][0]
        self.totalEvaluationEvents = metaDf["totalEvents"][0]
        self.totalEvaluationUsers = metaDf["totalUsers"][0]
        self.totalEvaluationItems = metaDf["totalItems"][0]
        print(f"ComparisonService ready: {self.totalEvaluationRows:,} rows across {self.totalEvaluationEvents:,} events.")

    def getDatasetOverview(self) -> Dict[str, Any]:
        """Returns baseline metadata of data/evaluation.csv."""
        return {
            "evaluationDataset": self.evaluationCsvPath.name,
            "totalRows": self.totalEvaluationRows,
            "totalEvents": self.totalEvaluationEvents,
            "totalUsers": self.totalEvaluationUsers,
            "totalItems": self.totalEvaluationItems,
            "candidatesPerSlate": self.candidatesPerEvent,
            "expectedHeader": self.expectedHeader
        }

    def auditSubmissionFile(self, submissionCsvPath: Path) -> Tuple[ComplianceAuditResult, Optional[pl.DataFrame]]:
        """
        Executes strict 5-point competition compliance check against INSTRUCTIONS.md.
        """
        if not submissionCsvPath.exists():
            audit = ComplianceAuditResult(
                passed=False,
                totalRows=0,
                expectedRows=self.expectedRowCount,
                validHeader=False,
                detectedHeader="File Not Found",
                nullCount=0,
                nanCount=0,
                minProbability=0.0,
                maxProbability=0.0,
                strictlyBounded=False,
                uniqueRowIds=False,
                duplicateCount=0,
                statusMessage=f"File not found: {submissionCsvPath.name}"
            )
            return audit, None

        with open(submissionCsvPath, "r", encoding="utf-8") as handle:
            detectedHeader = handle.readline().strip()

        validHeader = (detectedHeader == self.expectedHeader)
        if not validHeader:
            audit = ComplianceAuditResult(
                passed=False,
                totalRows=0,
                expectedRows=self.expectedRowCount,
                validHeader=False,
                detectedHeader=detectedHeader,
                nullCount=0,
                nanCount=0,
                minProbability=0.0,
                maxProbability=0.0,
                strictlyBounded=False,
                uniqueRowIds=False,
                duplicateCount=0,
                statusMessage=f"Invalid header '{detectedHeader}'. Expected '{self.expectedHeader}'."
            )
            return audit, None

        subDf = pl.read_csv(submissionCsvPath)
        totalRows = len(subDf)
        nullCount = int(subDf["predicted_probability"].is_null().sum())
        nanCount = int(subDf["predicted_probability"].is_nan().sum())

        probCol = subDf["predicted_probability"].to_numpy()
        minProb = float(np.min(probCol)) if len(probCol) > 0 else 0.0
        maxProb = float(np.max(probCol)) if len(probCol) > 0 else 0.0
        strictlyBounded = (0.0 <= minProb <= 1.0) and (0.0 <= maxProb <= 1.0) and not math.isnan(minProb) and not math.isinf(maxProb)

        uniqueRowIdsCount = subDf["rowid"].n_unique()
        duplicateCount = totalRows - uniqueRowIdsCount
        uniqueRowIds = (duplicateCount == 0)

        passed = (
            validHeader and
            (totalRows == self.expectedRowCount) and
            (nullCount == 0) and
            (nanCount == 0) and
            strictlyBounded and
            uniqueRowIds
        )

        statusMsg = "PASSED: File complies with all competition rules." if passed else "FAILED: Compliance issues detected."

        audit = ComplianceAuditResult(
            passed=passed,
            totalRows=totalRows,
            expectedRows=self.expectedRowCount,
            validHeader=validHeader,
            detectedHeader=detectedHeader,
            nullCount=nullCount,
            nanCount=nanCount,
            minProbability=minProb,
            maxProbability=maxProb,
            strictlyBounded=strictlyBounded,
            uniqueRowIds=uniqueRowIds,
            duplicateCount=duplicateCount,
            statusMessage=statusMsg
        )
        return audit, subDf

    def computeDistribution(self, probArray: np.ndarray) -> DistributionMetrics:
        """Calculates statistical summary and histogram distribution."""
        minVal = float(np.min(probArray))
        maxVal = float(np.max(probArray))
        meanVal = float(np.mean(probArray))
        medianVal = float(np.median(probArray))
        stdVal = float(np.std(probArray))

        p10 = float(np.percentile(probArray, 10))
        p25 = float(np.percentile(probArray, 25))
        p75 = float(np.percentile(probArray, 75))
        p90 = float(np.percentile(probArray, 90))
        iqrVal = p75 - p25

        # 20 uniform histogram bins
        counts, binEdges = np.histogram(probArray, bins=20)

        return DistributionMetrics(
            minVal=minVal,
            maxVal=maxVal,
            meanVal=meanVal,
            medianVal=medianVal,
            stdVal=stdVal,
            iqrVal=iqrVal,
            p10Val=p10,
            p25Val=p25,
            p75Val=p75,
            p90Val=p90,
            histogramBins=[float(b) for b in binEdges],
            histogramCounts=[int(c) for c in counts]
        )

    def computeRepeatMetrics(self, joinedDf: pl.DataFrame) -> RepeatConsumptionMetrics:
        """Quantifies how the model scores repeat items versus novel discovery items."""
        repeatGroup = (
            joinedDf
            .group_by("isRepeat")
            .agg([
                pl.len().alias("count"),
                pl.col("predicted_probability").mean().alias("avgProbability")
            ])
            .sort("isRepeat")
        )

        totalRepeat = 0
        totalNovel = 0
        avgRepeatProb = 0.0
        avgNovelProb = 0.0

        for row in repeatGroup.iter_rows(named=True):
            if row["isRepeat"]:
                totalRepeat = int(row["count"])
                avgRepeatProb = float(row["avgProbability"])
            else:
                totalNovel = int(row["count"])
                avgNovelProb = float(row["avgProbability"])

        totalCount = totalRepeat + totalNovel
        repeatPct = (totalRepeat / totalCount * 100.0) if totalCount > 0 else 0.0
        scoreLiftPct = ((avgRepeatProb - avgNovelProb) / avgNovelProb * 100.0) if avgNovelProb > 0 else 0.0

        return RepeatConsumptionMetrics(
            totalRepeatCandidates=totalRepeat,
            totalNovelCandidates=totalNovel,
            repeatCandidatePercentage=repeatPct,
            averageRepeatProbability=avgRepeatProb,
            averageNovelProbability=avgNovelProb,
            repeatScoreLiftPercentage=scoreLiftPct
        )

    def extractSampleSlates(self, joinedDf: pl.DataFrame, numSlates: int = 20) -> List[EventSlateDetail]:
        """Extracts detailed candidate slates with rank order and margins."""
        sampleRows = joinedDf.head(numSlates * self.candidatesPerEvent)
        slates: List[EventSlateDetail] = []

        numEvents = len(sampleRows) // self.candidatesPerEvent
        for evIdx in range(numEvents):
            startRow = evIdx * self.candidatesPerEvent
            endRow = startRow + self.candidatesPerEvent
            slateDf = sampleRows.slice(startRow, self.candidatesPerEvent)

            eventId = slateDf["event_id"][0]
            userId = slateDf["user_id"][0]
            timestamp = int(slateDf["timestamp"][0])

            probs = slateDf["predicted_probability"].to_numpy()
            maxProb = float(np.max(probs))
            minProb = float(np.min(probs))
            spread = maxProb - minProb

            # Intra-slate rank order (1 = highest probability)
            sortedPositions = np.argsort(-probs)
            rankOrder = np.empty(self.candidatesPerEvent, dtype=int)
            rankOrder[sortedPositions] = np.arange(1, self.candidatesPerEvent + 1)

            topCandMargin = float(probs[sortedPositions[0]] - probs[sortedPositions[1]]) if len(sortedPositions) > 1 else 0.0

            candidates: List[CandidateSlateItem] = []
            for pos in range(self.candidatesPerEvent):
                rId = slateDf["rowid"][pos]
                iId = slateDf["item_id"][pos]
                pVal = float(slateDf["predicted_probability"][pos])
                isRep = bool(slateDf["isRepeat"][pos])
                marginFromTop = maxProb - pVal

                candidates.append(CandidateSlateItem(
                    positionIndex=pos,
                    rankInSlate=int(rankOrder[pos]),
                    rowId=rId,
                    itemId=iId,
                    predictedProbability=pVal,
                    isRepeatItem=isRep,
                    scoreMarginFromTop=marginFromTop
                ))

            # Sort candidates by rankInSlate for display clarity
            candidates.sort(key=lambda c: c.rankInSlate)

            slates.append(EventSlateDetail(
                eventId=eventId,
                userId=userId,
                timestamp=timestamp,
                maxProbability=maxProb,
                minProbability=minProb,
                spreadMargin=spread,
                topCandidateMargin=topCandMargin,
                candidates=candidates
            ))

        return slates

    def generateFullComparison(self, submissionCsvPath: Path, numSampleSlates: int = 30) -> ComparisonSummaryReport:
        """
        Executes end-to-end audit, statistical distribution, repeat consumption lift,
        and slate-level inspection for an uploaded submission CSV.
        """
        fileSize = submissionCsvPath.stat().st_size if submissionCsvPath.exists() else 0
        audit, subDf = self.auditSubmissionFile(submissionCsvPath)

        if not audit.passed or subDf is None:
            emptyDist = DistributionMetrics(
                minVal=0.0, maxVal=0.0, meanVal=0.0, medianVal=0.0, stdVal=0.0,
                iqrVal=0.0, p10Val=0.0, p25Val=0.0, p75Val=0.0, p90Val=0.0,
                histogramBins=[], histogramCounts=[]
            )
            emptyRepeat = RepeatConsumptionMetrics(
                totalRepeatCandidates=0, totalNovelCandidates=0,
                repeatCandidatePercentage=0.0, averageRepeatProbability=0.0,
                averageNovelProbability=0.0, repeatScoreLiftPercentage=0.0
            )
            return ComparisonSummaryReport(
                fileName=submissionCsvPath.name,
                fileSizeBytes=fileSize,
                complianceAudit=audit,
                distribution=emptyDist,
                repeatMetrics=emptyRepeat,
                sampleSlates=[]
            )

        # Compute distribution metrics
        probArray = subDf["predicted_probability"].to_numpy()
        distMetrics = self.computeDistribution(probArray)

        # Join with evaluation dataset for slate and repeat item analysis
        evalSubDf = pl.read_csv(
            self.evaluationCsvPath,
            columns=["rowid", "event_id", "user_id", "item_id", "timestamp", "history_item_ids"]
        )

        joinedDf = evalSubDf.with_columns([
            subDf["predicted_probability"].alias("predicted_probability"),
            pl.col("history_item_ids").str.contains(pl.col("item_id")).alias("isRepeat")
        ])

        repeatMetrics = self.computeRepeatMetrics(joinedDf)
        sampleSlates = self.extractSampleSlates(joinedDf, numSlates=numSampleSlates)

        return ComparisonSummaryReport(
            fileName=submissionCsvPath.name,
            fileSizeBytes=fileSize,
            complianceAudit=audit,
            distribution=distMetrics,
            repeatMetrics=repeatMetrics,
            sampleSlates=sampleSlates
        )
