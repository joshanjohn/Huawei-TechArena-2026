"""
Enhanced Point-in-Time (PIT) Tabular & Sequential Feature Engine for mfOofEventLevelBlendV2.
Extends the base point-in-time feature set with:
  1. Multi-horizon exponential repeat recency decay (6h, 24h, 168h).
  2. Post-click negative exposure / skip fatigue detection (uiSkipAfterClick).
  3. Smoothed hierarchical user-item CTR and pre-window popularity ratios.
  4. Intra-slate relative rankings and margins for tabular item & repeat signals.
Strictly adheres to zero-underscore naming convention.
"""

import warnings
import polars as pl

from commonConfig import ExecutionTimer, secondsPerDay
from validationService import ValidationSplit

warnings.filterwarnings("ignore", category=UserWarning)

metaColumns = ["event_idx", "item", "user", "ts", "clicked", "is_holdout"]


def buildClickLog(eventsFrame: pl.DataFrame, labelledFrame: pl.DataFrame) -> pl.DataFrame:
    """Constructs the deduplicated union of all observable history clicks and labelled clicks."""
    historyClicks = (
        eventsFrame.select(
            "user",
            pl.col("hist_items").alias("item"),
            pl.col("hist_ts").alias("ts"),
        )
        .explode("item", "ts")
        .drop_nulls()
    )
    labelledClicks = labelledFrame.filter(pl.col("c") == 1).select("user", "item", "ts")
    return pl.concat([historyClicks, labelledClicks]).unique()


def computePointInTimeAggregates(
    queryFrame: pl.DataFrame,
    contribFrame: pl.DataFrame,
    groupKeys: list[str],
    valueColumns: list[str],
    featurePrefix: str,
    lookbackWindows: tuple[int, ...] = (),
    includeLastTimestamp: bool = False,
) -> pl.DataFrame:
    """
    Computes cumulative sums of valueColumns strictly before queryFrame.effTs
    using backward asof joins without exact timestamp matches.
    """
    timeline = (
        contribFrame.group_by(groupKeys + ["ts"])
        .agg([pl.col(colName).sum() for colName in valueColumns])
        .sort(groupKeys + ["ts"])
        .with_columns([
            pl.col(colName).cum_sum().over(groupKeys).alias(colName)
            for colName in valueColumns
        ])
    )
    if includeLastTimestamp:
        timeline = timeline.with_columns(pl.col("ts").alias("lastTsTemp"))
    timeline = timeline.sort("ts")

    sortedQuery = queryFrame.select(groupKeys + ["effTs", "rowIdTemp"]).sort("effTs")
    joined = sortedQuery.join_asof(
        timeline,
        left_on="effTs",
        right_on="ts",
        by=groupKeys,
        strategy="backward",
        allow_exact_matches=False,
    ).drop("ts")

    renameMap = {colName: f"{featurePrefix}{colName.capitalize()}" for colName in valueColumns}
    joined = joined.rename(renameMap).with_columns([
        pl.col(newCol).fill_null(0) for newCol in renameMap.values()
    ])
    if includeLastTimestamp:
        joined = joined.rename({"lastTsTemp": f"{featurePrefix}LastTs"})

    for windowSeconds in lookbackWindows:
        windowTag = f"{windowSeconds // 3600}h"
        windowQuery = sortedQuery.with_columns(
            (pl.col("effTs") - windowSeconds).alias("effWindowTs")
        ).sort("effWindowTs")
        windowJoined = windowQuery.join_asof(
            timeline.select(groupKeys + ["ts"] + valueColumns),
            left_on="effWindowTs",
            right_on="ts",
            by=groupKeys,
            strategy="backward",
            allow_exact_matches=False,
        )
        windowJoined = windowJoined.select(
            "rowIdTemp",
            *[
                pl.col(colName).fill_null(0).alias(f"{featurePrefix}{colName.capitalize()}Win")
                for colName in valueColumns
            ],
        )
        joined = (
            joined.join(windowJoined, on="rowIdTemp")
            .with_columns([
                (
                    pl.col(f"{featurePrefix}{colName.capitalize()}")
                    - pl.col(f"{featurePrefix}{colName.capitalize()}Win")
                ).alias(f"{featurePrefix}{colName.capitalize()}{windowTag}")
                for colName in valueColumns
            ])
            .drop([f"{featurePrefix}{colName.capitalize()}Win" for colName in valueColumns])
        )

    return joined.drop(groupKeys + ["effTs"])


def appendSlateRelativeFeatures(frame: pl.DataFrame, targetColumns: list[str]) -> pl.DataFrame:
    """Computes within-event rank, gap-to-max, z-score, max, mean, and std for target columns."""
    expressions = []
    for colName in targetColumns:
        if colName not in frame.columns:
            continue
        groupExpr = pl.col(colName).over("event_idx")
        expressions.extend([
            pl.col(colName).rank("average").over("event_idx").cast(pl.Float32).alias(f"{colName}Rank"),
            (pl.col(colName) - groupExpr.max()).cast(pl.Float32).alias(f"{colName}GapMax"),
            (pl.col(colName) - groupExpr.mean()).cast(pl.Float32).alias(f"{colName}DiffMean"),
            ((pl.col(colName) - groupExpr.mean()) / (groupExpr.std() + 1e-9)).cast(pl.Float32).alias(f"{colName}ZScore"),
            groupExpr.max().cast(pl.Float32).alias(f"{colName}EvMax"),
            groupExpr.mean().cast(pl.Float32).alias(f"{colName}EvMean"),
            groupExpr.std().cast(pl.Float32).alias(f"{colName}EvStd"),
        ])
    return frame.with_columns(expressions)


def buildEnhancedPointInTimeFeatures(
    splitObj: ValidationSplit,
    eventsFrame: pl.DataFrame,
    candidatesFrame: pl.DataFrame,
) -> pl.DataFrame:
    """
    Constructs the enhanced point-in-time feature table for a given ValidationSplit.
    All statistics are strictly point-in-time before effTs = min(ts, cutoffTimestamp).
    """
    cutoff = splitObj.cutoffTimestamp
    eventQuery = pl.concat([
        eventsFrame.join(splitObj.fitEvents.to_frame(), on="event_idx").with_columns(
            pl.lit(0, pl.Int8).alias("is_holdout")
        ),
        eventsFrame.join(splitObj.holdoutEvents.to_frame(), on="event_idx").with_columns(
            pl.lit(1, pl.Int8).alias("is_holdout")
        ),
    ]).with_columns(pl.min_horizontal("ts", pl.lit(cutoff)).alias("effTs"))

    queryCandidates = (
        candidatesFrame.join(
            eventQuery.select("event_idx", "user", "ts", "effTs", "is_holdout"),
            on="event_idx",
        )
        .with_columns(pl.int_range(pl.len(), dtype=pl.Int64).alias("rowIdTemp"))
    )

    labelledEvents = eventsFrame.filter(~pl.col("is_eval") & (pl.col("ts") < cutoff)).select(
        "event_idx", "user", "ts"
    )
    labelledCandidates = candidatesFrame.join(labelledEvents, on="event_idx").with_columns(
        pl.lit(1, pl.Int32).alias("n"),
        pl.col("clicked").cast(pl.Int32).alias("c"),
    )
    globalCtr = float(labelledCandidates["c"].mean())

    observableEvents = eventsFrame.filter(
        (pl.col("ts") < cutoff) | pl.col("event_idx").is_in(splitObj.holdoutEvents.implode())
    )
    clickLogFrame = buildClickLog(observableEvents, labelledCandidates).with_columns(
        pl.lit(1, pl.Int32).alias("k")
    )

    featureParts = [queryCandidates]

    with ExecutionTimer("PIT item stats"):
        featureParts.append(
            computePointInTimeAggregates(
                queryCandidates,
                labelledCandidates,
                ["item"],
                ["n", "c"],
                "i",
                lookbackWindows=(secondsPerDay,),
            )
        )
        featureParts.append(
            computePointInTimeAggregates(
                queryCandidates,
                clickLogFrame,
                ["item"],
                ["k"],
                "ilog",
                lookbackWindows=(secondsPerDay,),
            )
        )

    with ExecutionTimer("PIT user stats"):
        userEventsAgg = labelledCandidates.group_by("event_idx", "user", "ts").agg(
            pl.lit(1, pl.Int32).alias("ev"),
            pl.col("c").max().alias("evc"),
        )
        uniqueEventsQuery = queryCandidates.unique("event_idx").select(
            "event_idx", "user", "effTs", "rowIdTemp"
        )
        userEventStats = computePointInTimeAggregates(
            uniqueEventsQuery,
            userEventsAgg,
            ["user"],
            ["ev", "evc"],
            "u",
            lookbackWindows=(secondsPerDay,),
            includeLastTimestamp=True,
        )
        userClickLogStats = computePointInTimeAggregates(
            uniqueEventsQuery,
            clickLogFrame,
            ["user"],
            ["k"],
            "ulog",
            lookbackWindows=(secondsPerDay, 7 * secondsPerDay),
        )
        userFeatures = (
            uniqueEventsQuery.select("event_idx", "rowIdTemp")
            .join(userEventStats, on="rowIdTemp")
            .join(userClickLogStats, on="rowIdTemp")
            .drop("rowIdTemp")
        )

    with ExecutionTimer("PIT user x item stats"):
        featureParts.append(
            computePointInTimeAggregates(
                queryCandidates,
                labelledCandidates,
                ["user", "item"],
                ["n", "c"],
                "ui",
                includeLastTimestamp=True,
            )
        )
        featureParts.append(
            computePointInTimeAggregates(
                queryCandidates,
                clickLogFrame,
                ["user", "item"],
                ["k"],
                "uilog",
                includeLastTimestamp=True,
            )
        )

    with ExecutionTimer("PIT sequential history & multi-scale decay"):
        historyEvents = eventQuery.select("event_idx", "ts", "hist_items", "hist_ts")
        historyUserSummary = historyEvents.select(
            "event_idx",
            pl.col("hist_items").list.len().cast(pl.Int16).alias("hLen"),
            (pl.col("ts") - pl.col("hist_ts").list.last()).cast(pl.Float32).alias("hSinceLast"),
            (pl.col("hist_ts").list.last() - pl.col("hist_ts").list.first()).cast(pl.Float32).alias("hSpan"),
            pl.col("hist_items").list.n_unique().cast(pl.Int16).alias("hNuniq"),
        )
        explodedHistory = (
            historyEvents.select(
                "event_idx",
                "ts",
                pl.col("hist_items").alias("item"),
                "hist_ts",
                pl.int_ranges(pl.col("hist_items").list.len()).alias("posIdx"),
                pl.col("hist_items").list.len().alias("listLen"),
            )
            .explode("item", "hist_ts", "posIdx")
            .with_columns((pl.col("ts") - pl.col("hist_ts")).cast(pl.Float32).alias("deltaSec"))
        )

        history24h = (
            explodedHistory.filter(pl.col("deltaSec") <= secondsPerDay)
            .group_by("event_idx")
            .agg(pl.len().cast(pl.Int16).alias("hCnt24h"))
        )

        historyUserItem = explodedHistory.group_by("event_idx", "item").agg(
            pl.len().cast(pl.Int16).alias("uihCnt"),
            (pl.col("listLen").first() - 1 - pl.col("posIdx").max()).cast(pl.Float32).alias("uihPosFromEnd"),
            pl.col("deltaSec").min().cast(pl.Float32).alias("uihSince"),
            pl.col("deltaSec").max().cast(pl.Float32).alias("uihFirstSince"),
            (-pl.col("deltaSec") / (6.0 * 3600.0)).exp().sum().cast(pl.Float32).alias("uihDecay6h"),
            (-pl.col("deltaSec") / (24.0 * 3600.0)).exp().sum().cast(pl.Float32).alias("uihDecay24h"),
            (-pl.col("deltaSec") / (168.0 * 3600.0)).exp().sum().cast(pl.Float32).alias("uihDecay168h"),
        )

    assembled = queryCandidates
    for partFrame in featureParts[1:]:
        assembled = assembled.join(partFrame, on="rowIdTemp")

    assembled = (
        assembled.join(userFeatures, on="event_idx")
        .join(historyUserSummary, on="event_idx")
        .join(history24h, on="event_idx", how="left")
        .join(historyUserItem, on=["event_idx", "item"], how="left")
    )

    assembled = assembled.with_columns(
        pl.col("hCnt24h").fill_null(0),
        pl.col("uihCnt").fill_null(0),
        pl.col("uihDecay6h").fill_null(0.0),
        pl.col("uihDecay24h").fill_null(0.0),
        pl.col("uihDecay168h").fill_null(0.0),
        ((pl.col("iC") + 50.0 * globalCtr) / (pl.col("iN") + 50.0)).cast(pl.Float32).alias("iCtr"),
        ((pl.col("iC24h") + 10.0 * globalCtr) / (pl.col("iN24h") + 10.0)).cast(pl.Float32).alias("iCtr24h"),
        ((pl.col("ilogK") + 5.0) / (pl.col("iN") + 50.0)).cast(pl.Float32).alias("itemLogRatio"),
        ((pl.col("uEvc") + 5.0 * 0.63) / (pl.col("uEv") + 5.0)).cast(pl.Float32).alias("uRate"),
        (pl.col("ts") - pl.col("uLastTs")).cast(pl.Float32).alias("uSinceLastEv"),
        (pl.col("ts") - pl.col("uiLastTs")).cast(pl.Float32).alias("uiSinceLastImpr"),
        (pl.col("ts") - pl.col("uilogLastTs")).cast(pl.Float32).alias("uilogSinceLastClick"),
        (pl.col("uiN") - pl.col("uiC")).cast(pl.Int32).alias("uiNoclick"),
        (
            (pl.col("uiLastTs").is_not_null())
            & (pl.col("uilogLastTs").is_not_null())
            & (pl.col("uiLastTs") > pl.col("uilogLastTs"))
            & (pl.col("uiN") > pl.col("uiC"))
        ).cast(pl.Int8).alias("uiSkipAfterClick"),
        ((pl.col("ts") // 3600) % 24).cast(pl.Int8).alias("hour"),
        (((pl.col("ts") // secondsPerDay) + 3) % 7).cast(pl.Int8).alias("dow"),
    ).with_columns(
        ((pl.col("uiC") + 2.0 * pl.col("iCtr")) / (pl.col("uiN") + 2.0)).cast(pl.Float32).alias("uiCtr")
    ).drop("uLastTs", "uiLastTs", "uilogLastTs", "effTs", "rowIdTemp")

    assembled = appendSlateRelativeFeatures(
        assembled,
        ["iCtr", "iCtr24h", "uihDecay24h", "uiCtr"],
    )

    return assembled.sort("event_idx", "item")

