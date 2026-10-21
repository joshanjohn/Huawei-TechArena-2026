import argparse
import csv
import json
import math
import os
import sys
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import polars as pl
from scipy import sparse
from scipy.sparse.linalg import svds
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import accuracy_score, roc_auc_score, roc_curve
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torch.utils.data import DataLoader, Dataset


@dataclass
class SasrecPipelineConfig:
    """
    Configuration parameters for SASRec sequential recommendation model,
    exposure-corrected SVD factorization, intra-slate choice features,
    and GBDT committee training.
    """
    rowsPerEvent: int = 10
    maxHistory: int = 20
    numComponents: int = 9
    userPrior: float = 12.0
    itemPrior: float = 25.0
    repeatDamping: float = 0.35
    impressionCap: float = 2.0
    svdImpressionWeight: float = 0.075
    foldImpressionWeight: float = 0.04
    foldBlend: float = 0.75
    choiceTemperature: float = 0.15
    embeddingDim: int = 48
    numHeads: int = 2
    numLayers: int = 2
    dropoutRate: float = 0.1
    pretrainEpochs: int = 3
    finetuneEpochs: int = 2
    batchSize: int = 256
    learningRate: float = 0.001
    weightDecay: float = 1e-5
    gbdtLearningRate: float = 0.08
    maxIter: int = 85
    minSamplesLeaf: int = 25
    blendWeightGbdt: float = 0.90


@dataclass
class EventContainer:
    """
    Contiguous memory container storing candidate slates and history clicks.
    """
    numEvents: int
    userIndices: np.ndarray
    candidateIndices: np.ndarray
    timestamps: np.ndarray
    clickedLabels: np.ndarray
    rowIds: np.ndarray
    historyItems: np.ndarray
    historyLengths: np.ndarray

    def select(self, indices: np.ndarray) -> "EventContainer":
        return EventContainer(
            numEvents=len(indices),
            userIndices=self.userIndices[indices],
            candidateIndices=self.candidateIndices[indices],
            timestamps=self.timestamps[indices],
            clickedLabels=self.clickedLabels[indices],
            rowIds=self.rowIds[indices],
            historyItems=self.historyItems[indices],
            historyLengths=self.historyLengths[indices]
        )


@dataclass
class LatentSvdModel:
    """
    Unit-normalized latent factor vectors and item popularity priors from SVD.
    """
    userDirect: np.ndarray
    userFolded: np.ndarray
    itemVectors: np.ndarray
    itemDegrees: np.ndarray


class CategoricalIdEncoder:
    """
    Encodes raw user and item string keys into contiguous integer indices.
    """
    def __init__(self):
        self.userMap: Dict[str, int] = {}
        self.itemMap: Dict[str, int] = {}

    def encodeUser(self, rawId: str) -> int:
        idx = self.userMap.get(rawId)
        if idx is None:
            idx = len(self.userMap)
            self.userMap[rawId] = idx
        return idx

    def encodeItem(self, rawId: str) -> int:
        idx = self.itemMap.get(rawId)
        if idx is None:
            idx = len(self.itemMap)
            self.itemMap[rawId] = idx
        return idx

    @property
    def numUsers(self) -> int:
        return len(self.userMap)

    @property
    def numItems(self) -> int:
        return len(self.itemMap)

    def toDict(self) -> Dict[str, Dict[str, int]]:
        return {"userMap": self.userMap, "itemMap": self.itemMap}

    def fromDict(self, data: Dict[str, Dict[str, int]]) -> None:
        self.userMap = data.get("userMap", {})
        self.itemMap = data.get("itemMap", {})


class PointwiseFeedForward(nn.Module):
    """
    Two-layer position-wise feed-forward network with GELU activation and dropout.
    """
    def __init__(self, embeddingDim: int, dropoutRate: float = 0.1):
        super().__init__()
        self.linear1 = nn.Linear(embeddingDim, embeddingDim * 2)
        self.activation = nn.GELU()
        self.dropout = nn.Dropout(dropoutRate)
        self.linear2 = nn.Linear(embeddingDim * 2, embeddingDim)

    def forward(self, tensorInput: torch.Tensor) -> torch.Tensor:
        hidden = self.linear1(tensorInput)
        activated = self.activation(hidden)
        dropped = self.dropout(activated)
        return self.linear2(dropped)


class CausalSelfAttentionBlock(nn.Module):
    """
    Transformer encoder block with multi-head causal self-attention and layer norms.
    """
    def __init__(self, embeddingDim: int, numHeads: int = 2, dropoutRate: float = 0.1):
        super().__init__()
        self.attention = nn.MultiheadAttention(
            embed_dim=embeddingDim,
            num_heads=numHeads,
            dropout=dropoutRate,
            batch_first=True
        )
        self.norm1 = nn.LayerNorm(embeddingDim)
        self.norm2 = nn.LayerNorm(embeddingDim)
        self.feedForward = PointwiseFeedForward(embeddingDim, dropoutRate)
        self.dropout = nn.Dropout(dropoutRate)

    def forward(
        self,
        sequenceTensor: torch.Tensor,
        causalMask: torch.Tensor
    ) -> torch.Tensor:
        normalized = self.norm1(sequenceTensor)
        attnOutput, attnWeights = self.attention(
            query=normalized,
            key=normalized,
            value=normalized,
            attn_mask=causalMask
        )
        residual1 = sequenceTensor + self.dropout(attnOutput)
        residual2 = residual1 + self.dropout(self.feedForward(self.norm2(residual1)))
        return residual2


class SasrecModel(nn.Module):
    """
    Self-Attentive Sequential Recommendation (SASRec) architecture.
    Models historical click trajectories using causal multi-head self-attention.
    Index 0 is reserved for sequence padding.
    """
    def __init__(
        self,
        numItems: int,
        maxHistory: int = 20,
        embeddingDim: int = 48,
        numHeads: int = 2,
        numLayers: int = 2,
        dropoutRate: float = 0.1
    ):
        super().__init__()
        self.numItems = numItems
        self.maxHistory = maxHistory
        self.embeddingDim = embeddingDim

        self.itemEmbedding = nn.Embedding(numItems + 1, embeddingDim, padding_idx=0)
        self.positionEmbedding = nn.Embedding(maxHistory, embeddingDim)
        self.embeddingDropout = nn.Dropout(dropoutRate)
        self.embeddingNorm = nn.LayerNorm(embeddingDim)

        self.blocks = nn.ModuleList([
            CausalSelfAttentionBlock(embeddingDim, numHeads, dropoutRate)
            for layerIdx in range(numLayers)
        ])
        self.finalNorm = nn.LayerNorm(embeddingDim)

    def generateCausalMask(self, sequenceLength: int, device: torch.device) -> torch.Tensor:
        """
        Creates upper triangular float mask with -1e9 for causal autoregressive attention.
        """
        mask = torch.triu(torch.full((sequenceLength, sequenceLength), -1e9, device=device), diagonal=1)
        return mask

    def encodeSequence(self, sequenceIndices: torch.Tensor) -> torch.Tensor:
        """
        Transforms sequence of item indices (batch, seqLen) into contextual hidden states.
        """
        batchSize, seqLen = sequenceIndices.shape
        device = sequenceIndices.device

        itemEmbeds = self.itemEmbedding(sequenceIndices)
        positions = torch.arange(seqLen, device=device).unsqueeze(0).expand(batchSize, seqLen)
        posEmbeds = self.positionEmbedding(positions)

        hidden = self.embeddingNorm(itemEmbeds + posEmbeds)
        hidden = self.embeddingDropout(hidden)

        causalMask = self.generateCausalMask(seqLen, device)

        for block in self.blocks:
            hidden = block(hidden, causalMask)

        output = self.finalNorm(hidden)
        return output

    def extractFinalState(
        self,
        encodedSequence: torch.Tensor,
        historyLengths: torch.Tensor
    ) -> torch.Tensor:
        """
        Extracts final contextual sequence embedding vector corresponding to the latest valid click.
        Zeroes out representations for events with empty click histories.
        """
        batchSize, seqLen, embedDim = encodedSequence.shape
        finalIndices = torch.clamp(historyLengths - 1, min=0)
        batchIndices = torch.arange(batchSize, device=encodedSequence.device)
        finalVectors = encodedSequence[batchIndices, finalIndices]

        unitVectors = finalVectors / torch.clamp(torch.norm(finalVectors, p=2, dim=-1, keepdim=True), min=1e-8)
        # Empty histories get exact zero representation
        unitVectors = torch.where((historyLengths == 0).unsqueeze(-1), torch.zeros_like(unitVectors), unitVectors)
        return unitVectors

    def scoreCandidates(
        self,
        sequenceVector: torch.Tensor,
        candidateIndices: torch.Tensor
    ) -> torch.Tensor:
        """
        Computes cosine similarity preference scores between user sequence vector and candidate items.
        sequenceVector: (batch, dim)
        candidateIndices: (batch, numCandidates)
        returns: (batch, numCandidates)
        """
        candEmbeds = self.itemEmbedding(candidateIndices)
        candNorm = candEmbeds / torch.clamp(torch.norm(candEmbeds, p=2, dim=-1, keepdim=True), min=1e-8)
        scores = torch.einsum("bd,bcd->bc", sequenceVector, candNorm)
        return scores


class SasrecPretrainDataset(Dataset):
    """
    Dataset for self-supervised causal next-item pretraining.
    """
    def __init__(self, sequences: np.ndarray, targets: np.ndarray, lengths: np.ndarray, numItems: int):
        self.sequences = torch.tensor(sequences, dtype=torch.long)
        self.targets = torch.tensor(targets, dtype=torch.long)
        self.lengths = torch.tensor(lengths, dtype=torch.long)
        self.numItems = numItems

    def __len__(self) -> int:
        return len(self.sequences)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        seq = self.sequences[idx]
        pos = self.targets[idx]
        length = self.lengths[idx]
        neg = np.random.randint(1, self.numItems + 1)
        return seq, pos, torch.tensor(neg, dtype=torch.long), length


class SasrecFinetuneDataset(Dataset):
    """
    Dataset for fine-tuning on intra-slate candidate click events.
    """
    def __init__(
        self,
        sequences: np.ndarray,
        candidates: np.ndarray,
        clickedLabels: np.ndarray,
        lengths: np.ndarray
    ):
        self.sequences = torch.tensor(sequences, dtype=torch.long)
        self.candidates = torch.tensor(candidates, dtype=torch.long)
        self.clickedLabels = torch.tensor(clickedLabels, dtype=torch.float32)
        self.lengths = torch.tensor(lengths, dtype=torch.long)

    def __len__(self) -> int:
        return len(self.sequences)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        return self.sequences[idx], self.candidates[idx], self.clickedLabels[idx], self.lengths[idx]


def buildSequentialTensors(
    container: EventContainer,
    maxHistory: int = 20
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Prepares left-aligned 1-indexed sequential arrays and history lengths.
    0 is used for padding.
    """
    numEvents = container.numEvents
    seqArray = np.zeros((numEvents, maxHistory), dtype=np.int64)
    lengths = np.zeros(numEvents, dtype=np.int64)

    for evIdx in range(numEvents):
        hLen = int(container.historyLengths[evIdx])
        if hLen > 0:
            hist = container.historyItems[evIdx, :hLen]
            valid = [it + 1 for it in hist if it >= 0]
            if valid:
                seqArray[evIdx, :len(valid)] = valid
                lengths[evIdx] = len(valid)

    return seqArray, lengths


def pretrainSasrec(
    model: SasrecModel,
    fitContainer: EventContainer,
    config: SasrecPipelineConfig,
    device: torch.device
) -> None:
    """
    Phase 1 Pretraining: Learns item and transition representations via
    self-supervised next-item prediction with numerically stable softplus BPR loss.
    """
    startTime = time.time()
    print("Beginning Phase 1: SASRec self-supervised pretraining on click histories...")

    seqList: List[np.ndarray] = []
    targetList: List[int] = []
    lenList: List[int] = []

    for evIdx in range(fitContainer.numEvents):
        hLen = int(fitContainer.historyLengths[evIdx])
        if hLen >= 2:
            hist = fitContainer.historyItems[evIdx, :hLen]
            valid = [it + 1 for it in hist if it >= 0]
            if len(valid) >= 2:
                # Target is final click, sequence is preceding clicks (left aligned)
                seq = np.zeros(config.maxHistory, dtype=np.int64)
                subSeq = valid[:-1][:config.maxHistory]
                seq[:len(subSeq)] = subSeq
                seqList.append(seq)
                targetList.append(valid[-1])
                lenList.append(len(subSeq))

    if not seqList:
        print("Notice: Insufficient sequences for pretraining.")
        return

    dataset = SasrecPretrainDataset(
        np.array(seqList),
        np.array(targetList),
        np.array(lenList),
        model.numItems
    )
    loader = DataLoader(dataset, batch_size=config.batchSize, shuffle=True)

    optimizer = optim.Adam(model.parameters(), lr=config.learningRate, weight_decay=config.weightDecay)
    model.train()

    for epoch in range(config.pretrainEpochs):
        totalLoss = 0.0
        for bSeq, bPos, bNeg, bLen in loader:
            bSeq = bSeq.to(device)
            bPos = bPos.to(device)
            bNeg = bNeg.to(device)
            bLen = bLen.to(device)

            optimizer.zero_grad()
            encoded = model.encodeSequence(bSeq)
            seqVectors = model.extractFinalState(encoded, bLen)

            posEmbed = model.itemEmbedding(bPos)
            negEmbed = model.itemEmbedding(bNeg)

            posScores = torch.sum(seqVectors * posEmbed, dim=-1)
            negScores = torch.sum(seqVectors * negEmbed, dim=-1)

            # Numerically stable softplus BPR loss
            loss = torch.mean(F.softplus(-(posScores - negScores)))
            loss.backward()
            optimizer.step()
            totalLoss += loss.item()

        avgLoss = totalLoss / max(len(loader), 1)
        print(f"  Pretrain Epoch {epoch + 1}/{config.pretrainEpochs} - BPR Loss: {avgLoss:.4f}")

    elapsed = time.time() - startTime
    print(f"Phase 1 Pretraining completed in {elapsed:.2f}s.")


def finetuneSasrec(
    model: SasrecModel,
    fitContainer: EventContainer,
    config: SasrecPipelineConfig,
    device: torch.device
) -> None:
    """
    Phase 2 Fine-Tuning: Adapts SASRec sequence representations to discriminatively
    rank the clicked candidate above the 9 unclicked candidates in recommendation events.
    """
    startTime = time.time()
    print("Beginning Phase 2: SASRec fine-tuning on 10-candidate event slates...")

    seqArray, lengths = buildSequentialTensors(fitContainer, config.maxHistory)
    candArray = (fitContainer.candidateIndices + 1).astype(np.int64)

    clickMask = (fitContainer.clickedLabels.sum(axis=1) > 0) & (lengths > 0)
    filteredSeq = seqArray[clickMask]
    filteredCand = candArray[clickMask]
    filteredLabels = fitContainer.clickedLabels[clickMask].astype(np.float32)
    filteredLengths = lengths[clickMask]

    if len(filteredSeq) == 0:
        print("Notice: No clicked events available for fine-tuning.")
        return

    dataset = SasrecFinetuneDataset(filteredSeq, filteredCand, filteredLabels, filteredLengths)
    loader = DataLoader(dataset, batch_size=config.batchSize, shuffle=True)

    optimizer = optim.Adam(model.parameters(), lr=config.learningRate * 0.5, weight_decay=config.weightDecay)
    model.train()

    for epoch in range(config.finetuneEpochs):
        totalLoss = 0.0
        for bSeq, bCand, bLabels, bLen in loader:
            bSeq = bSeq.to(device)
            bCand = bCand.to(device)
            bLabels = bLabels.to(device)
            bLen = bLen.to(device)

            optimizer.zero_grad()
            encoded = model.encodeSequence(bSeq)
            seqVectors = model.extractFinalState(encoded, bLen)

            candidateScores = model.scoreCandidates(seqVectors, bCand)

            posMask = (bLabels == 1)
            negMask = (bLabels == 0)

            # Pairwise slate margin loss: softplus of unclicked minus clicked
            posScores = torch.sum(candidateScores * posMask, dim=1, keepdim=True)
            negScores = candidateScores

            diff = posScores - negScores
            # Mask out comparison with self
            maskedDiff = torch.where(negMask, diff, torch.tensor(100.0, device=device))
            slateLoss = torch.mean(F.softplus(-maskedDiff) * negMask.float())

            if not torch.isnan(slateLoss):
                slateLoss.backward()
                optimizer.step()
                totalLoss += slateLoss.item()

        avgLoss = totalLoss / max(len(loader), 1)
        print(f"  Fine-tune Epoch {epoch + 1}/{config.finetuneEpochs} - Slate Loss: {avgLoss:.4f}")

    elapsed = time.time() - startTime
    print(f"Phase 2 Fine-Tuning completed in {elapsed:.2f}s.")


def inferSasrecScores(
    model: SasrecModel,
    container: EventContainer,
    config: SasrecPipelineConfig,
    device: torch.device
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Computes SASRec candidate preference scores, slate ranks, and choice softmax probabilities.
    Returns: (rawScores: (numEvents, 10), slateRank: (numEvents, 10), choiceSoftmax: (numEvents, 10))
    """
    model.eval()
    numEvents = container.numEvents
    seqArray, lengths = buildSequentialTensors(container, config.maxHistory)
    candArray = (container.candidateIndices + 1).astype(np.int64)

    scoresList: List[np.ndarray] = []
    batchSize = 2048

    with torch.no_grad():
        for startIdx in range(0, numEvents, batchSize):
            endIdx = min(startIdx + batchSize, numEvents)
            bSeq = torch.tensor(seqArray[startIdx:endIdx], dtype=torch.long, device=device)
            bCand = torch.tensor(candArray[startIdx:endIdx], dtype=torch.long, device=device)
            bLen = torch.tensor(lengths[startIdx:endIdx], dtype=torch.long, device=device)

            encoded = model.encodeSequence(bSeq)
            seqVectors = model.extractFinalState(encoded, bLen)

            bScores = model.scoreCandidates(seqVectors, bCand)
            scoresList.append(bScores.cpu().numpy())

    allScores = np.vstack(scoresList).astype(np.float32)

    # Intra-slate ranks (1 is highest score, 10 is lowest)
    slateRank = (10 - np.argsort(np.argsort(allScores, axis=1), axis=1)).astype(np.float32)

    # Intra-slate softmax choice probability
    maxScores = np.max(allScores, axis=1, keepdims=True)
    expScores = np.exp((allScores - maxScores) / config.choiceTemperature)
    choiceSoftmax = expScores / np.sum(expScores, axis=1, keepdims=True)

    return allScores, slateRank, choiceSoftmax


def loadChronologicalData(
    trainCsvPath: Path,
    encoder: CategoricalIdEncoder,
    config: SasrecPipelineConfig,
    numSampleEvents: int = 80000
) -> Tuple[EventContainer, EventContainer]:
    """
    Loads training events using Polars lazy execution and splits chronologically.
    Strictly holds out the validation split before any matrix fitting or model training.
    """
    startTime = time.time()
    print(f"Loading {numSampleEvents:,} chronological events from {trainCsvPath.name}...")

    lazyScan = pl.scan_csv(trainCsvPath)
    eventFrame = (
        lazyScan.select(["user_id", "timestamp", "history_item_ids"])
        .gather_every(config.rowsPerEvent)
        .slice(0, numSampleEvents)
        .collect()
    )
    candidateFrame = (
        lazyScan.select(["item_id", "clicked", "rowid"])
        .slice(0, numSampleEvents * config.rowsPerEvent)
        .collect()
    )

    numEvents = len(eventFrame)
    rawUsers = eventFrame["user_id"].to_list()
    rawItems = candidateFrame["item_id"].to_list()
    rawRowIds = candidateFrame["rowid"].to_numpy().reshape(numEvents, config.rowsPerEvent)
    rawClicked = candidateFrame["clicked"].to_numpy().astype(np.int8).reshape(numEvents, config.rowsPerEvent)
    timestamps = eventFrame["timestamp"].to_numpy()

    userIndices = np.array([encoder.encodeUser(u) for u in rawUsers], dtype=np.int32)
    candidateIndices = np.array([encoder.encodeItem(it) for it in rawItems], dtype=np.int32).reshape(numEvents, config.rowsPerEvent)

    rawHistories = eventFrame["history_item_ids"].to_list()
    historyItems = np.full((numEvents, config.maxHistory), -1, dtype=np.int32)
    historyLengths = np.zeros(numEvents, dtype=np.int16)

    for evIdx, historyString in enumerate(rawHistories):
        if historyString and historyString != "[]":
            parsed = json.loads(historyString)[-config.maxHistory:]
            historyLengths[evIdx] = len(parsed)
            for posIdx, itemString in enumerate(parsed):
                historyItems[evIdx, posIdx] = encoder.encodeItem(itemString)

    # Sort events chronologically to prevent temporal leakage
    sortIndices = np.argsort(timestamps)
    userIndices = userIndices[sortIndices]
    candidateIndices = candidateIndices[sortIndices]
    timestamps = timestamps[sortIndices]
    rawClicked = rawClicked[sortIndices]
    rawRowIds = rawRowIds[sortIndices]
    historyItems = historyItems[sortIndices]
    historyLengths = historyLengths[sortIndices]

    splitPoint = int(numEvents * 0.80)

    fitContainer = EventContainer(
        numEvents=splitPoint,
        userIndices=userIndices[:splitPoint],
        candidateIndices=candidateIndices[:splitPoint],
        timestamps=timestamps[:splitPoint],
        clickedLabels=rawClicked[:splitPoint],
        rowIds=rawRowIds[:splitPoint],
        historyItems=historyItems[:splitPoint],
        historyLengths=historyLengths[:splitPoint]
    )

    valContainer = EventContainer(
        numEvents=numEvents - splitPoint,
        userIndices=userIndices[splitPoint:],
        candidateIndices=candidateIndices[splitPoint:],
        timestamps=timestamps[splitPoint:],
        clickedLabels=rawClicked[splitPoint:],
        rowIds=rawRowIds[splitPoint:],
        historyItems=historyItems[splitPoint:],
        historyLengths=historyLengths[splitPoint:]
    )

    elapsed = time.time() - startTime
    print(f"Data ingestion complete in {elapsed:.2f}s (Fit: {fitContainer.numEvents:,}, Val: {valContainer.numEvents:,}).")
    return fitContainer, valContainer


def buildInteractionMatrices(
    fitContainer: EventContainer,
    totalUsers: int,
    totalItems: int,
    config: SasrecPipelineConfig
) -> Tuple[sparse.csr_matrix, sparse.csr_matrix]:
    """
    Builds exposure-corrected positive clicks and impression sparse matrices for SVD.
    """
    pairClicks: Dict[Tuple[int, int], int] = {}
    pairImpressions: Dict[Tuple[int, int], int] = {}
    capInt = int(config.impressionCap)

    for evIdx in range(fitContainer.numEvents):
        uIdx = int(fitContainer.userIndices[evIdx])
        candItems = fitContainer.candidateIndices[evIdx]
        evClicks = fitContainer.clickedLabels[evIdx]

        for pos in range(config.rowsPerEvent):
            iIdx = int(candItems[pos])
            key = (uIdx, iIdx)

            curImp = pairImpressions.get(key, 0)
            if curImp < capInt:
                pairImpressions[key] = curImp + 1
            if evClicks[pos] == 1:
                pairClicks[key] = pairClicks.get(key, 0) + 1

    for evIdx in range(fitContainer.numEvents):
        uIdx = int(fitContainer.userIndices[evIdx])
        hLen = int(fitContainer.historyLengths[evIdx])
        evHist = fitContainer.historyItems[evIdx]
        for hPos in range(hLen):
            iIdx = int(evHist[hPos])
            if iIdx >= 0:
                key = (uIdx, iIdx)
                pairClicks[key] = pairClicks.get(key, 0) + 1

    posRows = np.fromiter((k[0] for k in pairClicks.keys()), dtype=np.int32, count=len(pairClicks))
    posCols = np.fromiter((k[1] for k in pairClicks.keys()), dtype=np.int32, count=len(pairClicks))
    posCounts = np.fromiter(pairClicks.values(), dtype=np.float32, count=len(pairClicks))
    posVals = 1.0 + config.repeatDamping * np.log(posCounts)

    impRows = np.fromiter((k[0] for k in pairImpressions.keys()), dtype=np.int32, count=len(pairImpressions))
    impCols = np.fromiter((k[1] for k in pairImpressions.keys()), dtype=np.int32, count=len(pairImpressions))
    impVals = np.fromiter(pairImpressions.values(), dtype=np.float32, count=len(pairImpressions))

    matrixShape = (totalUsers, totalItems)
    posMatrix = sparse.csr_matrix((posVals, (posRows, posCols)), shape=matrixShape, dtype=np.float32)
    impMatrix = sparse.csr_matrix((impVals, (impRows, impCols)), shape=matrixShape, dtype=np.float32)
    return posMatrix, impMatrix


def fitLatentSvdModel(
    posMatrix: sparse.csr_matrix,
    impMatrix: sparse.csr_matrix,
    config: SasrecPipelineConfig
) -> LatentSvdModel:
    """
    Fits Exposure-Corrected Truncated SVD.
    """
    netMatrix = posMatrix - impMatrix.multiply(config.svdImpressionWeight)
    netMatrix = netMatrix.tocsc()

    userDeg = np.array(posMatrix.sum(axis=1)).ravel() + config.userPrior
    itemDeg = np.array(posMatrix.sum(axis=0)).ravel() + config.itemPrior

    normMatrix = netMatrix.multiply(1.0 / np.sqrt(userDeg[:, None]))
    normMatrix = normMatrix.multiply(1.0 / np.sqrt(itemDeg[None, :])).tocsr()

    uVecs, sVals, vtVecs = svds(normMatrix, k=config.numComponents, random_state=42)
    sortIdx = np.argsort(-sVals)
    uVecs = uVecs[:, sortIdx]
    sVals = sVals[sortIdx]
    vtVecs = vtVecs[sortIdx, :]

    itemEmbeddings = (vtVecs.T * np.sqrt(sVals)).copy()
    itemNorms = np.linalg.norm(itemEmbeddings, axis=1, keepdims=True)
    itemNorms[itemNorms == 0] = 1.0
    itemEmbeddings /= itemNorms

    userDirect = (uVecs * np.sqrt(sVals)).copy()
    userNorms = np.linalg.norm(userDirect, axis=1, keepdims=True)
    userNorms[userNorms == 0] = 1.0
    userDirect /= userNorms

    foldNet = posMatrix - impMatrix.multiply(config.foldImpressionWeight)
    userFolded = foldNet.dot(itemEmbeddings)
    foldNorms = np.linalg.norm(userFolded, axis=1, keepdims=True)
    foldNorms[foldNorms == 0] = 1.0
    userFolded /= foldNorms

    return LatentSvdModel(
        userDirect=userDirect.astype(np.float32),
        userFolded=userFolded.astype(np.float32),
        itemVectors=itemEmbeddings.astype(np.float32),
        itemDegrees=itemDeg.astype(np.float32)
    )


def computeCandidateCosineScores(
    latentModel: LatentSvdModel,
    container: EventContainer,
    config: SasrecPipelineConfig
) -> np.ndarray:
    """
    Computes unit-normalized blended SVD cosine similarity scores.
    """
    uDir = latentModel.userDirect[container.userIndices]
    uFold = latentModel.userFolded[container.userIndices]
    uBlended = (1.0 - config.foldBlend) * uDir + config.foldBlend * uFold
    uNorms = np.linalg.norm(uBlended, axis=1, keepdims=True)
    uNorms[uNorms == 0] = 1.0
    uBlended = uBlended / uNorms

    candVecs = latentModel.itemVectors[container.candidateIndices]
    scores = np.einsum("nk,nck->nc", uBlended, candVecs)
    return scores.astype(np.float32)


def extractIntegratedFeatureMatrix(
    container: EventContainer,
    latentModel: LatentSvdModel,
    svdCosineScores: np.ndarray,
    sasrecScores: Optional[np.ndarray],
    sasrecRanks: Optional[np.ndarray],
    sasrecSoftmax: Optional[np.ndarray],
    config: SasrecPipelineConfig
) -> np.ndarray:
    """
    Integrates 17 baseline SVD + choice competition features with 5 SASRec sequential features:
      Baseline Features (0..16):
        - SVD cosine similarity
        - SVD choice softmax (tau=0.15)
        - SVD margin from slate mean
        - SVD margin from slate max
        - SVD intra-slate rank order (1..10)
        - History repeat indicator (0/1)
        - Positional history recency score
        - Log item popularity prior
        - 9 Latent SVD coordinate cross-products (u_k * v_k)
      SASRec Transfer Features (17..21):
        - Raw SASRec preference score
        - SASRec margin from slate mean
        - SASRec margin from slate max
        - SASRec intra-slate rank order
        - SASRec choice softmax probability
    """
    numEvents = container.numEvents
    totalRows = numEvents * config.rowsPerEvent
    includeSasrec = sasrecScores is not None
    extraDim = 5 if includeSasrec else 0
    totalDim = 8 + config.numComponents + extraDim

    features = np.empty((totalRows, totalDim), dtype=np.float32)
    tau = config.choiceTemperature
    itemDeg = latentModel.itemDegrees

    for evIdx in range(numEvents):
        uIdx = int(container.userIndices[evIdx])
        uDir = latentModel.userDirect[uIdx]
        uFold = latentModel.userFolded[uIdx]
        uBlended = (1.0 - config.foldBlend) * uDir + config.foldBlend * uFold
        uNorm = float(np.linalg.norm(uBlended))
        if uNorm > 0.0:
            uBlended = uBlended / uNorm

        evScores = svdCosineScores[evIdx]
        evMean = float(np.mean(evScores))
        maxScore = float(np.max(evScores))

        expScores = np.exp((evScores - maxScore) / tau)
        choiceSoftmax = expScores / np.sum(expScores)

        rankOrder = np.empty(config.rowsPerEvent, dtype=np.float32)
        sortedPositions = np.argsort(-evScores)
        rankOrder[sortedPositions] = np.arange(1, config.rowsPerEvent + 1, dtype=np.float32)

        hLen = int(container.historyLengths[evIdx])
        histList = container.historyItems[evIdx, :hLen].tolist() if hLen > 0 else []
        histSet = set(histList)

        candItems = container.candidateIndices[evIdx]
        candVecs = latentModel.itemVectors[candItems]

        if includeSasrec:
            evSasScores = sasrecScores[evIdx]
            evSasMean = float(np.mean(evSasScores))
            evSasMax = float(np.max(evSasScores))
            evSasRanks = sasrecRanks[evIdx]
            evSasSoftmax = sasrecSoftmax[evIdx]

        for pos in range(config.rowsPerEvent):
            rowIdx = evIdx * config.rowsPerEvent + pos
            iIdx = int(candItems[pos])
            isRepeat = 1.0 if (iIdx in histSet) else 0.0

            recencyScore = 0.0
            if isRepeat:
                lastPos = len(histList) - 1 - histList[::-1].index(iIdx)
                recencyScore = 1.0 / (1.0 + (len(histList) - 1 - lastPos))

            # Baseline SVD + Choice Features
            features[rowIdx, 0] = evScores[pos]
            features[rowIdx, 1] = choiceSoftmax[pos]
            features[rowIdx, 2] = evScores[pos] - evMean
            features[rowIdx, 3] = evScores[pos] - maxScore
            features[rowIdx, 4] = rankOrder[pos]
            features[rowIdx, 5] = isRepeat
            features[rowIdx, 6] = recencyScore
            features[rowIdx, 7] = math.log1p(float(itemDeg[iIdx]))
            features[rowIdx, 8:8 + config.numComponents] = candVecs[pos] * uBlended

            # Transfer-Learned SASRec Sequential Features
            if includeSasrec:
                offset = 8 + config.numComponents
                features[rowIdx, offset] = evSasScores[pos]
                features[rowIdx, offset + 1] = evSasScores[pos] - evSasMean
                features[rowIdx, offset + 2] = evSasScores[pos] - evSasMax
                features[rowIdx, offset + 3] = evSasRanks[pos]
                features[rowIdx, offset + 4] = evSasSoftmax[pos]

    return features


def auditSubmissionFile(submissionPath: Path, evaluationCsvPath: Path) -> bool:
    """
    Audits the generated submission file against the 5 criteria in INSTRUCTIONS.md.
    """
    print(f"Auditing submission file: {submissionPath.name} ...")
    if not submissionPath.exists():
        print(f"FAILED: {submissionPath} does not exist.")
        return False

    with open(submissionPath, "r", encoding="utf-8") as fileHandle:
        lines = [line.strip() for line in fileHandle if line.strip()]

    if not lines:
        print("FAILED: Submission file is empty.")
        return False

    header = lines[0]
    expectedHeader = "rowid,predicted_probability"
    if header != expectedHeader:
        print(f"FAILED: Header '{header}' does not match expected '{expectedHeader}'.")
        return False

    rowCount = len(lines) - 1
    expectedRowCount = 529390
    if rowCount != expectedRowCount:
        print(f"FAILED: Row count {rowCount:,} does not match expected {expectedRowCount:,}.")
        return False

    evalRowIds = set(pl.read_csv(evaluationCsvPath, columns=["rowid"])["rowid"].to_list())
    submittedRowIds = set()

    for lineIdx, line in enumerate(lines[1:]):
        parts = line.split(",")
        if len(parts) != 2:
            print(f"FAILED: Line {lineIdx + 2} has invalid column count.")
            return False
        rowId, probStr = parts[0], parts[1]
        try:
            prob = float(probStr)
            if math.isnan(prob) or math.isinf(prob):
                print(f"FAILED: Non-finite probability at line {lineIdx + 2}.")
                return False
            if prob < 0.0 or prob > 1.0:
                print(f"FAILED: Probability {prob} outside [0, 1] at line {lineIdx + 2}.")
                return False
        except ValueError:
            print(f"FAILED: Cannot parse probability '{probStr}' at line {lineIdx + 2}.")
            return False
        submittedRowIds.add(rowId)

    if submittedRowIds != evalRowIds:
        print("FAILED: Submitted row IDs do not match evaluation row IDs exactly.")
        return False

    print(f"SUCCESS: All 5 INSTRUCTIONS.md checks PASSED ({rowCount:,} valid predictions in [0, 1]).")
    return True


def savePipelineCheckpoint(
    checkpointPath: Path,
    sasrecModel: SasrecModel,
    encoder: CategoricalIdEncoder,
    config: SasrecPipelineConfig
) -> None:
    """
    Saves SASRec weights, categorical encoder mappings, and config to disk.
    """
    checkpointData = {
        "sasrecStateDict": sasrecModel.state_dict(),
        "encoder": encoder.toDict(),
        "config": asdict(config)
    }
    checkpointPath.parent.mkdir(parents=True, exist_ok=True)
    torch.save(checkpointData, checkpointPath)
    print(f"Saved pipeline checkpoint to: {checkpointPath}")


def loadPipelineCheckpoint(
    checkpointPath: Path,
    device: torch.device
) -> Tuple[SasrecModel, CategoricalIdEncoder, SasrecPipelineConfig]:
    """
    Loads SASRec weights, categorical encoder mappings, and config from disk.
    """
    print(f"Loading checkpoint from: {checkpointPath} ...")
    checkpointData = torch.load(checkpointPath, map_location=device, weights_only=False)
    encoder = CategoricalIdEncoder()
    encoder.fromDict(checkpointData["encoder"])

    configDict = checkpointData["config"]
    config = SasrecPipelineConfig(**configDict)

    model = SasrecModel(
        numItems=encoder.numItems,
        maxHistory=config.maxHistory,
        embeddingDim=config.embeddingDim,
        numHeads=config.numHeads,
        numLayers=config.numLayers,
        dropoutRate=config.dropoutRate
    ).to(device)
    model.load_state_dict(checkpointData["sasrecStateDict"])
    return model, encoder, config


def runSasrecTransferPipeline(
    trainCsvPath: Path,
    evaluationCsvPath: Path,
    outputSubmissionPath: Path,
    checkpointPath: Optional[Path] = None,
    loadCheckpointPath: Optional[Path] = None,
    sampleEvents: int = 80000,
    deviceChoice: str = "auto"
) -> None:
    """
    Executes the complete SASRec transfer-learning recommendation pipeline:
      1. Chronological ingestion & leakage-free split
      2. Exposure-corrected SVD factorization
      3. SASRec self-supervised pretraining on histories
      4. SASRec fine-tuning on candidate slates
      5. Extraction of user sequence embeddings & candidate scores
      6. Integration with SVD + HistGBDT
      7. Validation comparison: SASRec Alone vs Baseline vs Combined
      8. Evaluation scoring & INSTRUCTIONS.md verified submission
    """
    if deviceChoice == "mps" and torch.backends.mps.is_available():
        device = torch.device("mps")
    elif deviceChoice == "cuda" and torch.cuda.is_available():
        device = torch.device("cuda")
    elif deviceChoice == "auto":
        device = torch.device("mps" if torch.backends.mps.is_available() else "cuda" if torch.cuda.is_available() else "cpu")
    else:
        device = torch.device("cpu")
    print(f"Hardware execution device: {device}")

    config = SasrecPipelineConfig()
    encoder = CategoricalIdEncoder()

    if loadCheckpointPath and loadCheckpointPath.exists():
        sasrecModel, encoder, config = loadPipelineCheckpoint(loadCheckpointPath, device)
    else:
        print(f"Scanning {evaluationCsvPath.name} vocabulary...")
        evalFrame = pl.read_csv(evaluationCsvPath, columns=["user_id", "item_id", "rowid", "timestamp", "history_item_ids"])
        for u in evalFrame["user_id"]:
            encoder.encodeUser(u)
        for it in evalFrame["item_id"]:
            encoder.encodeItem(it)
        for hStr in evalFrame["history_item_ids"].gather_every(config.rowsPerEvent):
            if hStr and hStr != "[]":
                for histIt in json.loads(hStr):
                    encoder.encodeItem(histIt)

        sasrecModel = SasrecModel(
            numItems=encoder.numItems,
            maxHistory=config.maxHistory,
            embeddingDim=config.embeddingDim,
            numHeads=config.numHeads,
            numLayers=config.numLayers,
            dropoutRate=config.dropoutRate
        ).to(device)

    fitContainer, valContainer = loadChronologicalData(trainCsvPath, encoder, config, numSampleEvents=sampleEvents)
    valLabels = valContainer.clickedLabels.ravel()

    print("\n=======================================================")
    print("STEP 1: Exposure-Corrected Latent SVD Factorization")
    print("=======================================================")
    posMatrix, impMatrix = buildInteractionMatrices(fitContainer, encoder.numUsers, encoder.numItems, config)
    latentModel = fitLatentSvdModel(posMatrix, impMatrix, config)

    fitSvdCosine = computeCandidateCosineScores(latentModel, fitContainer, config)
    valSvdCosine = computeCandidateCosineScores(latentModel, valContainer, config)
    stageOneSvdAuc = float(roc_auc_score(valLabels, valSvdCosine.ravel()))
    print(f"Stage 1 Exposure-Corrected SVD Validation ROC AUC: {stageOneSvdAuc:.5f}")

    if not (loadCheckpointPath and loadCheckpointPath.exists()):
        print("\n=======================================================")
        print("STEP 2: SASRec Pretraining & Fine-Tuning Transfer Stages")
        print("=======================================================")
        pretrainSasrec(sasrecModel, fitContainer, config, device)
        finetuneSasrec(sasrecModel, fitContainer, config, device)

        if checkpointPath:
            savePipelineCheckpoint(checkpointPath, sasrecModel, encoder, config)

    print("\n=======================================================")
    print("STEP 3: SASRec Sequence Embeddings & Feature Inference")
    print("=======================================================")
    fitSasScores, fitSasRanks, fitSasSoftmax = inferSasrecScores(sasrecModel, fitContainer, config, device)
    valSasScores, valSasRanks, valSasSoftmax = inferSasrecScores(sasrecModel, valContainer, config, device)

    sasrecAloneAuc = float(roc_auc_score(valLabels, valSasScores.ravel()))
    print(f"SASRec Alone Standalone Validation ROC AUC:        {sasrecAloneAuc:.5f}")

    print("\n=======================================================")
    print("STEP 4: Global ROC AUC Benchmark Comparison")
    print("=======================================================")

    # Model A: Baseline SVD + Choice Features GBDT
    print("Fitting Model A: Existing Baseline (SVD + Choice GBDT)...")
    xFitBaseline = extractIntegratedFeatureMatrix(fitContainer, latentModel, fitSvdCosine, None, None, None, config)
    xValBaseline = extractIntegratedFeatureMatrix(valContainer, latentModel, valSvdCosine, None, None, None, config)
    yFit = fitContainer.clickedLabels.ravel()
    yVal = valContainer.clickedLabels.ravel()

    baselineClassifier = HistGradientBoostingClassifier(
        max_iter=config.maxIter,
        learning_rate=config.gbdtLearningRate,
        min_samples_leaf=config.minSamplesLeaf,
        random_state=42
    )
    baselineClassifier.fit(xFitBaseline, yFit)
    valProbsBaseline = baselineClassifier.predict_proba(xValBaseline)[:, 1]
    normValCosine = (valSvdCosine.ravel() * 0.5) + 0.5
    calibratedBaselineProbs = (config.blendWeightGbdt * valProbsBaseline) + ((1.0 - config.blendWeightGbdt) * normValCosine)
    baselineAuc = float(roc_auc_score(yVal, calibratedBaselineProbs))

    # Model B: Combined SVD + SASRec + Choice Features GBDT
    print("Fitting Model B: Combined Transfer Pipeline (SVD + SASRec + Choice GBDT)...")
    xFitCombined = extractIntegratedFeatureMatrix(
        fitContainer, latentModel, fitSvdCosine, fitSasScores, fitSasRanks, fitSasSoftmax, config
    )
    xValCombined = extractIntegratedFeatureMatrix(
        valContainer, latentModel, valSvdCosine, valSasScores, valSasRanks, valSasSoftmax, config
    )

    combinedClassifier = HistGradientBoostingClassifier(
        max_iter=config.maxIter,
        learning_rate=config.gbdtLearningRate,
        min_samples_leaf=config.minSamplesLeaf,
        random_state=42
    )
    combinedClassifier.fit(xFitCombined, yFit)
    valProbsCombined = combinedClassifier.predict_proba(xValCombined)[:, 1]
    calibratedCombinedProbs = (config.blendWeightGbdt * valProbsCombined) + ((1.0 - config.blendWeightGbdt) * normValCosine)
    combinedAuc = float(roc_auc_score(yVal, calibratedCombinedProbs))

    liftOverBaseline = combinedAuc - baselineAuc

    print("\n=======================================================")
    print("THREE-WAY MODEL BENCHMARK RESULTS (Global ROC AUC):")
    print("=======================================================")
    print(f"  1. SASRec Alone (Sequential Transformer):      {sasrecAloneAuc:.5f}")
    print(f"  2. Existing Baseline (SVD + Choice GBDT):       {baselineAuc:.5f}")
    print(f"  3. Combined Transfer Pipeline (SVD + SASRec):   {combinedAuc:.5f}")
    print(f"  Lift of Combined Model over Baseline:           {liftOverBaseline:+.5f} ({'+' if liftOverBaseline >= 0 else ''}{liftOverBaseline * 100:.3f}% AUC points)")

    # Select winning model for final submission
    bestClassifier = combinedClassifier if combinedAuc >= baselineAuc else baselineClassifier
    finalValProbs = calibratedCombinedProbs if combinedAuc >= baselineAuc else calibratedBaselineProbs
    bestModelName = "Combined SASRec + SVD" if combinedAuc >= baselineAuc else "Baseline SVD"
    print(f"\nWinning Model Selected for Submission: '{bestModelName}'")

    defaultAccuracy = float(accuracy_score(yVal, (finalValProbs >= 0.50).astype(int)))
    fpr, tpr, thresh = roc_curve(yVal, finalValProbs)
    bestThresh = float(thresh[np.argmax(tpr - fpr)])
    optimalAccuracy = float(accuracy_score(yVal, (finalValProbs >= bestThresh).astype(int)))

    # Slate-level Top-K recommendation accuracy
    valPreds2d = finalValProbs.reshape(valContainer.numEvents, config.rowsPerEvent)
    top1Hits = 0
    top3Hits = 0
    totalEventsWithClick = 0
    for evIdx in range(valContainer.numEvents):
        clickPos = np.where(valContainer.clickedLabels[evIdx] == 1)[0]
        if len(clickPos) > 0:
            targetPos = clickPos[0]
            rankedIndices = np.argsort(-valPreds2d[evIdx])
            if rankedIndices[0] == targetPos:
                top1Hits += 1
            if targetPos in rankedIndices[:3]:
                top3Hits += 1
            totalEventsWithClick += 1

    top1Acc = top1Hits / totalEventsWithClick if totalEventsWithClick > 0 else 0.0
    top3Acc = top3Hits / totalEventsWithClick if totalEventsWithClick > 0 else 0.0

    print(f"Default Binary Accuracy:           {defaultAccuracy * 100:.2f}%")
    print(f"Optimal Binary Accuracy:           {optimalAccuracy * 100:.2f}% (cutoff={bestThresh:.4f})")
    print(f"Top-1 Slate Recommendation Acc:    {top1Acc * 100:.2f}%")
    print(f"Top-3 Slate Recommendation Acc:    {top3Acc * 100:.2f}%")

    print("\n=======================================================")
    print("STEP 5: Scoring evaluation.csv & Writing Submission")
    print("=======================================================")

    evalFrame = pl.read_csv(evaluationCsvPath, columns=["user_id", "item_id", "rowid", "timestamp", "history_item_ids"])
    evalNumEvents = len(evalFrame) // config.rowsPerEvent
    evalUsers = np.array([encoder.encodeUser(u) for u in evalFrame["user_id"].to_list()[::config.rowsPerEvent]], dtype=np.int32)
    evalCandidates = np.array([encoder.encodeItem(it) for it in evalFrame["item_id"].to_list()], dtype=np.int32).reshape(evalNumEvents, config.rowsPerEvent)
    evalRowIds = evalFrame["rowid"].to_numpy().reshape(evalNumEvents, config.rowsPerEvent)
    evalHistStrings = evalFrame["history_item_ids"].to_list()[::config.rowsPerEvent]

    evalHistoryItems = np.full((evalNumEvents, config.maxHistory), -1, dtype=np.int32)
    evalHistoryLengths = np.zeros(evalNumEvents, dtype=np.int16)
    for evIdx, hStr in enumerate(evalHistStrings):
        if hStr and hStr != "[]":
            parsed = json.loads(hStr)[-config.maxHistory:]
            evalHistoryLengths[evIdx] = len(parsed)
            for posIdx, itemStr in enumerate(parsed):
                evalHistoryItems[evIdx, posIdx] = encoder.encodeItem(itemStr)

    evalContainer = EventContainer(
        numEvents=evalNumEvents,
        userIndices=evalUsers,
        candidateIndices=evalCandidates,
        timestamps=np.zeros(evalNumEvents, dtype=np.int64),
        clickedLabels=np.zeros((evalNumEvents, config.rowsPerEvent), dtype=np.int8),
        rowIds=evalRowIds,
        historyItems=evalHistoryItems,
        historyLengths=evalHistoryLengths
    )

    evalSvdCosine = computeCandidateCosineScores(latentModel, evalContainer, config)
    if combinedAuc >= baselineAuc:
        evalSasScores, evalSasRanks, evalSasSoftmax = inferSasrecScores(sasrecModel, evalContainer, config, device)
        xEval = extractIntegratedFeatureMatrix(
            evalContainer, latentModel, evalSvdCosine, evalSasScores, evalSasRanks, evalSasSoftmax, config
        )
    else:
        xEval = extractIntegratedFeatureMatrix(evalContainer, latentModel, evalSvdCosine, None, None, None, config)

    evalProbsGbdt = bestClassifier.predict_proba(xEval)[:, 1]
    normEvalCosine = (evalSvdCosine.ravel() * 0.5) + 0.5
    finalEvalProbs = (config.blendWeightGbdt * evalProbsGbdt) + ((1.0 - config.blendWeightGbdt) * normEvalCosine)
    finalEvalProbs = np.clip(finalEvalProbs, 0.000001, 0.999999)

    outputSubmissionPath.parent.mkdir(parents=True, exist_ok=True)
    flatRowIds = evalContainer.rowIds.ravel()
    with open(outputSubmissionPath, "w", newline="", encoding="utf-8") as outHandle:
        writer = csv.writer(outHandle)
        writer.writerow(["rowid", "predicted_probability"])
        for rId, prob in zip(flatRowIds, finalEvalProbs):
            writer.writerow([rId, f"{prob:.6f}"])

    print(f"Submission written to: {outputSubmissionPath}")
    auditSubmissionFile(outputSubmissionPath, evaluationCsvPath)


def main():
    projectRoot = Path(__file__).resolve().parents[2]
    parser = argparse.ArgumentParser(description="SASRec Transfer Learning Pipeline")
    parser.add_argument("--train", default=str(projectRoot / "data" / "train.csv"), help="Path to train.csv")
    parser.add_argument("--evaluation", default=str(projectRoot / "data" / "evaluation.csv"), help="Path to evaluation.csv")
    parser.add_argument("--out", default="sasrecTransferSubmission.csv", help="Output submission CSV path")
    parser.add_argument("--saveCheckpoint", default=None, help="Optional path to save model checkpoint")
    parser.add_argument("--loadCheckpoint", default=None, help="Optional path to load existing checkpoint")
    parser.add_argument("--sampleEvents", type=int, default=80000, help="Number of sample events")
    parser.add_argument("--device", default="auto", choices=["auto", "mps", "cuda", "cpu"], help="Hardware device")
    args = parser.parse_args()

    trainPath = Path(args.train).resolve()
    evalPath = Path(args.evaluation).resolve()
    outPath = (Path(__file__).resolve().parent / args.out).resolve() if not Path(args.out).is_absolute() else Path(args.out)
    saveCheckpointPath = Path(args.saveCheckpoint).resolve() if args.saveCheckpoint else None
    loadCheckpointPath = Path(args.loadCheckpoint).resolve() if args.loadCheckpoint else None

    runSasrecTransferPipeline(
        trainCsvPath=trainPath,
        evaluationCsvPath=evalPath,
        outputSubmissionPath=outPath,
        checkpointPath=saveCheckpointPath,
        loadCheckpointPath=loadCheckpointPath,
        sampleEvents=args.sampleEvents,
        deviceChoice=args.device
    )


if __name__ == "__main__":
    main()
