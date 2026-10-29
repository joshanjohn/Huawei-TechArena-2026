"""
GPU-Accelerated Slate Choice and Propensity Neural Networks for mfOofEventLevelBlendV4.
Utilizes Apple Silicon GPU via PyTorch Metal Performance Shaders (device = 'mps').
Implements intra-slate cross-candidate multi-head attention, choice-likelihood optimization,
and slate-level event propensity modeling to maximize deep learning diversity alongside GBDT.
Strictly adheres to zero-underscore naming convention.
"""

import time
from typing import Tuple

import numpy as np
import polars as pl
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

from commonConfig import ExecutionTimer, defaultSeed


def resolveComputeDevice() -> torch.device:
    """Detects and returns the MacBook Apple Silicon GPU device if available, otherwise CPU."""
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


class SlateTransformerBlock(nn.Module):
    """
    Intra-slate Transformer Block operating across candidate items within each slate on GPU.
    Captures competitive candidate interactions using multi-head self-attention and GELU MLP.
    """

    def __init__(self, hiddenDimension: int = 128, numHeads: int = 4, dropoutRate: float = 0.05):
        super().__init__()
        self.multiheadAttention = nn.MultiheadAttention(
            embed_dim=hiddenDimension,
            num_heads=numHeads,
            batch_first=True,
            dropout=dropoutRate,
        )
        self.normBeforeMlp = nn.LayerNorm(hiddenDimension)
        self.feedForward = nn.Sequential(
            nn.Linear(hiddenDimension, hiddenDimension * 2),
            nn.GELU(),
            nn.Dropout(dropoutRate),
            nn.Linear(hiddenDimension * 2, hiddenDimension),
        )
        self.normAfterMlp = nn.LayerNorm(hiddenDimension)

    def forward(self, slateEmbeddings: torch.Tensor) -> torch.Tensor:
        attentionOutput, _ = self.multiheadAttention(
            slateEmbeddings, slateEmbeddings, slateEmbeddings
        )
        intermediate = self.normBeforeMlp(slateEmbeddings + attentionOutput)
        mlpOutput = self.feedForward(intermediate)
        return self.normAfterMlp(intermediate + mlpOutput)


class GpuSlateTransformer(nn.Module):
    """
    Dual-layer GPU Slate Choice Transformer Architecture with Position Encodings:
      1. Candidate feature embedding projection + LayerNorm + GELU.
      2. Slate position-aware embedding (0 to 9) to model candidate position bias.
      3. 2 Sequential SlateTransformerBlocks with 4 attention heads each.
      4. Candidate utility scoring head.
    """

    def __init__(self, inputDimension: int, hiddenDimension: int = 128):
        super().__init__()
        self.featureProjector = nn.Sequential(
            nn.Linear(inputDimension, hiddenDimension),
            nn.LayerNorm(hiddenDimension),
            nn.GELU(),
            nn.Dropout(0.10),
            nn.Linear(hiddenDimension, hiddenDimension),
            nn.LayerNorm(hiddenDimension),
            nn.GELU(),
        )
        self.positionEmbedding = nn.Embedding(10, hiddenDimension)
        self.transformerBlock1 = SlateTransformerBlock(hiddenDimension, numHeads=4, dropoutRate=0.05)
        self.transformerBlock2 = SlateTransformerBlock(hiddenDimension, numHeads=4, dropoutRate=0.05)
        self.utilityHead = nn.Sequential(
            nn.Linear(hiddenDimension, 64),
            nn.GELU(),
            nn.Linear(64, 1),
        )

    def forward(self, slateFeatures: torch.Tensor) -> torch.Tensor:
        batchSize, slateLength, _ = slateFeatures.shape
        embeddings = self.featureProjector(slateFeatures)
        positions = torch.arange(slateLength, device=slateFeatures.device).unsqueeze(0).expand(batchSize, -1)
        embeddings = embeddings + self.positionEmbedding(positions)
        context1 = self.transformerBlock1(embeddings)
        context2 = self.transformerBlock2(context1)
        logits = self.utilityHead(context2).squeeze(-1)
        return logits


class GpuEventPropensityNet(nn.Module):
    """
    GPU Slate-Level Event Propensity Neural Network:
    Takes intra-slate candidate embeddings, performs symmetric pooling (mean + max),
    and outputs the calibrated slate click probability P(any candidate clicked).
    """

    def __init__(self, inputDimension: int, hiddenDimension: int = 128):
        super().__init__()
        self.candidateEncoder = nn.Sequential(
            nn.Linear(inputDimension, hiddenDimension),
            nn.LayerNorm(hiddenDimension),
            nn.GELU(),
            nn.Dropout(0.10),
        )
        self.eventHead = nn.Sequential(
            nn.Linear(hiddenDimension * 2, 64),
            nn.GELU(),
            nn.Dropout(0.10),
            nn.Linear(64, 1),
        )

    def forward(self, slateFeatures: torch.Tensor) -> torch.Tensor:
        encoded = self.candidateEncoder(slateFeatures)
        meanPooled = torch.mean(encoded, dim=1)
        maxPooled, _ = torch.max(encoded, dim=1)
        pooled = torch.cat([meanPooled, maxPooled], dim=-1)
        eventLogits = self.eventHead(pooled).squeeze(-1)
        return eventLogits


class PairwiseSlateAucLoss(nn.Module):
    """
    Pairwise convex surrogate for ROC AUC over recommendation slates.
    Directly maximizes the probability that clicked items score higher than unclicked items.
    """

    def forward(self, logits: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
        posMask = labels > 0.5
        negMask = labels < 0.5
        diff = logits.unsqueeze(2) - logits.unsqueeze(1)
        pairMask = posMask.unsqueeze(2) & negMask.unsqueeze(1)
        if pairMask.sum() == 0:
            return torch.tensor(0.0, device=logits.device, requires_grad=True)
        pairwiseLoss = torch.log1p(torch.exp(-diff))
        return (pairwiseLoss * pairMask.float()).sum() / (pairMask.float().sum() + 1e-6)


def trainAndPredictGpuSlateModels(
    fitFrame: pl.DataFrame,
    holdoutFrame: pl.DataFrame,
    featureCols: list,
    epochs: int = 4,
    batchSize: int = 2048,
    learningRate: float = 2e-3,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Trains the GPU Slate Transformer with Pairwise Slate AUC Loss and GPU Event Propensity Network.
    Returns:
      1. Holdout candidate click probabilities (N * 10,)
      2. Holdout slate event propensity probabilities (N,)
    """
    device = resolveComputeDevice()
    print(f"[GPU Slate Pipeline V9] Utilizing MacBook Apple Silicon device: {device}")

    fitSorted = fitFrame.sort("event_idx", "item")
    holdoutSorted = holdoutFrame.sort("event_idx", "item")

    fitMatrix = fitSorted.select(featureCols).to_numpy().astype(np.float32)
    holdMatrix = holdoutSorted.select(featureCols).to_numpy().astype(np.float32)

    colMeans = np.nanmean(fitMatrix, axis=0, keepdims=True)
    colStds = np.nanstd(fitMatrix, axis=0, keepdims=True) + 1e-6

    fitNormalized = np.nan_to_num((fitMatrix - colMeans) / colStds, nan=0.0)
    holdNormalized = np.nan_to_num((holdMatrix - colMeans) / colStds, nan=0.0)

    numFitEvents = fitSorted.height // 10
    numHoldEvents = holdoutSorted.height // 10

    fitSlates = fitNormalized.reshape(numFitEvents, 10, -1)
    holdSlates = holdNormalized.reshape(numHoldEvents, 10, -1)

    fitLabels = fitSorted["clicked"].to_numpy().reshape(numFitEvents, 10).astype(np.float32)
    fitEventLabels = (fitLabels.sum(axis=1) > 0.0).astype(np.float32)

    tensorX = torch.from_numpy(fitSlates)
    tensorY = torch.from_numpy(fitLabels)
    tensorEvY = torch.from_numpy(fitEventLabels)
    dataset = TensorDataset(tensorX, tensorY, tensorEvY)
    dataloader = DataLoader(dataset, batch_size=batchSize, shuffle=True, drop_last=False)

    torch.manual_seed(defaultSeed)
    if device.type == "mps":
        torch.mps.manual_seed(defaultSeed)

    # 1. Train Dual-Layer Slate Transformer
    transformerModel = GpuSlateTransformer(inputDimension=len(featureCols), hiddenDimension=128).to(device)
    propensityModel = GpuEventPropensityNet(inputDimension=len(featureCols), hiddenDimension=128).to(device)

    optTransformer = torch.optim.AdamW(transformerModel.parameters(), lr=learningRate, weight_decay=1e-4)
    optPropensity = torch.optim.AdamW(propensityModel.parameters(), lr=learningRate, weight_decay=1e-4)

    schedTransformer = torch.optim.lr_scheduler.CosineAnnealingLR(optTransformer, T_max=epochs)
    schedPropensity = torch.optim.lr_scheduler.CosineAnnealingLR(optPropensity, T_max=epochs)

    bceLoss = nn.BCEWithLogitsLoss()
    pairwiseLoss = PairwiseSlateAucLoss()

    startTime = time.time()
    for epoch in range(epochs):
        transformerModel.train()
        propensityModel.train()
        totalLossTrans = 0.0
        totalLossProp = 0.0
        batches = 0

        for batchX, batchY, batchEvY in dataloader:
            batchX = batchX.to(device)
            batchY = batchY.to(device)
            batchEvY = batchEvY.to(device)

            # Step 1: Train Slate Transformer with Joint BCE + Pairwise Slate AUC + Softmax Choice Loss
            optTransformer.zero_grad()
            logits = transformerModel(batchX)
            lossBce = bceLoss(logits, batchY)
            lossChoice = -torch.sum(batchY * torch.log_softmax(logits, dim=1)) / (torch.sum(batchY) + 1e-6)
            lossPair = pairwiseLoss(logits, batchY)
            lossTrans = 0.50 * lossBce + 0.35 * lossPair + 0.15 * lossChoice
            lossTrans.backward()
            optTransformer.step()

            # Step 2: Train Event Propensity Net
            optPropensity.zero_grad()
            evLogits = propensityModel(batchX)
            lossProp = bceLoss(evLogits, batchEvY)
            lossProp.backward()
            optPropensity.step()

            totalLossTrans += float(lossTrans.item())
            totalLossProp += float(lossProp.item())
            batches += 1

        schedTransformer.step()
        schedPropensity.step()

        if device.type == "mps":
            torch.mps.synchronize()

        avgTrans = totalLossTrans / max(batches, 1)
        avgProp = totalLossProp / max(batches, 1)
        print(f"  GPU Epoch [{epoch + 1}/{epochs}] - TransLoss: {avgTrans:.4f}, PropLoss: {avgProp:.4f} ({time.time() - startTime:.1f}s)")

    # 2. Inference on holdout slates
    transformerModel.eval()
    propensityModel.eval()

    holdoutCandidatePreds = []
    holdoutEventPreds = []

    with torch.no_grad():
        for startIdx in range(0, numHoldEvents, batchSize):
            endIdx = min(startIdx + batchSize, numHoldEvents)
            chunkX = torch.from_numpy(holdSlates[startIdx:endIdx]).to(device)

            chunkCandLogits = transformerModel(chunkX)
            chunkCandProbs = torch.sigmoid(chunkCandLogits)
            holdoutCandidatePreds.append(chunkCandProbs.cpu().numpy())

            chunkEvLogits = propensityModel(chunkX)
            chunkEvProbs = torch.sigmoid(chunkEvLogits)
            holdoutEventPreds.append(chunkEvProbs.cpu().numpy())

    candidateProbabilities = np.concatenate(holdoutCandidatePreds, axis=0).ravel()
    eventProbabilities = np.concatenate(holdoutEventPreds, axis=0).ravel()

    return candidateProbabilities, eventProbabilities

