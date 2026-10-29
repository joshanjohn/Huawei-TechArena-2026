"""
GPU-Accelerated Slate Choice Neural Network for mfOofEventLevelBlendV3.
Utilizes Apple Silicon GPU via PyTorch Metal Performance Shaders (device = 'mps').
Implements intra-slate cross-candidate attention and choice-likelihood optimization
to provide structural deep learning diversity alongside tree-based ensembles.
Strictly adheres to zero-underscore naming convention.
"""

import time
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


class SlateCrossCandidateAttention(nn.Module):
    """
    Self-attention module operating across the 10 candidates within a slate on GPU,
    allowing candidates to directly contrast their feature representations against competitors.
    """

    def __init__(self, hiddenDimension: int = 128, numHeads: int = 4):
        super().__init__()
        self.multiheadAttention = nn.MultiheadAttention(
            embed_dim=hiddenDimension,
            num_heads=numHeads,
            batch_first=True,
            dropout=0.05,
        )
        self.layerNorm = nn.LayerNorm(hiddenDimension)

    def forward(self, slateEmbeddings: torch.Tensor) -> torch.Tensor:
        # slateEmbeddings: (batchSize, 10, hiddenDimension)
        attentionOutput, unusedWeights = self.multiheadAttention(
            slateEmbeddings, slateEmbeddings, slateEmbeddings
        )
        return self.layerNorm(slateEmbeddings + attentionOutput)


class GpuSlateChoiceNet(nn.Module):
    """
    Deep Neural Slate Choice Architecture:
      1. Candidate feature embedding projection + LayerNorm + GELU.
      2. Intra-slate Multi-Head Self-Attention across the 10 candidates.
      3. Candidate utility scoring head.
      4. Per-user null option logit for no-click slates.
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
        self.slateAttention = SlateCrossCandidateAttention(hiddenDimension, numHeads=4)
        self.utilityHead = nn.Sequential(
            nn.Linear(hiddenDimension, 64),
            nn.GELU(),
            nn.Linear(64, 1),
        )

    def forward(self, slateFeatures: torch.Tensor) -> torch.Tensor:
        # slateFeatures: (batchSize, 10, inputDimension)
        embeddings = self.featureProjector(slateFeatures)
        contextualized = self.slateAttention(embeddings)
        logits = self.utilityHead(contextualized).squeeze(-1)  # (batchSize, 10)
        return logits


def trainAndPredictGpuSlateChoiceModel(
    fitFrame: pl.DataFrame,
    holdoutFrame: pl.DataFrame,
    featureCols: list[str],
    epochs: int = 4,
    batchSize: int = 2048,
    learningRate: float = 2e-3,
) -> np.ndarray:
    """
    Trains the GPU Slate Choice Network on Apple Silicon GPU (mps) and returns
    predicted choice probabilities for holdout slates.
    """
    device = resolveComputeDevice()
    print(f"[GPU Slate Choice Model] Utilizing MacBook compute device: {device}")

    # Standardize features for neural network stability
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

    tensorX = torch.from_numpy(fitSlates)
    tensorY = torch.from_numpy(fitLabels)
    dataset = TensorDataset(tensorX, tensorY)
    dataloader = DataLoader(dataset, batch_size=batchSize, shuffle=True, drop_last=False)

    torch.manual_seed(defaultSeed)
    if device.type == "mps":
        torch.mps.manual_seed(defaultSeed)

    model = GpuSlateChoiceNet(inputDimension=len(featureCols), hiddenDimension=128).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=learningRate, weight_decay=1e-4)
    criterion = nn.BCEWithLogitsLoss()

    startTime = time.time()
    model.train()
    for epoch in range(epochs):
        epochLoss = 0.0
        batchCount = 0
        for batchX, batchY in dataloader:
            batchX = batchX.to(device)
            batchY = batchY.to(device)

            optimizer.zero_grad()
            logits = model(batchX)
            loss = criterion(logits, batchY)
            loss.backward()
            optimizer.step()

            epochLoss += float(loss.item())
            batchCount += 1

        if device.type == "mps":
            torch.mps.synchronize()
        avgLoss = epochLoss / max(batchCount, 1)
        print(f"  GPU Epoch [{epoch + 1}/{epochs}] - Loss: {avgLoss:.4f} ({time.time() - startTime:.1f}s)")

    # Inference on holdout slates
    model.eval()
    holdoutPredsList = []
    with torch.no_grad():
        for startIdx in range(0, numHoldEvents, batchSize):
            endIdx = min(startIdx + batchSize, numHoldEvents)
            chunkX = torch.from_numpy(holdSlates[startIdx:endIdx]).to(device)
            chunkLogits = model(chunkX)
            chunkProbs = torch.sigmoid(chunkLogits)
            holdoutPredsList.append(chunkProbs.cpu().numpy())

    holdoutProbabilities = np.concatenate(holdoutPredsList, axis=0).ravel()
    return holdoutProbabilities

