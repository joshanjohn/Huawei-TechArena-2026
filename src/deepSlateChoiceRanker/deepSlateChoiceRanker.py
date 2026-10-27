"""Deep slate choice neural architecture with target-aware attention and joint discrete choice heads.

Models recommendation events as an 11-way discrete choice over 10 slate candidates plus
an explicit no-click alternative, capturing candidate interactions and user sequential context.
"""

from dataclasses import dataclass
from typing import Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as functional

from dataConfig import (
    deepHiddenDimensions,
    latentDimensions,
    maximumHistoryClicks,
    totalCandidatesPerSlate,
    totalItemCount,
    totalUserCount,
)


@dataclass
class DeepSlateChoiceConfig:
    """Hyperparameters for deep slate choice neural network."""
    embeddingDimensions: int = latentDimensions
    hiddenDimensions: int = deepHiddenDimensions
    dropoutRate: float = 0.10
    learningRate: float = 0.003
    weightDecay: float = 0.0001
    batchSize: int = 2048
    epochs: int = 8


class TargetAttentionModule(nn.Module):
    """Computes target-aware attention between candidate items and user history clicks."""

    def __init__(self, embeddingDimensions: int):
        super().__init__()
        self.scalingFactor = embeddingDimensions ** 0.5
        self.queryProjection = nn.Linear(embeddingDimensions, embeddingDimensions, bias=False)
        self.keyProjection = nn.Linear(embeddingDimensions, embeddingDimensions, bias=False)

    def forward(
        self,
        candidateEmbeddings: torch.Tensor,
        historyEmbeddings: torch.Tensor,
        historyMask: torch.Tensor,
    ) -> torch.Tensor:
        """Projects queries and keys to calculate attention weights over valid click histories."""
        queries = self.queryProjection(candidateEmbeddings)  # (B, 10, d)
        keys = self.keyProjection(historyEmbeddings)          # (B, 20, d)

        # Scaled dot-product attention scores
        attentionScores = torch.einsum("bsd,bhd->bsh", queries, keys) / self.scalingFactor
        maskExpanded = historyMask.unsqueeze(1).expand_as(attentionScores)
        maskedScores = attentionScores.masked_fill(~maskExpanded, -1e4)

        attentionWeights = functional.softmax(maskedScores, dim=-1)
        attendedContext = torch.einsum("bsh,bhd->bsd", attentionWeights, historyEmbeddings)
        return attendedContext


class DeepSlateChoiceNetwork(nn.Module):
    """Deep neural network with discrete choice softmax over 10 candidates and 1 no-click logit."""

    def __init__(self, config: DeepSlateChoiceConfig):
        super().__init__()
        self.config = config
        d = config.embeddingDimensions
        h = config.hiddenDimensions

        self.userEmbedding = nn.Embedding(totalUserCount, d)
        self.itemEmbedding = nn.Embedding(totalItemCount + 1, d, padding_idx=totalItemCount)
        self.itemBias = nn.Embedding(totalItemCount + 1, 1, padding_idx=totalItemCount)
        self.userNullBias = nn.Embedding(totalUserCount, 1)

        self.targetAttention = TargetAttentionModule(d)
        self.inputDropout = nn.Dropout(config.dropoutRate)

        # Candidate interaction MLP
        interactionInputDimensions = 4 * d + 1
        self.candidateMlp = nn.Sequential(
            nn.Linear(interactionInputDimensions, h),
            nn.LayerNorm(h),
            nn.GELU(),
            nn.Dropout(config.dropoutRate),
            nn.Linear(h, h // 2),
            nn.GELU(),
            nn.Linear(h // 2, 1),
        )

        # Null option MLP
        self.nullMlp = nn.Sequential(
            nn.Linear(d + 1, h // 2),
            nn.GELU(),
            nn.Linear(h // 2, 1),
        )

        self.initialiseParameters()

    def initialiseParameters(self) -> None:
        """Applies Xavier and normal parameter initializations."""
        nn.init.normal_(self.userEmbedding.weight, std=0.05)
        nn.init.normal_(self.itemEmbedding.weight, std=0.05)
        nn.init.zeros_(self.itemBias.weight)
        nn.init.zeros_(self.userNullBias.weight)
        with torch.no_grad():
            self.itemEmbedding.weight[totalItemCount].zero_()

    def loadPretrainedEmbeddings(self, userVectors: np.ndarray, itemVectors: np.ndarray) -> None:
        """Loads spectral or SVD initialized embeddings into network weights."""
        with torch.no_grad():
            self.userEmbedding.weight[:userVectors.shape[0]].copy_(torch.tensor(userVectors))
            self.itemEmbedding.weight[:itemVectors.shape[0]].copy_(torch.tensor(itemVectors))

    def forward(
        self,
        userIds: torch.Tensor,
        candidateItems: torch.Tensor,
        historyItems: torch.Tensor,
        historyLengths: torch.Tensor,
    ) -> torch.Tensor:
        """Computes logits across 10 candidates and 1 no-click alternative."""
        batchCount = len(userIds)
        userVectors = self.userEmbedding(userIds)                                      # (B, d)
        candidateVectors = self.itemEmbedding(candidateItems)                          # (B, 10, d)
        historyVectors = self.itemEmbedding(historyItems)                              # (B, 20, d)

        historyMask = historyItems != totalItemCount                                   # (B, 20)
        attendedHistory = self.targetAttention(candidateVectors, historyVectors, historyMask)  # (B, 10, d)

        # Dot-product baseline score
        userExpanded = userVectors.unsqueeze(1).expand_as(candidateVectors)
        dotScores = (candidateVectors * userExpanded).sum(dim=-1, keepdim=True)        # (B, 10, 1)

        # Non-linear feature interactions
        elementProducts = candidateVectors * userExpanded
        candidateInteractions = torch.cat(
            [candidateVectors, userExpanded, elementProducts, attendedHistory, dotScores],
            dim=-1,
        )

        candidateLogits = self.candidateMlp(candidateInteractions).squeeze(-1)          # (B, 10)
        candidateBiases = self.itemBias(candidateItems).squeeze(-1)
        candidateScores = candidateLogits + candidateBiases

        # Event-level null option logit
        nullInputs = torch.cat([userVectors, torch.log1p(historyLengths.float()).unsqueeze(-1)], dim=-1)
        nullLogit = self.nullMlp(nullInputs) + self.userNullBias(userIds)              # (B, 1)

        combinedLogits = torch.cat([candidateScores, nullLogit], dim=1)                 # (B, 11)
        return combinedLogits


class DeepSlateRankerTrainer:
    """Orchestrates mini-batch training and evaluation for DeepSlateChoiceNetwork."""

    def __init__(self, network: DeepSlateChoiceNetwork, device: Optional[torch.device] = None):
        self.device = device if device is not None else (
            torch.device("mps") if torch.backends.mps.is_available() else torch.device("cpu")
        )
        self.network = network.to(self.device)
        self.optimizer = torch.optim.AdamW(
            self.network.parameters(),
            lr=self.network.config.learningRate,
            weight_decay=self.network.config.weightDecay,
        )

    def trainEpoch(
        self,
        eventUsers: np.ndarray,
        candidateSlates: np.ndarray,
        historyItems: np.ndarray,
        historyLengths: np.ndarray,
        clickedPositions: np.ndarray,
    ) -> float:
        """Executes one training epoch with discrete choice cross-entropy loss."""
        self.network.train()
        numEvents = len(eventUsers)
        batchSize = self.network.config.batchSize
        permutation = np.random.permutation(numEvents)

        runningLoss = 0.0
        totalBatches = int(np.ceil(numEvents / batchSize))

        # Clean negative padding tokens to totalItemCount
        cleanedHistory = np.where(historyItems < 0, totalItemCount, historyItems)

        for batchIndex in range(totalBatches):
            batchIndices = permutation[batchIndex * batchSize:(batchIndex + 1) * batchSize]
            batchUsers = torch.tensor(eventUsers[batchIndices], dtype=torch.long, device=self.device)
            batchCandidates = torch.tensor(candidateSlates[batchIndices], dtype=torch.long, device=self.device)
            batchHistory = torch.tensor(cleanedHistory[batchIndices], dtype=torch.long, device=self.device)
            batchLengths = torch.tensor(historyLengths[batchIndices], dtype=torch.long, device=self.device)
            batchTargets = torch.tensor(clickedPositions[batchIndices], dtype=torch.long, device=self.device)

            logits = self.network(batchUsers, batchCandidates, batchHistory, batchLengths)
            loss = functional.cross_entropy(logits, batchTargets)

            self.optimizer.zero_grad(set_to_none=True)
            loss.backward()
            self.optimizer.step()

            runningLoss += loss.item()

        return runningLoss / totalBatches

    @torch.no_grad()
    def predictProbabilities(
        self,
        eventUsers: np.ndarray,
        candidateSlates: np.ndarray,
        historyItems: np.ndarray,
        historyLengths: np.ndarray,
    ) -> np.ndarray:
        """Infers calibrated click probabilities across candidate slates."""
        self.network.eval()
        numEvents = len(eventUsers)
        batchSize = 4096
        probabilityChunks = []
        cleanedHistory = np.where(historyItems < 0, totalItemCount, historyItems)

        for startIndex in range(0, numEvents, batchSize):
            endIndex = min(startIndex + batchSize, numEvents)
            batchUsers = torch.tensor(eventUsers[startIndex:endIndex], dtype=torch.long, device=self.device)
            batchCandidates = torch.tensor(candidateSlates[startIndex:endIndex], dtype=torch.long, device=self.device)
            batchHistory = torch.tensor(cleanedHistory[startIndex:endIndex], dtype=torch.long, device=self.device)
            batchLengths = torch.tensor(historyLengths[startIndex:endIndex], dtype=torch.long, device=self.device)

            logits = self.network(batchUsers, batchCandidates, batchHistory, batchLengths)
            probabilities = functional.softmax(logits, dim=1)[:, :totalCandidatesPerSlate]
            probabilityChunks.append(probabilities.cpu().numpy())

        return np.concatenate(probabilityChunks, axis=0)
