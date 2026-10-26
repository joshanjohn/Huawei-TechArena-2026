import torch
import torch.nn as nn
import torch.nn.functional as F

class DynamicTargetAttention(nn.Module):
    """
    Computes dynamic user interest representation with respect to each candidate item.
    Follows Deep Interest Network (DIN) formulation.
    """
    def __init__(self, embeddingDim=14, hiddenDim=32):
        super().__init__()
        # Input features: [v, h, v * h, |v - h|] -> 4 * embeddingDim
        self.attentionMlp = nn.Sequential(
            nn.Linear(4 * embeddingDim, hiddenDim),
            nn.ReLU(),
            nn.Linear(hiddenDim, 1)
        )
        
    def forward(self, candidateEmbeddings, historyEmbeddings, historyMask):
        """
        candidateEmbeddings: (batchSize, 10, embeddingDim)
        historyEmbeddings:   (batchSize, 20, embeddingDim)
        historyMask:         (batchSize, 20) boolean
        Returns dynamicInterest: (batchSize, 10, embeddingDim)
        """
        batchSize, numCandidates, embeddingDim = candidateEmbeddings.shape
        numHistory = historyEmbeddings.shape[1]
        
        # Expand for all candidate x history pairs
        candExp = candidateEmbeddings.unsqueeze(2).expand(batchSize, numCandidates, numHistory, embeddingDim)
        histExp = historyEmbeddings.unsqueeze(1).expand(batchSize, numCandidates, numHistory, embeddingDim)
        
        interactionFeatures = torch.cat([
            candExp,
            histExp,
            candExp * histExp,
            torch.abs(candExp - histExp)
        ], dim=-1)
        
        attentionLogits = self.attentionMlp(interactionFeatures).squeeze(-1) # (batchSize, 10, 20)
        
        # Apply history mask (mask out non-existent history items)
        maskExp = historyMask.unsqueeze(1).expand(batchSize, numCandidates, numHistory)
        attentionLogits = attentionLogits.masked_fill(~maskExp, -1e4)
        
        attentionWeights = F.softmax(attentionLogits, dim=-1) # (batchSize, 10, 20)
        dynamicInterest = torch.einsum("bch,bhd->bcd", attentionWeights, historyEmbeddings)
        return dynamicInterest

class SlateSelfAttentionBlock(nn.Module):
    """
    Multi-head self-attention encoder across the 10 candidate items on the slate.
    Captures intra-slate competitive interactions.
    """
    def __init__(self, hiddenDim=32, numHeads=4, feedForwardDim=64):
        super().__init__()
        self.selfAttention = nn.MultiheadAttention(
            embed_dim=hiddenDim,
            num_heads=numHeads,
            batch_first=True
        )
        self.layerNormOne = nn.LayerNorm(hiddenDim)
        self.feedForward = nn.Sequential(
            nn.Linear(hiddenDim, feedForwardDim),
            nn.ReLU(),
            nn.Linear(feedForwardDim, hiddenDim)
        )
        self.layerNormTwo = nn.LayerNorm(hiddenDim)
        
    def forward(self, slateRepresentations):
        """
        slateRepresentations: (batchSize, 10, hiddenDim)
        Returns: (batchSize, 10, hiddenDim)
        """
        attentionOutput, unusedWeights = self.selfAttention(
            slateRepresentations,
            slateRepresentations,
            slateRepresentations
        )
        normalizedOne = self.layerNormOne(slateRepresentations + attentionOutput)
        forwardOutput = self.feedForward(normalizedOne)
        return self.layerNormTwo(normalizedOne + forwardOutput)

class DeepInterestSlateTransformer(nn.Module):
    """
    State-of-the-art recommendation network combining:
    1. Static taste interaction (U * V)
    2. Dynamic Target Attention (DIN)
    3. Multi-Head Slate Self-Attention (Set Transformer)
    4. Outside alternative (Null choice) utility
    """
    def __init__(self, latentDim=14, attentionHidden=32, slateHidden=32, numFeatures=8):
        super().__init__()
        self.latentDim = latentDim
        self.targetAttention = DynamicTargetAttention(embeddingDim=latentDim, hiddenDim=attentionHidden)
        
        # Candidate projection into slate transformer hidden space
        self.candidateProjection = nn.Sequential(
            nn.Linear(3 * latentDim + numFeatures, slateHidden),
            nn.ReLU(),
            nn.Linear(slateHidden, slateHidden)
        )
        
        self.slateTransformer = SlateSelfAttentionBlock(hiddenDim=slateHidden, numHeads=4)
        
        # Choice utility scoring head
        self.utilityHead = nn.Sequential(
            nn.Linear(slateHidden, 16),
            nn.ReLU(),
            nn.Linear(16, 1)
        )
        
        # Outside alternative (Null choice) scoring network
        self.nullChoiceHead = nn.Sequential(
            nn.Linear(latentDim + 3, 16),
            nn.ReLU(),
            nn.Linear(16, 1)
        )
        
        self.alphaParam = nn.Parameter(torch.tensor(1.0))
        self.biasScale = nn.Parameter(torch.tensor(1.0))
        self.repeatWeights = nn.Parameter(torch.zeros(4))
        
    def forward(self, userEmbeddings, candidateEmbeddings, historyEmbeddings, historyMask, candidateBiases, userNullBiases, extraFeatures):
        """
        userEmbeddings:      (batchSize, latentDim)
        candidateEmbeddings: (batchSize, 10, latentDim)
        historyEmbeddings:   (batchSize, 20, latentDim)
        historyMask:         (batchSize, 20) boolean
        candidateBiases:     (batchSize, 10)
        userNullBiases:      (batchSize, 1)
        extraFeatures:       (batchSize, 10, numFeatures)
        """
        batchSize = userEmbeddings.shape[0]
        
        # 1. Dynamic target attention
        dynamicUserInterest = self.targetAttention(candidateEmbeddings, historyEmbeddings, historyMask)
        
        # 2. Static user expansion
        userExpanded = userEmbeddings.unsqueeze(1).expand(-1, 10, -1)
        
        # 3. Base latent dot product
        baseUtility = self.alphaParam * (userExpanded * candidateEmbeddings).sum(dim=-1, keepdim=True)
        
        # 4. Form candidate representations for Slate Transformer
        candidateInputs = torch.cat([
            candidateEmbeddings,
            userExpanded * candidateEmbeddings,
            dynamicUserInterest * candidateEmbeddings,
            extraFeatures
        ], dim=-1)
        
        projectedCandidates = self.candidateProjection(candidateInputs)
        
        # 5. Intra-slate self-attention
        contextualCandidates = self.slateTransformer(projectedCandidates)
        
        # 6. Candidate utility scores
        nonlinearUtilities = self.utilityHead(contextualCandidates).squeeze(-1)
        totalCandidateUtilities = nonlinearUtilities + baseUtility.squeeze(-1) + self.biasScale * candidateBiases
        
        # 7. Null choice outside alternative logit
        meanHistory = (historyEmbeddings * historyMask.unsqueeze(-1).float()).sum(dim=1) / historyMask.sum(dim=1, keepdim=True).clamp(min=1)
        historyRatio = historyMask.sum(dim=1, keepdim=True).float() / 20.0
        
        nullInputs = torch.cat([
            userEmbeddings,
            userNullBiases,
            historyRatio,
            (userEmbeddings * meanHistory).sum(dim=-1, keepdim=True)
        ], dim=-1)
        
        nullUtility = self.nullChoiceHead(nullInputs).squeeze(-1)
        
        return totalCandidateUtilities, nullUtility
