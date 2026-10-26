import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

device = "mps" if torch.backends.mps.is_available() else "cpu"

class NeuralChoiceHead(nn.Module):
    def __init__(self, latentDimensions=14, hiddenUnits=32, globalMlpUnits=64):
        super().__init__()
        self.d = latentDimensions
        
        # Coordinate-wise interaction
        self.w1 = nn.Parameter(torch.randn(latentDimensions, 3, hiddenUnits) * 0.3)
        self.b1 = nn.Parameter(torch.zeros(latentDimensions, hiddenUnits))
        self.w2 = nn.Parameter(torch.zeros(latentDimensions, hiddenUnits))
        
        self.alpha = nn.Parameter(torch.tensor(1.0))
        self.gammaBias = nn.Parameter(torch.tensor(1.0))
        self.repeatWeights = nn.Embedding(4, 1)
        
        # Global interaction MLP
        self.globalMlp = nn.Sequential(
            nn.Linear(latentDimensions * 4, globalMlpUnits),
            nn.GELU(),
            nn.Linear(globalMlpUnits, globalMlpUnits // 2),
            nn.GELU(),
            nn.Linear(globalMlpUnits // 2, 1),
        )
        
        # Null logit MLP
        self.gammaNull = nn.Parameter(torch.tensor(1.0))
        self.nullMlp = nn.Sequential(
            nn.Linear(latentDimensions * 2 + 3, 32),
            nn.GELU(),
            nn.Linear(32, 1),
        )
        
    def forward(self, batch):
        u = batch["u"] # (B, d)
        v = batch["v"] # (B, 10, d)
        hv = batch["hv"] # (B, d)
        bi = batch["bi"] # (B, 10)
        nb = batch["nb"] # (B,)
        
        # Base dot product
        baseUtility = self.alpha * (u.unsqueeze(1) * v).sum(dim=-1) + self.gammaBias * bi
        
        # Coordinate-wise nonlinear interaction
        xCoord = torch.stack([u.unsqueeze(1).expand_as(v), v, hv.unsqueeze(1).expand_as(v)], dim=-1)
        coordScores = (torch.relu(torch.einsum("bcdi,dih->bcdh", xCoord, self.w1) + self.b1) * self.w2).sum(dim=(-1, -2))
        
        # Cross features
        uExp = u.unsqueeze(1).expand_as(v)
        hvExp = hv.unsqueeze(1).expand_as(v)
        crossTerms = torch.cat([
            uExp * v,
            (uExp - v).abs(),
            (uExp - v).pow(2),
            hvExp * v,
        ], dim=-1)
        globalScore = self.globalMlp(crossTerms).squeeze(-1)
        
        repBoost = self.repeatWeights(batch["inHistory"]).squeeze(-1)
        
        candidateScores = baseUtility + coordScores + globalScore + repBoost
        
        # Null logit
        nullInputs = torch.cat([
            u, hv, nb.unsqueeze(-1),
            batch["historyLength"].unsqueeze(-1),
            batch["gapLast"].unsqueeze(-1),
        ], dim=-1)
        nullScore = self.gammaNull * nb + self.nullMlp(nullInputs).squeeze(-1)
        
        return candidateScores, nullScore

def prepareNeuralTensors(eventIndices, candidateSlate, userEmbeddings, itemEmbeddings, itemBiases, nullBiases, targetDataset):
    users = targetDataset["e_user"][eventIndices]
    timestamps = targetDataset["e_ts"][eventIndices]
    hLens = targetDataset["e_hlen"][eventIndices].astype(int)
    hItems = targetDataset["e_hitem"][eventIndices]
    hTs = targetDataset["e_hts"][eventIndices]
    numEvents = len(eventIndices)
    
    inHistory = np.zeros((numEvents, 10), dtype=np.int64)
    for e in range(numEvents):
        length = hLens[e]
        if length > 0:
            seq = hItems[e, :length]
            for c in range(10):
                matches = np.where(seq == candidateSlate[e, c])[0]
                if len(matches) > 0:
                    inHistory[e, c] = min(3, len(matches))
                    
    itemNorms = np.linalg.norm(itemEmbeddings, axis=1, keepdims=True) + 1e-9
    normalizedItems = itemEmbeddings / itemNorms
    
    historyCentroids = np.zeros((numEvents, 14), dtype=np.float32)
    for e in range(numEvents):
        length = hLens[e]
        if length > 0:
            centroid = normalizedItems[hItems[e, :length]].mean(axis=0)
            historyCentroids[e] = centroid / (np.linalg.norm(centroid) + 1e-9)
            
    gapLast = np.where(
        hLens > 0,
        np.log1p(np.maximum(0, timestamps - hTs[np.arange(numEvents), np.maximum(hLens - 1, 0)]) / 60.0),
        -1.0,
    ).astype(np.float32)
    
    return {
        "u": torch.tensor(userEmbeddings[users]),
        "v": torch.tensor(itemEmbeddings[candidateSlate]),
        "hv": torch.tensor(historyCentroids),
        "bi": torch.tensor(itemBiases[candidateSlate]),
        "nb": torch.tensor(nullBiases[users]),
        "inHistory": torch.tensor(inHistory),
        "historyLength": torch.tensor((hLens / 20.0).astype(np.float32)),
        "gapLast": torch.tensor(gapLast),
    }

def fitNeuralChoiceModel(tensorsTrain, trainLabels10, numEpochs=4, batchSize=2048, learningRate=3e-3, randomSeed=42):
    torch.manual_seed(randomSeed)
    np.random.seed(randomSeed)
    
    model = NeuralChoiceHead().to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=learningRate, weight_decay=1e-4)
    
    labelsChoice = np.where(trainLabels10.sum(axis=1) > 0, trainLabels10.argmax(axis=1), 10)
    labelsTensor = torch.tensor(labelsChoice, dtype=torch.long)
    numEvents = len(labelsChoice)
    
    for epoch in range(numEpochs):
        model.train()
        permutations = np.random.permutation(numEvents)
        for startIdx in range(0, numEvents, batchSize):
            batchIdx = permutations[startIdx:startIdx + batchSize]
            batchTensors = {k: v[batchIdx].to(device) for k, v in tensorsTrain.items()}
            
            candScores, nullScore = model(batchTensors)
            logits = torch.cat([candScores, nullScore.unsqueeze(-1)], dim=-1)
            loss = F.cross_entropy(logits, labelsTensor[batchIdx].to(device))
            
            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            optimizer.step()
            
    return model

def predictNeuralChoiceProbabilities(model, tensorsTest, batchSize=4096):
    model.eval()
    predictionsList = []
    numEvents = len(tensorsTest["u"])
    
    with torch.no_grad():
        for startIdx in range(0, numEvents, batchSize):
            batchTensors = {k: v[startIdx:startIdx + batchSize].to(device) for k, v in tensorsTest.items()}
            candScores, nullScore = model(batchTensors)
            logits = torch.cat([candScores, nullScore.unsqueeze(-1)], dim=-1)
            probs = torch.softmax(logits, dim=-1)[:, :10].cpu().numpy()
            predictionsList.append(probs)
            
    return np.concatenate(predictionsList, axis=0)
