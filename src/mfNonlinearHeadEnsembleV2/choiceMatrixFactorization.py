import numpy as np
import scipy.sparse as sp
from scipy.sparse.linalg import svds
import torch
import torch.nn as nn
import torch.nn.functional as F
from commonConfig import (
    trainDict,
    candidateItems,
    clickLabels,
    eventDays,
    totalUsers,
    totalItems,
    baseTimestamp,
    secondsPerDay,
    fetchAllClicks,
    splitEventsByDay,
    computeRocAuc,
)

executionDevice = "mps" if torch.backends.mps.is_available() else "cpu"


class ChoiceMatrixFactorization(nn.Module):
    def __init__(self, numUsers, numItems, latentDimensions=14):
        super().__init__()
        self.latentDimensions = latentDimensions
        self.userEmbeddings = nn.Parameter(torch.randn(numUsers, latentDimensions) * 0.01)
        self.itemEmbeddings = nn.Parameter(torch.randn(numItems, latentDimensions) * 0.01)
        self.itemBias = nn.Parameter(torch.zeros(numItems))
        self.nullBias = nn.Parameter(torch.zeros(numUsers))

    def computeCandidateScores(self, userIndices, candidateSlateIndices):
        userVectors = self.userEmbeddings[userIndices]
        itemVectors = self.itemEmbeddings[candidateSlateIndices]
        dotProducts = (userVectors.unsqueeze(1) * itemVectors).sum(dim=-1)
        biases = self.itemBias[candidateSlateIndices]
        return dotProducts + biases

    def computeNullLogits(self, userIndices):
        return self.nullBias[userIndices]

    def forward(self, userIndices, candidateSlateIndices, isRealEventMask=None):
        candidateScores = self.computeCandidateScores(userIndices, candidateSlateIndices)
        nullScores = self.computeNullLogits(userIndices)
        if isRealEventMask is not None:
            nullScores = torch.where(
                isRealEventMask,
                nullScores,
                torch.full_like(nullScores, -30.0),
            )
        combinedLogits = torch.cat([candidateScores, nullScores.unsqueeze(1)], dim=1)
        return combinedLogits


def buildDegreeNormalizedSvd(clickRecords, numUsers, numItems, latentDimensions=14):
    clickMatrix = sp.csr_matrix(
        (np.ones(len(clickRecords)), (clickRecords[:, 0], clickRecords[:, 1])),
        shape=(numUsers, numItems),
        dtype=np.float64,
    )
    clickMatrix.data[:] = 1.0

    itemDegrees = np.asarray(clickMatrix.sum(axis=0)).ravel()
    userDegrees = np.asarray(clickMatrix.sum(axis=1)).ravel()

    rowScaling = sp.diags(1.0 / np.sqrt(userDegrees + 1.0))
    colScaling = sp.diags(1.0 / np.sqrt(itemDegrees + 1.0))
    normalizedMatrix = rowScaling @ clickMatrix @ colScaling

    _, _, rightSingularVectors = svds(normalizedMatrix, k=latentDimensions)
    itemInitialWeights = rightSingularVectors.T / (
        np.linalg.norm(rightSingularVectors.T, axis=1, keepdims=True) + 1e-9
    )

    userInitialWeights = clickMatrix @ itemInitialWeights
    userInitialWeights /= (
        np.linalg.norm(userInitialWeights, axis=1, keepdims=True) + 1e-9
    )

    return (
        torch.tensor(userInitialWeights, dtype=torch.float32),
        torch.tensor(itemInitialWeights, dtype=torch.float32),
    )


def trainChoiceModel(
    cutoffDay=5,
    latentDimensions=14,
    numEpochs=16,
    learningRate=3e-3,
    l2User=0.15,
    l2Item=0.40,
    l2ItemBias=0.50,
    frequencyExponent=0.50,
    batchSize=4096,
    seedValue=0,
):
    torch.manual_seed(seedValue)
    np.random.seed(seedValue)

    fitIndices, testIndices, firstEventIndices = splitEventsByDay(cutoffDay)
    cutoffTimestamp = baseTimestamp + cutoffDay * secondsPerDay

    allClicksData = fetchAllClicks()
    trainingClicks = allClicksData[allClicksData[:, 2] < cutoffTimestamp]

    initialUserVectors, initialItemVectors = buildDegreeNormalizedSvd(
        trainingClicks, totalUsers, totalItems, latentDimensions
    )

    model = ChoiceMatrixFactorization(totalUsers, totalItems, latentDimensions).to(executionDevice)
    model.userEmbeddings.data.copy_(initialUserVectors.to(executionDevice))
    model.itemEmbeddings.data.copy_(initialItemVectors.to(executionDevice))

    eventUsers = trainDict["e_user"][fitIndices]
    eventCandidates = candidateItems[fitIndices]
    eventClicks = clickLabels[fitIndices]
    eventTargets = np.where(eventClicks.sum(axis=1) > 0, eventClicks.argmax(axis=1), 10)

    warmClicks = trainingClicks[trainingClicks[:, 2] < baseTimestamp]
    numWarmClicks = len(warmClicks)
    candidatePool = candidateItems[fitIndices].ravel()

    warmCandidates = np.random.choice(candidatePool, (numWarmClicks, 10))
    warmPositions = np.random.randint(0, 10, numWarmClicks)
    warmCandidates[np.arange(numWarmClicks), warmPositions] = warmClicks[:, 1]

    numRealEvents = len(fitIndices)
    combinedUsers = np.concatenate([eventUsers, warmClicks[:, 0]])
    combinedCandidates = np.concatenate([eventCandidates, warmCandidates])
    combinedTargets = np.concatenate([eventTargets, warmPositions])
    realEventFlags = np.concatenate([np.ones(numRealEvents, dtype=bool), np.zeros(numWarmClicks, dtype=bool)])

    tensorUsers = torch.tensor(combinedUsers, dtype=torch.long, device=executionDevice)
    tensorCandidates = torch.tensor(combinedCandidates, dtype=torch.long, device=executionDevice)
    tensorTargets = torch.tensor(combinedTargets, dtype=torch.long, device=executionDevice)
    tensorRealFlags = torch.tensor(realEventFlags, dtype=torch.bool, device=executionDevice)

    userCounts = torch.bincount(tensorUsers, minlength=totalUsers).float().clamp(min=1.0)
    itemCounts = torch.bincount(tensorCandidates.ravel(), minlength=totalItems).float().clamp(min=1.0)

    userWeights = userCounts.pow(frequencyExponent - 1.0)
    itemWeights = itemCounts.pow(frequencyExponent - 1.0)

    optimizer = torch.optim.Adam(model.parameters(), lr=learningRate)
    totalSamples = len(tensorUsers)

    for epochIndex in range(numEpochs):
        randomPermutation = torch.randperm(totalSamples, device=executionDevice)
        model.train()

        for batchStart in range(0, totalSamples, batchSize):
            batchIndices = randomPermutation[batchStart : batchStart + batchSize]
            batchUsers = tensorUsers[batchIndices]
            batchCandidates = tensorCandidates[batchIndices]
            batchLabels = tensorTargets[batchIndices]
            batchRealFlags = tensorRealFlags[batchIndices]

            logits = model(batchUsers, batchCandidates, batchRealFlags)
            crossEntropyLoss = F.cross_entropy(logits, batchLabels)

            batchSizeCurrent = len(batchIndices)
            userL2 = (
                l2User
                * (model.userEmbeddings[batchUsers].pow(2).sum(dim=1) * userWeights[batchUsers]).sum()
                / batchSizeCurrent
            )
            itemL2 = (
                l2Item
                * (model.itemEmbeddings[batchCandidates].pow(2).sum(dim=-1) * itemWeights[batchCandidates]).sum()
                / batchSizeCurrent
            )
            biasL2 = (
                l2ItemBias
                * (model.itemBias[batchCandidates].pow(2) * itemWeights[batchCandidates]).sum()
                / batchSizeCurrent
            )

            totalLoss = crossEntropyLoss + userL2 + itemL2 + biasL2

            optimizer.zero_grad()
            totalLoss.backward()
            optimizer.step()

    model.eval()
    if len(firstEventIndices) > 0:
        with torch.no_grad():
            testUserTensor = torch.tensor(trainDict["e_user"][firstEventIndices], dtype=torch.long, device=executionDevice)
            testCandidateTensor = torch.tensor(candidateItems[firstEventIndices], dtype=torch.long, device=executionDevice)
            evaluationLogits = model(testUserTensor, testCandidateTensor, torch.ones(len(firstEventIndices), dtype=torch.bool, device=executionDevice))
            evaluationProbabilities = torch.softmax(evaluationLogits, dim=1)[:, :10].cpu().numpy()

        testLabels = clickLabels[firstEventIndices].ravel()
        validationAuc = computeRocAuc(testLabels, evaluationProbabilities.ravel())
    else:
        evaluationProbabilities = None
        testLabels = None
        validationAuc = None

    return {
        "model": model,
        "validationAuc": validationAuc,
        "probabilities": evaluationProbabilities,
        "testIndices": firstEventIndices,
        "testLabels": testLabels,
        "userEmbeddings": model.userEmbeddings.detach().cpu().numpy(),
        "itemEmbeddings": model.itemEmbeddings.detach().cpu().numpy(),
        "itemBias": model.itemBias.detach().cpu().numpy(),
        "nullBias": model.nullBias.detach().cpu().numpy(),
    }
