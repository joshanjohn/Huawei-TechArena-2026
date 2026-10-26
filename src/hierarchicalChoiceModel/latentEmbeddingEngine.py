import numpy as np
import scipy.sparse as sp
from scipy.sparse.linalg import svds
from sklearn.decomposition import FastICA
from commonConfig import totalUniqueUsers, totalUniqueItems

def computeDegreeNormalizedSvd(clicksArray, latentDimensions=14):
    users = clicksArray[:, 0]
    items = clicksArray[:, 1]
    
    clickMatrix = sp.csr_matrix(
        (np.ones(len(users), dtype=np.float32), (users, items)),
        shape=(totalUniqueUsers, totalUniqueItems),
    )
    clickMatrix.data[:] = 1.0
    
    userDegrees = np.asarray(clickMatrix.sum(axis=1)).ravel()
    itemDegrees = np.asarray(clickMatrix.sum(axis=0)).ravel()
    
    rowScaling = sp.diags(1.0 / np.sqrt(userDegrees + 1.0))
    colScaling = sp.diags(1.0 / np.sqrt(itemDegrees + 1.0))
    normalizedMatrix = rowScaling @ clickMatrix @ colScaling
    
    _, _, rightSingularVectors = svds(normalizedMatrix, k=latentDimensions)
    itemEmbeddings = rightSingularVectors.T.astype(np.float32)
    itemNorms = np.linalg.norm(itemEmbeddings, axis=1, keepdims=True) + 1e-9
    itemEmbeddings = itemEmbeddings / itemNorms
    
    userEmbeddings = (clickMatrix @ itemEmbeddings).astype(np.float32)
    userNorms = np.linalg.norm(userEmbeddings, axis=1, keepdims=True) + 1e-9
    userEmbeddings = userEmbeddings / userNorms
    
    return {
        "userEmbeddings": userEmbeddings,
        "itemEmbeddings": itemEmbeddings,
        "clickMatrix": clickMatrix,
    }

def computeFastIcaComponents(itemEmbeddings, clickMatrix, latentDimensions=14):
    itemDegrees = np.asarray(clickMatrix.sum(axis=0)).ravel()
    degreeThreshold = np.percentile(itemDegrees, 90)
    frequentItemMask = (itemDegrees >= degreeThreshold)
    
    icaTransformer = FastICA(
        n_components=latentDimensions,
        random_state=42,
        max_iter=3000,
    )
    icaTransformer.fit(itemEmbeddings[frequentItemMask])
    components = icaTransformer.components_.astype(np.float32)
    componentNorms = np.linalg.norm(components, axis=1, keepdims=True) + 1e-9
    normalizedComponents = components / componentNorms
    return normalizedComponents

def computeGraphPropagationVectors(userEmbeddings, itemEmbeddings, clicksArray, trainEventIndices, trainDict, candidateItems, clickLabels):
    users = clicksArray[:, 0]
    items = clicksArray[:, 1]
    
    clickMatrix = sp.csr_matrix(
        (np.ones(len(users), dtype=np.float32), (users, items)),
        shape=(totalUniqueUsers, totalUniqueItems),
    )
    clickMatrix.data[:] = 1.0
    
    itemDegrees = np.asarray(clickMatrix.sum(axis=0)).ravel()
    userDegrees = np.asarray(clickMatrix.sum(axis=1)).ravel()
    
    itemDirectTaste = (clickMatrix.T @ userEmbeddings) / (itemDegrees[:, None] + 3.0)
    userDirectTaste = (clickMatrix @ itemEmbeddings) / (userDegrees[:, None] + 3.0)
    
    itemTwoHopTaste = (clickMatrix.T @ userDirectTaste) / (itemDegrees[:, None] + 3.0)
    userTwoHopTaste = (clickMatrix @ itemDirectTaste) / (userDegrees[:, None] + 3.0)
    
    trainUsers = np.repeat(trainDict["e_user"][trainEventIndices], 10)
    trainCandidates = candidateItems[trainEventIndices].ravel()
    trainNegativeMask = (clickLabels[trainEventIndices].ravel() == 0)
    
    negativeMatrix = sp.csr_matrix(
        (np.ones(int(trainNegativeMask.sum()), dtype=np.float32), (trainUsers[trainNegativeMask], trainCandidates[trainNegativeMask])),
        shape=(totalUniqueUsers, totalUniqueItems),
    )
    negativeItemDegrees = np.asarray(negativeMatrix.sum(axis=0)).ravel()
    negativeExposureTaste = (negativeMatrix.T @ userEmbeddings) / (negativeItemDegrees[:, None] + 10.0)
    
    return {
        "itemDirectTaste": itemDirectTaste.astype(np.float32),
        "userDirectTaste": userDirectTaste.astype(np.float32),
        "itemTwoHopTaste": itemTwoHopTaste.astype(np.float32),
        "userTwoHopTaste": userTwoHopTaste.astype(np.float32),
        "negativeExposureTaste": negativeExposureTaste.astype(np.float32),
        "itemLogClicks": np.log1p(itemDegrees).astype(np.float32),
    }
