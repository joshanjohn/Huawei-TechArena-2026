import time
import numpy as np
from collections import defaultdict
from commonConfig import (
    trainDict,
    evalDict,
)

def evaluateSkipTransitions():
    print("Evaluating 1-step and 2-step skip transitions...")
    startTime = time.time()
    
    trans1 = defaultdict(int)
    trans2 = defaultdict(int)
    itemOutDegrees = defaultdict(int)
    
    for dataset in [trainDict, evalDict]:
        hLens = dataset["e_hlen"]
        hItems = dataset["e_hitem"]
        for e in range(len(hLens)):
            length = hLens[e]
            if length >= 2:
                seq = hItems[e, :length]
                # 1-step transitions
                for a, b in zip(seq[:-1], seq[1:]):
                    trans1[(a, b)] += 1
                    itemOutDegrees[a] += 1
                # 2-step skip transitions
                if length >= 3:
                    for a, c in zip(seq[:-2], seq[2:]):
                        trans2[(a, c)] += 1
                        
    print(f"  -> Extracted {len(trans1):,} 1-step transitions and {len(trans2):,} 2-step skip transitions in {time.time() - startTime:.2f}s")
    
    # Check evaluation coverage
    evalLens = evalDict["e_hlen"]
    evalItems = evalDict["e_hitem"]
    evalCands = evalDict["r_item"].reshape(-1, 10)
    
    hits1 = 0
    hits2 = 0
    total = len(evalLens) * 10
    
    for e in range(len(evalLens)):
        length = evalLens[e]
        if length > 0:
            for lookback in range(min(3, length)):
                histItem = evalItems[e, length - 1 - lookback]
                for c in range(10):
                    cand = evalCands[e, c]
                    if (histItem, cand) in trans1:
                        hits1 += 1
                    elif (histItem, cand) in trans2:
                        hits2 += 1
                        
    print(f"Eval candidates with 1-step transition hits: {hits1:,} ({hits1/total*100:.2f}%)")
    print(f"Additional eval candidates with 2-step skip hits: {hits2:,} ({hits2/total*100:.2f}%)")
    print(f"Total transition coverage: {hits1 + hits2:,} ({(hits1 + hits2)/total*100:.2f}%)")

if __name__ == "__main__":
    evaluateSkipTransitions()
