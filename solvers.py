import math
import random 
from scorer import PerplexityScorer
from validator import is_valid_permutation

import csv

def load_puzzle(csv_path: str, puzzle_id: int = 0) -> list[str]:
    """Reads a puzzle row from the Santa 2024 CSV and returns its words as a list."""
    puzzles=[]
    with open(r"C:\Users\Tejaswi\Downloads\sample_submission.csv", mode="r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            puzzles.append((int(row["id"]), row["text"].split()))
    return puzzles
            
    

## greedy search##
def greedy_search(words:list[str],scorer:PerplexityScorer)-> tuple[list[str],float]:
    """Builds the permutation one word at a time by picking the lowest perplexity addition"""
    remaining=list(words)
    current=[remaining.pop(0)]
    while remaining:
        best_id=0
        best_score=float('inf')
        for i, word in enumerate(remaining):
            candidate=current+[word]
            score=scorer.score(candidate)
            if score<best_score:
                best_score=score
                best_idx=i
            current.append(remaining.pop(best_idx))
    return current,scorer.score(current)

## Local search ##
def local_search(words:list[str],scorer: PerplexityScorer,max_iter: int=100, seed: int=42)-> tuple[list[str],float]:
    shuffler=random.Random(seed)
    current=list(words)
    shuffler.shuffle(current)
    current_score=scorer.score(current)
    for _ in range(max_iter):
        i,j=shuffler.sample(range(len(current)),2)
        candidate=list(current)
        candidate[i],candidate[j]=candidate[j],candidate[i]
        score=scorer.score(candidate)
        if score<current_score:
            current=candidate
            current_score=score
    return current,current_score
# Simulated annealing
def simulated_annealing(words: list[str],scorer: PerplexityScorer, t0: float= 100.0, cooling : float=0.95, max_iters: int=150, seed: int=42 )-> tuple[list[str], float]:
    shuffler=random.Random(seed)
    current=list(words)
    shuffler.shuffle(current)
    current_score=scorer.score(current)
    best=list(current)
    best_score=current_score
    temp=t0
    for _ in range(max_iters):
        i,j=shuffler.sample(range(len(current)),2)
        candidate=list(current)
        candidate[i],candidate[j]=candidate[j],candidate[i]
        score=scorer.score(candidate)
        delta=score-(current_score)
        if delta<0 or shuffler.random()<math.exp(-delta/max(temp,1e-8)):
            current=candidate
            current_score=score
            if score<best_score:
                best=list(current)
                best_score=score
        temp*=cooling
    return best, best_score

##beam search
def beam_search(words: list[str], scorer:PerplexityScorer, k:int=3)-> tuple[list[str],float]:
    beams=[([], list(words),0.0)]
    for _ in range(len(words)):
        candidates=[]
        for order,remaining, _ in beams:
            for i,word in enumerate(remaining):
                new_order=order+[word]
                new_remaining=remaining[:i]+remaining[i+1:]
                score=scorer.score(new_order)
                candidates.append((new_order,new_remaining,score))
        candidates.sort(key=lambda x:x[2])
        beams=candidates[:k]
    best_order, _, best_score=beams[0]
    return best_order, best_score
## n-gram
def ngram_search(words: list[str],scorer: PerplexityScorer,n: int=2)->tuple[list[str], float]:
    """Chains words by scoring the last n-1 words plus each candidate word."""
    remaining=list(words)
    current=[remaining.pop(0)]
    while remaining:
        # Take up to the last (n - 1) words as local context
        context=current[-(n-1): ] if n>1 else []
        best_idx=0
        best_score=float('inf')
        for i,word in enumerate(remaining):
            score=scorer.score(context+[word])
            if score<best_score:
                best_score=score
                best_idx=i
        current.append(remaining.pop(best_idx))
    return current,scorer.score(current)

# Hybrid simulated annealing search

def hybrid_sa_search(words:list[str],scorer: PerplexityScorer,seed:int=42,steps_per_word: int=8, max_steps:int=600,initial_temp:float=15.0,cooling_rate:float=0.992)-> tuple[list[str],float]:
    rng=random.Random(seed)
    n=len(words)
    #1.warm start
    if n<20:
        current,current_score=beam_search(words,scorer,k=3)
    else:
        current,current_score=ngram_search(words,scorer,n=3)
    best_order=list(current)
    best_score=current_score
    # adaptive budget temperature schedule
    total_steps=min(max_steps,max(100,steps_per_word*n))
    temp=initial_temp
    stagnation=0
    for _ in range(total_steps):
        candidate=list(current)
        move=rng.random()
        if move<0.40:
            # move 1: swap two random positions
            i,j=rng.sample(range(n),2)
            candidate[i],candidate[j]=candidate[j],candidate[i]
        elif move<0.70:
            #move 2: insert words from index i to index j 
            i,j=rng.sample(range(n),2)
            word=candidate.pop(i)
            candidate.insert(j,word)
        else:
            # move 3:2-opt reversal of a short segment
            i=rng.randrange(n-1)
            max_len=min(6,n-i)
            j=i+rng.randint(2,max_len)
            candidate[i:j]=reversed(candidate[i:j])
        cand_score=scorer.score(candidate)
        delta=cand_score-current_score
        # 3. accept better moves always worse moves probabilistically
        if delta<0 or rng.random()<math.exp(-delta/max(temp,1e-6)):
            current=candidate
            current_score=cand_score
            if cand_score<best_score:
                best_order=list(candidate)
                best_score=cand_score
                stagnation=0
            else:
                stagnation=1
        # 4. cool down or reheat slightly if stuck
        if stagnation>40:
            temp=max(temp,initial_temp*0.5)
            stagnation=0
        else:
            temp*=cooling_rate
    return best_order,best_score




if __name__ == "__main__":
    import pandas as pd
    import time
    df = pd.read_csv("data/sample_submission.csv")
    puzzle_0 = df.loc[0, "text"].split()  # 10 words
    print(f"Puzzle 0 ({len(puzzle_0)} words): {' '.join(puzzle_0)}\n")
    algos = {
    "Greedy": greedy_search,
    "Beam (k=3)": beam_search,
    "Local Search": local_search,
    "Simulated Annealing": simulated_annealing,
    "Bigram (n=2)": lambda w, s: ngram_search(w, s, n=2),
    "Trigram (n=3)": lambda w, s: ngram_search(w, s, n=3),
    "hybrid_sa_search": hybrid_sa_search
}
    csv_path = r"C:\Users\Tejaswi\OneDrive\Constraint_Guided_Perplexity_Permutation_Search\data.csv"
    puzzles = load_puzzle(csv_path)

    scorer = PerplexityScorer("gpt2")
    for puzzle_id, words in puzzles:
        print(f"\n================ Puzzle {puzzle_id} ({len(words)} words) ================")
        for name, fn in algos.items():
            scorer.reset_stats()     # reset calls = 0 and clear cache fairly
            start = time.perf_counter()
            order, score = fn(words, scorer)
            elapsed = time.perf_counter() - start
            valid = is_valid_permutation(order, words)

            print(f"--- {name} ---")
            print(f"Valid      : {valid}")
            print(f"Perplexity : {score:.2f}")
            print(f"Time       : {elapsed:.2f}s | Calls: {scorer.calls} | Cache hits: {scorer.cache_hits}")
            print(f"Order      : {' '.join(order)}\n")


