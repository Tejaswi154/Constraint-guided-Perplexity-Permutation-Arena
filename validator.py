from collections import Counter
def is_valid_permutation(candidate: list[str], original: list[str])-> bool:
    """Returns True if candidate contains the exact same words (with the exact same
    counts) as original, regardless of order."""
    # Structural check: must have atleast 2 words for GPT-2 perplexity scoring
    if len(candidate)<2:
        return False
    #Exact multiset match (handles dupplicate words safely)
    return Counter(candidate)==Counter(original)