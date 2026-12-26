import math
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
class PerplexityScorer:
    """Scores word sequences using a frozen gpt-2 model with dictionary caching"""
    def __init__(self, model_name:str="gpt2", device: str | None=None):
        self.device=device or ('cuda' if torch.cuda.is_available() else "cpu")
        self.tokenizer=AutoTokenizer.from_pretrained(model_name)
        self.model= AutoModelForCausalLM.from_pretrained(model_name).to(self.device)
        self.model.eval() #Freeze behavir (no dropout)
        self.cache: dict[str,float]={}
        """An empty dictionary mapping {sentence_string: perplexity_score}"""
        self.calls: int=0 #Real GPT-2 forward passes
        self.cache_hits: int=0 #Saved lookups from cache
    def score(self,words: list[str]| str)-> float:
        """Returns the perplexity score (lower is better) for a word list or string"""
        text=" ".join(words) if isinstance(words,list) else words.strip()
        # 1.return cache score immediately if we already scored this exact text
        if text in self.cache:
            self.cache_hits+=1
            return self.cache[text]

        # otherwise run GPT-2
        self.calls+=1
        inputs=self.tokenizer(text,return_tensors='pt').to(self.device)
        #{
    #"input_ids":      tensor([[1169, 3290, 22481]], device="cuda:0"),
    #"attention_mask": tensor([[1,    1,    1]],     device="cuda:0")
#}
        with torch.no_grad():
            outputs=self.model(**inputs,labels=inputs["input_ids"])
            loss=outputs.loss.item()
        perplexity=math.exp(loss)
        self.cache[text]=perplexity
        return perplexity
    def reset_stats(self)-> None:
        """Clears counters and cache between algorithm benchmarks"""
        self.cache.clear()
        self.calls=0
        self.cache_hits=0

        

        