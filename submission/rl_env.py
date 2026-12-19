"""Reward environment for RL/GRPO-style fine tuning of a recognizer.
Action is a proposed string. The reward combines exact match, edit similarity,
and a conservative lexicon safety penalty for a wrong real medicine."""
from difflib import SequenceMatcher
def reward(pred,target,lexicon):
 p=' '.join(pred.strip().lower().split()); t=' '.join(target.strip().lower().split())
 if p==t: return 1.0
 sim=SequenceMatcher(None,p,t).ratio()
 wrong_real=(p in {x.lower() for x in lexicon}) and p!=t
 return max(-1.0, 0.55*sim-0.75*float(wrong_real))
class MedicineEnv:
 def __init__(self,target,lexicon): self.target=target; self.lexicon=lexicon
 def step(self,action): return reward(action,self.target,self.lexicon), action==self.target
