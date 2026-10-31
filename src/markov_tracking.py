import numpy as np
STATES=['GOOD','MODERATE','POOR']
def transition_matrix(states,alpha=1.0):
 counts=np.full((3,3),float(alpha)); idx={s:i for i,s in enumerate(STATES)}
 seq=[idx[s] for s in states if s in idx]
 for a,b in zip(seq[:-1],seq[1:]): counts[a,b]+=1
 return counts/counts.sum(axis=1,keepdims=True),counts

def smooth_states(predictions,matrix):
 # Lightweight transition-aware Viterbi with classifier state as per-step emission preference.
 if not predictions:return []
 idx={s:i for i,s in enumerate(STATES)}; logp=np.log(np.maximum(matrix,1e-12)); n=len(predictions); dp=np.full((n,3),-1e9); back=np.zeros((n,3),int)
 dp[0,idx.get(predictions[0],'MODERATE')]=0
 for t in range(1,n):
  emit=np.full(3,-2.0); emit[idx.get(predictions[t],'MODERATE')]=0.0
  for j in range(3):
   scores=dp[t-1]+logp[:,j]+emit[j]; back[t,j]=int(np.argmax(scores)); dp[t,j]=np.max(scores)
 path=[int(np.argmax(dp[-1]))]
 for t in range(n-1,0,-1):path.append(int(back[t,path[-1]]))
 return [STATES[i] for i in path[::-1]]


def transition_matrix_by_recording(frame, alpha=1.0):
    """Estimate transitions within each recording, never across recording boundaries."""
    counts=np.full((3,3),float(alpha)); idx={s:i for i,s in enumerate(STATES)}
    for _, group in frame.sort_values(['recording','window']).groupby('recording',sort=True):
        seq=[idx[s] for s in group['label'].astype(str) if s in idx]
        for a,b in zip(seq[:-1],seq[1:]): counts[a,b]+=1
    return counts/counts.sum(axis=1,keepdims=True),counts
