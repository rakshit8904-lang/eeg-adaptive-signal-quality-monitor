import numpy as np

def diffuse(x,r=0.08,steps=2):
 if not 0<=r<=0.5: raise ValueError('Explicit diffusion stability requires 0 <= r <= 0.5')
 if int(steps)<0: raise ValueError('steps must be nonnegative')
 u=np.asarray(x,float).copy()
 if len(u)<3 or steps==0:return u
 for _ in range(int(steps)):
  v=u.copy(); v[1:-1]=u[1:-1]+r*(u[2:]-2*u[1:-1]+u[:-2]); u=v
 return u
