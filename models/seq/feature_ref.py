"""After mirroring, select the highest-scoring left-half box.
p = stick_probs(cls, score, kpts)
if facing_left: p[[1,3]] = p[[3,1]]
history.append(np.r_[p, cls is not None])
feats = build_window(history)[None]
"""
import numpy as np

def from_angle(angle, score):
    z = 4*np.cos(np.asarray(angle)[...,None]-np.array([np.pi,1.5*np.pi,0,np.pi/2]))
    m = np.exp(z)
    q = np.asarray(score)[...,None]
    return np.concatenate((1-q,q*m/m.sum(-1,keepdims=True)),axis=-1).astype(np.float32)

def stick_probs(cls, score, kpts21):
    if cls not in (5,2,'thumb','one'):
        return np.array([1,0,0,0,0],np.float32)
    a,b = (4,2) if cls in (5,'thumb') else (8,5)
    x,y = np.subtract(kpts21[a],kpts21[b])[:2]
    return from_angle(np.arctan2(y,x),score)

def build_window(history):
    x = np.zeros((48,6),np.float32)
    x[:,0] = 1
    h = list(history)[-48:]
    if h: x[-len(h):] = h
    return x

def test_features():
    for i,v in enumerate([(-1,0),(0,-1),(1,0),(0,1)],1):
        k=np.zeros((21,3))
        k[4 if i==1 else 8,:2]=v
        p=stick_probs(5 if i==1 else 2,.9,k)
        assert np.isclose(p.sum(),1) and np.argmax(p)==i and np.isclose(p[0],.1)
    assert np.array_equal(stick_probs(None,0,None),[1,0,0,0,0])
    assert (build_window([])[:,0]==1).all()
    assert build_window([[0]*6]*49).sum()==0
    assert build_window([[0]*6]).sum()==47

if __name__=='__main__': test_features()
