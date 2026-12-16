"""Sequence-only reconstructions, gated by agreement with the public examples."""
from pathlib import Path
import numpy as np
from protocol import VIEWS, PRIOR, check

AA = 'ACDEFGHIKLMNPQRSTVWY'
PAAC_ORDER = 'ARNDCQEGHILKMFPSTWYV'
# Property values from https://github.com/Superzchen/iFeature/blob/master/data/PAAC.txt
PROPERTIES = np.array([
    [.62,-2.53,-.78,-.9,.29,-.85,-.74,.48,-.4,1.38,1.06,-1.5,.64,1.19,.12,-.18,-.05,.81,.26,1.08],
    [-.5,3,.2,3,-1,.2,3,0,-.5,-1.8,-1.8,3,-1.3,-2.5,0,.3,-.4,-3.4,-2.3,-1.5],
    [15,101,58,59,47,72,73,1,82,57,57,73,75,91,42,31,45,130,107,43]])
STANDARD = (PROPERTIES-PROPERTIES.mean(1,keepdims=True))/PROPERTIES.std(1,keepdims=True)


def groups(sequence, alphabet):
    mapping = {a:i for i,group in enumerate(alphabet) for a in group}
    return np.array([mapping[a] for a in sequence])


def pairs(x, distance, size):
    return np.bincount(x[:-distance]*size+x[distance:],minlength=size**2)


def encode(sequence):
    x = groups(sequence,AA)
    counts = np.bincount(x,minlength=20)
    one = np.zeros(4200,dtype=np.uint8)
    one[np.arange(len(x))*21+x] = 1
    dr = np.concatenate([counts]+[pairs(x,k,20) for k in (1,2,3)])
    tri = groups(sequence,'AGV ILFP YMTS HNQW RK DE C'.split())
    ks = np.bincount(49*tri[:-2]+7*tri[1:-1]+tri[2:],minlength=343)
    reduced = 'IVM L F WY G P C A S T N HKQR E D'.split()
    z = groups(sequence,sorted(reduced))
    dp = np.concatenate([pairs(z,k,14)/(len(z)-k) for k in (3,2,1)]
                        +[np.bincount(groups(sequence,reduced),minlength=14)/len(z)])
    order = groups(sequence,PAAC_ORDER)
    props = STANDARD[:,order]
    theta = .05*np.array([np.mean((props[:,:-k]-props[:,k:])**2) for k in range(1,6)])
    paac = np.r_[np.bincount(order,minlength=20),theta]/(1+theta.sum())
    return dict(AAC=counts/len(x),Onehot=one,DR=dr,KSCTriad=ks/ks.max(),DP=np.round(dp,3),PAAC=paac)


def reconstruct(out,ids,seq,y):
    from protocol import save, digest
    sample = PRIOR/'dataset/example'
    check(np.array_equal(np.loadtxt(sample/'labels.txt'), y[:10]),'example labels')
    arrays = {}
    for i,s in enumerate(seq):
        for name,row in encode(s).items():
            if name not in arrays:
                arrays[name] = np.empty((len(ids),VIEWS[name]),dtype=row.dtype)
            arrays[name][i] = row
    errors = {}
    for name,matrix in arrays.items():
        ref = np.loadtxt(sample/(name+'.txt'))
        errors[name] = float(np.max(abs(matrix[:10]-ref)))
        check(errors[name] < 1e-10 and np.isfinite(matrix).all(), name+' example mismatch')
    np.savez_compressed(out/'six_views.npz',ids=ids,**arrays)
    save(out/'verification.json',dict(max_abs_error_first_10=errors,rows=len(ids),
        source='Sequence-only reconstruction from PPTPP and the ten public examples',
        code=digest(Path(__file__)),uses_labels=False,uses_cohort_statistics=False))
