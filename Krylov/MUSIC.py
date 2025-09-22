import numpy  as np
import scipy
import math
from scipy import linalg
import matplotlib
from matplotlib import pyplot as plt 
import source as mycode

def signal(t):

    return 0.8*math.cos(t*math.pi/3) + 0.2*math.cos(t*math.pi/4)         

N = 100
T= np.linspace(0,N,N)
S=np.zeros(N,dtype = complex)

for n in range(N):
    S[n] = signal(T[n])

Nhalf = int(N/2)
Hankel = np.zeros((Nhalf,Nhalf),dtype = complex)
for n1 in range(Nhalf):
    for n2 in range(Nhalf):
        Hankel[n1][n2] = S[n1+n2]

rank=4
U,Lambda,V = np.linalg.svd(Hankel)
U_null = U[:,rank:Nhalf]


w = math.pi/3 
vec = np.zeros(Nhalf,dtype = complex)
for n in range(Nhalf):
    vec[n] = signal(T[n])

Unullvec = (np.conj(U_null).T).dot(vec)
print(len(Unullvec))
print(np.vdot(Unullvec,Unullvec))