import numpy  as np
import scipy
import math
from scipy import linalg
import matplotlib
from matplotlib import pyplot as plt
import scipy.linalg 
import source as mycode

def Inner_product(O1,O2,psi):

    v1 = O1.dot(psi)
    v2 = O2.dot(psi)

    return np.vdot(v1,v2)

A = np.load('List_of_a.npy')
B = np.load('List_of_b.npy')
V = np.load('List_of_v.npy')

print(len(A))


site = 4 
dim = 2**site 

HX = mycode.H_X(site)
HZ = mycode.H_Z(site)
HZZ = mycode.H_ZZ(site)
J = 4
H = -HX - J*HZZ

eig,vec = np.linalg.eig(H)
idx = np.argsort(eig)[0]
E0 = eig[idx]
GS = np.zeros(dim,dtype = complex)
for i in range(dim):
    GS[i] = vec[i][idx]



length = len(V)

Lanczos = np.zeros((length,length),dtype = complex)
for l in range(length-1):
    Lanczos[l][l] = B[l]
    Lanczos[l][l+1] = A[l+1]
    Lanczos[l+1][l] = A[l+1]
Lanczos[length-1][length-1] = B[length-1]

v0 = V[0]

# v1 = V[1]
# v2 = V[2]
# b0 = B[0]
# a0 = A[0]0
# a1 = A[1]
# b1 = B[1]
# a2 = A[2]
# L2 = Lanczos.dot(Lanczos)
# Hv0 = H.dot(v0) - v0.dot(H)
# HHv0 = H.dot(Hv0) - Hv0.dot(H)

# print(L2[0][0])
# print(Inner_product(v0,HHv0,GS))

# # print(mycode.matrix_norm(HHv0 - (a1*a1+b0*b0)*v0 - (a1*b0 + a1*b1)*v1 - a1*a2*v2,dim))

# print(a1*a1 + b0*b0)
# print(Lanczos)

T=100
X_axis = np.zeros(T)
Y1_axis = np.zeros(T)
Y2_axis = np.zeros(T)

for t in range(T):

    U = scipy.linalg.expm(1j*H*t)
    EV0 = U.dot(v0).dot(np.conj(U).T)
    eLt = scipy.linalg.expm(1j*Lanczos*t)

    X_axis[t] = t
    Y1_axis[t] = Inner_product(v0,EV0,GS).real 
    Y2_axis[t] = eLt[0][0].real 


plt.scatter(X_axis,Y1_axis)
plt.scatter(X_axis,Y2_axis)
plt.show()
