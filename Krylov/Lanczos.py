import numpy  as np
import scipy
import math
from scipy import linalg
import matplotlib
from matplotlib import pyplot as plt 
import source as mycode


def Inner_product(O1,O2,psi):

    v1 = O1.dot(psi)
    v2 = O2.dot(psi)

    return np.vdot(v1,v2)

site = 4 
dim = 2**site 

HX = mycode.H_X(site)
HZ = mycode.H_Z(site)
HZZ = mycode.H_ZZ(site)
J = 4
H = -HX - J*HZZ


eig,vec = np.linalg.eig(H)
idx = np.argsort(eig)[0]
GS = np.zeros(dim,dtype = complex)
for i in range(dim):
    GS[i] = vec[i][idx]


V0 = mycode.SingleZ(0,site)


List_of_a = []
List_of_b = []
List_of_v = []



a0 = math.sqrt(Inner_product(V0,V0,GS).real)
v0 = V0/a0 
Hv0 = H.dot(v0) - v0.dot(H)
b0 = Inner_product(v0,Hv0,GS)

print(b0)

List_of_a.append(a0)
List_of_b.append(b0)
List_of_v.append(v0)



V1 = Hv0 - b0*v0
a1 = math.sqrt(Inner_product(V1,V1,GS).real)

v1 = V1/a1 
Hv1 = H.dot(v1) - v1.dot(H)
b1 = Inner_product(v1,Hv1,GS)

List_of_a.append(a1)
List_of_b.append(b1)
List_of_v.append(v1)

v_pre = np.zeros((dim,dim),dtype = complex)
v_now = np.zeros((dim,dim),dtype = complex)
for x in range(dim):
    for y in range(dim):
        v_pre[x][y] = v0[x][y]
        v_now[x][y] = v1[x][y]

a = a1 
b = b1

Cutoff = 500

for n in range(1,Cutoff):

    V_next = H.dot(v_now) - v_now.dot(H) - b*v_now - a*v_pre 
    a = math.sqrt(Inner_product(V_next,V_next,GS).real)

    if(a < 0.001):
        break

    v_next = V_next/a
    Hv_next = H.dot(v_next) - v_next.dot(H)
    b = Inner_product(v_next,Hv_next,GS)

    List_of_a.append(a)
    List_of_b.append(b)
    List_of_v.append(v_next)


    for x in range(dim):
        for y in range(dim):
            v_pre[x][y] = v_now[x][y]
            v_now[x][y] = v_next[x][y]


np.save('List_of_a.npy',List_of_a)
np.save('List_of_b.npy',List_of_b)
np.save('List_of_v.npy',List_of_v)