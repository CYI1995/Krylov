import numpy  as np
import scipy
import math
from scipy import linalg
import matplotlib
from matplotlib import pyplot as plt 
import source as mycode


site = 4 
dim = 2**site 

HX = mycode.H_X(site)
HZ = mycode.H_Z(site)
HZZ = mycode.H_ZZ(site)
J = 0.1
H = -HX - J*HZZ


eig,vec = np.linalg.eig(H)
idx = np.argsort(eig)[0]
E0 = eig[idx]
GS = np.zeros(dim,dtype = complex)
for i in range(dim):
    GS[i] = vec[i][idx]

V0 = mycode.SingleZ(0,site)
Psi = V0.dot(GS)

X_axis = np.zeros(dim)
Y_axis = np.zeros(dim)