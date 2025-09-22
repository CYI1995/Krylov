import numpy  as np
import scipy
import math
from scipy import linalg
import matplotlib
from matplotlib import pyplot as plt 
import source as mycode

def signal(t):

    return 0.8*math.cos(t*math.pi/3) + 0.2*math.cos(t*math.pi/4)         

N = 6


Nhalf = int(N/2)
Hankel = np.zeros((Nhalf,Nhalf),dtype = complex)
for n1 in range(Nhalf):
    for n2 in range(Nhalf):
        Hankel[n1][n2] = n1+n2

print(Hankel)
print(Hankel[:,1:3])