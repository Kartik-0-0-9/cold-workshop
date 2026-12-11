"""Run the Task 1 (GP regression) demo and save its plot.

Builds a random 2-D field, sweeps the number of measured points, and plots
RMSE against the number of measurements plus the reconstructed field.
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from plot import plot_task1  # noqa: E402

if __name__ == "__main__":
    plot_task1()

import GPy
import numpy as np
import math
import scipy as sp

class GP:
    def __init__(self,l,sgm,noise):
        self.l = l
        self.sgm = sgm
        self.noise = noise
    def RBF(self,x,y):
        return (self.sgm**2)*np.exp((-np.linalg.norm(x-y)**2)/(2*self.l**2))
    def cholesky(self,X):
        return np.linalg.cholesky(X)
    def kernel_matrix(self, X1, X2):
        return np.array([
        [self.RBF(x1, x2) for x2 in X2]for x1 in X1])   
    def gp_posterior(self,x,y,x_t):
        L = self.cholesky(self.kernel_matrix(x,x)+(self.noise**2*np.identity(x.shape[0])))
        v = np.linalg.solve(L,y)
        a = np.linalg.solve(L.T,v)
        mean = self.kernel_matrix(x_t,x)@ a
        v1 = np.linalg.solve(L,self.kernel_matrix(x,x_t))
        a1 = np.linalg.solve(L.T,v1)
        var = self.kernel_matrix(x_t,x_t)-self.kernel_matrix(x_t,x)@a1
        return mean,var
                               
    def logl(self,y,x):
        L = self.cholesky(self.kernel_matrix(x,x)+(self.noise**2*np.identity(x.shape[0])))
        v = np.linalg.solve(L,y)
        a = np.linalg.solve(L.T,v)
        return -0.5*y.T@a-0.5*np.log(np.linalg.det(self.kernel_matrix(x,x)+(self.noise**2*np.identity(y.shape[0]))))-(len(y)/2)*math.log(2*math.pi)
    def hypopt(self,x,y):
        def obj(p):
          self.l, self.sgm, self.noise = np.exp(p)    
          return -self.logl(y,x)
        init = np.log([self.l,self.sgm,self.noise])
        result = sp.optimize.minimize(obj,init,method = 'L-BFGS-B')
        self.l, self.sgm, self.noise = np.exp(result.x)
        return result
import matplotlib.pyplot as plt
x = np.linspace(0, 10, 100).reshape(-1, 1)
y = np.sin(x).ravel() + np.random.normal(0, 0.1, len(x))
x_t = np.linspace(0, 10, 200).reshape(-1, 1)
gp1 = GP(l=0.1, sgm=0.1, noise=0.01)
rmse = np.zeros(100)
for i in range(1,101):
  x1 = np.linspace(0, 10, i).reshape(-1, 1)
  y1 = np.sin(x1).ravel() + np.random.normal(0, 0.1, len(x1))
  result =gp1.hypopt(x1, y1)
  mean, cov = gp1.gp_posterior(x1, y1, x_t)
  error = np.sin(x_t).ravel() - mean.ravel()
  rmse[i-1] = np.sqrt(np.mean(error**2))
std = np.sqrt(np.maximum(np.diag(cov), 0))
plt.figure(figsize=(10, 6))
plt.scatter(x, y, label="Observations")
plt.plot(x_t, mean, label="GP mean")
plt.plot(np.linspace(1,100,100),rmse,label = "RMSE wrt points")
plt.fill_between(x_t.ravel(),mean - 2*std,mean + 2*std,alpha=0.2,label="95% confidence interval")
plt.legend()
plt.savefig('GP.png')
plt.show()
