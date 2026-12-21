"""Exact radial spin trace for the two-determinant Cartesian p-shell fixture.

The spin-summed density is quartic in positions. Three-point Gaussian quadrature
for the center coordinate and the degree-five 14-point spherical rule integrate
its conditional angular average exactly, giving A+B*r^2+C*r^4. Radial Gaussian
moments then use incomplete gamma functions. No QMCPACK ratios/data are used.
"""
import itertools,math
import numpy as np
from scipy.special import gammainc

def pair_reference(coefficients,alpha=2.5,bins=8,cutoff=2.):
    spinors=np.array([[1,1j],[1,-1j],[1,1],[1,-1j]],complex)/math.sqrt(2)
    axes=[0,1,2,0]
    def density(r1,r2):
        amplitude=np.zeros((2,2),complex)
        for coefficient,(a,b) in zip(coefficients,[(0,1),(2,3)]):
            amplitude+=4*alpha*coefficient*(r1[axes[a]]*r2[axes[b]]*np.outer(spinors[a],spinors[b])-
                                          r1[axes[b]]*r2[axes[a]]*np.outer(spinors[b],spinors[a]))
        return np.sum(abs(amplitude)**2)
    sigma=1/math.sqrt(8*alpha)
    normal=[(-math.sqrt(3)*sigma,1/6),(0.,2/3),(math.sqrt(3)*sigma,1/6)]
    sphere=[]
    for axis in range(3):
        for sign in [-1,1]:
            direction=np.zeros(3);direction[axis]=sign;sphere.append((direction,1/15))
    sphere.extend((np.array(signs)/math.sqrt(3),3/40) for signs in itertools.product([-1,1],repeat=3))
    def average(radius):
        total=0.
        for center in itertools.product(normal,repeat=3):
            R=np.array([x[0] for x in center]);weight=math.prod(x[1] for x in center)
            for direction,angular_weight in sphere:
                displacement=radius*direction/2
                total+=weight*angular_weight*density(R+displacement,R-displacement)
        return total
    A=average(0);one=average(1);two=average(2)
    C=(two-4*one+3*A)/12;B=one-A-C
    normalization=2*np.vdot(coefficients,coefficients).real
    integrated=A+B*1.5/alpha+C*3.75/alpha**2
    np.testing.assert_allclose(integrated,normalization,rtol=1e-12,atol=1e-12)
    edges=np.linspace(0,cutoff,bins+1)
    cumulative=(A*gammainc(1.5,alpha*edges**2)+B*1.5/alpha*gammainc(2.5,alpha*edges**2)+
                C*3.75/alpha**2*gammainc(3.5,alpha*edges**2))/normalization
    shell=4*math.pi/3*np.diff(edges**3)
    return dict(pair=(np.diff(cumulative)/shell).tolist(),pair_polynomial=[A,B,C],
                pair_normalization=float(normalization),pair_cutoff=cutoff,pair_bins=bins)
