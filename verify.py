"""Offline checks for the KP-I multi-lump stability certificate. Standard library, plus extra diagnostics if NumPy is installed."""
import os
import cmath
for name in ("OMP_NUM_THREADS","VECLIB_MAXIMUM_THREADS","OPENBLAS_NUM_THREADS","MKL_NUM_THREADS"):
    os.environ[name] = "1"
from fractions import Fraction as F

if not __debug__:
    raise RuntimeError("Run with assertions enabled")

from itertools import product, combinations, permutations
from math import sqrt, pi, log, exp
from cmath import log as clog
from random import Random


# x,y are such that Y=sqrt(c)y.  Use a small exact rational complex type.
class C:
    def __init__(self, x=0, y=0):
        self.x, self.y = F(x), F(y)
    def __repr__(self):
        return f"({self.x}+{self.y}i)"
    def __add__(self, b):
        b = as_c(b)
        return C(self.x+b.x, self.y+b.y)
    __radd__ = __add__
    def __neg__(self):
        return C(-self.x, -self.y)
    def __sub__(self, b):
        return self + (-b)
    def __rsub__(self, b):
        return -self+b
    def __mul__(self, b):
        b = as_c(b)
        return C(self.x*b.x-self.y*b.y, self.x*b.y+self.y*b.x)
    __rmul__ = __mul__
    def conj(self):
        return C(self.x, -self.y)
    def __truediv__(self, b):
        b = as_c(b)
        t = self*b.conj()
        n = b.x*b.x+b.y*b.y
        return C(t.x/n, t.y/n)
    def __rtruediv__(self, b):
        return as_c(b)/self
    def __eq__(self, b):
        return self.x == as_c(b).x and self.y == as_c(b).y
    def __pow__(self, n):
        assert n >= 0
        out = C(1)
        for _ in range(n):
            out *= self
        return out

def as_c(b):
    return b if isinstance(b, C) else C(b)

I = C(0, 1)


def lax_and_lump():
    # Frequencies are (p,sqrt(3)*r). Off-diagonal Lax coefficients.
    z = C(F(5, 3), F(-1, 4))
    def ell(p, r):
        return -p*p+2*I*z*p-r
    def b0(p):
        return -4*(z+I*p)**3
    def b1(p, q, m):
        return -3*I*(p+q)-6*z+3*I*m
    cnt = 0
    for p, q, r, s in product(map(F, range(-3, 4)), repeat=4):
        if p == q:
            continue
        a, b = p-q, r-s
        v = b0(p)-b0(q)+b1(p,q,b/a)*(ell(q,s)-ell(p,r))
        assert v == I*(a**3+3*b*b/a)
        cnt += 1
    for a,b,m,n,k in product(map(F, [-2, 1, 3]), repeat=5):
        p = k+a+b
        pair = b1(p,k+b,m)-b1(k+b,k,n)+b1(p,k+a,n)-b1(k+a,k,m)
        assert pair == -6*I*(a+b)
    for s,x,Y in product([F(1,4), F(2,3), F(1)], map(F, range(-3,4)), map(F, range(-2,3))):
        tau = x*x+Y*Y+1/(4*s*s)
        P = x-I*Y-1/(2*s)
        Pt = x-I*Y+1/(2*s)
        Q = 4/tau-8*x*x/tau**2
        assert (P*Pt).x == -Q*tau**2/4
        for sign, f in [(1,P),(-1,Pt)]:
            # direct derivatives of f/tau
            dx = 1/tau-2*x*f/tau**2
            dY = -I/tau-2*Y*f/tau**2
            dxx = -4*x/tau**2-2*f/tau**2+8*x*x*f/tau**3
            assert dxx+sign*2*s*(dx+I*dY)+Q*f/tau == 0
            if x == Y == 0:
                assert dxx+sign*2*s*(dx-I*dY)+Q*f/tau != 0
    # beta integrals for mass at c=1, divided by pi
    assert 16*(F(9,81)+F(1,18)) == F(8,3)
    print("Lax commutators,",cnt,"linear cases, rational lump and opposite-sign control OK")


def wheels():
    for n in range(2, 8):
        edges = [(0,j+1) for j in range(n)]+[(j+1,(j+1)%n+1) for j in range(n)]
        margin = 2*n
        for bit in range(1, (1<<(2*n))-1):
            marks = list(range(n+1))
            j = rank = 0
            for k,(u,v) in enumerate(edges):
                if bit & (1<<k):
                    j += 1
                    a,b = marks[u],marks[v]
                    if a != b:
                        marks = [a if q==b else q for q in marks]
                        rank += 1
            margin = min(margin, 2*rank-j)
        assert margin == (0 if n==2 else 1)
    print("Wheel rank test n=3..7 OK, n=2 failure detected")


def omega(k):
    x,y = k
    return x**3+3*y*y/x


def residue(offsets, z):
    # Integrate r by exact simple poles. Integrate p by 16-point Gauss quadrature.
    nodes = [(.0950125098376374,.1894506104550685),(.281603550779259,.182603415044924),
             (.458016777657227,.169156519395003),(.617876244402644,.149595988816577),
             (.755404408355003,.124628971255534),(.865631202387832,.095158511682493),
             (.944575023073233,.062253523938648),(.98940093499165,.027152459411754)]
    def integrand(i,p):
        ti,vi=offsets[i]
        t=1+0j
        for j,(tj,vj) in enumerate(offsets):
            if i==j:
                continue
            t *= (tj-ti)*(2j*z-2*p-ti-tj)-(vj-vi)
        return 1/t
    out=0j
    for i,(t,v) in enumerate(offsets):
        for x,w in nodes:
            for sg in [-1,1]:
                out += (t*w/2)*integrand(i,(sg*x-1)*t/2)
    return -2j*out  # divided by 1/(4*pi*alpha)


def loops():
    z = C(F(2),F(3,5))
    count = res = 0
    for a,b,m,n in product(map(F, range(-3,4)), repeat=4):
        d=a+b
        if a*b*d==0:
            continue
        ks=[(a,a*m),(b,b*n),(-d,-a*m-b*n)]
        om = sum(map(omega,ks))
        plus = minus = 1
        for x,y in ks:
            plus *= z+I*(y/x+x)/2
            minus *= z+I*(y/x-x)/2
        assert plus-minus == -I*om/12
        if om==0:
            assert (m-n)**2==d*d
            res += 1
        count+=1
    rng=Random(88)
    def sym(keys,z):
        vals=[]
        for seq in permutations(keys):
            off=[(0.,0.)]
            for x,y in seq[:-1]:
                p,r=off[-1]
                off.append((p-x,r-y))
            vals.append(residue(off,z))
        return sum(vals)/len(vals)
    for it in range(36):
        n=3+it%2
        keys=[(rng.uniform(.4,1.4),rng.uniform(-1.,1.)) for _ in range(n-1)]
        keys.append(tuple(-sum(vals) for vals in zip(*keys)))
        zz=3.2+.45j
        k=sym(keys,zz)
        om=sum(map(omega,keys))
        short=0j
        for i,j in combinations(range(n),2):
            merged=tuple(keys[i][d]+keys[j][d] for d in (0,1))
            sh=[v for l,v in enumerate(keys) if l not in (i,j)]+[merged]
            short+=merged[0]*sym(sh,zz)
        assert abs(om*k/n+3*short/(n*(n-1)/2)) < 3e-11
        if n==3:
            def w(x,y):
                return (clog(zz+.5j*(y/x+x))-clog(zz+.5j*(y/x-x)))/(1j*x)
            assert abs(sym([keys[0],tuple(-x for x in keys[0])],zz)-w(*keys[0]))<1e-12
            assert abs(om*k-3*sum(x*w(x,y) for x,y in keys))<2e-11
            # Complex multiplier has an O(1/a) imaginary correction.
            low=sym(keys,1000)*1000**3
            high=sym(keys,2000)*2000**3
            assert abs(high+.25)<.51*abs(low+.25)
            assert abs(2*high-low+.25)<1.e-6
    print("Log product", count, "cases including", res, "resonances. Independent quadrature loops 2,3,4 OK")


def scalar_tests():
    # Test Poisson lower and upper bounds and the finite zero contribution.
    from math import atan, log1p
    count=0
    for a,x,m in product([1.,3.,17.,64.], [.01,.3,1.,5.,30.,500.], [-13.,-3.,-.1,0.,1.,40.]):
        w = a/x*(atan((m/sqrt(3)+x)/(2*a))-atan((m/sqrt(3)-x)/(2*a)))
        sym = 6*a*a*(1-w)
        r2 = x*x+m*m
        assert .33*min(a*a,r2) <= sym <= 6.0001*min(a*a,r2)
        count += 1
    def Z(a,s,b):
        return a*a*(2*s-.5*a*log1p(4*a*s/((a-s)**2+b*b)))
    for s,b in product([.1, .3, 1., 5.], [0.,1.,5.,-2.,30.,1e4]):
        for k in [2.01, 3., 4., 10., 100., 1000.]:
            a = k*s
            assert abs(Z(a,s,b)-2*s*(a*b)**2/(a*a+b*b)) <= s**3
        a = 1000*max(s,abs(b))
        assert abs(Z(a,s,b)-2*s*b*b+2*s**3/3) < 4.e-6*s*(s*s+b*b)
    for c in [1.,4.,9.]:
        alpha=1/sqrt(3)
        d=16*pi*alpha
        s=sqrt(c/12)
        mass=d*s
        assert abs(mass-8*pi*sqrt(c)/3)<1.e-13
        assert abs(mass*c/6-2*mass**3/d**2)<1.e-12
        assert abs(48*pi*alpha*(-2*s*s)*2/d+c)<1.e-13
    print("Quadratic symbol",count,"cases. Poisson and zero weights, mass & Hessian constants OK")


def evolution():
    # Discrete longitudinal Fourier nodes. Compare the actual growing-block
    # minor for a piecewise constant skew perturbation with the Hermitian bound.
    rng=Random(2026)
    def matmul(A,B):
        return [[sum(a*b for a,b in zip(row,col)) for col in zip(*B)] for row in A]
    def expmat(A,t):
        n=len(A)
        result=[[int(i==j) for i in range(n)] for j in range(n)]
        term=result
        for k in range(1,35):
            term=[[v*t/k for v in row] for row in matmul(A,term)]
            result=[[x+y for x,y in zip(X,Y)] for X,Y in zip(result,term)]
        return result
    def det(A):
        if len(A)==1:
            return A[0][0]
        return sum((-1)**j*x*det([row[:j]+row[j+1:] for row in A[1:]]) for j,x in enumerate(A[0]))
    worst=0.
    for n in (2,4,6):
        for case in range(16):
            z=rng.uniform(.3,2.)+1j*rng.uniform(-.5,.5)
            p=[(2*i+1-n)/n for i in range(n)]
            D=[1j*sqrt(3)*(-k*k+2j*z*k) for k in p]
            U=[[int(i==j) for i in range(n)] for j in range(n)]
            for _ in range(5):
                coeff={0:rng.random()}
                for k in range(1,n):
                    coeff[k]=rng.random()+1j*rng.uniform(-1.,1.)
                    coeff[-k]=coeff[k].conjugate()
                G=[[int(i==j)*D[i]+1j*coeff[i-j] for j in range(n)] for i in range(n)]
                U=matmul(expmat(G,.1),U)
            b=n//2
            vol=abs(det([row[:b] for row in U[:b]])*cmath.exp(-sum(D[:b])*.5))
            assert vol <= 1.+1.e-11
            worst=max(worst,vol)
    # Reversing the projection can fail. Opposite off-diagonal pulses
    # with p=+-1/2 and real z. Drop the scalar imaginary part.
    pulse=lambda sg: expmat([[2,sg*1j],[sg*1j,-2]],.5)
    U=matmul(pulse(-1),pulse(1))
    assert abs(U[0][0])*exp(-2)<1.
    wrong=abs(U[1][1])*exp(2)
    assert wrong>1.
    print("Growing minor, 48 tests. Maximum modulus",format(worst,'.8f'),"wrong projection",format(wrong,".5f"))


def endpoint():
    # y entries are in units of i sqrt(3).
    def entry(p,q):
        return [p+q,p*p-q*q,4*(p+q-p**3-q**3)]
    def poly(v):
        x,y,t=v
        return x**4-4*x*x+x*t+3*y*y
    def cross(p,q,r,s):
        return poly([a-b for a,b in zip(entry(p,q),entry(r,s))])
    vals=[F(1,64),F(1,8),F(1,3),F(3,4),F(1)]
    for p,q,r,s in product(vals,repeat=4):
        assert poly(entry(p,q))==0
        assert cross(p,q,r,s)==12*(p+q)*(r+s)*(p-r)*(s-q)
        assert cross(p,q,r,s)/((p+q)*(r+s))+cross(p,s,r,q)/((p+s)*(r+q))==0
    for p in vals[:-1]:
        for d in (p-1,p+1):
            assert poly([d,1-p*p,4*p*(1-p*p)])==0
    for j in range(6,25):
        h=2.**(-j)
        width=h*h
        rates=[]
        for k in (sqrt(3)*(1-h)-width/2,sqrt(3)*(1-h)+width/2):
            p=sqrt(1-k/sqrt(3))
            assert abs(k/sqrt(3)-(1-h))<= h/16
            rates.append(4*p*(1-p*p))
        assert min(rates)>3.7*sqrt(h) and max(rates)<4.2*sqrt(h)
        T=2*log(1/h)/min(rates)
        assert -.5/h**2+10*T < -5*log(1/h)
        assert abs(h**(-.75)*sqrt(width)-h**.25) < 1.e-14
    print("Line edge, 625 exact four-parameter identities and 19 bandwidth tests OK")


def direct_lump_test():
    # No determinant formula is used in the solver. March the conjugated
    # transverse equation by half free steps and a unitary Cayley potential
    # step. The partial Fourier transform of Q_c is
    # 4*pi*abs(p)*exp(-abs(p)*sqrt(c*y*y+3/c)). QR tracks the volume growth.
    try:
        import numpy as np
    except ImportError:
        print("Standalone core complete. Optional transverse QR check needs NumPy.")
        return

    def crossing(zs,band,n,Y,steps,L=None):
        a=1/sqrt(3)
        dx=band/n
        p=(-n+.5+np.arange(2*n))*dx
        diff=np.abs(p[:,None]-p[None,:])
        if L is not None:
            phase=np.exp(-1j*L*(p[:,None]-p[None,:]))
        t=2*Y/steps
        zs=np.array(zs,dtype=complex)
        D=np.exp(.5*t*1j/a*(-p*p+2j*zs[:,None]*p))
        X=np.zeros((len(zs),2*n,n),dtype=complex)
        X[:,:n,:]=np.eye(n)
        I=np.eye(2*n)
        logvol=np.zeros(len(zs))
        for j in range(steps):
            y=-Y+t*(j+.5)
            V=1j*t*dx/a*diff*np.exp(-diff*sqrt(y*y+3))
            if L is not None:
                V+=1j*t*dx/a*diff*np.exp(-diff*sqrt(4*y*y+.75))*phase
            U=np.linalg.solve(I-V,I+V)
            X=D[:,:,None]*(U@(D[:,:,None]*X))
            X,tri=np.linalg.qr(X,mode="reduced")
            logvol+=np.log(np.abs(tri.diagonal(axis1=1,axis2=2))).sum(axis=1)
            logvol-=2*np.log(np.abs(D[:,:n])).sum(axis=1)
        vol=np.exp(logvol)*np.linalg.svd(X[:,:n,:],compute_uv=False).prod(axis=1)
        return vol

    s=sqrt(1/12)
    zs=np.array([.2,s,.4,1.,.5+.4j])
    target=np.abs((zs-s)/(zs+s))
    errors=[]
    for arg in [(3,16,10,200),(4,32,14,560),(4,48,20,1200)]:
        scores=crossing(zs,*arg)
        assert np.isfinite(scores).all() and np.max(scores)<=1.0000001
        errors.append(float(np.max(np.abs(scores-target))))
    assert errors[2]<.005 and errors[2]<errors[1]<errors[0]
    print("Direct Q_1 minor, max errors by refinement:",*(f"{x:.6f}" for x in errors))
    zs=np.array([.2,s,.4,2*s,.84])
    target=np.abs((zs-s)/(zs+s)*(zs-2*s)/(zs+2*s))
    errors=[]
    for L in [0,10,20]:
        scores=crossing(zs,5.5,64,14,840,L)
        assert np.isfinite(scores).all() and np.max(scores)<=1.0000001
        errors.append(float(np.max(np.abs(scores-target))))
    assert errors[2]<.01 and errors[2]<errors[1]<errors[0] and errors[0]>.05
    print("Direct Q_1 + Q_4 minor, product errors at gaps 0,10,20:",*(f"{x:.6f}" for x in errors))


if __name__ == "__main__":
    lax_and_lump()
    wheels()
    loops()
    scalar_tests()
    evolution()
    endpoint()
    direct_lump_test()
    print("PASS. Algebra and finite diagnostics only.")
