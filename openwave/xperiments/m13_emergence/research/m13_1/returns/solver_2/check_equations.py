# symbolic check of n(r), the two printed equations, and the massless tail series used in solve.py
import sympy as sp
x,y,z=X=sp.symbols('x y z',real=True); f,m,M,g=sp.symbols('f m M g',positive=True)
R=sp.symbols('R',positive=True); Fs=sp.Function('F'); ws=sp.Function('w')
tau=[sp.Matrix([[0,1],[1,0]]),sp.Matrix([[0,-sp.I],[sp.I,0]]),sp.Matrix([[1,0],[0,-1]])]
rr=sp.sqrt(x*x+y*y+z*z); F0,F1=sp.symbols('F0 F1',real=True)
nt=[X[a]/rr for a in range(3)]
nn=sum((nt[a]*tau[a] for a in range(3)),sp.zeros(2))
U=sp.cos(F0)*sp.eye(2)+sp.I*sp.sin(F0)*nn
pt={x:sp.Rational(2,7)*R,y:sp.Rational(3,7)*R,z:sp.Rational(6,7)*R}   # generic direction, |x|=R
def d(i): # chain rule: F depends on r
    return (U.diff(F0)*F1*X[i]/rr+U.diff(X[i])).subs(pt)
dU=[d(i).applyfunc(sp.simplify) for i in range(3)]; U0=U.subs(pt).applyfunc(sp.simplify); Ud=U0.H
L=[Ud*a for a in dU]
n=-sum(sp.LeviCivita(i,j,k)*(L[i]*L[j]*L[k]).trace() for i in range(3) for j in range(3) for k in range(3))/(24*sp.pi**2)
print('n - printed =',sp.simplify(sp.expand(n)+F1*sp.sin(F0)**2/(2*sp.pi**2*R**2)))
kin=sp.simplify(sp.expand(sum((a.H*a).trace() for a in dU)))
print('Tr dU^+dU - 2(F\'^2+2 sin^2F/r^2) =',sp.simplify(kin-2*(F1**2+2*sp.sin(F0)**2/R**2)))
print('Tr(1-U) =',sp.simplify((sp.eye(2)-U0).trace()))
F=Fs(R); w=ws(R); nr=-F.diff(R)*sp.sin(F)**2/(2*sp.pi**2*R**2)
Lag=R**2*(f**2/2*(F.diff(R)**2+2*sp.sin(F)**2/R**2)+f**2*m**2*(1-sp.cos(F))-w.diff(R)**2/2-M**2*w**2/2+g*w*nr)
EL=lambda q: sp.diff(Lag,q)-sp.diff(sp.diff(Lag,q.diff(R)),R)
c=g/(2*sp.pi**2)
e1=F.diff(R,2)+2/R*F.diff(R)-sp.sin(2*F)/R**2-m**2*sp.sin(F)-c*w.diff(R)*sp.sin(F)**2/R**2
e2=w.diff(R,2)+2/R*w.diff(R)-M**2*w-c*F.diff(R)*sp.sin(F)**2/R**2
print('EL_F/(-r^2) - printed F eq =',sp.simplify(sp.expand_trig(sp.expand(-EL(F).subs(f,1)/R**2-e1))))
print('EL_w/r^2 - printed w eq =',sp.simplify(sp.expand(EL(w)/R**2-e2)))
print('w field eq - printed w eq =',sp.simplify(sp.expand(w.diff(R,2)+2/R*w.diff(R)-M**2*w+g*nr-e2)))
# massless tail F=u-u^3/21+2u^5/385, u=B/r^2: residual of r^2F''+2rF'-sin 2F, sin expanded to F^5
B=sp.symbols('B'); u=B/R**2; t=u-u**3/21+sp.Rational(2,385)*u**5
s2=2*t-sp.Rational(4,3)*t**3+sp.Rational(4,15)*t**5
res=sp.Poly(sp.expand((R**2*t.diff(R,2)+2*R*t.diff(R)-s2).subs(R,1)),B)
print('tail residual coefficients of B^1..B^6:',[res.coeff_monomial(B**k) for k in range(1,7)])
