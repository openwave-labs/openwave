# M5.80, J-1
# refutation attempt 1
# run from the repository root: python3 -I -B openwave/xperiments/m5_liquid_crystal/research/scripts/m5_80_x1_j1_dwaves.py
"""J-1. Own route: D waves projected from the p^4 contact amplitude (sympy), loop constants by inverting V-13,
then the card's constants rebuilt from the commutator and the amplitude modes."""
import sympy as sp, math
print("INPUTS: Mpi=139.57, Fpi=92.2 MeV (p.9); l1bar=-0.4(6), l2bar=4.3(1), gamma=1/3,2/3 (p.41; V-9, V-11); MZ=4.18 GeV (p.44);")
print("        MZ=889, MH=5000 MeV give +0.01086 to l1 (p.256); loop constants 49/40, 27/20 from V-13; V-12 used as a cross-check")
M,F=139.57,92.2
# --- 1 contact amplitude from l1 (d pi.d pi)^2 + l2 (d_mu pi.d_nu pi)^2, with l3 and l4 kept as terms at most linear in s
l1,l2,a,b,q,z,m,f=sp.symbols('l1 l2 a b q z m f')
s=4*(m**2+q**2); t=-2*q**2*(1-z); u=-2*q**2*(1+z)
A=lambda s,t,u:(2*l1*(s-2*m**2)**2+l2*((t-2*m**2)**2+(u-2*m**2)**2))/f**4+a+b*s   # a,b: any tree, l3, l4 piece
T0=3*A(s,t,u)+A(t,s,u)+A(u,t,s); T2=A(t,s,u)+A(u,t,s)
def Dlen(T): # t_l = 1/(64 pi) int P_l T dz ; t_l -> q^(2l) a_l
    tl=sp.integrate(sp.expand(sp.legendre(2,z)*T),(z,-1,1))/(64*sp.pi)
    return sp.simplify(sp.limit(sp.expand(tl)/q**4,q,0))
d0,d2=Dlen(T0),Dlen(T2)
print("contact a2^0 =",sp.factor(d0),"   contact a2^2 =",sp.factor(d2),"   (a and b, that is l3, l4 and the tree, have dropped out)")
assert not (d0.free_symbols|d2.free_symbols)&{a,b}
# compare with the coefficients of V-12: d l_n^r = gamma_n/(32 pi^2) d lbar_n
c=lambda e,v,g: sp.simplify(sp.diff(e,v)*g/(32*sp.pi**2)*1440*sp.pi**3*f**4)
print("weights of l1bar, l2bar in units 1/(1440 pi^3 F^4): isospin 0:",c(d0,l1,sp.Rational(1,3)),c(d0,l2,sp.Rational(2,3))," isospin 2:",c(d2,l1,sp.Rational(1,3)),c(d2,l2,sp.Rational(2,3)))
# --- 2 lengths by solving V-13
def lengths(x1,x2):
    N=480*math.pi**3*F**4
    A1=(x1-49/40)/N; A2=(x2-27/20)/N     # A1=-a0+4a2 ; A2=a0-a2
    a2=(A1+A2)/3; a0=A2+a2
    v12=((x1+4*x2-53/8)/(1440*math.pi**3*F**4),(x1+x2-103/40)/(1440*math.pi**3*F**4))
    assert abs(a0-v12[0])<1e-15 and abs(a2-v12[1])<1e-15
    return 1e3*a0*M**4,1e3*a2*M**4
print("data's constants: 10^3 a2^0, a2^2 = %.3f %.3f"%lengths(-.4,4.3), " l1bar +-0.6: a2^2 = %.3f to %.3f"%(lengths(-1,4.3)[1],lengths(.2,4.3)[1]))
# --- 3 the card
def card(x1,x2,g1,g2,shift=0.):
    L=-(g1*x1+g2*x2)/(g1+g2)          # ln(M^2/mu^2) where l1+l2=0
    mu=M*math.exp(-L/2); l2r=g2*(x2+L)/(32*math.pi**2)
    if l2r<=0: return mu,None,None,None
    eS=1/math.sqrt(4*l2r)
    back1=32*math.pi**2*(-l2r+shift)/g1-L; back2=32*math.pi**2*l2r/g2-L
    return mu,eS,back1,back2
g=(1/3,2/3)
r=card(-.4,4.3,*g); print("commutator alone: mu*=%.1f MeV, eS=%.2f, returns l1bar=%.4f l2bar=%.4f"%r)
for x1 in(-1.,.2):
  for x2 in(4.2,4.4): print("   at the ends l1bar=%.1f l2bar=%.1f: mu*=%.0f eS=%.2f returns %.4f %.4f"%((x1,x2)+card(x1,x2,*g)))
w=(0.01086-F**2/889**2)*5000**2/F**2
print("weight of the second mode from p.256: %.3f (1/3 within rounding)"%w)
for MZ in(4180.,889.,1e9):
    sh=F**2/MZ**2+F**2/5000**2/3
    r=card(-.4,4.3,*g,sh); a=lengths(r[2],r[3])
    print("MZ=%.0f: shift of l1 %.5f, l1bar=%.3f = %.2f sigma, lengths %.3f %.3f"%(MZ,sh,r[2],(r[2]+.4)/.6,*a))
print("the 1 sigma condition alone, two modes: MZ >= %.2f GeV"%(F/math.sqrt(.6/3/(32*math.pi**2)-F**2/5000**2/3)/1e3))
r=card(-.4,4.3,2/3,1/3); print("FAILING INPUT gamma exchanged: mu*=%.1f MeV, not 547:"%r[0],"FLAGGED" if abs(r[0]-547)>5 else "MISSED")
