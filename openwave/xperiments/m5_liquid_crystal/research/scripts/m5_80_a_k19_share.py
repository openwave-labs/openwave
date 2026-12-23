# M5.80, K-19
# reader A
# run from the repository root: python3 -I -B openwave/xperiments/m5_liquid_crystal/research/scripts/m5_80_a_k19_share.py
"""K-19: largest even share s with chi (1-s) allowed by a02 = -0.0444(10), for every chi the release prints."""
from math import pi
from scipy.stats import norm
print("inputs: a02 = -0.0444(10) (pp. 10, 36; V-2); m = 138.04, 139.57, F = 92.2 (p. 9); chi: 0.2466 (p. 10), 0.247 (pp. 73, 119), 1/4 (p. 10), 0.2618 (p. 100), 0.262 (p. 73), 0.266 (p. 119)")
print("premise: the even pin alone has chi = 0, so with share s of m^2 the quartic is chi (1-s) (p. 99)")
conf=(("68",norm.ppf(.84)),("95",norm.ppf(.975)),("99.7",norm.ppf(.9985)))
S={}
for m in(138.04,139.57):
  k=m*m/(4*pi*92.2**2)
  for c in(.2466,.247,.25,.2618,.262,.266):
    r=[]
    for n,z in conf:
        hi=1-(.0444-z*.001)/(k*c); lo=1-(.0444+z*.001)/(k*c); r.append((max(lo,0),hi)); S[m,c,n]=(max(lo,0),hi)
    print(f"m={m} chi={c}: s in "+"; ".join(f"{n}%: {100*a:.1f} to {100*b:.1f}" if b>0 else f"{n}%: none" for (n,_),(a,b) in zip(conf,r)))
print("s that rounds to 6 percent (5.5 to 6.5):",[k for k,v in S.items() if .055<=v[1]<.065])
print("sign-invariant pin of p. 66, x + chi x^2 + x^3/8 + 5x^4/64: expansion of 2(1-sqrt(1-x)) = x + x^2/4 + x^3/8 + 5x^4/64, so chi = 1/4 and a02 is the odd pin's; an even pin of this form has no smaller |a02| and a02 sets no bound on its share")
print("the other printed route to the number: Ke4, 'more than 94 %' of m_pi^2 linear in the quark mass (p. 119), complement 6 percent; the source's limit (V-66) rests on a00 = 0.221(26) and |lbar3| < 16, not on a02")
print("FAILING INPUT s = 0.2 at 99.7%: rejected for every chi:",all(.2>v[1] for k,v in S.items() if k[2]=='99.7'))
