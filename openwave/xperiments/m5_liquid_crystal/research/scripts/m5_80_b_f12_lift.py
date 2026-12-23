# M5.80, F-12
# reader B
# run from the repository root: python3 -I -B openwave/xperiments/m5_liquid_crystal/research/scripts/m5_80_b_f12_lift.py
"""F-12: what the sign of charge needs: degree of the body-frame axis under flips of u and e1."""
import numpy as np
print("inputs: e1~ = u^-1 e1, u a unit quaternion, p.18; 'a relative-sign lift distinguishes the two charge signs while keeping the headless top line', p.19")
def qm(a,b): return np.stack([a[...,0]*b[...,0]-(a[...,1:]*b[...,1:]).sum(-1),*(np.moveaxis(a[...,:1]*b[...,1:]+b[...,:1]*a[...,1:]+np.cross(a[...,1:],b[...,1:]),-1,0))],-1)
th=np.linspace(0,np.pi,161); ph=np.linspace(0,2*np.pi,321); t,p=np.meshgrid(th,ph,indexing='ij')
r=np.stack([np.sin(t)*np.cos(p),np.sin(t)*np.sin(p),np.cos(t)],-1)
f=.7*np.sin(t)*np.cos(p); a=np.stack([f,.3*np.cos(t),.2*np.sin(t)*np.sin(p)],-1); A=np.linalg.norm(a,axis=-1,keepdims=True)+1e-15
u=np.concatenate([np.cos(A),np.sin(A)*a/A],-1); e=qm(u,np.concatenate([0*r[...,:1],r],-1))   # smooth pion dressing, e1 = u e1~
def deg(u,e):
    d=qm(u*np.array([1,-1,-1,-1]),e)[...,1:]; s=0
    for (i,j,k) in(((0,0),(1,0),(1,1)),((0,0),(1,1),(0,1))):
        q=lambda c:d[c[0]:d.shape[0]-1+c[0],c[1]:d.shape[1]-1+c[1]]; x,y,z=q(i),q(j),q(k)
        s+=2*np.arctan2((x*np.cross(y,z)).sum(-1),1+(x*y).sum(-1)+(y*z).sum(-1)+(z*x).sum(-1)).sum()
    return s/4/np.pi
print("  orthogonality u.e1: %.1e"%abs((u*e).sum(-1)).max())
D={k:deg(a*u,b*e) for k,(a,b) in {"(u, e1)":(1,1),"(-u, e1)":(-1,1),"(u, -e1)":(1,-1),"(-u, -e1)":(-1,-1)}.items()}
for k,x in D.items(): print("  degree for %-10s %+.6f"%(k,x))
print("  the degree is a function of the pair (u,e1) up to a common sign: a relative sign is enough, u itself may stay headless")
M=lambda u:np.einsum('...i,...j',u,u); print("  the even pin sees uu^T only: change under u -> -u %.1e; n^T uu^T n is unchanged"%abs(M(u)-M(-u)).max())
print("consequence for p.134: with the pair identified up to a common sign, (-n, e1) is the same state as (n, -e1), and that is joined to (n, e1) by turning e1, along which the coupling is 'exactly flat' (p.10): one connected vacuum, not two")
print("  a turn of u by pi still is a closed loop in RP^3 and costs 2F^2 m per area, a planar soliton that can end on lines; it does not separate two vacua")
print("standing: sec. 6.4 (sections 2-6 'hold', p.8); search over 'relative-sign', 'sign of charge', 'charge sign', 'oriented lift': no page withdraws the sentence")
print("  the other passages: p.18 'electron and positron need an oriented lift of the frame'; p.20 'an oriented boundary datum of E (its spacetime partner), invisible to M'; p.9 (iv) 'an oriented (spin) lift of the frame'; p.23 'A relative-sign lift alone does not produce a spinorial representation'; p.134 'with an oriented u, which the sign of charge and the odd pin need'")
x=deg(u,e)-deg(-u,-e); y=deg(u,e)-deg(-u,e); print("FAILING INPUT, the claim that a flip of u alone leaves the charge: difference %.3f -> %s"%(y,"flagged" if abs(y)>.5 else "NOT FLAGGED"))
