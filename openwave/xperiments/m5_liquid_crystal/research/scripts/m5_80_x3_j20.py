# M5.80, J-20
# refutation attempt 3
# run from the repository root: M5_80_PAGES_DIR=<folder> python3 -I -B openwave/xperiments/m5_liquid_crystal/research/scripts/m5_80_x3_j20.py
# reads pages of the paper (version 4.0), which is not in the repository: without it the stored output is the record; <folder> is made by python3 openwave/xperiments/m5_liquid_crystal/research/scripts/m5_80_run_all.py --pages <folder>
"""J-20. Ranges: p. 3 (both tables), p. 5, table of p. 140, best card pp. 137, 143. Optional: PGM of Fig. 2 at 600 dpi to place the best card's diamond."""
import os, sys, numpy as np
r1,r2,band=(1.37,1.51),(1.40,1.51),(1.1,1.4); col={'localized':(1.31,1.41),'at rest':(1.36,1.45),'spins exact':(1.37,1.51)}; ga=1.2754
print("inputs",r1,r2,band,col)
def owner(r): return [k for k,c in col.items() if c==r]
print("owner of 1.37-1.51:",owner(r1),"; of 1.40-1.51:",owner(r2)); print("low ends meet within half a digit:",r1[0]+.005>=r2[0]-.005)
print("same row of p. 3, '+8 to +19 %':",[round(ga*k,3) for k in(1.08,1.19)],"; 1.40-1.51 would be",[round((k/ga-1)*100,1) for k in r2],"%")
loc=1.35; print("best card: localized 1.35 (p. 137) +0.135 =",round(loc+.135,3),"(rc2's 1.48); -0.088 =",round(loc+.135-.088,3),"(1.39, now)")
f=[r1[0]/col['localized'][0], r1[1]/col['at rest'][1]]; print("raise by exact spins read off the table: low end over localized",round(f[0],3),", high end over at rest",round(f[1],3))
print(" applied to the best card, from 1.35 to 1.39:",[round(1.35*min(f),2),round(1.397*max(f),2)],"; applied to rc2's 1.48:",[round(1.48*k,2) for k in sorted(f)])
if "M5_80_PAGES_DIR" in os.environ:
    raw=open(os.path.join(os.environ["M5_80_PAGES_DIR"],"fig2_600dpi.pgm"),'rb').read().split(b'\n',3); W,H=map(int,raw[1].split()); im=np.frombuffer(raw[3][:W*H],np.uint8).reshape(H,W)
    dark=im<40
    s=W/1100                       # crop of 1100 px at 300 dpi
    ax=[]                          # ticks below the axis line
    row=int(1138*s); xs=np.where(dark[row,int(400*s):int(920*s)])[0]+int(400*s); gr=np.split(xs,np.where(np.diff(xs)>3)[0]+1); t=[q.mean() for q in gr]; print("tick centers",[round(z/s,1) for z in t])
    lab=[.5,.7,1,1.4,2]; p=np.polyfit(t,np.log(lab),1); print("axis fit residual",np.abs(np.polyval(p,t)-np.log(lab)).max())
    def dia(y,x0,x1):
        sub=dark[int((y-7)*s):int((y+7)*s),int(x0*s):int(x1*s)]; return (np.where(sub)[1].mean()+int(x0*s))
    for n,y,x0,x1,ref in(('g_A',748,695,725,ga),('mu_V',338,628,655,4.706),('mu_S',372,546,574,.880),('sigma_N',816,714,732,51.5)):
        z=dia(y,x0,x1); q=np.exp(np.polyval(p,z)); print(f"diamond {n}: ratio {q:.3f} -> {q*ref:.3f}")
    print("middle of 1.40-1.51:",1.455,"; of 1.37-1.51:",1.44,"; best card at rest, p. 143: 1.39")
if "M5_80_PAGES_DIR" in os.environ:
    mv,ms=[np.exp(np.polyval(p,dia(y,a,b)))*r for y,a,b,r in((338,628,655,4.706),(372,546,574,.880))]
    mup=(mv+ms)/2; print(f"check of the diamond's meaning: mu_p of the diamonds {mup:.3f}, lacking {2.792847-mup:.3f} (V-19); p. 140, best card: 0.24-0.44, middle 0.34")
print("failing input: 1.36-1.45 must be recognized as a column ->",owner((1.36,1.45)),"; 1.40-1.51 ->","FLAGGED, no column" if not owner(r2) else "column")
