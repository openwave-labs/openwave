# M5.80, K-14
# reader B
# run from the repository root: python3 -I -B openwave/xperiments/m5_liquid_crystal/research/scripts/m5_80_b_k14_states.py
"""K-14: masses of extra states printed in the cited passages and pages 1-5, against m_pi=138.04 MeV (p.9)."""
S=[("scalar at 2m, the pair's attraction","extra scalar",768,"3, 8 (2m = 768(50))","PRESENT, in use"),("amplitude, M_S = 2m","extra scalar",768,"134","PRESENT, reserve"),
("amplitude M_Z of the V0 card","extra scalar",889,"41, 256","RECORD"),("lower mean","extra scalar",4180,"159","RECORD"),("lower minor split, M_H","extra scalar",5000,"3, 62, 256","PRESENT ('V1's lower tensor modes about 5 GeV')"),
("neutral V1 clock","doublet / clock",200,"3 (lower bound)","PRESENT, a frequency and not a listed state"),("omega","vector, neutral",782.65,"243","measured"),
("body W of the gauged exterior","charged vector",70.025,"19, 256 (UPPER bound m_e/alpha)","STRUCTURE; a control with two photons, not in the action"),("same, other normalization","charged vector",163.3,"19, 256 (UPPER bound)","STRUCTURE; same control"),
("minor split as a light exterior","extra scalar",2.044,"223 (m_out)","RECORD; window closed by pi-pi on p.62"),("closed vortex loops (neutrinos)","lepton",3e-8,"4 (m >~ 30 meV)","PRESENT, a Standard Model particle")]
def run(S):
    f=[]
    for n,c,m,p,s in S:
        b=m<138.04; f+= [n] if b else []; print("  %-38s %-18s %10.4g MeV  p. %-34s %s%s"%(n,c,m,p,s,"  <- BELOW m_pi" if b else ""))
    return f
b=run(S); print("below m_pi:",b)
print("classes the gate names: 'charged vectors' -> only the 70.025 and 163.3 MeV upper bounds of a branch not in the action; no mass for the present action beyond W; 'extra scalars' -> masses printed; 'doublet levels' -> NO MASS PRINTED (a search for 'doublet level' finds the gate only)")
print("p.9 (PRESENT) repeats the statement ('No new light particles'); no list of the spectrum is printed there")
print("FAILING INPUT, planted state at 100 MeV:", "flagged" if "planted" in run([("planted","extra scalar",100,"-","toy")]) else "NOT FLAGGED")
