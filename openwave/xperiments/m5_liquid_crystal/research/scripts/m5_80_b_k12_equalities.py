# M5.80, K-12
# reader B
# run from the repository root: python3 -I -B openwave/xperiments/m5_liquid_crystal/research/scripts/m5_80_b_k12_equalities.py
"""K-12: the three equalities of G5a, inputs as the release names them (a list made by reading)."""
L=[("j = 1/2","'from the lifted frame' (p.35); p_theta = N/2, assignment A (pp. 2, 30); N=1 'given a biaxial carrier' (p.2)",["choice of sign FR- (experiment, p.36)"],"no measured number; the half-unit N is assumed"),
("hbar omega = m_e c^2","'from the clock core' (p.35); 'its rate by assignment A (conditional)' (p.2); m_e an anchor (p.34)",["m_e"],"kappa_theta, delta(r) that would set the rate are 'to be shown' (Table 6)"),
("g = 2","'from the clock core' (p.35); 'Q_tw = 2J gives g = 2 kinematically' (p.2); 'its dipole field needs a magnetization current'",[],"the current is not printed")]
for q,i,a,m in L: print("%-22s inputs: %s\n%22s anchors among them: %s\n%22s missing: %s"%(q,i,"",a or "NONE (listed as such)","",m))
print("present state (pp.2, 5): the three are properties of quanta of the level, 'by construction', 'inherited'")
toy=("toy equality","no input",[],"-"); print("FAILING INPUT, equality with no anchor among its inputs:", "listed as such" if not toy[2] else "not listed")
