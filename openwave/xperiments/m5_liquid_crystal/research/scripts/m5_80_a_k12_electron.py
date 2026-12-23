# M5.80, K-12
# reader A
# run from the repository root: python3 -I -B openwave/xperiments/m5_liquid_crystal/research/scripts/m5_80_a_k12_electron.py
"""K-12: inputs of the three equalities of G5a as the release derives them."""
I={"j = 1/2":[("a spin lift of the frame (doublet chi)","pp. 18, 25","H; Table 6 'none if a lift'",False),("the loop class of the 2 pi rotation at degree one","p. 256 (T1), p. 36","S/O",False),("the sign -1 (FR-) chosen","p. 36: 'With experiment as the anchor'","anchor: neutron interferometry",True)],
"hbar omega = m_e c^2":[("p_theta = N/2, omega_chi = dE/dN","p. 25","S",False),("E = N m_e c^2","p. 28","anchor: m_e",True),("assignment A of three","p. 26","H, 'Working assignment'",False),("I_theta = 0.489 MeV^-1, E_clock = 0.256 MeV","p. 26","from the equality itself",True)],
"g = 2":[("a current with <r^2> = (3/4) lambda_C^2","p. 41","needed size, not derived",False),("a Pauli coupling in the doublet's equation","p. 41","'g = 2 fixes its coupling': the measured g",True)],
"TOY":[("a number","p. 0","derived",False)]}
for k,v in I.items(): print(k,"-> anchors among the inputs:",[a for a in v if a[3]] or "NONE"); [print("    ",x[:3]) for x in v]
print("numbers: 1/(2 x 0.511 MeV)/2 = %.3f MeV^-1 (0.489); m_e/2 = %.4f MeV (0.256); sqrt(3)/2 x 386.16 fm = %.1f fm (334.4)"%(1/(2*.51099895*2),.51099895/2,3**.5/2*386.159))
print("FAILING INPUT: toy equality listed without an anchor:",not any(a[3] for a in I["TOY"]))
