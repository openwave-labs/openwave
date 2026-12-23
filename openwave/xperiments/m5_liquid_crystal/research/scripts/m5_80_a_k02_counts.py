# M5.80, K-2
# reader A
# run from the repository root: python3 -I -B openwave/xperiments/m5_liquid_crystal/research/scripts/m5_80_a_k02_counts.py
"""K-2: the printed counts of pp. 1, 3, 8, 34, enumerated from their own lists."""
L={ "p. 34 'Ten measured numbers'":(10,"G_N G_F m_H m_W m_Z m_pi f_pi M_N Delta-N m_e"),
 "p. 34 on V1 (l1+l2=0 replaces Delta-N)":(10,"G_N G_F m_H m_W m_Z m_pi f_pi M_N l1+l2=0 m_e"),
 "p. 1 'eight measured'":(8,"G g_w g' v lambda_H c F_pi e_S"),"p. 1 'five open'":(5,"g eps delta V'' kappa_theta"),
 "p. 8 'Eight are fixed by experiment'":(8,"G v lambda_H g_w g' F_pi c e_S"),"p. 8 'Five are open'":(5,"g eps delta V'' kappa_theta"),
 "p. 8 'Twelve of them are the grandparent's own' (thirteen less e_S: 'the quartic is not put in, the sea has one')":(12,"G v lambda_H g_w g' Lambda m0 g eps delta V'' kappa_theta"),
 "p. 8 'the other five'":(5,"m g_omega m_omega alpha_str kappa_Z"),
 "p. 8 'twelve measured anchors' (p. 3 list without rho_DE)":(12,"G_F m_W m_Z m_H G m_e f_pi m_pi M_N Delta-N m_omega g_piNN"),
 "p. 8 'fourteen'":(14,"G_F m_W m_Z m_H G m_e f_pi m_pi M_N Delta-N m_omega g_piNN m a_s"),
 "p. 8 'from the nucleon to neutron stars eight of them' (not enumerated there; the reader's list without G)":(8,"f_pi m_pi M_N Delta-N m_omega g_piNN m a_s")}
ok=lambda n,l:len(set(l.split()))==n
for k,(n,l) in L.items(): print(f"{k}: printed {n}, list gives {len(set(l.split()))} -> {'AGREES' if ok(n,l) else 'DIFFERS'} [{l}]")
print("differences between the anchor lists: p. 3 names Delta-N ('clock') and no pi-pi number; p. 8 names e_S = 8.7 +- 0.6 '(pi pi scattering)' among the eight fixed by experiment; p. 34 names either")
print("with G counted as an input of the stars the last list has nine")
n,l=L["p. 34 'Ten measured numbers'"]; print("FAILING INPUT m_e removed: flagged",not ok(n,l.replace(" m_e","")))
