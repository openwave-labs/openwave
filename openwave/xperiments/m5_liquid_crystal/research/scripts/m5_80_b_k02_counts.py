# M5.80, K-2
# reader B
# run from the repository root: python3 -I -B openwave/xperiments/m5_liquid_crystal/research/scripts/m5_80_b_k02_counts.py
"""K-2: counts of anchors, enumerated."""
T=["G_N","G_F","m_H","m_W","m_Z","m_pi","f_pi","M_N","Delta-N","m_e"]            # caption of Table 6, p.34
P3=["G_F","m_W","m_Z","m_H","G","m_e","f_pi","m_pi","M_N","Delta-N"]; P3b=["m_omega","g_piNN"]  # p.3
g8=["G","v","lambda_H","g_w","g'","F_pi","c","e_S"]; g5=["g","eps","delta","V''","kappa_theta"]    # p.8
lev=[x for x in g8+g5 if x!="e_S"]; five=["m","g_omega","m_omega","alpha_str","kappa_Z"]            # p.8: "the quartic is not put in"
into=T+["m_omega","g_piNN"]; fitted=["m","a_s"]
stars=["f_pi","m_pi","M_N","Delta-N","m_omega","g_piNN","m","a_s"]
def chk(n,l,c): print("  %-52s printed %2d  listed %2d  %s"%(n,c,len(l),"agrees" if len(set(l))==c else "COUNT NOT GIVEN BY ITS LIST")); return len(set(l))==c
chk("ten measured numbers (p.34)",T,10); chk("anchors of p.3, without the pair's two",P3,10)
chk("measured numbers of the grandparent (p.8)",g8,8); chk("open ones (p.8)",g5,5); chk("thirteen (pp.1, 8)",g8+g5,13)
chk("the grandparent's own in the level: twelve (p.8)",lev,12); chk("seventeen (p.8)",lev+five,17)
chk("twelve measured anchors (p.8)",into,12); chk("fourteen (p.8)",into+fitted,14); chk("eight, nucleon to stars (p.8)",stars,8)
print("  note: the twelve and the eight are not listed in the release; the lists here are the reader's, from p.3 and Table 6")
print("  V1: with l1+l2=0 in place of Delta-N (Table 6) the ten stay ten, but p.3 keeps Delta-N and p.8 has e_S from pi-pi AND alpha_str from Delta-N; ten on V1 then omits one")
print("  union of the measured numbers named on V1:",len(set(T+["l1+l2=0"])))
print("FAILING INPUT, one anchor removed:"); chk("ten",T[1:],10)
