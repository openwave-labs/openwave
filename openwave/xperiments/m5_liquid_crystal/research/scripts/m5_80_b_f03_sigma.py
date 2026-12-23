# M5.80, F-3
# reader B
# run from the repository root: python3 -I -B openwave/xperiments/m5_liquid_crystal/research/scripts/m5_80_b_f03_sigma.py
"""F-3: every sigma term of the level, by field."""
S=[("static minimum of the static energy","119",{330:54,360:55,400:54,450:52,500:49},"static","stands (RECORD)"),("static, quarks' share only of recoil (A.39 table)","116",{360:43,400:46,500:48},"static","earlier step"),
("static, cloud rigid","119",{360:73},"static","said to miss the neutron radius"),("ordered part in the field equation","119",{360:64,400:62,450:58},"ordered","stands (RECORD)"),
("best effective card (ordered, m=400, pp.133, 135)","135",{400:62},"ordered","PRESENT"),("parent's own amplitude, 'nothing added'","134, 135",{400:40,450:37,500:34},"static","dropped, 0.1 percent (p.138)"),
("with the quarks' quantum energy","116",{360:30,400:31,500:31},"static","branch closed (p.119)"),("stiff amplitude plateau, one card","129",{0:32,1:35},"not named","shrinks the nucleon; 'does not repair the card'"),
("level dressed / sea too","121",{360:71,400:68,450:52},"ordered force","WITHDRAWN (p.140): left out")]
print("inputs: tables of pp.116, 119, 134, 135 (119 and 135 on the page image)")
for n,p,d,f,s in S: print("  %-52s p.%-9s %-10s %s  %s"%(n,p,f,d,s))
st=S[0][2].values(); od=S[3][2].values()
print("printed range 49-64 (pp.3, 5): static gives %d-%d, ordered %d-%d; lower end from static: %s, upper end from ordered: %s"%(min(st),max(st),min(od),max(od),min(st)==49,max(od)==64))
print("overlap of the ordered field with the data's 44-59: %d-%d"%(max(44,min(od)),min(59,max(od))))
lo,hi=1.12,1.23
for c,n in((51.5,"middle of 44-59"),): 
    print("Fig.2 1.12-1.23 of the %s: %.1f-%.1f MeV; ordered %.2f-%.2f, static %.2f-%.2f"%(n,lo*c,hi*c,min(od)/c,max(od)/c,min(st)/c,max(st)/c))
print("mass band 340-450 (p.3), 384+-25 (p.5): ordered field at 359-409 MeV, linear between the columns: %.1f to %.1f"%(62+(409-400)/50*-4,64))
print("with the card's own N_c=3 gap sigma moves by +5 MeV (p.119): ordered then %d-%d"%(min(od)+5,max(od)+5))
print("p.5 on the static field: 'static field (PCAC to 15 %; 5 % of the weight): an approximation', in the column 'dropped (< 1 %), and by what'; p.138: 'It stays as a measure of the error'")
print("sheet: V-28 59.1(3.5), V-29 59.0(3.5), V-30 55.9(2.5): the ordered 58-64 against V-28 is %.1f to %.1f errors, against V-30 %.1f to %.1f"%((58-59.1)/3.5,(64-59.1)/3.5,(58-55.9)/2.5,(64-55.9)/2.5))
b=[(n,m,x) for n,p,d,f,s in S if f=="ordered" for m,x in d.items() if x<58]; print("standing ordered card below 58 MeV:",b or "none")
t=[("planted",400,55)]; print("FAILING INPUT, a planted ordered card at 55 MeV:", "flagged" if [x for x in t if x[2]<58] else "NOT FLAGGED")
