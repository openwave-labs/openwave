# M5.80, J-17
# refutation attempt 3
# run from the repository root: python3 -I -B openwave/xperiments/m5_liquid_crystal/research/scripts/m5_80_x3_j17.py
"""J-17. Inputs read on the images: table of p. 119; pp. 3, 5 ranges; Fig. 2; m = 384 +- 25 MeV pp. 5, 8; V-28, V-30."""
st={330:54,360:55,400:54,450:52,500:49}; od={360:64,400:62,450:58}; rng=(49,64); data=(44,59)
print("static",st,"\nordered",od,"\nprinted range",rng,"data",data)
def test(od,name):
    lo=min(od.values()); print(f"{name}: lowest ordered {lo}; below 58:", lo<58); return lo<58
test(od,"p. 119")
print("range rebuilt from both rows:",(min([*st.values(),*od.values()]),max([*st.values(),*od.values()])))
print("overlap ordered/data:",(max(58,44),min(64,59)),"; with half a last digit",(57.5,59.5))
ip=lambda m:(od[360]+(od[400]-od[360])*(m-360)/40) if m<=400 else od[400]+(od[450]-od[400])*(m-400)/50
print("ordered at m = 359/384/409:",[round(ip(max(360,m)),1) for m in (359,384,409)],"(above 59 all through the error band of m)")
mid=sum(data)/2; print("Fig. 2: 1.12-1.23 times",mid,"=",[round(x*mid,1) for x in (1.12,1.23)],"; static 49-55 would be",[round(x/mid,2) for x in (49,55)])
for n,c,d in(("V-28",59.1,3.5),("V-30",55.9,2.5)): print(n,"errors above for 58, 62, 64:",[round((x-c)/d,1) for x in(58,62,64)])
print("failing input: planted ordered card 55 MeV ->","FLAGGED" if test({**od,500:55},"planted") else "not flagged")
