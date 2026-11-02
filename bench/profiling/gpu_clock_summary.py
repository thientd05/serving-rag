# Tóm tắt logs/gpu/*.csv: chỉ mẫu util>=50%; cờ: 0x60 = SW/HW thermal slowdown, 0x4 = SW power cap, 0x88 = HW slowdown/power brake.
# Chạy: .venv/bin/python bench/profiling/gpu_clock_summary.py > results/gpu_clock_summary_YYYY-MM-DD.txt
import csv,glob,os,statistics as st,sys
rows=[]
for f in sorted(glob.glob('logs/gpu/*.csv')):
    sm=[];T=[];P=[];fl=[];t0=None
    try:
        for r in csv.reader(open(f)):
            if not r or r[0].startswith('timestamp'): continue
            try:
                util=float(r[5].split()[0])
            except: continue
            if t0 is None: t0=r[0][:16]
            if util<50: continue
            sm.append(float(r[1].split()[0]));T.append(float(r[4]));P.append(float(r[3].split()[0]));fl.append(int(r[7],16))
    except Exception as e: continue
    if len(sm)<20: continue
    s=sorted(sm);n=len(s)
    th=sum(1 for x in fl if x&0x60)/n; pw=sum(1 for x in fl if x&0x4)/n; hw=sum(1 for x in fl if x&0x88)/n
    rows.append((t0,os.path.basename(f)[:45],n,s[n//10],s[n//2],max(T),st.median(P),th,pw,hw))
print(f"{'start':16} {'file':45} {'n':>5} {'sm_p10':>6} {'sm_p50':>6} {'Tmax':>4} {'Pmed':>5} {'therm':>5} {'pwcap':>5} {'hwslow':>5}")
for r in rows: print(f"{r[0]:16} {r[1]:45} {r[2]:5d} {r[3]:6.0f} {r[4]:6.0f} {r[5]:4.0f} {r[6]:5.1f} {r[7]:5.2f} {r[8]:5.2f} {r[9]:5.2f}")
