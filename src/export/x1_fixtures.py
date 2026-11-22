# -*- coding: utf-8 -*-
"""x1_fixtures — 이식판 검사용 경계 fixture(합성 입력 · 라벨 무관 · 확인 자료는 쓰지 않음).
만드는 것(조각 = 경계 묶음 하나 · 무음 하나 이상 · ticks_fix.jsonl 은 x1_export 의 tick 형식 그대로):
  F 분기 경계: 노드마다 그 열을 thr − mar · thr · thr + mar 와 각각의 바로 앞 · 뒤 double 로(여백 0 이면 thr ± 1ulp) · 나머지 열 = 기준 행
  G 분기 경계: 노드마다 float32(x) 가 thr 바로 아래 · 위가 되는 값과 thr 그 자체(double)
  θ 경계: 기준 행에서 열마다 이분 탐색으로 5자리 점수가 θ 미만 → 이상으로 바뀌는 이웃 double 쌍(모형마다 자기 θ)
  5자리 반올림 경계: 같은 방식으로 5자리 점수가 바뀌는 이웃 double 쌍(θ 아닌 곳)
  상태 경계: NaN · ±Inf 열 · held · held+NaN · 시작 지연 경계 t = e + 0.7 − 1e-9 와 그 바로 앞 · 동점 연속 · 끝까지 무응답 · 무음 여러 개(응답 뒤 다음 무음)
기준 행 = 71517 최종 cal 유한 tick 의 열별 중앙값(라벨을 보지 않음). 정답 = 원 구현(x1_export 와 같은 oracle 식).
사용(분석용 docker 이미지 phd-vap1-snap · x1_export 와 같은 마운트): python3 -I x1_fixtures.py <export 폴더>  → <export>/ticks_fix.jsonl · oracle_fix.jsonl · oracle_counts_fix.json"""
import sys, os, json, pickle, math, collections
import numpy as np
EXP = sys.argv[1]
def stop(m): print("X1FIXSTOP", m, flush=True); sys.exit(2)
for f in ("ticks_fix.jsonl", "oracle_fix.jsonl", "oracle_counts_fix.json"):        # 앞서 만든 산출이 있으면 멈춘다(다시 만들려면 먼저 다른 곳으로 옮긴다)
    if os.path.exists(f"{EXP}/{f}"): stop(f"이미 있음 {f}")
FXP = "/out/fx/fdtx_v4.py"; _a = sys.argv; sys.argv = ["fdtx_v4.py", "__lib__"]; F = {"__name__": "fdtx_lib", "__file__": FXP}
try: exec(compile(open(FXP, encoding="utf-8").read(), FXP, "exec"), F)
except SystemExit as ex:
    if str(ex) != "모드?": raise
sys.argv = _a
OnRegion, POL = F["OnRegion"], F["POL"]; TH = {"F": 0.27994, "G": 0.33612}; RULE = [1, 0.7]
D = {"F": pickle.load(open("/m/E3_F8[k=1,m=0.7].pkl", "rb")), "G": pickle.load(open("/m/E3_GBDT[k=1,m=0.7].pkl", "rb"))}
MM = {k: D[k]["model"][1] for k in D}; SC = {k: F["scorer"](D[k]["model"], D[k]["cols"]) for k in D}; der = F["make_der"](RULE)
EF = json.load(open(f"{EXP}/F.json", encoding="utf-8")); EG = json.load(open(f"{EXP}/G.json", encoding="utf-8"))
def s5(k, x): return float(SC[k]({"X": np.asarray([x], float)})[0])
X0 = []
for l in open(f"{EXP}/ticks_cal.jsonl", encoding="utf-8"):
    r = json.loads(l)
    for S in r["sil"]:
        for row in S["X"]:
            v = [float.fromhex(a) for a in row]
            if all(math.isfinite(a) for a in v): X0.append(v)
base = [float(np.median([x[j] for x in X0])) for j in range(6)]
SX = {k: SC[k]({"X": np.asarray(X0, float)}) for k in ("F", "G")}       # 실제 tick 점수(라벨 없음) → θ 양쪽 행을 파일 순서 첫 행으로 고른다
up, dn = (lambda v: math.nextafter(v, math.inf)), (lambda v: math.nextafter(v, -math.inf))
groups = collections.OrderedDict()
def put(name, x): groups.setdefault(name, []).append([float(a) for a in x])
for i, nd in enumerate(EF["nodes"]):
    if "leaf" in nd: continue
    f, t, m = nd["f"], float.fromhex(nd["thr"]), float.fromhex(nd["mar"])
    pts = [t, dn(t), up(t)] if m < 1e-12 else [p for c in (t - m, t, t + m) for p in (dn(c), c, up(c))]
    for p in pts: x = list(base); x[f] = p; put(f"F 분기 경계 노드{i}", x)
for ti, tr in enumerate(EG["trees"]):
    for i, l in enumerate(tr["L"]):
        if l == -1: continue
        f, t = tr["f"][i], float.fromhex(tr["thr"][i]); a = float(np.float32(t))
        lo = a if a <= t else float(np.nextafter(np.float32(a), np.float32(-np.inf))); hi = float(np.nextafter(np.float32(lo), np.float32(np.inf)))
        for p in (lo, hi, t): x = list(base); x[f] = p; put(f"G 분기 경계 나무{ti}", x)
def seg_bisect(k, a, b, pred):
    """두 행 a(pred 거짓) · b(pred 참) 를 잇는 선분 x(λ) = a + λ(b − a) 위에서 pred(s5) 가 바뀌는 이웃 λ double 쌍 → 두 행."""
    A, B = np.asarray(a), np.asarray(b); at = lambda l: [float(v) for v in A + l * (B - A)]
    if pred(s5(k, at(0.0))) or not pred(s5(k, at(1.0))): return None
    lo, hi = 0.0, 1.0
    for _ in range(400):
        mid = lo + (hi - lo) / 2
        if mid in (lo, hi): break
        if pred(s5(k, at(mid))): hi = mid
        else: lo = mid
    return at(lo), at(hi)
nb = {"θ": 0, "반올림": 0}; HOT = {}
for k in ("F", "G"):
    lo_i = [i for i, v in enumerate(SX[k]) if not math.isnan(v) and v < TH[k]]; hi_i = [i for i, v in enumerate(SX[k]) if not math.isnan(v) and v >= TH[k]]
    if not lo_i or not hi_i: stop(f"θ 양쪽 행 없음 {k}")
    HOT[k] = X0[hi_i[0]]
    for q in range(6):                                              # 파일 순서 앞쪽 행 쌍 6개(라벨 무관 · 고정 순서)
        r = seg_bisect(k, X0[lo_i[q]], X0[hi_i[q]], lambda s, k=k: (not math.isnan(s)) and s >= TH[k])
        if r: nb["θ"] += 1; [put(f"θ 경계 {k}", x) for x in r]
        a = X0[lo_i[q]]; sa = s5(k, a); r = seg_bisect(k, a, X0[hi_i[q]], lambda s, sa=sa: (not math.isnan(s)) and s > sa)
        if r: nb["반올림"] += 1; [put(f"5자리 반올림 경계 {k}", x) for x in r]
# ── 조각 만들기 ──
pieces = []
def piece(name, sils, refs):
    pieces.append({"src": "fix", "piece": name, "comp": "fix", "min": 1.0, "refs": refs, "sil": sils})
def sil_of(rows, e=4.05, dt=0.1, held=None, ri=None, t0=None):
    n = len(rows); t = [e + 0.8 + dt * i for i in range(n)] if t0 is None else t0
    return {"t": t, "e": e, "held": held or [False] * n, "sp": [i % 3 == 0 for i in range(n)], "ri": ri or [0 if i % 2 == 0 else 1 for i in range(n)], "X": rows}
R2 = [[1.0, 0.8, "shift"], [2.0, 0.8, "hold"]]
for g, rows in groups.items():                                       # 경계 행마다 무음 하나(tick 하나) — 한 무음에 몰면 첫 응답만 보여 θ 부등호 변이 등이 가려진다
    for c in range(0, len(rows), 200): piece(f"{g} #{c // 200}", [sil_of([r]) for r in rows[c:c + 200]], R2)
nan, inf = float("nan"), float("inf")
e = 4.05; tb = e + 0.7 - 1e-9
for k in ("F", "G"):                                                 # 상태 경계를 모형마다(그 모형이 응답하는 행 HOT[k] 로) 만든다 — 두 모형 모두 응답이 일어나는 입력을 갖게 한다
    hot = HOT[k]; hn = list(hot); hn[0] = nan; hi_ = list(hot); hi_[1] = inf; hm = list(hot); hm[2] = -inf
    piece(f"상태 held · NaN · Inf ({k})", [sil_of([hot], held=[True]), sil_of([hn, hot]), sil_of([hi_, hm, hot]), sil_of([hot, hot], held=[True, False])], R2)
    piece(f"시작 지연 경계 ({k})", [sil_of([hot, hot], e=e, t0=[dn(tb), tb]), sil_of([hot], e=e, t0=[dn(tb)]), sil_of([hot], e=e, t0=[tb])], R2)
    piece(f"동점 · 연속 무응답 · EOF ({k})", [sil_of([list(base)] * 5), sil_of([hot] * 4), sil_of([list(base)] * 3)], R2)
    piece(f"응답 뒤 다음 무음 ({k})", [sil_of([hot]), sil_of([hot]), sil_of([list(base), hot])], R2)
hx = float.hex
def enc(P): return {**P, "min": hx(P["min"]), "refs": [[hx(a), hx(b), l] for a, b, l in P["refs"]], "sil": [{**S, "t": [hx(x) for x in S["t"]], "e": hx(S["e"]), "X": [[hx(v) for v in r] for r in S["X"]]} for S in P["sil"]]}
with open(f"{EXP}/ticks_fix.jsonl", "w", encoding="utf-8") as fo:
    for P in pieces: fo.write(json.dumps(enc(P), ensure_ascii=False) + "\n")
# ── 정답(원 구현) ──
Ps = []
for P in pieces:
    Ps.append({"src": P["src"], "piece": P["piece"], "comp": P["comp"], "min": P["min"], "refs": [tuple(r) for r in P["refs"]],
               "sil": {POL: [{"t": np.array(S["t"]), "e": S["e"], "held": np.array(S["held"]), "sp": np.array(S["sp"]), "ri": np.array(S["ri"]), "X": np.array(S["X"], float)} for S in P["sil"]]}})
with open(f"{EXP}/oracle_fix.jsonl", "w", encoding="utf-8") as fo:
    for P in Ps:
        row = {"src": P["src"], "piece": P["piece"], "sil": []}
        for S in P["sil"][POL]:
            X = S["X"]; ok = np.isfinite(X).all(1); r = {}
            for k in ("F", "G"):
                M = MM[k]; pr = np.full(len(X), np.nan)
                if ok.any(): pr[ok] = np.clip(M.predict_proba(X[ok])[:, list(M.classes_).index(1)], 1e-6, 1 - 1e-6)
                v = SC[k](S); z = der(S["t"], S["e"], np.where(S["held"], np.nan, v)); hit = np.flatnonzero(np.nan_to_num(z, nan=-1.0) >= TH[k])
                r[k] = {"p": [None if not math.isfinite(a) else hx(float(a)) for a in pr], "s5": [None if not math.isfinite(a) else hx(float(a)) for a in v], "fire": int(hit[0]) if len(hit) else -1}
            row["sil"].append(r)
        fo.write(json.dumps(row, ensure_ascii=False) + "\n")
out = {}
for k in ("F", "G"):
    c = OnRegion(Ps, POL, SC[k], der).count(TH[k]); out[k] = {"전체": {a: (hx(float(b)) if a == "min" else int(b)) for a, b in c.items()}, "fix": {a: (hx(float(b)) if a == "min" else int(b)) for a, b in c.items()}}
json.dump({"fix": out}, open(f"{EXP}/oracle_counts_fix.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)
print("X1FIXDONE", json.dumps({"묶음": len(groups), "조각": len(pieces), "행": sum(len(S["X"]) for P in pieces for S in P["sil"]), "이분 탐색 찾음": nb}, ensure_ascii=False), flush=True)
