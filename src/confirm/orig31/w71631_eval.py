# -*- coding: utf-8 -*-
"""w71631_eval — 71631 탐색용 일반화 평가(탐색 · 판정 아님 · 확인용 금지).
사용(phd-vap1-snap · /out = online · /w31 = 71631 prep): python3 -I w71631_eval.py <변형 이름> [part=탐색]
  ① 71631 onprep: 조각 = pieces_<part>.json · 참조 사건 = events_<part>.jsonl(음성 끝 −0.5초 뒤에 다음 발화가 시작하는 사건은 뺌 · 음성 잘림)
     · 확인 tick = <part>/ticks_x.jsonl(cont35) · 발화 구간 = 라벨 발화 합집합 · 분 = 음성 길이 · 시각 이동 표시 = align_<part>.json |이동| ≥ 0.4초.
  ② 71517 겹 k(0~4) 마다 fdtx_err 와 같이 1차 pkl 의 cfg 로 모형을 다시 학습하고 71517 cal θ 재현을 확인(어긋나면 W71631EVALSTOP).
  ③ 두 θ 로 71631 을 센다:
     옮김   = 71517 cal 에서 고른 θ(λ) 를 그대로 · 겹 5개 각각 + 평균
     재보정 = 71631 화자 성분을 시간 균형 두 반으로 나눠 한 반에서 θ(λ·α · λ·β) 를 골라 다른 반에 적용(양방향 합) · 모형은 겹 k 그대로
  자료 판: 전체 · 정렬 의심 제외(|이동| ≥ 0.4초 또는 |배율 − 1| ≥ 0.01 · 비유한값도 의심) · (v2) 정렬 의심 + 맞장구 의심 shift 제외.
  유효 시간 창 = [첫 발화 시작, min(마지막 발화 끝, 음성 끝 − 0.5)] — 창 밖 사건은 빼고 분도 창 길이로 잰다. 창 밖 tick 은 **지우지 않고 세지만 않는다**(최초 응답 · 시간 결합 이력 보존).
  정정(결과 열람 전): 창 계산 전에 발화 목록 · 시각 · 음성 길이를 엄격히 검사(이상이면 멈춤)하고, 유한한 w1 ≤ w0 은 멈추지 않고
     **평가 창 없음**(P["평가 창"] = "없음" · 참조 0 · 분 0 · tick 은 남기되 창 귀속 · 발화 중 표지 꺼짐)으로 표시한다. 정상 무응답 · 평가 성공이 아니다.
  입력 해시: 사건 · intra · tick · 음성 메타 · 정렬 · 조각 목록 + 라벨 조각별 전체 해시(음성 원본 해시는 아님).
  W71631_BUILDONLY=1 이면 onprep 만 만들어 통계를 찍고 끝낸다(모형 학습 없음 · 경로 시험용).
  산출 /w31/eval/<이름>__<part>.json · W71631_DRY=1 이면 tick 없이 경로 시험(/w31/eval_dry)"""
import sys, os, json, pickle, time, hashlib, collections
import numpy as np
FX = "/out/fx/fdtx_v4.py"; D = "/w31"
def fsha(p): return hashlib.sha256(open(p, "rb").read()).hexdigest()
NAME = sys.argv[1]; PART = sys.argv[2] if len(sys.argv) > 2 else "탐색"
if PART != "탐색" and os.environ.get("W71631_ALLOW_CONFIRM") != "1": raise SystemExit("확인용은 등록 뒤에만")
_argv = sys.argv; sys.argv = ["fdtx_v4.py", "__lib__"]; F = {"__name__": "fdtx_lib", "__file__": FX}
try: exec(compile(open(FX, encoding="utf-8").read(), FX, "exec"), F)
except SystemExit as ex:
    if str(ex) != "모드?": raise
sys.argv = _argv
SELF = fsha(os.path.abspath(__file__)); FXH = fsha(FX)
OnRegion, sel, A0, B0, G, POL = F["OnRegion"], F["sel"], F["A0"], F["B0"], F["G"], F["POL"]
EV = "eval_dry" if os.environ.get("W71631_DRY") == "1" else "eval"; os.makedirs(f"{D}/{EV}", exist_ok=True); stem = NAME.replace(":", "_").replace("/", "_")
t0 = time.time()
# ══ ① 71631 onprep ══
def union(iv):
    out = []
    for a, b in sorted(iv):
        if out and a <= out[-1][1]: out[-1][1] = max(out[-1][1], b)
        else: out.append([a, b])
    return out
# 사건 판 W71631_EV = v2(기본 · events2 모드 — 두 채널 OR 무음 확인 · 발화 안 쉼 hold 추가 · 그 구간은 "발화 중" 에서 뺌) | v1(원 events)
EVV = os.environ.get("W71631_EV", "v2"); assert EVV in ("v1", "v2")
def minus(iv, cut):
    out = []
    for a, b in iv:
        segs = [[a, b]]
        for c0, c1 in cut:
            nxt = []
            for s0, s1 in segs:
                if c1 <= s0 or c0 >= s1: nxt.append([s0, s1]); continue
                if s0 < c0: nxt.append([s0, c0])
                if c1 < s1: nxt.append([c1, s1])
            segs = nxt
        out += segs
    return out
def build31(drop_bc=False):
    pieces = json.load(open(f"{D}/pieces_{PART}.json")); AU = json.load(open(f"{D}/audio_{PART}.json", encoding="utf-8"))["파일"]
    AL = {o["f"]: o for o in json.load(open(f"{D}/align_{PART}.json", encoding="utf-8"))}
    miss_al = [f for f in pieces if f not in AL]
    if miss_al: raise SystemExit(f"W71631EVALSTOP align 기록 없는 조각 {len(miss_al)}")  # 없으면 "이동 제외" 판에 섞이던 것을 막음
    INTRA = json.load(open(f"{D}/intra_{PART}.json", encoding="utf-8")) if EVV == "v2" else {}
    if EVV == "v2" and set(INTRA) != set(pieces): raise SystemExit(f"W71631EVALSTOP intra 조각 불일치 {len(set(pieces) - set(INTRA))}")  # 누락을 빈 목록으로 허용하지 않음
    refs = collections.defaultdict(list); st = collections.Counter()
    for l in open(f"{D}/events_{PART}.v2.jsonl" if EVV == "v2" else f"{D}/events_{PART}.jsonl", encoding="utf-8"):
        e = json.loads(l); L_ = AU[e["piece"]]["초"]
        if e["t"] + e["gap"] > L_ - 0.5: st["음성 끝 뒤 사건 뺌"] += 1; continue
        if drop_bc and e.get("맞장구 의심"): st["맞장구 의심 shift 뺌"] += 1; continue
        refs[e["piece"]].append((e["t"], e["gap"], e["label"]))
    recs = collections.defaultdict(list); DRY = os.environ.get("W71631_DRY") == "1"  # 시험: tick 없이 나머지 경로만(산출은 eval_dry)
    for l in ([] if DRY else open(f"{D}/{PART}/ticks_x.jsonl", encoding="utf-8")):
        r = json.loads(l)
        if r["pol"] == POL: recs[r["piece"]].append(r)
    P_ALL = []
    def _fin(x): return isinstance(x, (int, float)) and not isinstance(x, bool) and bool(np.isfinite(x))
    for f in pieces:
        lab = json.load(open(f"{D}/lab/{f}.json", encoding="utf-8")); U = lab.get("utt"); d_ = AU[f].get("초")
        # 창 계산 **전에** 메타를 엄격히 검사한다 — 누락 · 빈 목록 · NaN/Inf · 잘못된 형 · 역전 발화 · 비양수 음성 길이는 멈춤(0 기여로 바꾸지 않음).
        #   Python min 에서 NaN 음성 길이가 숨을 수 있으므로 w0/w1 만 보지 않고 D 를 따로 본다.
        if not isinstance(U, list) or not U: raise SystemExit(f"W71631EVALSTOP 발화 목록 이상 {f}")
        if any(not (isinstance(u, (list, tuple)) and len(u) >= 2 and _fin(u[0]) and _fin(u[1]) and 0 <= u[0] < u[1]) for u in U): raise SystemExit(f"W71631EVALSTOP 발화 시각 이상 {f}")
        if not (_fin(d_) and d_ > 0): raise SystemExit(f"W71631EVALSTOP 음성 길이 이상 {f} {d_!r}")
        ru = minus(union([(u[0], u[1]) for u in U]), INTRA.get(f, []))
        # 유효 시간 창 = [첫 발화 시작, min(마지막 발화 끝, 음성 끝 − 0.5)] — 전사가 없는 앞뒤 구간을 "발화 없음" 으로 세면 R₂ 가 낮아진다.
        #   창 밖의 사건 · tick 은 빼고 분(시간 분모)도 창 길이로 잰다(71517 은 전사가 파일 전체를 덮어 파일 길이를 썼다 · 차이로 기록).
        w0 = min(u[0] for u in U); w1 = min(max(u[1] for u in U), d_ - 0.5)
        R_ = sorted(x for x in refs.get(f, []) if x[0] >= w0 and x[0] + x[1] <= w1); st["창 밖 사건 뺌"] += len(refs.get(f, [])) - len(R_)
        if not (np.isfinite(w0) and np.isfinite(w1)): raise SystemExit(f"W71631EVALSTOP 유효 창 이상 {f} {w0} {w1}")
        # 결과 열람 전 기술 정정(원 규칙은 여기서 멈췄다): 유한한 w1 ≤ w0 = **등록 정의상 평가 창 없음**.
        #   원본 WAV 선언 길이와 라벨 시각이 불일치한 조각(71631 확인 2조각 · 원본 헤더 진단으로 확인)을 위해 둔다.
        #   조각은 남기되 평가 가능성 = 없음으로 표시 · 참조 사건 0 · 분 0 · tick 은 지우지 않고 창 귀속(ri) · 발화 중(sp) 표지만 꺼진다(아래 inw 가 전부 거짓).
        #   이것은 정상 무응답 · 평가 성공이 아니라 **평가 지원 구간이 없음**이다(보고서 '평가 가능성' 칸에 목록 · 사유를 공개).
        nowin = not (w1 > w0)
        if nowin:
            if R_: raise SystemExit(f"W71631EVALSTOP 평가 창 없음인데 참조 사건이 남음 {f}")
            st["평가 창 없음 조각"] += 1
        # 정렬 의심(탐색 규칙 · 확인용 전에 등록): |이동| ≥ 0.4초 또는 |배율 − 1| ≥ 0.01(실제 연산 그대로) · 이동 · 배율이 유한값이 아니면 의심으로 둔다
        al = AL[f]; sh_, sc_ = float(al["이동"]), float(al["배율"])
        mis = (not np.isfinite(sh_)) or (not np.isfinite(sc_)) or abs(sh_) >= 0.4 or abs(sc_ - 1.0) >= 0.01
        P = {"src": "w71631", "piece": f, "comp": lab["comp"], "refs": R_, "min": max(w1 - w0, 0.0) / 60.0, "sil": {}, "이동": mis, "창": [round(w0, 3), round(w1, 3)],
             "평가 창": "없음" if nowin else "있음", "음성 초": d_}
        lst = []
        for r in sorted(recs.get(f, []), key=lambda r: r["sil"]):
            # 수리: 창 밖 tick 을 **지우지 않는다** — 지우면 창 전에 이미 응답한 무음에서 창 안 새 최초 응답이 생겼다(반례 tick [.9, 1, 2.2]).
            #   전체 이력으로 최초 응답 · 시간 결합을 그대로 계산하고, 창 밖 tick 은 참조 사건 귀속(ri)과 발화 중(sp) 표시만 꺼서 위험 · 효용 어디에도 세지 않는다.
            T = np.array([q[0] for q in r["ticks"]], float); inw = (T >= w0) & (T < w1); st["창 밖 tick(세지 않음)"] += int((~inw).sum())
            HELD = np.array([bool(q[2]) for q in r["ticks"]])
            X = np.array([q[6] if q[6] is not None else [np.nan] * 6 for q in r["ticks"]], float).reshape(len(T), 6)
            sp = np.array([any(a <= x < b for a, b in ru) for x in T], bool) & inw; ri = -np.ones(len(T), np.int64)
            for k, x in enumerate(T):
                if not inw[k]: continue
                for j, (tt, g, _) in enumerate(R_):
                    if tt <= x < tt + g: ri[k] = j; break
            lst.append({"sil": r["sil"], "e": r["e"], "t": T, "held": HELD, "X": X, "sp": sp, "ri": ri, "stored": [q[1] for q in r["ticks"]]})
        P["sil"][POL] = lst; P_ALL.append(P)
        st["조각"] += 1; st["tick 기록 없는 조각"] += (not lst); st["shift"] += sum(1 for *_, lb in R_ if lb == "shift"); st["hold"] += sum(1 for *_, lb in R_ if lb == "hold")
    return P_ALL, dict(st)
P31, ST = build31()
if os.environ.get("W71631_BUILDONLY") == "1":
    print("W71631BUILDONLY", json.dumps(ST, ensure_ascii=False), "정렬 의심", sum(1 for P in P31 if P["이동"]), "분 합", round(sum(P["min"] for P in P31), 1), flush=True); sys.exit(0)
def halves(Ps):
    m = collections.Counter()
    for P in Ps: m[P["comp"]] += P["min"]
    a = {"A": 0.0, "B": 0.0}; asg = {}
    for c, v in sorted(m.items(), key=lambda kv: (-kv[1], kv[0])):
        h = "A" if a["A"] <= a["B"] else "B"; asg[c] = h; a[h] += v
    return asg, a
VER = {"전체": P31, "정렬 의심 제외": [P for P in P31 if not P["이동"]]}
if EVV == "v2":
    P31b, ST["맞장구 의심 제외 판"] = build31(drop_bc=True); VER["정렬 의심 제외 · 맞장구 의심 shift 제외"] = [P for P in P31b if not P["이동"]]
# 산출이 어느 판의 입력으로 만들어졌는지 — 입력 파일 전체 해시를 함께 기록(사건 v1/v2 · intra · tick · 음성 · 정렬)
INH = {k_: (fsha(p_) if os.path.exists(p_) else None) for k_, p_ in {"사건": f"{D}/events_{PART}.v2.jsonl" if EVV == "v2" else f"{D}/events_{PART}.jsonl",
       "intra": f"{D}/intra_{PART}.json", "tick": f"{D}/{PART}/ticks_x.jsonl", "음성": f"{D}/audio_{PART}.json", "정렬": f"{D}/align_{PART}.json", "조각": f"{D}/pieces_{PART}.json"}.items()}
# 실제로 읽는 라벨 파일(lab/<piece>.json)도 조각별 전체 해시로 기록(라벨만 바뀌어도 창 · SP · comp 가 바뀐다)
LABH = {f: fsha(f"{D}/lab/{f}.json") for f in json.load(open(f"{D}/pieces_{PART}.json"))}
INH["라벨 조각별"] = LABH; INH["라벨 묶음"] = hashlib.sha256("".join(f"{k}:{v}\n" for k, v in sorted(LABH.items())).encode()).hexdigest()
def metr(c, lam):
    return {"U1.5": c["sa1.5"] / c["s"] if c["s"] else None, "hold 침범": c["hi"] / c["h"] if c["h"] else None, "발화 중 응답/h": c["speech"] / (c["min"] / 60),
            "hold 예산": lam * A0, "발화 중 예산/h": lam * B0, "s": c["s"], "h": c["h"], "분": round(c["min"], 1), "응답(창 밖 포함 · 창 안 응답 수 아님)": c["fires"]}  # OnRegion.count 의 fires 는 창 밖 최초 응답도 센다 — 논문에 응답 수를 쓰려면 창 마스크로 따로 센다(R₁ · R₂ · U 는 창 안만)
# ══ ② 71517 겹별 모형 ══
P_ON, P_OFF, A = F["load"](); R0 = pickle.load(open(f"/out/fdtx/runs/{stem}.pkl", "rb")); V = R0["spec"]
kind, cols, which = V["kind"], V.get("cols", list(range(6))), V.get("rows", "pol")
out = {"이름": NAME, "part": PART, "사건 판": EVV, "입력 해시": INH, "script": SELF, "fdtx": FXH, "onprep 통계": ST, "λ": list(G), "겹": {}, "판": {}}
for vn, Ps in VER.items():
    asg, am = halves(Ps); out["판"][vn] = {"조각": len(Ps), "분": round(sum(P["min"] for P in Ps), 1), "s": sum(1 for P in Ps for *_, lb in P["refs"] if lb == "shift"),
                                         "h": sum(1 for P in Ps for *_, lb in P["refs"] if lb == "hold"), "반 분": {k: round(v, 1) for k, v in am.items()}, "옮김": {}, "재보정": {}}
for K in range(5):
    fk = R0["겹"][str(K)]; role = A["역할"][str(K)]
    X, y, w, g, ty = F["stack"]([P for P in P_OFF if role.get(P["comp"]) == "fit"], cols, which)
    wt = F["reweight"](w, y, ty, X, V.get("weight"), kind, V["grid"][0])  # run_variant 처럼 표본 가중 반영(가중 없는 변형은 w 그대로)
    M = F["fit_one"](kind, fk["cfg"], X, y, wt)
    if V.get("refit"): M = F["refit"](M, X, y, w, ty, V["refit"])
    f = F["cached"](F["scorer"](M, cols)); der = F["make_der"](fk["규칙"])
    calOn = [P for P in P_ON if role[P["comp"]] == "cal"]; AG = OnRegion(calOn, POL, f, der).aggs(); TH = {}
    for lam in G:
        b, _ = sel(AG, lam * A0, lam * B0); TH[lam] = b["θ"] if b else None
        if TH[lam] != fk["θ"][str(lam)]: print("W71631EVALSTOP θ 재현 실패", NAME, K, lam, flush=True); sys.exit(2)
    out["겹"][K] = {"θ 71517": {str(l): TH[l] for l in G}, "규칙": fk["규칙"]}
    for vn, Ps in VER.items():
        R = OnRegion(Ps, POL, f, der); o = out["판"][vn]
        o["옮김"][K] = {str(l): metr(R.count(TH[l]), l) for l in G}
        asg, _ = halves(Ps); H = {h: [P for P in Ps if asg[P["comp"]] == h] for h in "AB"}; RH = {h: OnRegion(H[h], POL, f, der) for h in "AB"}; AGH = {h: RH[h].aggs() for h in "AB"}
        rc = {}
        for lam in G:
            tot = {}; th_ = {}
            for src_, dst in (("A", "B"), ("B", "A")):
                b, _ = sel(AGH[src_], lam * A0, lam * B0); th_[src_] = b["θ"] if b else None; F["addc"](tot, RH[dst].count(th_[src_]))
            rc[str(lam)] = dict(metr(tot, lam), θ=th_)
        o["재보정"][K] = rc
    print("W71631EVAL 겹", K, "끝", round(time.time() - t0), flush=True)
for vn, o in out["판"].items():
    o["옮김 평균"] = {str(l): {k_: float(np.mean([o["옮김"][K][str(l)][k_] for K in range(5) if o["옮김"][K][str(l)][k_] is not None])) for k_ in ("U1.5", "hold 침범", "발화 중 응답/h")} for l in G}
    o["재보정 평균"] = {str(l): {k_: float(np.mean([o["재보정"][K][str(l)][k_] for K in range(5) if o["재보정"][K][str(l)][k_] is not None])) for k_ in ("U1.5", "hold 침범", "발화 중 응답/h")} for l in G}
out["초"] = round(time.time() - t0)
json.dump(out, open(f"{D}/{EV}/{stem}__{PART}__{EVV}.json", "w", encoding="utf-8"), ensure_ascii=False, default=str, indent=0)
o = out["판"]["전체"]
print("W71631EVALDONE", NAME, ST, "λ0.7 옮김", o["옮김 평균"]["0.7"], "재보정", o["재보정 평균"]["0.7"], out["초"], flush=True)
