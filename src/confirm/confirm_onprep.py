# -*- coding: utf-8 -*-
"""confirm_onprep — 확인 실행기 단계 9: 새 자료의 onprep(조각별 refs · 분 · 정책별 무음 tick 배열).
규칙은 `s32bon_cv.py` b568bcaf 의 `build_onprep`(L38-74)을 **그대로** 옮기고, 하드코딩된 경로 · 출처 이름만 인자로 바꿨다:
  발화 구간 = 라벨 segments(없으면 sentences) 시각의 합집합 · 분 = wav 프레임 / 표본율 / 60 · 정책(cont35 · event · cont10) 일부만 기록된 조각은 멈춤 ·
  tick 칸 q[0] = t · q[1] = stored · q[2] = held · q[6] = x(6특징 · None → NaN 6개) · sp = 발화 구간 안 · ri = 첫 대응 참조 사건(t0 ≤ x < t0 + gap · 사건 파일 순서).
  refs = 사건 파일에서 목록 조각의 (t, gap, label) · 사건 파일 줄 순서 그대로.
모드:
  build <src 이름> <ticks jsonl> <events jsonl> <조각 목록 json> <라벨 json 폴더> <wav 폴더> <출력 pkl>
  same  <onprep.pkl(기존 · P_ALL 목록)> <src> <출력 pkl(이 도구 · (P_ALL, st))>   — 리허설: 같은 src 몫이 배열 바이트까지 같은지(키 · dtype · 모양 · 값)
사용(phd-vap1-snap · CPU)."""
import sys, os, json, pickle, hashlib, collections
import numpy as np
POLS = ("cont35", "event", "cont10")
def fsha(p): return hashlib.sha256(open(p, "rb").read()).hexdigest()
def stop(m): print("ONPREPSTOP", m, flush=True); sys.exit(2)
def secs(t):
    h, m, s_ = t.split(":"); return int(h) * 3600 + int(m) * 60 + float(s_)
def union(iv):
    out = []
    for a, b in sorted(iv):
        if out and a <= out[-1][1]: out[-1][1] = max(out[-1][1], b)
        else: out.append([a, b])
    return out
def build(src, ticks, events, plist, jdir, wdir):
    import soundfile as sf
    files = list(json.load(open(plist, encoding="utf-8"))); FS = set(files)
    if len(FS) != len(files): stop("조각 목록 중복")
    refs = collections.defaultdict(list)
    for l in open(events, encoding="utf-8"):
        e = json.loads(l)
        if e["piece"] in FS: refs[e["piece"]].append((e["t"], e["gap"], e["label"]))
    recs = collections.defaultdict(lambda: collections.defaultdict(list))
    for l in open(ticks, encoding="utf-8"):
        r = json.loads(l)
        if r["piece"] not in FS: stop(f"목록 밖 조각 {r['piece']}")
        recs[r["piece"]][r["pol"]].append(r)
    P_ALL = []; st = collections.Counter()
    for f in files:
        d = json.load(open(f"{jdir}/{f}.json", encoding="utf-8-sig"))
        ru = union([(secs(x["startTime"]), secs(x["endTime"])) for x in d["transcription"]["segments"]] or [(secs(x["startTime"]), secs(x["endTime"])) for x in d["transcription"]["sentences"]])
        i = sf.info(f"{wdir}/{f}.wav"); mins = i.frames / i.samplerate / 60.0
        P = {"src": src, "piece": f, "refs": refs.get(f, []), "min": mins, "sil": {}, "spk": None}
        pols_present = set(recs[f].keys())
        if pols_present and pols_present != set(POLS): stop(f"정책 일부만 기록 {f} {pols_present}")
        for pol in POLS:
            lst = []
            for r in sorted(recs[f].get(pol, []), key=lambda r: r["sil"]):
                T = np.array([q[0] for q in r["ticks"]], float); HELD = np.array([bool(q[2]) for q in r["ticks"]])
                X = np.array([q[6] if q[6] is not None else [np.nan] * 6 for q in r["ticks"]], float)
                sp = np.zeros(len(T), bool); ri = -np.ones(len(T), np.int64)
                for k, x in enumerate(T):
                    if ru and ru[0][0] <= x <= ru[-1][1] and any(a <= x < b for a, b in ru): sp[k] = True
                    for j, (t0, g, lab) in enumerate(P["refs"]):
                        if t0 <= x < t0 + g: ri[k] = j; break
                lst.append({"sil": r["sil"], "e": r["e"], "t": T, "held": HELD, "X": X, "sp": sp, "ri": ri, "stored": [q[1] for q in r["ticks"]]})
            P["sil"][pol] = lst
        st["조각"] += 1; st["기록 없는 조각(원 실행기 기준 무응답)"] += (not pols_present); st["shift"] += sum(1 for *_, lb in P["refs"] if lb == "shift"); st["hold"] += sum(1 for *_, lb in P["refs"] if lb == "hold")
        P_ALL.append(P)
    return P_ALL, dict(st)
def _eq(a, b, where):
    if isinstance(a, np.ndarray) or isinstance(b, np.ndarray):
        a, b = np.ascontiguousarray(a), np.ascontiguousarray(b)
        if a.dtype != b.dtype or a.shape != b.shape or a.tobytes() != b.tobytes(): stop(f"다름 {where}")
    elif isinstance(a, dict):
        if not isinstance(b, dict) or set(a) != set(b): stop(f"키 다름 {where}")
        for k in a: _eq(a[k], b[k], f"{where}.{k}")
    elif isinstance(a, (list, tuple)):
        if type(a) != type(b) or len(a) != len(b): stop(f"길이 다름 {where}")
        for i, (x, y) in enumerate(zip(a, b)): _eq(x, y, f"{where}[{i}]")
    elif a != b and not (isinstance(a, float) and isinstance(b, float) and np.isnan(a) and np.isnan(b)): stop(f"값 다름 {where} {a!r} {b!r}")
def same(old_pkl, src, new_pkl):
    Po = pickle.load(open(old_pkl, "rb")); Pn, stn = pickle.load(open(new_pkl, "rb"))      # 기존 onprep.pkl = P_ALL 목록(s32bon_cv L245)
    if isinstance(Po, tuple): Po = Po[0]
    Po = [{k: v for k, v in P.items() if k != "comp"} for P in Po if P["src"] == src]    # 기존 판은 s32bon qa 가 comp 를 덧붙여 저장(L231-232) — 성분은 실행기가 inventory 에서 따로 붙인다
    if len(Po) != len(Pn): stop(f"조각 수 {len(Po)} ≠ {len(Pn)}")
    Do = {P["piece"]: P for P in Po}
    for P in Pn: _eq(Do[P["piece"]], P, P["piece"])
    print("ONPREPSAME", src, len(Pn), "조각 · 배열 바이트까지 같음", flush=True)
if __name__ == "__main__":
    m = sys.argv[1]
    if m == "build":
        src, ticks, events, plist, jdir, wdir, out = sys.argv[2:9]
        if os.path.exists(out): stop(f"이미 있음 {out}")
        P, st = build(src, ticks, events, plist, jdir, wdir)
        pickle.dump((P, st), open(out, "wb"))
        json.dump({"통계": st, "입력 sha256": {k: fsha(v) for k, v in (("ticks", ticks), ("events", events), ("pieces", plist))}, "script sha256": fsha(os.path.abspath(__file__)), "출력 sha256": fsha(out)},
                  open(out + ".json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)
        print("ONPREPDONE", json.dumps(st, ensure_ascii=False), flush=True)
    elif m == "same": same(*sys.argv[2:5])
    else: stop("모드?")
