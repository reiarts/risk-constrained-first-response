# -*- coding: utf-8 -*-
"""confirm_l2cmp — 리허설 계수 층 대조(개발 자료만 · 판정 로직 · 점수 · 계수 계산 코드는 바꾸지 않음).
LLM 점수는 같은 장치(같은 UUID)에서도 실행마다 비트 단위로 같지 않다(두 리허설 실행 · 8,173글 중 3,308글 p 다름 · |차| 최대 0.01166).
그래서 LLM 의존 정책(policies.json 점수 = 'l2')은 '새 추론 계수 = 기대 계수' 대신 아래 계약으로 대조하고, 나머지 정책은 지금처럼 기대 계수와 완전 일치를 요구한다.
  ① 실행 정보: LLM 단계 설정 · 이미지 · GPU 줄(UUID) · 런타임 · hf-llm 묶음 · 채점 코드(base12_llm_score.py) sha 가 기대 실행과 같아야 한다(점수가 비슷하다고 모형 동일성을 인정하지 않음).
  ② 점수 층: 새 글 · tick 대응표는 기대 실행과 바이트가 같아야 하고, 두 점수 파일 모두 원행 id 유일 · id 집합 = 새 글 집합 · p 유한 [0,1] · ntok 같음.
     대응 p 의 |차| 최대 ≤ 0.02(기술 경보 · 관측 최대 0.01166 을 본 뒤 고정한 값 · 통계적 상한 · 계수 동등성 · 확인 자료 보장 아님 · 실패해도 늘리지 않음).
     mass 차이는 요약만(4자리 반올림 값). 원시 p 의 0.35 · 0.7 통과는 검사하지 않는다(정책 이름의 @0.35 · @0.7 은 시간 규칙 m(초)이고 θ 는 head 점수 공간).
  ③ 재생(같은 동결 confirm_score · 같은 비LLM 입력 · LLM p 만 교체): R-old = 기대 실행 점수 → 기대 계수표와 바이트 같음 · R-new = 이번 실행 점수 → 이번 계수표와 바이트 같음.
  ④ 비LLM 정책: 이번 계수표의 성분별 계수 · λ · θ = 기대 계수표(제외 목록 밖 · 지금 제외 0).
  ⑤ 변화 추적: 기대 ↔ 이번 계수가 다른 LLM 정책마다, 같은 head · 시간 규칙으로 조각 · 쉼 단위 계수 차이와 θ 판정이 바뀐 tick(head 점수 · 글 id · p)을 낸다.
     조각 단위 차이의 합이 성분별 계수 차이와 정확히 같아야 '설명됨'(여러 tick 이 함께 바꾸면 공동 원인으로 그대로 나열).
  진단(합격 조건 아님): LLM 정책마다 이번 head 점수와 θ 의 거리 |head − θ| ≤ 0.001 · 0.005 · 0.02 tick 수.
하나라도 어긋나면 통과 = false. 같은 점수의 결정적 재생은 구현 무결성 검사이며 '새 추론까지 비트 동일'을 뜻하지 않는다.
사용(phd-vap1-snap 안): python3 -I confirm_l2cmp.py <기대 폴더> <이번 /s> <이번 stages/llm.done.json> <출력 json> -- <confirm_score 인자 11개(L2 점수 칸 · 출력 칸은 무시하고 바꿔 씀)>
  기대 폴더: counts_cal.json · exempt.json · llm/{l2_scores_rt.jsonl, new_texts.jsonl, tick_text.jsonl, ident.json}"""
import sys, os, json, math, hashlib, subprocess, copy, collections
ALARM = 0.02
NEAR = (0.001, 0.005, 0.02)
def fsha(p): return hashlib.sha256(open(p, "rb").read()).hexdigest()

# ── 순수 함수(단위 시험 대상 · numpy 없음) ──
def ident_of(done, base12_sha):
    """LLM 단계 done 기록에서 대조할 실행 정보만 뽑는다(confirm 묶음 sha · 시각은 코드가 바뀌면 달라지므로 넣지 않음)."""
    return {"설정": done.get("설정"), "이미지": done.get("이미지"), "GPU": (done.get("검사") or {}).get("GPU"), "런타임": (done.get("검사") or {}).get("런타임"),
            "hf-llm": (done.get("코드") or {}).get("hf-llm"), "채점 코드": base12_sha}
def ident_check(exp, run):
    bad = sorted(k for k in set(exp) | set(run) if exp.get(k) != run.get(k) or exp.get(k) in (None, "", {}))
    return {"같음": not bad, "다른 칸": bad}
def parse_scores(text, label):
    """원행 그대로 읽는다(dict 로 먼저 모으면 중복 id 가 덮여 보이지 않음)."""
    rows, err = [], []
    for i, l in enumerate(text.splitlines()):
        if not l.strip(): err.append(f"{label} 빈 줄 {i}"); continue
        try: r = json.loads(l)
        except Exception: err.append(f"{label} JSON {i}"); continue
        rows.append(r)
    ids = [r.get("id") for r in rows]; cnt = collections.Counter(ids)
    dup = sorted(str(k) for k, v in cnt.items() if v > 1)
    if dup: err.append(f"{label} id 중복 {dup[:5]}")
    for r in rows:
        p = r.get("p")
        if isinstance(p, bool) or not isinstance(p, (int, float)) or not math.isfinite(p) or not 0 <= p <= 1: err.append(f"{label} p 값 {r.get('id')}"); break
    return {r.get("id"): r for r in rows}, err
def score_layer(exp_scores, run_scores, exp_texts, run_texts, exp_tt, run_tt, alarm=ALARM):
    """② 점수 층. 입력은 파일 내용(bytes · str). 반환 {통과 · 오류 · 요약}."""
    err = []
    if exp_texts != run_texts: err.append("새 글 파일이 기대 실행과 바이트 다름")
    if exp_tt != run_tt: err.append("tick 대응표가 기대 실행과 바이트 다름")
    T = []
    for i, l in enumerate(run_texts.decode("utf-8").splitlines()):
        if l.strip(): T.append(json.loads(l))
    tid = [r["id"] for r in T]
    if len(set(tid)) != len(tid): err.append("새 글 id 중복")
    by_text = collections.defaultdict(list)
    for r in T: by_text[r["text"]].append(r["id"])
    E, e1 = parse_scores(exp_scores.decode("utf-8"), "기대 점수"); R, e2 = parse_scores(run_scores.decode("utf-8"), "이번 점수"); err += e1 + e2
    if set(E) != set(tid): err.append("기대 점수 id 집합 ≠ 새 글")
    if set(R) != set(tid): err.append("이번 점수 id 집합 ≠ 새 글")
    for lab, S in (("기대", E), ("이번", R)):
        if any(len({S[i]["p"] for i in ids if i in S}) > 1 for ids in by_text.values()): err.append(f"{lab} 실행 안 같은 글 다른 p")
    ok = not (e1 or e2); both = sorted(set(E) & set(R), key=str) if ok else []
    d = [abs(E[i]["p"] - R[i]["p"]) for i in both]
    ntok = sum(E[i].get("ntok") != R[i].get("ntok") for i in both) if ok else None
    mass = [abs((E[i].get("mass") or 0) - (R[i].get("mass") or 0)) for i in both if E[i].get("mass") != R[i].get("mass")]
    if ntok: err.append(f"ntok 다름 {ntok}")
    mx = max(d) if d else None
    if mx is not None and mx > alarm + 1e-12: err.append(f"|Δp| 최대 {mx} > 경보 {alarm}")
    sm = {"글": len(tid), "p 같음": sum(x == 0 for x in d), "p 다름": sum(x > 0 for x in d), "|Δp| 최대": mx, "|Δp| > 1e-3": sum(x > 1e-3 for x in d),
          "|Δp| > 1e-2": sum(x > 1e-2 for x in d), "경보 한도": alarm, "ntok 다름": ntok, "mass 다름": len(mass), "mass |차| 최대": max(mass) if mass else 0}
    return {"통과": not err, "오류": err, "요약": sm}
def nonllm_check(pol_kinds, exp_pol, run_pol, exempt):
    """④ LLM 을 쓰지 않는 정책: 성분별 계수 · λ · θ 완전 일치. pol_kinds = {키: 점수 종류}."""
    out = {}
    for k in sorted(pol_kinds):
        if pol_kinds[k] == "l2" or k in exempt: continue
        x, y = exp_pol.get(k), run_pol.get(k)
        out[k] = x is not None and y is not None and x["counts"] == y["counts"] and x.get("lambda") == y.get("lambda") and x.get("theta") == y.get("theta")
    return out
def count_diff(x, y):
    """성분 · 칸별 (기대, 이번) 차이(같으면 빈 dict)."""
    out = {}
    for c in sorted(set(x) | set(y)):
        a, b = x.get(c, {}), y.get(c, {})
        for f in sorted(set(a) | set(b)):
            if a.get(f) != b.get(f): out[f"{c}|{f}"] = (a.get(f), b.get(f))
    return out
def explained(cdiff, piece_diffs):
    """⑤ 조각 단위 (기대, 이번) 차이를 성분 · 칸별로 더한 값이 계수표의 성분별 차이와 정확히 같은가. piece_diffs = [{성분, 계수(기대, 이번): {칸: (a, b)}}]."""
    acc = collections.defaultdict(float)
    for e in piece_diffs:
        for f, (a, b) in e["계수(기대, 이번)"].items(): acc[f"{e['성분']}|{f}"] += b - a
    want = {k: (b or 0) - (a or 0) for k, (a, b) in cdiff.items()}
    keys = set(acc) | set(want)
    return all(abs(acc.get(k, 0.0) - want.get(k, 0.0)) < 1e-9 for k in keys) and bool(want) == bool(acc)
def flips(a, b, th):
    """θ 판정(점수 ≥ θ)이 바뀐 위치. 원시 p 가 아니라 최종 head 점수 기준."""
    return [i for i, (x, y) in enumerate(zip(a, b)) if x is not None and y is not None and (x >= th) != (y >= th)]

# ── 컨테이너 안 실행부 ──
def run_score(cs, args, scores, out):
    a = list(args); a[7] = f"{a[7].split(',')[0]},{scores}"; a[10] = out
    p = subprocess.run([sys.executable, "-I", cs] + a, capture_output=True, text=True)
    tail = (p.stdout + p.stderr).strip().splitlines()[-3:]
    return p.returncode, tail
def trace(cs, args, exp_scores, run_scores, keys):
    """⑤ · 진단: 동결 confirm_score 의 점수원 · OnRegion 을 그대로 불러 두 점수판(기대 · 이번)을 나란히 계산(판정 로직 사본을 만들지 않음)."""
    import numpy as np
    src = open(cs, encoding="utf-8").read(); cut = "RES = {}; NOT = {}"
    if src.count(cut) != 1: raise RuntimeError("confirm_score 본문 경계 표지")
    head = src.split(cut)[0]
    def env(scores):
        a = list(args); a[7] = f"{a[7].split(',')[0]},{scores}"; a[10] = "/tmp/r1/l2cmp_never.json"
        old = sys.argv; sys.argv = [cs] + a; G = {"__name__": "cs_l2cmp", "__file__": cs}
        try: exec(compile(head, cs, "exec"), G)
        finally: sys.argv = old
        return G
    GO, GN = env(exp_scores), env(run_scores); POL = GO["POL"]; K9 = GO["K9"]
    td = args[7].split(",")[0]; TT = {}
    for l in open(os.path.join(td, "tick_text.jsonl"), encoding="utf-8"):
        r = json.loads(l); TT[(r["src"], r["piece"])] = {j: row for j, row in r["p"]}
    PO = {json.loads(l)["id"]: json.loads(l)["p"] for l in open(exp_scores, encoding="utf-8")}
    PN = {json.loads(l)["id"]: json.loads(l)["p"] for l in open(run_scores, encoding="utf-8")}
    res = {}
    for p in GO["REG"]["정책"]:
        if p["점수"] != "l2": continue
        fo, der, th = GO["score_of"](p); fn = GN["score_of"](p)[0]
        near = {str(w): 0 for w in NEAR}; nt = 0; fl = []; pdiff = []; dmax = 0.0
        for Qo, Qn in zip(GO["P_ON"], GN["P_ON"]):
            if Qo["piece"] != Qn["piece"]: raise RuntimeError("조각 순서")
            for j, (So, Sn) in enumerate(zip(Qo["sil"][POL], Qn["sil"][POL])):
                a, b = fo(So), fn(Sn); m = np.isfinite(a) & np.isfinite(b)
                if not np.array_equal(np.isfinite(a), np.isfinite(b)): raise RuntimeError("두 판 유효 tick 무늬 다름")
                nt += int(m.sum())
                if m.any(): dmax = max(dmax, float(np.abs(a[m] - b[m]).max()))
                for w in NEAR: near[str(w)] += int((np.abs(b[m] - th) <= w).sum())
                if p["키"] in keys:
                    aa = [float(x) if ok else None for x, ok in zip(a, m)]; bb = [float(x) if ok else None for x, ok in zip(b, m)]
                    for q in flips(aa, bb, th):
                        row = TT[(Qo["src"], Qo["piece"])][j][q]; fid, emp = row if row is not None else (None, None)
                        fl.append({"성분": Qo["comp"], "조각": Qo["piece"], "쉼": j, "tick": q, "t": float(So["t"][q]), "head 기대": aa[q], "head 이번": bb[q],
                                   "글 id": fid, "빈 글": emp, "p 기대": PO.get(fid), "p 이번": PN.get(fid)})
            if p["키"] in keys:
                co = GO["OnRegion"]([Qo], POL, fo, der).count(th); cn = GN["OnRegion"]([Qn], POL, fn, der).count(th)
                dd = {k: (float(co[k]), float(cn[k])) for k in K9 if float(co[k]) != float(cn[k])}
                if dd:
                    ent = {"성분": Qo["comp"], "조각": Qo["piece"], "계수(기대, 이번)": dd, "쉼별": []}
                    for j, (So, Sn) in enumerate(zip(Qo["sil"][POL], Qn["sil"][POL])):
                        q1, q2 = copy.copy(Qo), copy.copy(Qn); q1["sil"] = {**Qo["sil"], POL: [So]}; q2["sil"] = {**Qn["sil"], POL: [Sn]}
                        c1 = GO["OnRegion"]([q1], POL, fo, der).count(th); c2 = GN["OnRegion"]([q2], POL, fn, der).count(th)
                        d2 = {k: (float(c1[k]), float(c2[k])) for k in K9 if float(c1[k]) != float(c2[k])}
                        if d2: ent["쉼별"].append({"쉼": j, "계수(기대, 이번)": d2})
                    pdiff.append(ent)
        res[p["키"]] = {"θ": th, "m(초)": p["시간 규칙"]["m"], "arm": p["arm"], "유효 tick": nt, "head |차| 최대": dmax,
                       "이번 head 가 θ ± w 안 tick(진단)": near, **({"θ 판정 바뀐 tick": fl, "계수 다른 조각": pdiff} if p["키"] in keys else {})}
    return res
def main():
    EX, S, LDONE, OUT = sys.argv[1:5]; args = sys.argv[sys.argv.index("--") + 1:]; cs = "/cr/confirm_score.py"
    if len(args) != 11: raise SystemExit("confirm_score 인자 11개")
    if os.path.exists(OUT): raise SystemExit(f"이미 있음 {OUT}")
    rd = lambda p: open(p, "rb").read()
    rep = {"대조기": fsha(os.path.abspath(__file__)), "채점기": fsha(cs), "경보 한도": ALARM, "llm.done sha": fsha(LDONE)}; bad = []
    # ①
    run_done = json.load(open(LDONE, encoding="utf-8"))
    ie = json.load(open(f"{EX}/llm/ident.json", encoding="utf-8")); ir = ident_of(run_done, fsha("/cr/orig/base12_llm_score.py"))
    rep["① 실행 정보"] = {**ident_check(ie, ir), "이번": ir}
    if not rep["① 실행 정보"]["같음"]: bad.append(f"LLM 실행 정보 다름 {rep['① 실행 정보']['다른 칸']}")
    # ②
    sl = score_layer(rd(f"{EX}/llm/l2_scores_rt.jsonl"), rd(f"{S}/llm/l2_scores_rt.jsonl"), rd(f"{EX}/llm/new_texts.jsonl"), rd(f"{S}/l2dump/l2/new_texts.jsonl"),
                     rd(f"{EX}/llm/tick_text.jsonl"), rd(f"{S}/l2dump/l2/tick_text.jsonl"))
    rep["② 점수 층"] = sl; bad += sl["오류"]
    # ③
    os.makedirs("/tmp/r1/l2cmp", exist_ok=True); R = {}
    for nm, sc, want in (("R-old", f"{EX}/llm/l2_scores_rt.jsonl", f"{EX}/counts_cal.json"), ("R-new", f"{S}/llm/l2_scores_rt.jsonl", f"{S}/score/confirm_counts.json")):
        o = f"/tmp/r1/l2cmp/{nm}.json"; rc, tail = run_score(cs, args, sc, o)
        same = rc == 0 and os.path.exists(o) and rd(o) == rd(want)
        R[nm] = {"rc": rc, "출력 sha": fsha(o) if os.path.exists(o) else None, "대상 sha": fsha(want), "바이트 같음": same, "끝줄": tail}
        if not same: bad.append(f"{nm} 재생 ≠ 대상")
    rep["③ 재생"] = R
    # ④
    REG = json.load(open(args[0], encoding="utf-8")); kinds = {p["키"]: p["점수"] for p in REG["정책"]}
    exp_pol = json.load(open(f"{EX}/counts_cal.json", encoding="utf-8"))["policies"]; run_pol = json.load(open(f"{S}/score/confirm_counts.json", encoding="utf-8"))["policies"]
    EXM = set(json.load(open(f"{EX}/exempt.json", encoding="utf-8"))["계수 대조 제외"])
    if set(exp_pol) != set(kinds) or set(run_pol) != set(kinds): bad.append("정책 키 ≠ 등록표")
    nl = nonllm_check(kinds, exp_pol, run_pol, EXM); rep["④ 비LLM 정책 계수 같음"] = nl; bad += [f"비LLM 계수 {k}" for k, v in nl.items() if not v]
    if not nl: bad.append("비LLM 대조 0건")
    # ⑤
    l2k = [k for k, v in kinds.items() if v == "l2"]
    cd = {k: count_diff(exp_pol[k]["counts"], run_pol[k]["counts"]) for k in l2k if k in exp_pol and k in run_pol}
    lt = {k: (exp_pol[k].get("lambda"), exp_pol[k].get("theta")) == (run_pol[k].get("lambda"), run_pol[k].get("theta")) for k in l2k if k in exp_pol and k in run_pol}
    bad += [f"LLM 정책 λ · θ 다름 {k}" for k, v in lt.items() if not v]
    diffk = sorted(k for k, v in cd.items() if v)
    tr = trace(cs, args, f"{EX}/llm/l2_scores_rt.jsonl", f"{S}/llm/l2_scores_rt.jsonl", set(diffk))
    ex = {k: explained(cd[k], tr[k]["계수 다른 조각"]) for k in diffk}
    rep["⑤ LLM 정책"] = {k: {"계수 차이(성분|칸: 기대, 이번)": cd[k], "설명됨": ex.get(k, True), **tr[k]} for k in sorted(l2k)}
    bad += [f"LLM 정책 차이 설명 안 됨 {k}" for k, v in ex.items() if not v]
    rep["다름"] = bad; rep["통과"] = not bad
    json.dump(rep, open(OUT, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    print("L2CMPDONE", json.dumps({"통과": rep["통과"], "다름": bad[:10], "계수 다른 LLM 정책": diffk}, ensure_ascii=False), flush=True)
    # 종료 0 = 보고서를 끝까지 썼음(통과 여부는 보고서 '통과' 칸 · 실행기가 읽고 fail-closed). 중간 예외는 0 이 아닌 종료로 드러남.
if __name__ == "__main__": main()
