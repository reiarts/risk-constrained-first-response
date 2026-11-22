"""응답 원장 기반 정책 비교(무음 구간 · 정책별 첫 응답 규칙 · 결과 분류). 결과 보기 전에 고정한 규칙이며 모델 재추론은 하지 않는다.
  점수: a17_stream.jsonl 의 s(적응 VAP p_now 상대 채널 · 0.1초 격자 · 20초 창 10초 이동 · 유효 과거 10~20초) 를 재사용.
        ⚠ s 의 '말하던 사람' 은 상위 두 예측 화자 기준으로 정했다(A17 그대로 · 기록).
  무음: **모든 예측 화자 구간의 합집합**(A15 F · 확장 없음) 사이의 무음 구간 · 구간마다 ID. 첫 발화 이전 무음은 '선행 없음' 으로 제외·집계.
  정책(무음 구간마다 최대 1회 응답 · 같은 점수):
    P-event : 무음 시작 e 에 대해 목표 e+{0.35, 0.50, 0.70, 1.00} 의 **각 목표 이상인 첫 격자**에서만 점수 확인
    P-cont35: e+0.35 이상인 모든 격자에서 확인(대기는 사건 방식과 같고 확인만 연속)
    P-cont10: e+0.10 이상인 모든 격자에서 확인
    P-fix   : e+1.00 이상인 첫 격자에서 무조건 응답
    (무음 구간 끝 이후 격자는 쓰지 않음)
  응답 원장: piece · policy · τ · 응답 시각 · 무음 ID · 점수 · 예측 무음 길이 · 결과 분류.
    결과 분류(사람 전사 · 모든 화자 어절 합집합): '참조 발화 중'(응답 시각을 어절이 덮음) /
      'hold 공백' · 'shift 공백'(연구 1 참조 사건의 [t, t+gap) 안) / '그 밖의 참조 무음' / '검열'(첫 참조 어절 전 · 마지막 어절 뒤).
  사건 지표: hold 끼어듦 = 공백 안 응답이 있는 hold 비율 · shift 응답 = [t, t+min(gap,1.0)) 안 첫 응답 비율 · 응답한 shift 평균 결정(t 기준).
    공백마다 응답 수도 셈(한 공백 여러 응답 · 한 응답 여러 공백 점검).
  위험: 참조 발화 중 응답/분 · 전체 응답/분.
  문턱: dev 에서 hold 끼어듦 ≤ 10% 를 만족하는 τ 중 가장 작은 값(가장 많이 응답) · 없으면 '응답 안 함'. test 고정. P-fix 는 문턱 없음.
  skip 조각(예측 화자 2명 미만) 수·분·참조 사건 수를 따로 보고.
사용(phd-vap1): python3 a17b_policy.py /work /work/a17/a17_stream.jsonl /work/a15/a15_diar.json /work/a15/a2_events.jsonl /work/a17/a17b_result.json /work/a17/a17b_ledger.jsonl
"""
import collections
import json
import sys

import numpy as np

R, ST, DI, REF, OUT, LED = sys.argv[1:7]
D = json.load(open(DI))["full"]
ref = collections.defaultdict(list)
for l in open(REF, encoding="utf-8"):
    e = json.loads(l); ref[e["piece"]].append((e["t"], e["gap"], e["label"]))
TAUS = np.round(np.arange(0.02, 0.99, 0.02), 2)


def sec(t):
    h, m, s = t.split(":")
    return int(h) * 3600 + int(m) * 60 + float(s)


def union(iv):
    out = []
    for a, b in sorted(iv):
        if out and a <= out[-1][1]:
            out[-1][1] = max(out[-1][1], b)
        else:
            out.append([a, b])
    return out


pieces = []
skip = collections.Counter()
for l in open(ST, encoding="utf-8"):
    s = json.loads(l)
    if "rows" not in s:
        skip["조각"] += 1; skip["참조 사건"] += len(ref.get(s["piece"], [])); skip["shift"] += sum(x[2] == "shift" for x in ref.get(s["piece"], []))
        continue
    P = s["piece"]
    d = json.load(open(f"{R}/val2/json/{P}.json", encoding="utf-8-sig"))
    rw = [(sec(x["startTime"]), sec(x["endTime"])) for x in d["transcription"]["segments"]] or [(sec(x["startTime"]), sec(x["endTime"])) for x in d["transcription"]["sentences"]]
    ru = union(rw)
    pu = union([(float(a), float(b)) for a, b, _ in D[P]])
    t = np.array([r[0] for r in s["rows"]]); sc = np.array([np.nan if r[1] is None else r[1] for r in s["rows"]])
    sil = []  # (id, e, end)
    for k in range(len(pu)):
        e = pu[k][1]; end = pu[k + 1][0] if k + 1 < len(pu) else t[-1] + 0.1
        if end > e:
            sil.append((k, e, end))
    pieces.append({"piece": P, "split": s["split"], "t": t, "s": sc, "sil": sil, "ru": ru, "ref": ref.get(P, []),
                   "min": (t[-1] + 0.1) / 60, "skip_lead": 1 if pu and pu[0][0] > 0 else 0})


def cands(p, pol):
    """무음 구간마다 (확인 시각 배열, 점수 배열)."""
    out = []
    for sid, e, end in p["sil"]:
        if pol == "event":
            idx = []
            for tg in (0.35, 0.50, 0.70, 1.00):
                j = int(np.searchsorted(p["t"], e + tg - 1e-9))
                if j < len(p["t"]) and p["t"][j] < end and (not idx or j > idx[-1]):
                    idx.append(j)
            idx = np.array(idx, int)
        else:
            lo = {"cont35": 0.35, "cont10": 0.10, "fix": 1.00}[pol]
            j0 = int(np.searchsorted(p["t"], e + lo - 1e-9)); j1 = int(np.searchsorted(p["t"], end - 1e-9))
            idx = np.arange(j0, j1) if pol != "fix" else np.arange(j0, min(j0 + 1, j1))
        out.append((sid, e, p["t"][idx], p["s"][idx]))
    return out


def classify(p, x):
    if not p["ru"] or x < p["ru"][0][0] or x > p["ru"][-1][1]:
        return "검열"
    if any(a <= x < b for a, b in p["ru"]):
        return "참조 발화 중"
    for t0, g, lab in p["ref"]:
        if t0 <= x < t0 + g:
            return f"{lab} 공백"
    return "그 밖의 참조 무음"


def fires(p, pol, tau, C):
    out = []
    for sid, e, tt, ss in C:
        if len(tt) == 0:
            continue
        if pol == "fix":
            out.append((sid, e, float(tt[0]), None)); continue
        ok = np.where(np.nan_to_num(ss, nan=-1) >= tau)[0]
        if len(ok):
            out.append((sid, e, float(tt[ok[0]]), float(ss[ok[0]])))
    return out


def evaluate(split, pol, tau, ledger=None):
    h = hi = sh = sa = 0; lat = []; outc = collections.Counter(); mins = 0.0; multi = 0
    for p in pieces:
        if p["split"] != split:
            continue
        mins += p["min"]; F = fires(p, pol, tau, CAND[pol][p["piece"]]); ft = np.array([f[2] for f in F])
        for sid, e, x, sc in F:
            o = classify(p, x); outc[o] += 1
            if ledger is not None:
                ledger.write(json.dumps({"piece": p["piece"], "policy": pol, "tau": tau, "fire": round(x, 2), "silence_id": sid,
                                         "score": sc, "pred_sil": round(x - e, 2), "outcome": o}, ensure_ascii=False) + "\n")
        for t0, g, lab in p["ref"]:
            inside = ft[(ft >= t0) & (ft < t0 + g)] if len(ft) else ft
            multi += len(inside) > 1
            if lab == "hold":
                h += 1; hi += len(inside) > 0
            else:
                sh += 1
                if len(inside) and inside.min() - t0 < 1.0:
                    sa += 1; lat.append(float(inside.min() - t0))
    n = sum(outc.values())
    return {"hold 끼어듦": round(hi / max(1, h), 4), "shift 응답(1초)": round(sa / max(1, sh), 4), "응답 shift": sa, "shift": sh, "hold": h,
            "응답 shift 평균 결정": round(float(np.mean(lat)), 3) if lat else None, "전체 응답": n, "응답/분": round(n / max(1e-9, mins), 3),
            "참조 발화 중 응답/분": round(outc["참조 발화 중"] / max(1e-9, mins), 3), "결과 분류": dict(outc), "여러 응답 공백": multi}


CAND = {pol: {p["piece"]: cands(p, pol) for p in pieces} for pol in ("event", "cont35", "cont10", "fix")}
res = {"skip 조각": dict(skip), "분석 조각": len(pieces)}
led = open(LED, "w", encoding="utf-8")
for pol in ("event", "cont35", "cont10"):
    dv = {float(tau): evaluate("dev", pol, tau) for tau in TAUS}
    okt = [tau for tau in dv if dv[tau]["hold 끼어듦"] <= 0.10]
    if not okt:
        res[f"P-{pol}"] = {"선택": "응답 안 함(dev 10% 상한을 만족하는 τ 없음)"}; continue
    tau = min(okt)
    res[f"P-{pol}"] = {"τ(dev · 끼어듦 ≤10% 중 최소)": tau, "dev": dv[tau], "test": evaluate("test", pol, tau, led)}
res["P-fix"] = {"dev": evaluate("dev", "fix", 0), "test": evaluate("test", "fix", 0, led)}
led.close()
json.dump(res, open(OUT, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
print(json.dumps(res, ensure_ascii=False, indent=1))
print("A17BDONE", flush=True)
