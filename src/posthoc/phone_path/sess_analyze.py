"""sess_analyze — P1 충전 분리 세션 분석(결과 전 고정 규칙).
구간: idle(대기) · vap(VAP 만 1회) · bat r0 · bat r1(통합 2회). 각 구간의 표본(5초 dumpsys)에서:
  전원: 'USB powered' · 'AC powered' 가 둘 다 false 인 표본만 '분리'로 센다(분리 표본 비율 보고).
  전류 current now(기기 단위 · 부호는 표본에서 판단: 분리 구간 값의 부호를 그대로 보고) · voltage(mV) · charge counter(µAh 로 표시되는 값) · level · 배터리 온도(0.1°C) · AP · SKIN · thermal status.
  전력 추정 P ≈ |I| × V(단위 가정: I mA · V mV → mW) 는 분리 표본만 · 기기 전체 · 필터된 값의 한계를 함께 적는다.
  charge counter 차(구간 처음 → 끝)를 구간 시간으로 나눈 평균 방전량(분리 구간만).
지연: trace 의 tick 명령 지연 · 단계 준비→완료 · svc 분포 · 앞 절반 / 뒤 절반 비교 · 100ms 초과 · RSS 최대.
판정하지 않는다: 에너지 '절감' · 앱 귀속 · 선형 외삽.
사용: python -I sess_analyze.py <폴더(sampler_*.jsonl · trace_*_r*.jsonl)> <out.json>
"""
import json, re, sys, os
import numpy as np
D, OUT = sys.argv[1:3]
def rd(p): return [json.loads(l) for l in open(p, encoding="utf-8") if l.strip()]
def bval(bat, key):
    for x in bat:
        if x.startswith(key): return x.split(":", 1)[1].strip()
def tval(th, name):
    for x in th:
        m = re.search(r"mValue=([\d.]+), mType=\d+, mName=%s," % name, x)
        if m: return float(m.group(1))
def q(a):
    a = np.asarray(a, float)
    return None if not len(a) else {"p50": float(np.percentile(a, 50)), "p95": float(np.percentile(a, 95)), "p99": float(np.percentile(a, 99)), "max": float(a.max()), "n": int(len(a))}
def phase_samples(S, ph_prefix):
    return [s for s in S if s["ph"].startswith(ph_prefix)]
def power(samps):
    b = [s for s in samps if "bat" in s]
    if not b: return None
    unp = [s for s in b if bval(s["bat"], "USB powered") == "false" and bval(s["bat"], "AC powered") == "false"]
    I = [float(bval(s["bat"], "current now")) for s in unp]; V = [float(bval(s["bat"], "voltage")) for s in unp]
    cc = [float(bval(s["bat"], "charge counter")) for s in unp]; ts = [s["s"] / 1000.0 for s in unp]
    tb = [float(bval(s["bat"], "temperature")) / 10 for s in b]; ap = [tval(s.get("th", []), "AP") for s in b]; sk = [tval(s.get("th", []), "SKIN") for s in b]
    st = sorted(set(x for s in b for x in s.get("th", []) if x.startswith("Thermal Status")))
    r = {"표본(5초)": len(b), "분리 표본": len(unp), "level 처음 · 끝": [bval(b[0]["bat"], "level"), bval(b[-1]["bat"], "level")],
         "배터리 온도 처음 · 끝 · 최대": [tb[0], tb[-1], max(tb)], "AP 처음 · 끝 · 최대": [ap[0], ap[-1], max(x for x in ap if x is not None)],
         "SKIN 처음 · 끝 · 최대": [sk[0], sk[-1], max(x for x in sk if x is not None)], "thermal status": st}
    if len(unp) >= 2:
        P = [abs(i) * v / 1000.0 for i, v in zip(I, V)]
        r.update({"current now 평균 · 중앙(기기 단위 · 부호 그대로)": [float(np.mean(I)), float(np.median(I))], "voltage 평균 mV": float(np.mean(V)),
                  "전력 추정 평균 mW(|I|·V · I mA 가정)": float(np.mean(P)), "분리 시간 s": ts[-1] - ts[0],
                  "charge counter 차(처음 − 끝)": cc[0] - cc[-1], "charge counter 차 / 시간(단위/h)": (cc[0] - cc[-1]) / ((ts[-1] - ts[0]) / 3600.0) if ts[-1] > ts[0] else None})
    return r
R = {}
S_idle = rd(f"{D}/sampler_idle.jsonl") if os.path.exists(f"{D}/sampler_idle.jsonl") else []
S_vap = rd(f"{D}/sampler_vap.jsonl"); S_bat = rd(f"{D}/sampler_bat.jsonl")
R["대기"] = power(phase_samples(S_idle, "idle"))
R["VAP 만"] = power(phase_samples(S_vap, "vap"))
for rep in (0, 1): R[f"통합 r{rep}"] = power(phase_samples(S_bat, f"path_bat r{rep}"))
R["RSS 최대 MiB"] = {"VAP 만": max(s["rss_kb"] for s in S_vap) / 1024, "통합": max(s["rss_kb"] for s in S_bat) / 1024}
def lat(path):
    T = rd(path); st = [x for x in T if x["k"] == "step"]; tk = [x for x in T if x["k"] == "tick"]
    sl = [x["done_ms"] - x["avail_ms"] for x in st]; sv = [x["svc_ms"] for x in st]
    h = len(st) // 2; o = {"단계 svc ms": q(sv), "단계 준비→완료 ms": q(sl), "단계 100ms 초과": int(sum(v > 100 for v in sl)), "ρ": float(np.sum(sv) / (len(st) * 100.0)),
                         "단계 준비→완료 앞 절반 · 뒤 절반 p99": [float(np.percentile(sl[:h], 99)), float(np.percentile(sl[h:], 99))]}
    if tk:
        tl = [x["w1_ms"] - x["t"] * 1000 for x in tk]; th_ = len(tk) // 2
        o.update({"tick 명령 지연 ms": q(tl), "tick 100ms 초과": int(sum(v > 100 for v in tl)), "tick 명령 지연 앞 · 뒤 p99": [float(np.percentile(tl[:th_], 99)), float(np.percentile(tl[th_:], 99))],
                  "응답 수": int(sum(x["fire"] for x in tk))})
    return o
R["VAP 만 시간"] = lat(f"{D}/trace_vap_r0.jsonl")
for rep in (0, 1): R[f"통합 r{rep} 시간"] = lat(f"{D}/trace_bat_r{rep}.jsonl")
json.dump(R, open(OUT, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
print(json.dumps(R, ensure_ascii=False, indent=1))
