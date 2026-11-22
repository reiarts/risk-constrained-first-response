# -*- coding: utf-8 -*-
"""h2_check_asr — ASR 출력 인수 검사: 이름 집합만이 아니라 **완료·구조** 를 본다. 모델 재추론 없음 · 내용 정답 채점 아님.
  ① 채널 집합: 스트림 대상(piece × spk) == 출력 채널 · 누락/여분/중복/깨진 행 0 · config revision 일치.
  ② 행 구조: 키(piece·split·spk·dur·chunks·tokens) · chunks=[e,p,done,n] 유한 · p ≥ 0 · n 양의 정수 · e 엄격 증가 · done ≥ e · done 단조 · tokens=[cum,k,j,kk,tok,pr] 의 k 가 chunk 범위 · 0 ≤ j < n_k · cum == Σn[:k]+j · pr ∈ [0,1] · k 단조.
  ③ 길이: dur == 원 wav 길이(frames/SR · 1e-3 초) · chunk 생성 규칙(h2_asr.slices: 첫 청크 끝 E1 · 둘째 끝 E2 · 이후 주기 PER 을 **데이터에서 유도**해 전 채널 동일함을 assert)에서 기대 chunk 수·끝 시각과 일치 · 빈 chunks 거부(첫 청크는 항상 나옴) · **tokens=[] 는 무음일 수 있어 허용**(개수만 보고).
  ④ 완료 기록: 실행 로그에 H2ASRDONE 이 있고 거기 적힌 조각 수 == 대상 조각 수.
사용: python3 h2_check_asr.py <스트림 jsonl> <ASR 채널 jsonl> <기대 revision> <wav 루트> <ASR 실행 로그> [출력 json]   — 실패면 exit 1.
"""
import json, sys, collections, math, re
import numpy as np
import soundfile as sf
ST, CH, EXP_REV, WAV, LOG = sys.argv[1:6]; OUTJ = sys.argv[6] if len(sys.argv) > 6 else None
SR = 16000
exp = set(); exp_pieces = set()
for l in open(ST, encoding="utf-8"):
    s = json.loads(l)
    if "rows" in s:
        exp_pieces.add(s["piece"])
        for sp in s["spk"]: exp.add((s["piece"], int(sp)))
got = collections.Counter(); bad = 0; ps = []; err = collections.Counter(); ex = collections.defaultdict(list); consts = collections.Counter(); ntok0 = 0; durs = {}
def E(k, msg):
    err[k] += 1
    if len(ex[k]) < 3: ex[k].append(msg)
rows = 0
for l in open(CH, encoding="utf-8"):
    try: r = json.loads(l)
    except Exception: bad += 1; continue
    rows += 1
    if not all(k in r for k in ("piece", "split", "spk", "dur", "chunks", "tokens")): E("키 누락", r.get("piece")); continue
    key = (r["piece"], int(r["spk"])); got[key] += 1
    ck = r["chunks"]; tk = r["tokens"]
    if not ck: E("빈 chunks", key); continue
    try:
        e = np.array([c[0] for c in ck], float); p = np.array([c[1] for c in ck], float); dn = np.array([c[2] for c in ck], float); n = [c[3] for c in ck]
    except Exception: E("chunk 모양", key); continue
    if not (np.isfinite(e).all() and np.isfinite(p).all() and np.isfinite(dn).all()): E("비유한 값", key)
    if (p < 0).any(): E("p<0", key)
    if not all(isinstance(x, int) and x > 0 for x in n): E("n 비양의정수", key)
    if not (np.diff(e) > 0).all(): E("e 비증가", key)
    if (dn < e - 1e-9).any() or not (np.diff(dn) >= -1e-9).all(): E("done 규칙", key)
    cum_n = np.concatenate([[0], np.cumsum(n)])
    lastk = -1
    for t in tk:
        if len(t) != 6: E("token 모양", key); break
        cum, k, j, kk, tok, pr = t
        if not (0 <= k < len(ck)) or not (0 <= j < n[k]) or cum != cum_n[k] + j or not (isinstance(pr, (int, float)) and math.isfinite(pr) and 0 <= pr <= 1) or k < lastk: E("token 범위/누적/확률/순서", (key, t)); break
        lastk = k
    ntok0 += (len(tk) == 0)
    # 길이·chunk 규칙
    if r["piece"] not in durs:
        try: i = sf.info(f"{WAV}/{r['piece']}.wav"); durs[r["piece"]] = i.frames / i.samplerate
        except Exception as ee: durs[r["piece"]] = None; E("wav 없음", (r["piece"], str(ee)[:60]))
    d = durs[r["piece"]]
    if d is not None and abs(float(r["dur"]) - d) > 1e-3: E("dur≠wav", (key, r["dur"], d))
    nn = int(round(float(r["dur"]) * SR)); E1 = int(round(e[0] * SR))
    if len(e) >= 3:
        E2 = int(round(e[1] * SR)); PER = int(round((e[2] - e[1]) * SR)); consts[(E1, E2, PER)] += 1
        expect_n = 1 + max(0, math.ceil((nn - E2) / PER)) if nn > E2 else 1
        exp_e = [E1] + [E2 + i * PER for i in range(expect_n - 1)]
        if expect_n != len(e) or any(abs(int(round(x * SR)) - y) > 1 for x, y in zip(e, exp_e)) or not (exp_e[-1] < nn <= exp_e[-1] + PER): E("chunk 수/끝 ≠ 규칙", (key, len(e), expect_n, nn))
    else: consts[("short", E1)] += 1
    ps += list(p)
cfg = json.load(open(CH + ".config.json", encoding="utf-8"))
dup = {k: v for k, v in got.items() if v > 1}; miss = exp - set(got); extra = set(got) - exp
done = [int(x) for x in re.findall(r"H2ASRDONE (\d+) 조각", open(LOG, encoding="utf-8", errors="replace").read())] if LOG != "-" else []
done_ok = bool(done) and (done[-1] == len(exp_pieces) or sum(done) == len(exp_pieces))  # 재개(resume) 실행이면 회차별 조각 수의 합이 대상 수
full_consts = {k: v for k, v in consts.items() if k[0] != "short"}
out = {"기대 채널": len(exp), "출력 채널": len(got), "행": rows, "누락": len(miss), "여분": len(extra), "중복": len(dup), "깨진 행": bad, "revision 일치": cfg.get("revision") == EXP_REV, "transformers": cfg.get("transformers"), "gpu": cfg.get("gpu"), "wav_root(config)": cfg.get("wav_root"),
       "구조 오류": dict(err), "구조 오류 예": {k: v for k, v in ex.items()}, "chunk 상수(E1,E2,PER) 종류": {str(k): v for k, v in consts.items()}, "chunk 상수 단일": len(full_consts) == 1, "tokens=[] 채널(허용)": ntok0,
       "완료 기록": {"H2ASRDONE 조각(회차별)": done, "대상 조각": len(exp_pieces), "일치": done_ok},
       "p(ms) 분위 5/50/95/99": [round(float(x) * 1000, 2) for x in np.percentile(ps, [5, 50, 95, 99])] if ps else None, "chunk 수": len(ps)}
ok = not miss and not extra and not dup and not bad and out["revision 일치"] and not err and out["chunk 상수 단일"] and done_ok
out["OK"] = ok
print(json.dumps(out, ensure_ascii=False))
if OUTJ: json.dump(out, open(OUTJ, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
print("ASRCHECK", "OK" if ok else "FAIL"); sys.exit(0 if ok else 1)
