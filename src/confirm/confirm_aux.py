# -*- coding: utf-8 -*-
"""confirm_aux — 확인 실행기 단계 7 · 8: 보조 점수(Smart Turn 두 판 · L2 글 재구성)를 새 자료에 돌리는 경로 어댑터.
방식: 원 스크립트(st_ticks.py · st_user.py · l2_dump.py)의 **sha256 을 확인**하고, 아래 표의 **경로 문자열 치환만** 적용해(각 치환의 일치 횟수가 기대와 같아야 함)
      원 파일 이름으로 실행한다. 점수 · 전처리 · 대조 로직은 한 글자도 바꾸지 않는다. 치환 목록 · 원본 sha · 치환 뒤 sha 를 <출력 폴더>/_aux_<모드>_<i>.json 에 남긴다.
      리허설(71517)에서 치환 판이 개발 산출과 같은지 대조한다.
모드:
  list <onprep pkl> <출력 ticks.jsonl>                     st_ticks.py list 와 같은 형식(onprep 의 cont35 무음별 t(3자리) · held)
  st   <st_ticks.py> <i> <n> <ST 폴더> <wav 폴더>           Smart Turn 섞인 입력 점수 → <ST>/score_<i>.jsonl
  stu  <st_user.py>  <i> <n> <ST 폴더> <wav 폴더> <src=ds.jsonl>[,…]   사용자 턴 판 → <ST>/user/score_<i>.jsonl
  l2   <l2_dump.py>  <onprep pkl> <ST 폴더> <src=ds.jsonl:S2_asr.jsonl>[,…]   글 재구성 → <ST>/l2/{tick_text, new_texts, dump}
사용(st · stu = Smart Turn 이미지(vllm · CPU · /m 모델) · l2 · list = phd-vap1-snap)."""
import sys, os, json, pickle, hashlib, collections
SHA = {"st_ticks.py": "db4a32a74f7cfb4d93e4c98abfecea7a8a49b03098b904443efb4ed3f4fa6ee0",
       "st_user.py": "a0e173605ac24cc667fb1f282bbe258daa0066e8a34c57c3f8b42e2e36ef9b35",
       "l2_dump.py": "757d6be0945e00e73e2aef67ff40dcb86f46bff51d073a561866ba59285b1f34"}
def fsha_b(b): return hashlib.sha256(b).hexdigest()
def stop(m): print("AUXSTOP", m, flush=True); sys.exit(2)
def patched(path, reps):
    b = open(path, "rb").read(); name = os.path.basename(path)
    if fsha_b(b) != SHA.get(name): stop(f"원 스크립트 sha 다름 {name}")
    s = b.decode("utf-8"); log = []
    for a, r, n in reps:
        k = s.count(a)
        if k != n: stop(f"치환 일치 횟수 {name} {a!r} {k} ≠ {n}")
        s = s.replace(a, r); log.append({"원문": a, "치환": r, "횟수": n})
    return s, {"원본": name, "원본 sha256": SHA[name], "치환 뒤 sha256": fsha_b(s.encode("utf-8")), "치환": log, "어댑터 sha256": fsha_b(open(os.path.abspath(__file__), "rb").read())}
def run(path, src, argv, glb=None):
    g = {"__name__": "__main__", "__file__": os.path.abspath(path)}; g.update(glb or {})
    sys.argv = [path] + argv; exec(compile(src, os.path.abspath(path), "exec"), g)
def note(d, tag, info):
    os.makedirs(d, exist_ok=True); json.dump(info, open(os.path.join(d, f"_aux_{tag}.json"), "w", encoding="utf-8"), ensure_ascii=False, indent=1)
def load_on(p):
    X = pickle.load(open(p, "rb")); return X[0] if isinstance(X, tuple) else X
M = sys.argv[1]
if M == "list":
    P_ON = load_on(sys.argv[2]); out = sys.argv[3]; POL = "cont35"; n = 0
    if os.path.exists(out): stop(f"이미 있음 {out}")
    with open(out, "w", encoding="utf-8") as fo:           # st_ticks.py L22-25 와 같은 줄
        for P in P_ON:
            fo.write(json.dumps({"src": P["src"], "piece": P["piece"], "sil": [[j, [round(float(x), 3) for x in S["t"]], [bool(h) for h in S["held"]]] for j, S in enumerate(P["sil"][POL])]}, ensure_ascii=False) + "\n")
            n += sum(len(S["t"]) for S in P["sil"][POL])
    print("AUXLISTDONE 조각", len(P_ON), "tick", n, flush=True)
elif M == "st":
    path, I, N, STD, WAV = sys.argv[2:7]
    src, info = patched(path, [('"/st/ticks.jsonl"', f'"{STD}/ticks.jsonl"', 2), ('f"/st/score_{I}.jsonl"', f'f"{STD}/score_{{I}}.jsonl"', 1),
                               ("f\"/work/train71517/wav/{r['piece']}.wav\"", f"f\"{WAV}/{{r['piece']}}.wav\"", 1)])
    note(STD, f"st_{I}", info); run(path, src, ["score", I, N])
elif M == "stu":
    path, I, N, STD, WAV, DSA = sys.argv[2:8]
    pairs = tuple((k, v) for k, v in (x.split("=", 1) for x in DSA.split(",")))
    src, info = patched(path, [('(("cal", "/out/cal/ds.jsonl"), ("holdout2", "/out/h2run/ds.jsonl"))', repr(pairs), 1),
                               ('"/st/ticks.jsonl"', f'"{STD}/ticks.jsonl"', 3), ('os.makedirs("/st/user", exist_ok=True)', f'os.makedirs("{STD}/user", exist_ok=True)', 1),
                               ('outp = f"/st/user/score_{I}.jsonl"', f'outp = f"{STD}/user/score_{{I}}.jsonl"', 1),
                               ("f\"/work/train71517/wav/{r['piece']}.wav\"", f"f\"{WAV}/{{r['piece']}}.wav\"", 1)])
    note(os.path.join(STD, "user"), f"stu_{I}", info); run(path, src, ["score", I, N])
elif M == "l2":
    path, ONP, STD, DSA = sys.argv[2:6]
    m = {}
    for x in DSA.split(","):
        k, v = x.split("=", 1); a, b = v.split(":"); m[k] = (a, b)
    dsp = {k: a for k, (a, b) in m.items()}; asp = {k: b for k, (a, b) in m.items()}
    src, info = patched(path, [('P_ON, _, _ = F["load"]()', "P_ON = __R1_PON__", 1),
                               ('DSP = {"cal": "/out/cal/ds.jsonl", "holdout2": "/out/h2run/ds.jsonl"}; ASRP = {"cal": "/out/cal/S2_asr.jsonl", "holdout2": "/out/h2fx/S2_asr.jsonl"}',
                                f"DSP = {dsp!r}; ASRP = {asp!r}", 1),
                               ('"/st/l2', f'"{STD}/l2', 4), ('"/st/ticks.jsonl"', f'"{STD}/ticks.jsonl"', 2)])
    note(os.path.join(STD, "l2"), "l2", info); run(path, src, [], {"__R1_PON__": load_on(ONP)})
else: stop("모드?")
