# -*- coding: utf-8 -*-
"""w71631_prep — 71631(감정 태깅 자유대화 · 성인 통화) 앞단 준비.
고정 분할 `w71631_split.json`(423a0f43…)의 탐색용·확인용 파일만 다룬다(예비는 손대지 않음). 모드:
  audio  <VS_01 zip> <split json> <출력 폴더> [part]  : zip 에서 해당 wav 만 꺼내 16 kHz 그대로(48 kHz 면 resample_poly 1/3) ·
            mix/<f>.wav(두 채널 평균 모노 = 71517 처럼 섞인 녹음 · 분리 사슬 입력) · st/<f>.wav(16 kHz 스테레오 · 채널 0 = Speaker1 가정 · 보조/사건 무음 확인용)
            part = 탐색 | 확인 | 둘 다(기본 탐색) · 이미 있으면 건너뜀 · 끝에 audio_<part>.json(파일별 길이·채널 RMS·해시)
  labels <VL_01 zip> <split json> <출력 폴더> [part] : 라벨 → lab/<f>.json(발화 [시작, 끝, 화자 1/2, 글] · 화자 나이) · pieces_<part>.json
  events <출력 폴더> [part]                          : 쉼 사건(71517 h2_events 규칙의 발화 단위 이식) → events_<part>.jsonl
            사건 후보 = 발화 끝 t · 다음 발화 = t 이후(t−0.01 이상)에 시작하는 첫 발화(그 전에 시작한 상대 발화 · 맞장구는 건너뜀)
            간격 ≥ 0.35 · Silero 무음 검출이 [t+0.1, t+0.3] 의 절반 넘게 음성이면 제외(채널 0·1 중 하나라도) · label = 다음 발화 화자가 같으면 hold / 다르면 shift
            · 끝 t 가 상대의 진행 중 발화 안이면(겹침 속 끝) 제외 · 기록: piece · comp(분할 성분) · spk · age · t · gap · label · gap_voiced
  check  <출력 폴더> [part]                          : 채널 0 = Speaker1 가정 점검(화자별 발화 구간 안 RMS 비 · 파일별)
  events2 <출력 폴더> [part]                         : 검토 반영판(원 events 는 그대로 둔다) → events_<part>.v2.jsonl · intra_<part>.json
            ① 무음 확인 = 두 채널 VAD 의 프레임별 OR 평균(71517 의 섞인 한 채널 확인과 같은 뜻 · 원판은 채널별 평균의 max)
            ② 확인 창이 음성 끝 밖이면 사건에서 뺌(원판은 확인 없이 기록)
            ③ 발화 안 쉼: 71517 은 어절 끝마다 사건 후보였다 → 같은 화자 발화 안에서 두 채널 모두 무음(OR 거짓)인 구간 ≥ 0.35초를
               hold 사건(t = 무음 시작 · gap = 길이 · 다음 말 = 같은 화자)으로 더하고, 그 구간을 intra 로 기록(평가에서 "발화 중" 에서 뺀다)
            ④ shift 사건 중 다음 발화가 짧은(≤ 1.0초) 상대 발화이고 원 화자가 그 발화 끝 + 0.5초 안에 다시 말하면 "맞장구 의심" 표시(사건은 그대로)"""
import sys, os, json, zipfile, hashlib, io
import numpy as np
MODE = sys.argv[1]
# 확인용 막음은 사슬만이 아니라 여기서도 · "둘다" 로 뚫리지 않게(탐색 밖이면 W71631_ALLOW_CONFIRM=1 필요)
_PART = (sys.argv[5] if len(sys.argv) > 5 else "탐색") if MODE in ("audio", "labels") else (sys.argv[3] if len(sys.argv) > 3 else "탐색")
if _PART != "탐색" and os.environ.get("W71631_ALLOW_CONFIRM") != "1": raise SystemExit("확인용은 등록 뒤에만")
def fl(x): return float(str(x).replace(",", ""))
def parts(p): return ["탐색", "확인"] if p == "둘다" else [p]
def files_of(split, part): return sorted(f for p_ in parts(part) for f in split["파일"][p_])
def comp_of(split):
    return {}  # 분할 json 은 파일 목록만 고정 · 성분 번호는 화자 ID 로 다시 만든다(labels 단계)
if MODE == "audio":
    import soundfile as sf
    from scipy.signal import resample_poly
    ZP, SPL, OUT = sys.argv[2:5]; part = sys.argv[5] if len(sys.argv) > 5 else "탐색"
    split = json.load(open(SPL, encoding="utf-8")); want = set(files_of(split, part)); os.makedirs(f"{OUT}/mix", exist_ok=True); os.makedirs(f"{OUT}/st", exist_ok=True)
    z = zipfile.ZipFile(ZP); names = {os.path.splitext(os.path.basename(n))[0]: n for n in z.namelist() if n.lower().endswith(".wav")}
    miss = sorted(want - set(names)); rec = {"zip": os.path.basename(ZP), "없음": miss, "파일": {}}
    for f in sorted(want & set(names)):
        if os.path.exists(f"{OUT}/mix/{f}.wav") and os.path.exists(f"{OUT}/st/{f}.wav"):  # 건너뛴 파일도 기록(재시작 때 audio json 이 비지 않게)
            i_ = sf.info(f"{OUT}/st/{f}.wav"); rec["파일"][f] = {"초": round(i_.frames / 16000, 3), "원 sr": None, "건너뜀": True,
                                                              "mix sha": hashlib.sha256(open(f"{OUT}/mix/{f}.wav", "rb").read()).hexdigest()[:16]}; continue
        x, sr = sf.read(io.BytesIO(z.read(names[f])), dtype="float32", always_2d=True)
        assert sr in (16000, 48000) and x.shape[1] == 2, (f, sr, x.shape)  # 실제 VS_01 은 16 kHz 스테레오 · 48 kHz 면 1/3 로 내림
        y = x if sr == 16000 else np.stack([resample_poly(x[:, c], 1, 3).astype(np.float32) for c in (0, 1)], 1)
        sf.write(f"{OUT}/st/{f}.wav", y, 16000, subtype="PCM_16"); sf.write(f"{OUT}/mix/{f}.wav", y.mean(1), 16000, subtype="PCM_16")
        rec["파일"][f] = {"초": round(len(y) / 16000, 3), "원 sr": sr, "RMS": [round(float(np.sqrt(np.mean(y[:, c] ** 2))), 6) for c in (0, 1)],
                         "mix sha": hashlib.sha256(open(f"{OUT}/mix/{f}.wav", "rb").read()).hexdigest()[:16]}
        print("W71631AUDIO", f, rec["파일"][f]["초"], flush=True)
    json.dump(rec, open(f"{OUT}/audio_{part}.json", "w", encoding="utf-8"), ensure_ascii=False, indent=0)
    print("W71631AUDIODONE", part, "변환", len(rec["파일"]), "없음", len(miss))
elif MODE == "labels":
    ZP, SPL, OUT = sys.argv[2:5]; part = sys.argv[5] if len(sys.argv) > 5 else "탐색"
    split = json.load(open(SPL, encoding="utf-8")); want = set(files_of(split, part)); os.makedirs(f"{OUT}/lab", exist_ok=True)
    z = zipfile.ZipFile(ZP); got = []
    par = {}
    def find(a):
        par.setdefault(a, a)
        while par[a] != a: par[a] = par[par[a]]; a = par[a]
        return a
    L = {}
    for n in z.namelist():
        if not n.endswith(".json"): continue
        f = os.path.splitext(os.path.basename(n))[0]
        if f not in want: continue
        d = json.loads(z.read(n).decode("utf-8-sig")); s1, s2 = d["Speaker1"], d["Speaker2"]; par[find(s1["ID"])] = find(s2["ID"])
        U = [[fl(u["StartTime"]), fl(u["EndTime"]), 1 if u["SpeakerNo"] == "Speaker1" else 2, u["Text"]] for u in d["Conversation"]]
        L[f] = {"piece": f, "len": fl(d["File"]["FileLength"]), "ids": [s1["ID"], s2["ID"]], "age": {"1": s1["Age"], "2": s2["Age"]}, "utt": sorted(U)}
    for f, r in L.items():
        r["comp"] = find(r["ids"][0]); json.dump(r, open(f"{OUT}/lab/{f}.json", "w", encoding="utf-8"), ensure_ascii=False)
    json.dump(sorted(L), open(f"{OUT}/pieces_{part}.json", "w")); print("W71631LABELSDONE", part, len(L), "없음", len(want - set(L)))
elif MODE == "events":
    import soundfile as sf, torch
    from silero_vad import load_silero_vad
    OUT = sys.argv[2]; part = sys.argv[3] if len(sys.argv) > 3 else "탐색"; VAD = load_silero_vad()
    P = json.load(open(f"{OUT}/pieces_{part}.json")); fo = open(f"{OUT}/events_{part}.jsonl", "w", encoding="utf-8"); n_ev = 0; st = {"겹침 속 끝": 0, "간격<0.35": 0, "무음 아님": 0, "맞장구 건너뜀": 0}
    for f in P:
        r = json.load(open(f"{OUT}/lab/{f}.json", encoding="utf-8")); U = r["utt"]
        x, sr = sf.read(f"{OUT}/st/{f}.wav", dtype="float32", always_2d=True); vp = []
        for c in (0, 1):
            VAD.reset_states(); xc = x[:, c]; vp.append(np.array([VAD(torch.from_numpy(xc[i:i + 512]), sr).item() for i in range(0, len(xc) - 512, 512)]) >= 0.5)
        vp = np.vstack([v[:min(map(len, vp))] for v in vp])
        for k, (a0, b0, s, _) in enumerate(U):
            if any(o[2] != s and o[0] < b0 - 1e-6 and o[1] > b0 + 1e-6 for o in U): st["겹침 속 끝"] += 1; continue
            later = [o for o in U if o[0] >= b0 - 0.01 and o is not U[k]]
            if not later: continue
            st["맞장구 건너뜀"] += sum(1 for o in U if o[2] != s and a0 < o[0] < b0 - 0.01 and o[1] <= b0 + 1e-6)
            nxt = min(later, key=lambda o: o[0]); gap = nxt[0] - b0
            if gap < 0.35: st["간격<0.35"] += 1; continue
            w0, w1 = int((b0 + 0.1) / 0.032), int((b0 + 0.3) / 0.032)
            if w1 > w0 and w1 <= vp.shape[1] and max(vp[0, w0:w1].mean(), vp[1, w0:w1].mean()) > 0.5: st["무음 아님"] += 1; continue
            g0, g1 = int(b0 / 0.032), min(int(nxt[0] / 0.032), vp.shape[1])
            fo.write(json.dumps({"piece": f, "comp": r["comp"], "spk": s, "age": r["age"][str(s)], "t": round(b0, 3), "gap": round(gap, 3), "label": "hold" if nxt[2] == s else "shift",
                                 "gap_voiced": round(float(vp[:, g0:g1].max(0).mean()) if g1 > g0 else 0.0, 3)}, ensure_ascii=False) + "\n"); n_ev += 1
    fo.close(); print("W71631EVENTSDONE", part, "조각", len(P), "사건", n_ev, json.dumps(st, ensure_ascii=False))
elif MODE == "events2":
    import soundfile as sf, torch
    from silero_vad import load_silero_vad
    OUT = sys.argv[2]; part = sys.argv[3] if len(sys.argv) > 3 else "탐색"; VAD = load_silero_vad(); FR = 0.032
    P = json.load(open(f"{OUT}/pieces_{part}.json")); fo = open(f"{OUT}/events_{part}.v2.jsonl", "w", encoding="utf-8"); n_ev = 0; INTRA = {}
    st = {"겹침 속 끝": 0, "간격<0.35": 0, "무음 아님": 0, "음성 끝 밖": 0, "맞장구 건너뜀": 0, "발화 안 쉼 hold": 0, "맞장구 의심 shift": 0}
    for f in P:
        r = json.load(open(f"{OUT}/lab/{f}.json", encoding="utf-8")); U = r["utt"]
        x, sr = sf.read(f"{OUT}/st/{f}.wav", dtype="float32", always_2d=True); vp = []
        for c in (0, 1):
            VAD.reset_states(); xc = x[:, c]; vp.append(np.array([VAD(torch.from_numpy(xc[i:i + 512]), sr).item() for i in range(0, len(xc) - 512, 512)]) >= 0.5)
        n = min(map(len, vp)); vor = np.logical_or(vp[0][:n], vp[1][:n])
        def put(e): fo.write(json.dumps(e, ensure_ascii=False) + "\n")
        for k, (a0, b0, s, _) in enumerate(U):
            if any(o[2] != s and o[0] < b0 - 1e-6 and o[1] > b0 + 1e-6 for o in U): st["겹침 속 끝"] += 1; continue
            later = [o for o in U if o[0] >= b0 - 0.01 and o is not U[k]]
            if not later: continue
            st["맞장구 건너뜀"] += sum(1 for o in U if o[2] != s and a0 < o[0] < b0 - 0.01 and o[1] <= b0 + 1e-6)
            nxt = min(later, key=lambda o: o[0]); gap = nxt[0] - b0
            if gap < 0.35: st["간격<0.35"] += 1; continue
            w0, w1 = int((b0 + 0.1) / FR), int((b0 + 0.3) / FR)
            if w1 > n: st["음성 끝 밖"] += 1; continue
            if w1 > w0 and vor[w0:w1].mean() > 0.5: st["무음 아님"] += 1; continue
            lab = "hold" if nxt[2] == s else "shift"; bc = False
            if lab == "shift" and nxt[1] - nxt[0] <= 1.0 and any(o[2] == s and nxt[0] < o[0] <= nxt[1] + 0.5 for o in U): bc = True; st["맞장구 의심 shift"] += 1
            put({"piece": f, "comp": r["comp"], "spk": s, "age": r["age"][str(s)], "t": round(b0, 3), "gap": round(gap, 3), "label": lab, "kind": "발화 끝", "맞장구 의심": bc}); n_ev += 1
        # ③ 발화 안 쉼(같은 화자 발화 [a0, b0] 안 · 두 채널 무음 ≥ 0.35초 · 그 구간에 상대 발화 시작 없음)
        iv = []; seen = set()  # 겹친 발화 안 같은 무음이 hold 2개가 되던 반례 → 상대 화자 발화와 겹치면 주인 불명으로 빼고 · 같은 구간은 한 번만
        for a0, b0, s, _ in U:
            i0, i1 = int(np.ceil(a0 / FR)), min(int(b0 / FR), n)
            if i1 - i0 < 12: continue
            sil = ~vor[i0:i1]; j = 0
            while j < len(sil):
                if not sil[j]: j += 1; continue
                q = j
                while q < len(sil) and sil[q]: q += 1
                t0_, t1_ = (i0 + j) * FR, (i0 + q) * FR
                amb = any(o[2] != s and o[0] < t1_ and o[1] > t0_ for o in U)
                if t1_ - t0_ >= 0.35 and amb: st["발화 안 쉼 주인 불명 뺌"] = st.get("발화 안 쉼 주인 불명 뺌", 0) + 1
                if t1_ - t0_ >= 0.35 and t0_ > a0 + 0.05 and t1_ < b0 - 0.05 and not amb and (round(t0_, 3), round(t1_, 3)) not in seen:
                    seen.add((round(t0_, 3), round(t1_, 3))); iv.append([round(t0_, 3), round(t1_, 3)])
                    put({"piece": f, "comp": r["comp"], "spk": s, "age": r["age"][str(s)], "t": round(t0_, 3), "gap": round(t1_ - t0_, 3), "label": "hold", "kind": "발화 안 쉼", "맞장구 의심": False})
                    n_ev += 1; st["발화 안 쉼 hold"] += 1
                j = q
        INTRA[f] = iv
    fo.close(); json.dump(INTRA, open(f"{OUT}/intra_{part}.json", "w", encoding="utf-8"))
    print("W71631EVENTS2DONE", part, "조각", len(P), "사건", n_ev, json.dumps(st, ensure_ascii=False))
elif MODE == "check":
    import soundfile as sf
    OUT = sys.argv[2]; part = sys.argv[3] if len(sys.argv) > 3 else "탐색"; P = json.load(open(f"{OUT}/pieces_{part}.json")); res = {}
    for f in P:
        r = json.load(open(f"{OUT}/lab/{f}.json", encoding="utf-8")); x, sr = sf.read(f"{OUT}/st/{f}.wav", dtype="float32", always_2d=True); e = np.zeros((2, 2))
        for a0, b0, s, _ in r["utt"]:
            seg = x[int(a0 * sr):int(b0 * sr)]
            if len(seg): e[s - 1] += np.sqrt((seg ** 2).mean(0))
        res[f] = {"화자1 구간 ch0/ch1": round(float(e[0, 0] / max(e[0, 1], 1e-9)), 2), "화자2 구간 ch1/ch0": round(float(e[1, 1] / max(e[1, 0], 1e-9)), 2)}
    ok = sum(1 for v in res.values() if v["화자1 구간 ch0/ch1"] > 1 and v["화자2 구간 ch1/ch0"] > 1)
    json.dump(res, open(f"{OUT}/chcheck_{part}.json", "w", encoding="utf-8"), ensure_ascii=False, indent=0); print("W71631CHECKDONE", part, f"채널 0 = Speaker1 맞음 {ok}/{len(res)}")
else: raise SystemExit("모드?")
