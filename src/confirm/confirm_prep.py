# -*- coding: utf-8 -*-
"""confirm_prep — 확인 실행기 단계 0(71558 확증용만 · 예비분 손대지 않음).
모드:
  inventory <h3_71558_split.json> <출력 inventory.json>
      고정 분할(fb64ebb2…)의 **파일 이름만**으로 확증용 (성분, 파일) 목록을 만든다(자료 미개방 · 동결 전에 만들어 manifest 의 inventory artifact · sealed 에 넣는다).
      성분 = h3_split.py 와 같은 파일 이름 정규식 · 같은 union-find(정렬된 파일 순서로 union(a, b) · 뿌리 화자 이름). 성분은 확증/예비에 걸치지 않으므로
      확증용 파일만으로 다시 계산해도 같은 뿌리가 나와야 하며, 그 집합 = 고정 분할의 "확증용" 성분 88 · 파일 1,521 이어야 한다(아니면 PREPSTOP).
  extract <zip 루트> <h3_71558_zip.sha256> <h3_71558_split.json> <inventory.json> <출력 폴더>
      ① zip 6개(원천 3 · 라벨 3)의 sha256 = 고정 sha 목록 파일 · split · inventory 의 sha = 실행 인자로 받은 기대값(gate 가 이미 대조한 artifact) ②
      zip 안 이름 목록에서 **확증용 1,521 조각의 .wav · .json 만** 꺼낸다(다른 멤버의 바이트는 읽지 않는다) · 조각마다 정확히 한 번 ·
      ③ wav = 16 kHz · 1채널 · PCM_16 · 길이 > 0 · json = UTF-8(-sig) JSON 객체 ④ 출력: wav/<조각>.wav · json/<조각>.json · pieces.json(정렬) ·
      meta.json({조각: {pair: 성분, split: "confirm-71558"}} — h2_events 입력) · prep.json(수 · 파일별 sha · 길이 · 시각).
      이미 출력 폴더에 파일이 있으면 멈춘다(실행기 단계 재개는 confirm_core.Stages 가 정한다).
  extract … --correction <정정 descriptor>   (71558 정정 목적에서만 실행기가 넘김)
      descriptor(r1-correction-1)의 rule 이 지정한 **한 파일**만: 원 wav bytes sha · 헤더(14,400 Hz · mono · PCM_16 · 프레임 수)를 대조한 뒤 원본을 orig/<id>.wav 로 옮겨 보존하고
      헤더 선언 시간축을 유지해 고정 연산 하나(int16/32768 float64 → resample_poly(10, 9, kaiser 5.0, constant 0) → round(y·32768) · clip → int16 · 16 kHz PCM_16)로 wav/<id>.wav 를 만든다.
      나머지 파일은 원 bytes 그대로 · 대상 밖의 비 16 kHz · 다른 채널/형식 · sha 불일치는 그대로 PREPSTOP · 변환 기록은 prep.json 의 '정정'. descriptor 가 없으면 이전과 같은 동작.
사용(phd-vap1-snap · CPU): python3 -I confirm_prep.py inventory … | extract …"""
import sys, os, re, json, glob, hashlib, zipfile, collections, time

SPLIT_SHA = "fb64ebb286cc0ae23f64feeef54d5cec2b55659fc5d32bc53fbb101c0cefcd32"
PAT = re.compile(r"talk_set1_collector\w+?_(speaker([a-z]+)\d+)_(speaker[a-z]+\d+)_")
def fsha(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""): h.update(b)
    return h.hexdigest()
def stop(m): print("PREPSTOP", m, flush=True); sys.exit(2)
def load_split(p):
    if fsha(p) != SPLIT_SHA: stop("분할 파일 sha 가 고정 값과 다름")
    return json.load(open(p, encoding="utf-8"))
def components(files):
    par = {}
    def find(x):
        while par.setdefault(x, x) != x: x = par[x]
        return x
    def union(a, b): par[find(a)] = find(b)
    pairs = {}
    for f in sorted(files):
        m = PAT.match(f)
        if not m: stop(f"파일 이름 형식 {f}")
        a, b = m.group(1), m.group(3); union(a, b); pairs[f] = a
    return {f: find(a) for f, a in pairs.items()}
def inventory(split_p, out_p):
    S = load_split(split_p); C = S["확증용"]; F = sorted(C["파일"])
    if len(F) != 1521 or len(set(F)) != 1521 or len(C["성분"]) != 88: stop("분할의 확증용 수가 88 · 1,521 이 아님")
    cm = components(F)
    if set(cm.values()) != set(C["성분"]): stop("파일 이름 union-find 성분 ≠ 분할의 확증용 성분")
    if set(F) & set(S["예비용"]["파일"]): stop("확증/예비 파일 중복")
    inv = [{"component": cm[f], "file": f} for f in F]
    if os.path.exists(out_p): stop(f"이미 있음 {out_p}")
    json.dump(inv, open(out_p, "w", encoding="utf-8"), ensure_ascii=False, indent=0)
    print("PREPINVENTORY", len(inv), "성분", len(set(cm.values())), "sha", fsha(out_p), flush=True)
def zip_shas(sha_file):
    want = {}
    for l in open(sha_file, encoding="utf-8"):
        if l.strip():
            h, p = l.strip().split(" ", 1); want[p.lstrip("*")] = h
    if len(want) != 6: stop("zip sha 목록 줄 수가 6 이 아님")
    return want
def load_correction(p):
    """정정 descriptor(r1-correction-1)의 재표집 규칙만 읽어 형식을 엄격히 대조한다. 규칙 밖의 값이면 멈춤."""
    D = json.load(open(p, encoding="utf-8")); R = D.get("rule") if isinstance(D, dict) else None
    if not isinstance(D, dict) or D.get("schema") != "r1-correction-1" or not isinstance(R, dict): stop("정정 descriptor 형식")
    want = {"target_id", "raw_sha256", "header", "method", "up", "down", "window", "padtype", "cval", "read", "quantize", "out_rate", "out_frames"}
    if set(R) != want: stop(f"정정 규칙 칸 {sorted(set(R) ^ want)}")
    if (R["method"], R["up"], R["down"], R["window"], R["padtype"], R["cval"], R["out_rate"]) != ("scipy.signal.resample_poly", 10, 9, ["kaiser", 5.0], "constant", 0.0, 16000): stop("정정 규칙 값이 고정 규칙과 다름")
    if R["read"] != "int16 / 32768 → float64" or R["quantize"] != "round(y × 32768) → clip [−32768, 32767] → int16": stop("정정 읽기 · 양자화 규칙")
    H = R["header"]
    if set(H) != {"samplerate", "channels", "subtype", "frames"} or (H["samplerate"], H["channels"], H["subtype"]) != (14400, 1, "PCM_16"): stop("정정 대상 헤더 규칙")
    if R["out_frames"] != -(-H["frames"] * 10 // 9): stop("정정 출력 프레임 수 ≠ ceil(N × 10 / 9)")
    return R
def resample_one(src, dst, R):
    """고정 연산 하나: mono PCM16 → float64(int16/32768) → resample_poly(10, 9, kaiser 5.0, constant pad) → round(y·32768) · clip → int16 · 16 kHz PCM_16.
    반환 변환 기록(원 · 새 헤더 · sha · clip 수 · 길이 차)."""
    import numpy as np, soundfile as sf, scipy, scipy.signal
    i = sf.info(src)
    if (i.samplerate, i.channels, i.subtype, i.frames) != (R["header"]["samplerate"], R["header"]["channels"], R["header"]["subtype"], R["header"]["frames"]): stop(f"정정 대상 헤더 다름 {i.samplerate} {i.channels} {i.subtype} {i.frames}")
    x16, sr = sf.read(src, dtype="int16", always_2d=False)
    if x16.ndim != 1 or len(x16) != R["header"]["frames"]: stop("정정 대상 읽기 모양")
    x = x16.astype(np.float64) / 32768.0
    y = scipy.signal.resample_poly(x, up=10, down=9, axis=0, window=("kaiser", 5.0), padtype="constant", cval=0.0)
    if len(y) != R["out_frames"] or not np.isfinite(y).all(): stop(f"정정 출력 길이 · 유한성 {len(y)}")
    q = np.round(y * 32768.0); clipped = int((q < -32768).sum() + (q > 32767).sum()); q = np.clip(q, -32768, 32767).astype(np.int16)
    sf.write(dst, q, 16000, subtype="PCM_16", format="WAV")
    o = sf.info(dst)
    if (o.samplerate, o.channels, o.subtype, o.frames) != (16000, 1, "PCM_16", R["out_frames"]): stop("정정 출력 헤더")
    dt = abs(R["header"]["frames"] / R["header"]["samplerate"] - R["out_frames"] / 16000.0)
    if dt >= 1 / 16000.0: stop(f"정정 길이 차 {dt} ≥ 한 출력 샘플")
    return {"대상": os.path.basename(src)[:-4], "원 sha256": fsha(src), "원 헤더": [i.samplerate, i.channels, i.subtype, i.frames], "새 sha256": fsha(dst), "새 헤더": [o.samplerate, o.channels, o.subtype, o.frames],
            "clip 샘플 수": clipped, "길이 차(초)": dt, "규칙": "resample_poly(10, 9, kaiser 5.0, constant 0) · int16/32768 float64 · round·clip int16",
            "판": {"scipy": scipy.__version__, "numpy": np.__version__, "soundfile": sf.__version__, "libsndfile": sf.__libsndfile_version__}}
def extract(zroot, sha_file, split_p, inv_p, out, corr_p=None):
    S = load_split(split_p); inv = json.load(open(inv_p, encoding="utf-8")); R = load_correction(corr_p) if corr_p else None
    if R and R["target_id"] not in {r["file"] for r in inv}: stop("정정 대상이 inventory 밖")
    F = sorted(r["file"] for r in inv); comp = {r["file"]: r["component"] for r in inv}
    if F != sorted(S["확증용"]["파일"]): stop("inventory 파일 ≠ 분할의 확증용 파일")
    if components(F) != comp: stop("inventory 성분 ≠ 파일 이름 union-find")
    want = zip_shas(sha_file); Fs = set(F)
    for d in ("wav", "json"):
        if os.path.exists(os.path.join(out, d)) and os.listdir(os.path.join(out, d)): stop(f"출력 {d} 가 비어 있지 않음")
        os.makedirs(os.path.join(out, d), exist_ok=True)
    got = {"wav": {}, "json": {}}; zinfo = {}
    for rel, h in sorted(want.items()):
        zp = os.path.join(zroot, *rel.split("/"))
        if not os.path.isfile(zp) or os.path.islink(zp): stop(f"zip 없음 · 링크 {rel}")
        if fsha(zp) != h: stop(f"zip sha 다름 {rel}")
        kind = "wav" if os.path.basename(rel).startswith("(비식별화완료)VS_") else "json" if os.path.basename(rel).startswith("(비식별화완료)VL_") else None
        if kind is None: stop(f"zip 종류 {rel}")
        n_take = 0
        with zipfile.ZipFile(zp) as z:
            for info in z.infolist():
                b, e = os.path.splitext(os.path.basename(info.filename))
                if e.lower() != "." + kind or b not in Fs: continue          # 확증용 밖 멤버는 바이트를 읽지 않는다
                if b in got[kind]: stop(f"조각 중복 {kind} {b}")
                dst = os.path.join(out, kind, b + "." + kind)
                with z.open(info) as src, open(dst, "xb") as f:
                    while True:
                        blk = src.read(1 << 20)
                        if not blk: break
                        f.write(blk)
                got[kind][b] = rel; n_take += 1
        zinfo[rel] = {"sha256": h, "꺼낸 수": n_take, "종류": kind}
    for kind in ("wav", "json"):
        miss = Fs - set(got[kind])
        if miss: stop(f"{kind} 누락 {len(miss)}")
    import soundfile as sf
    corr = None
    if R:                                                                     # 정정: 고정 대상 한 파일만 · 원 bytes sha 대조 · 원본은 orig/ 에 그대로 보존
        b = R["target_id"]; wp = os.path.join(out, "wav", b + ".wav")
        if fsha(wp) != R["raw_sha256"]: stop("정정 대상 원 wav sha 가 descriptor 와 다름")
        os.makedirs(os.path.join(out, "orig"), exist_ok=False); op = os.path.join(out, "orig", b + ".wav"); os.replace(wp, op)
        corr = resample_one(op, wp, R)
    rows = {}
    for b in F:
        wp, jp = os.path.join(out, "wav", b + ".wav"), os.path.join(out, "json", b + ".json")
        i = sf.info(wp)
        if i.samplerate != 16000 or i.channels != 1 or i.subtype != "PCM_16" or i.frames <= 0: stop(f"wav 형식 {b} {i.samplerate} {i.channels} {i.subtype}")
        try: d = json.load(open(jp, encoding="utf-8-sig"))
        except Exception as ex: stop(f"json 해석 {b} {type(ex).__name__}")
        if not isinstance(d, dict): stop(f"json 객체 아님 {b}")
        rows[b] = {"comp": comp[b], "dur": i.frames / 16000, "wav_sha256": fsha(wp), "json_sha256": fsha(jp)}
    json.dump(F, open(os.path.join(out, "pieces.json"), "w", encoding="utf-8"))
    json.dump({b: {"pair": comp[b], "split": "confirm-71558"} for b in F}, open(os.path.join(out, "meta.json"), "w", encoding="utf-8"), ensure_ascii=False)
    rep = {"조각": len(F), "성분": len(set(comp.values())), "총 시간(h)": round(sum(r["dur"] for r in rows.values()) / 3600, 4), "zip": zinfo,
           "split sha256": SPLIT_SHA, "inventory sha256": fsha(inv_p), "파일": rows, "script sha256": fsha(os.path.abspath(__file__)), "시각": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
           "정정": ({"descriptor sha256": fsha(corr_p), **corr} if corr else None)}
    json.dump(rep, open(os.path.join(out, "prep.json"), "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    print("PREPEXTRACTDONE", len(F), "조각", rep["성분"], "성분", rep["총 시간(h)"], "h", flush=True)
if __name__ == "__main__":
    m = sys.argv[1]
    if m == "inventory": inventory(sys.argv[2], sys.argv[3])
    elif m == "extract":
        if len(sys.argv) not in (7, 9) or (len(sys.argv) == 9 and sys.argv[7] != "--correction"): stop("extract 인자")
        extract(*sys.argv[2:7], corr_p=sys.argv[8] if len(sys.argv) == 9 else None)
    else: stop("모드?")
