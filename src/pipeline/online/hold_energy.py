# -*- coding: utf-8 -*-
"""online.hold_energy — 재개 의심 에너지 보류 신호. runner_hold_v0x.py 가 부르고, 이 파일 끝의 selftest 가 경계 사례를 시험한다.
  r_j = max(sqrt(mean(x²)), 1e-6) · 프레임 j = 샘플 [160j, 160j+160)(16kHz · 끝의 불완전 프레임 버림)
  L_recent = 20·log10(mean r_j) · j ∈ [⌈(t−0.15)/0.01⌉, ⌊t/0.01⌋)
  L_base = median(20·log10 r_j) · 현재 무음 [e, C(t)−0.05) 의 완전 프레임 ≥ 10 개면 '현재 무음' · 아니면 t 까지 commit 된 관측상 무음(Observed.sil · 첫 발화 전 제외) 누적 '누적' · 없으면 '없음'(보류 안 함)
  held = L_recent − L_base > 10(엄격) · 비유한이면 예외.
"""
import numpy as np
FR, RW, DB, PAD, NMIN = 0.01, 0.15, 10.0, 0.05, 10
def frame_rms(x, sr):
    assert sr == 16000; n = len(x) // 160; f = x[: n * 160].reshape(n, 160).astype(np.float64); r = np.maximum(np.sqrt((f ** 2).mean(1)), 1e-6)
    if not np.isfinite(r).all(): raise ValueError("기술 오류: 원음 RMS 비유한")
    return r
def _lo(v): return int(np.ceil(v / FR - 1e-9))
def _hi(v): return int(np.floor(v / FR + 1e-9))
def hold_sig(rms, Ct, sil, t, e):
    """(held, L_recent, L_base, 출처, n_base, C(t)) · Ct = 시각 t 의 commit 끝 C(t) · sil = Observed.sil [(e, a(e), end, end_obs)] · e = 현재 무음 시작."""
    C = Ct - PAD; lo = _lo(t - RW); hi = min(_hi(t), len(rms))
    if lo < 0 or hi <= lo: return (False, None, None, "최근 없음", 0, round(Ct, 3))
    recent = 20 * np.log10(rms[lo:hi].mean())
    a0, a1 = _lo(e), min(_hi(C), len(rms))
    if a1 - a0 >= NMIN: base = float(np.median(20 * np.log10(rms[a0:a1]))); src = "현재 무음"; nb = a1 - a0
    else:
        fr = []
        for e_, ae_, end_, eo_ in sil:
            if e_ >= C: break
            b0 = _lo(e_); b1 = min(_hi(min(C, end_ if end_ is not None else C)), len(rms))
            if b1 > b0: fr.append(rms[b0:b1])
        if not fr: return (False, round(float(recent), 3), None, "없음", 0, round(Ct, 3))
        q = np.concatenate(fr); base = float(np.median(20 * np.log10(q))); src = "누적"; nb = len(q)
    if not (np.isfinite(recent) and np.isfinite(base)): raise ValueError("기술 오류: 비유한 에너지")
    return (bool(recent - base > DB), round(float(recent), 3), round(float(base), 3), src, int(nb), round(Ct, 3))
if __name__ == "__main__":
    # 경계 시험 — 합성 RMS 를 직접 넣는다.
    def R(vals): return np.array(vals, float)
    base = 1e-3; L = lambda db: base * 10 ** (db / 20)
    # 현재 무음 프레임 0..19 = base(−60 dB) · 최근 [t−.15, t) 를 원하는 dB 로
    def mk(rec_db, n=40, t=0.4): r = np.full(n, base); lo, hi = _lo(t - RW), _hi(t); r[lo:hi] = L(rec_db); return r
    sil = [(0.0, 0.0, None, None)]
    h = hold_sig(mk(10.0), Ct=0.30, sil=sil, t=0.40, e=0.0); assert h[3] == "현재 무음" and h[4] == 25 and abs(h[1] - h[2] - 10.0) < 1e-6 and h[0] is False, h   # 정확히 10 dB → 보류 안 함
    h = hold_sig(mk(10.5), Ct=0.30, sil=sil, t=0.40, e=0.0); assert h[0] is True, h                                                                            # 10 dB 초과 → 보류
    # 기준 프레임 9 개 → 누적으로 넘어감(이전 무음이 있으면) · 10 개 → 현재 무음
    r = np.full(60, base); sil2 = [(0.0, 0.0, 0.2, 0.25), (0.3, 0.35, None, None)]
    h = hold_sig(r, Ct=0.44, sil=sil2, t=0.50, e=0.30); assert h[3] == "누적" and h[4] == 29, h          # 현재 [0.30, 0.39) 9개 → 누적 = [0,0.2) 20 + [0.30,0.39) 9
    h = hold_sig(r, Ct=0.45, sil=sil2, t=0.50, e=0.30); assert h[3] == "현재 무음" and h[4] == 10, h      # 현재 [0.30, 0.40) 10개
    # 기준 없음(현재 무음 commit 부족 · 이전 무음 없음) → 보류 안 함
    h = hold_sig(np.full(40, base), Ct=0.10, sil=[(0.08, 0.10, None, None)], t=0.30, e=0.08); assert h[3] == "없음" and h[0] is False, h
    # 완전 무음(0 진폭) → 바닥 1e-6 · 유한
    rz = frame_rms(np.zeros(16000, np.float32), 16000); assert np.all(rz == 1e-6)
    h = hold_sig(rz, Ct=0.6, sil=[(0.0, 0.0, None, None)], t=0.8, e=0.0); assert h[0] is False and np.isfinite(h[1]) and np.isfinite(h[2]), h
    # 조각 시작(최근 창이 0 앞) → 최근 없음 · 조각 끝(프레임 범위 밖) → 있는 프레임까지만
    h = hold_sig(np.full(40, base), Ct=0.1, sil=sil, t=0.10, e=0.0); assert h[3] == "최근 없음" and h[0] is False, h
    h = hold_sig(np.full(30, base), Ct=0.2, sil=sil, t=0.35, e=0.0); assert h[1] is not None, h
    # commit 경계: Ct 를 0.01 줄이면 기준 프레임 한 개가 빠진다
    a = hold_sig(np.full(60, base), Ct=0.40, sil=sil, t=0.5, e=0.0); b = hold_sig(np.full(60, base), Ct=0.39, sil=sil, t=0.5, e=0.0); assert a[4] - b[4] == 1, (a, b)
    # 미래 suffix 불변: t 뒤 프레임을 바꿔도 같다
    r1 = mk(5.0, n=80); r2 = r1.copy(); r2[_hi(0.40):] = L(40.0); assert hold_sig(r1, 0.30, sil, 0.40, 0.0) == hold_sig(r2, 0.30, sil, 0.40, 0.0)
    try: hold_sig(R([np.nan] * 40), 0.3, sil, 0.4, 0.0); raise AssertionError("비유한 통과")
    except ValueError: pass
    print("HOLDENERGYSELFTEST OK")
