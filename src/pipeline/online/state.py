# -*- coding: utf-8 -*-
"""online.state — 확정(commit) 일정 위의 관측 상태(S1·S2 공통 · 계산 시간 0 시뮬레이션).
  입력: 프레임(10ms) 단위 채널별 활동(bool) + 청크 일정(chunk_end 초 · chunk_frames). S2 = diar_stream 출력 · S1 = 오프라인 화자 분리(F) 구간을 10ms 프레임으로 바꾼 것 + 같은 조각의 S2 청크 일정.
  commit(i) = 프레임 i 를 낸 청크의 chunk_end · C(t) = commit ≤ t 인 프레임 수 × 0.01 · M(t) = C(t) − 0.05(마스크 · ±0.05 확장을 한 번만 뺌).
  slot 1·2 = 확정 프레임에서 처음 활동한 두 채널(동시면 낮은 번호) · slot 준비 시각 = 두 번째 slot 의 첫 활동 프레임 commit 시각.
  발화 합집합 = 모든 채널(3번째 이후 포함) · 무음 = 합집합의 비활동 구간(첫 발화 전 제외) · e = 무음 첫 프레임 시각 · a(e) = 그 프레임 commit 시각 · 끝 관측 = 다음 활동 첫 프레임 commit 시각.
  cur(t) = 종료가 확정된(끝 다음 프레임이 commit 된) slot 발화 중 가장 늦게 끝난 slot · 없으면 slot 1.
"""
import bisect
import numpy as np

FS = 0.01   # 출력 프레임 길이(초)
PAD = 0.05


class Commit:
    def __init__(self, chunk_end, chunk_frames):
        self.ce = np.asarray(chunk_end, float); self.cum = np.cumsum(np.asarray(chunk_frames, int)); self.n = int(self.cum[-1])
    def time_of(self, i):
        """프레임 i 의 commit 시각(초)."""
        k = int(np.searchsorted(self.cum, i, side="right")); return float(self.ce[min(k, len(self.ce) - 1)])
    def C(self, t):
        """시각 t 까지 확정된 라벨 prefix 의 끝(초)."""
        k = bisect.bisect_right(self.ce.tolist(), t + 1e-12); return (int(self.cum[k - 1]) if k > 0 else 0) * FS
    def ready_time(self, v):
        """음성 시각 v 의 마스크가 준비되는 시각 = 처음 M(t) = C(t) − 0.05 ≥ v 인 t(= 프레임 ⌈(v+0.05)/FS⌉−1 의 commit)."""
        i = int(np.ceil((v + PAD) / FS - 1e-9)) - 1
        if i < 0: return 0.0
        if i >= self.n: return float(self.ce[-1])
        return self.time_of(i)


class Observed:
    """한 조각의 관측 상태. act: {채널: bool 배열(n 프레임)}."""
    def __init__(self, act, commit, fixed=False):
        """fixed=True(고정 slot 대조): slot = 모델 출력 채널 0·1 고정 · 준비 시각 0 · 활동 없는 slot 채널은 빈 배열. 기본(False)은 온라인 slot 규칙 그대로."""
        self.cm = commit; n = commit.n; self.act = {int(c): np.asarray(a[:n], bool) for c, a in act.items()}
        firsts = sorted((int(np.argmax(a)), c) for c, a in self.act.items() if a.any())
        if fixed:
            for c in (0, 1): self.act.setdefault(c, np.zeros(n, bool))
            self.slots = [0, 1]; self.third = [c for _, c in firsts if c not in (0, 1)]; self.ready_t = 0.0
        else:
            self.slots = [c for _, c in firsts[:2]]; self.third = [c for _, c in firsts[2:]]
            self.ready_t = commit.time_of(firsts[1][0]) if len(firsts) >= 2 else float("inf")
        uni = np.zeros(n, bool)
        for a in self.act.values(): uni |= a
        self.uni = uni
        # 무음 구간(첫 발화 전 제외): (e 초, a(e) 초, 끝 초 또는 None, 끝 관측 초 또는 None)
        self.sil = []
        if uni.any():
            i = int(np.argmax(uni))
            while i < n:
                if uni[i]: i += 1; continue
                j = i
                while j < n and not uni[j]: j += 1
                end = j * FS if j < n else None; end_obs = commit.time_of(j) if j < n else None
                self.sil.append((i * FS, commit.time_of(i), end, end_obs)); i = j
        # slot 발화의 종료(끝 다음 프레임 commit 시각에 확정)
        self.ends = []
        for c in self.slots:
            a = self.act[c]; d = np.diff(np.r_[0, a.astype(int), 0]); stops = np.nonzero(d == -1)[0]
            for s_ in stops:
                if s_ < n: self.ends.append((commit.time_of(s_), s_ * FS, c))
        self.ends.sort()
    def cur(self, t):
        best = None
        for known, end, c in self.ends:
            if known > t + 1e-12: break
            if best is None or end >= best[0]: best = (end, c)
        return best[1] if best else (self.slots[0] if self.slots else None)
    def segments(self, c):
        """채널 c 의 활동 구간(초) — 마스크용(최종 확정 = 온라인 확정 · first-decision)."""
        a = self.act[c]; d = np.diff(np.r_[0, a.astype(int), 0]); on = np.nonzero(d == 1)[0]; off = np.nonzero(d == -1)[0]
        return [(i * FS, j * FS) for i, j in zip(on, off)]


def frames_from_segments(segs, D):
    """F 구간 [(a, b, 화자)] → {화자: bool 배열} (10ms · 프레임 i 활동 = [i·FS, (i+1)·FS) 와 겹침)."""
    n = int(np.ceil(D / FS - 1e-9)); out = {}
    for a, b, s in segs:
        arr = out.setdefault(int(s), np.zeros(n, bool)); i0 = int(np.floor(float(a) / FS + 1e-9)); i1 = int(np.ceil(float(b) / FS - 1e-9)); arr[max(0, i0):min(n, i1)] = True
    return out


def frames_from_runs(runs, n):
    out = {}
    for c, rr in runs.items():
        arr = np.zeros(n, bool)
        for a, b in rr: arr[a:b] = True
        out[int(c)] = arr
    return out
