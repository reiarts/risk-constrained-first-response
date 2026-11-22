# -*- coding: utf-8 -*-
"""turnjudge.policy — 응답 정책(오프라인 정책 재생의 cands·fires 를 스트리밍으로 옮김).

무음 구간마다 최대 1회 응답한다.
  cont35(주 사양) : 무음 시작 e 뒤 0.35초가 지난 모든 격자에서 확인 · p ≥ θ 인 첫 격자에서 응답
  cont10          : 같은 방식 · 대기 0.10초
  event           : e+{0.35, 0.50, 0.70, 1.00} 각 목표 이상인 첫 격자에서만 확인
  점수 없음(None·nan) = −1(응답 안 함). 무음 끝(상대 발화 재개) 뒤 격자는 보지 않는다.
경계 규칙(연구와 바이트 일치를 위해 그대로): 대기 비교 t ≥ e+대기−1e-9 · 끝 비교 cont = t < end−1e-9 / event = t < end.

운영 사용: silence_start(e) — VAD 가 무음 시작을 확정했을 때(e 는 무음이 시작된 시각) · speech_start(t) — 발화 재개 감지 ·
          tick(t, p) — 격자마다 · True 면 지금 응답. AI 재생 중 억제 등은 서버 정책(이 모듈 밖).
"""
import math

WAIT = {"cont35": 0.35, "cont10": 0.10}
EVENT_TARGETS = (0.35, 0.50, 0.70, 1.00)


class Policy:
    def __init__(self, theta, mode="cont35"):
        assert mode in ("cont35", "cont10", "event"), mode
        self.theta, self.mode = float(theta), mode
        self.e = None; self.end = None; self.fired = False; self._targets = []

    def silence_start(self, e, end=None):
        self.e, self.end, self.fired = float(e), (None if end is None else float(end)), False
        self._targets = [self.e + tg for tg in EVENT_TARGETS] if self.mode == "event" else []

    def speech_start(self, t):
        """발화 재개(무음 끝). 재생(replay)에서는 silence_start(e, end) 로 끝을 미리 줘도 같다."""
        if self.e is not None and self.end is None:
            self.end = float(t)

    def _inside(self, t):
        if self.e is None or self.fired:
            return False
        if self.end is not None and not (t < (self.end - 1e-9 if self.mode != "event" else self.end)):
            return False
        return True

    def tick(self, t, p):
        if not self._inside(t):
            return False
        if self.mode == "event":
            hit = False
            while self._targets and t >= self._targets[0] - 1e-9:
                self._targets.pop(0); hit = True
            if not hit:
                return False
        elif t < self.e + WAIT[self.mode] - 1e-9:
            return False
        v = -1.0 if (p is None or (isinstance(p, float) and math.isnan(p))) else float(p)
        if v >= self.theta:
            self.fired = True
            return True
        return False
