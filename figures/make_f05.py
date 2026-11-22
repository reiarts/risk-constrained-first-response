"""논문용 [그림 5] 시작 지연과 쉼 길이(71517 최종 개발 cal · 사후 기술 · 확인 자료 아님).
입력: 개발 보정 집합의 tick 기록 ticks_cal.jsonl(src/export/x1_export.py 가 만드는 형식 · 조각별 refs = [t0, 틈 길이, shift/hold])
  이 파일은 조각 이름 · 사건 행이 들어 있어 공개하지 않는다.
- 쉼 길이 = 사람 전사의 어절 사이 틈(참조 사건 정의 · 0.35초 이상만 사건)
- 시작 지연 0.7초는 검출 무음 시작 e 기준 규칙이며, 여기서는 사람 쉼 길이 축에 참고로 겹친다
검산: shift 수가 Ⅴ.6 의 보정 집합 shift 679 와 같아야 한다.
사용: python -I make_f05.py <ticks_cal.jsonl> → 같은 폴더에 F05_pause_len.png · 집계를 표준 출력
"""
import json, os, sys
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

plt.rcParams.update({"font.family": "Malgun Gothic", "axes.unicode_minus": False, "font.size": 9})
O = os.path.dirname(os.path.abspath(__file__))
hx = float.fromhex
G = {"shift": [], "hold": []}
for line in open(sys.argv[1], encoding="utf-8"):
    for r in json.loads(line)["refs"]:
        G[r[2]].append(hx(r[1]))
S, H = np.array(G["shift"]), np.array(G["hold"])
assert len(S) == 679, len(S)
st = {k: {"n": len(v), "중앙(초)": round(float(np.median(v)), 3), "0.7초 미만 비율": round(float(np.mean(v < 0.7)), 4),
          "0.7초 미만 수": int(np.sum(v < 0.7))} for k, v in (("shift", S), ("hold", H))}
print(json.dumps(st, ensure_ascii=False))

bins = np.arange(0.35, 3.05, 0.05)
fig, ax = plt.subplots(figsize=(8.5, 3.6))
for v, c, lab in ((H, "#d9822b", "hold(같은 사람이 이은 쉼)"), (S, "#2f6db5", "shift(상대가 이어받은 쉼)")):
    w = np.ones_like(v) / len(v) * 100
    ax.hist(np.clip(v, None, 3.0), bins=bins, weights=w, histtype="stepfilled", alpha=0.35, color=c)
    ax.hist(np.clip(v, None, 3.0), bins=bins, weights=w, histtype="step", color=c, lw=1.2,
            label="%s · %s개 · 0.7초 미만 %.0f%%" % (lab, format(len(v), ","), 100 * np.mean(v < 0.7)))
ax.axvline(0.7, color="k", lw=1.2, ls="--")
ax.text(0.72, ax.get_ylim()[1] * 0.92, "시작 지연 0.7초\n(검출 무음 시작 기준 · 참고선)", fontsize=8, va="top")
ax.set_xlim(0.35, 3.0)
ax.set_xlabel("사람 전사의 쉼 길이(초 · 3초 이상은 마지막 칸에 합침)")
ax.set_ylabel("사건 비율(%, 0.05초 칸)")
ax.legend(fontsize=8, frameon=False, loc="upper right")
ax.spines[["top", "right"]].set_visible(False)
fig.tight_layout(); fig.savefig(os.path.join(O, "F05_pause_len.png"), dpi=200, bbox_inches="tight")
print("ok")
