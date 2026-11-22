"""Ⅴ장 논문용 그림 4 · 8 · 10 · 17.

수치 출처
- 그림 4: models/F.json(동결 F · 노드 경계 · 폭 · 잎 점수). 잎 번호는 F.json 의 잎 순서와 같다.
- 그림 17: data/fuzzy_explain/d1_examples.json('응답' · '시간 규칙 차단' 계산 추적 예시 · 개발 평가용 조각).
  이 파일은 조각 이름이 들어 있어 공개하지 않는다. 파일이 없으면 그림 4 를 그린 뒤 여기서 멈춘다.
- 그림 8: 71558 확인 자료의 운영점별 사후 기술 표(λ 0.4~0.8) 값을 직접 입력.
- 그림 10: 개발 보정 집합 shift 679 의 판단 기회 원인 집계 값을 직접 입력.
사용: python -I make_ch5_figs.py → 같은 폴더에 F04 · F08 · F10 · F17 png
"""
import json, os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch

plt.rcParams.update({"font.family": "Malgun Gothic", "axes.unicode_minus": False, "font.size": 10})
O = os.path.dirname(os.path.abspath(__file__))
R = os.path.normpath(os.path.join(O, "..", "."))
CF, CG, CB = "#2f6db5", "#d9822b", "#8a96a3"
LEAFC = ["#dce6f2", "#c6d8ee", "#a9c5e8", "#86ade0", "#5f92d4", "#2f6db5", "#e8c9a0", "#d9822b"]

# ---------------------------------------------------------------- 그림 4 규칙 카드
F = json.load(open(os.path.join(R, "models", "F.json"), encoding="utf-8"))
nodes = F["nodes"]
leafp = [float.fromhex(p[1]) for p in F["leaf_probs"]]
FN = {0: "VAP", 1: "T8", 3: "글 나이(초)", 4: "log1p 어절 수"}

fig = plt.figure(figsize=(10, 4.6))
ax = fig.add_axes([0.0, 0.0, 0.66, 1.0]); ax.axis("off"); ax.set_xlim(0, 100); ax.set_ylim(0, 100)
pos = {0: (50, 92), 1: (12, 70), 2: (62, 74), 3: (36, 52), 4: (24, 30), 5: (46, 30),
       6: (80, 54), 7: (68, 34), 14: (93, 34), 8: (58, 14), 9: (80, 14),
       10: (72, -4), 13: (94, -4), 11: (64, -22), 12: (82, -22)}
ax.set_ylim(-30, 108)
def box(xy, text, fc, ec="#555", w=17, h=8.5, fs=8.5):
    x, y = xy
    ax.add_patch(FancyBboxPatch((x - w / 2, y - h / 2), w, h, boxstyle="round,pad=0.4,rounding_size=1.5", fc=fc, ec=ec, lw=0.8))
    ax.text(x, y, text, ha="center", va="center", fontsize=fs)
for i, n in enumerate(nodes):
    if "leaf" in n:
        l = n["leaf"]
        box(pos[i], "잎 %d\n점수 %.3f" % (l, leafp[l]), LEAFC[l], w=13, h=9)
    else:
        t, m = float.fromhex(n["thr"]), float.fromhex(n["mar"])
        box(pos[i], "%s ≤ %.2f\n[%.2f, %.2f]" % (FN[n["f"]], t, t - m, t + m), "white", w=19, h=9)
        for side, child in (("L", n["L"]), ("R", n["R"])):
            x0, y0 = pos[i]; x1, y1 = pos[child]
            ax.annotate("", xy=(x1, y1 + 4.6), xytext=(x0, y0 - 4.6), arrowprops=dict(arrowstyle="-", color="#777", lw=0.8))
            ax.text((x0 + x1) / 2 + (-2 if side == "L" else 2), (y0 + y1) / 2, "왼쪽(≤)" if side == "L" else "오른쪽(>)", fontsize=7.5, color="#555", ha="center")
ax.text(1, 107, "(a) 8개 잎의 퍼지 결정 트리(분할 경계 · [전이 구간] · 잎 점수 · 전이 구간 안에서는 양쪽이 함께 기여)", fontsize=9.5, va="top")

# (b) 소속함수: 노드 6(VAP 4.46 · 폭 2.60)
bx = fig.add_axes([0.72, 0.18, 0.26, 0.62])
import numpy as np
t, m = float.fromhex(nodes[6]["thr"]), float.fromhex(nodes[6]["mar"])
x = np.linspace(t - 2 * m, t + 2 * m, 400)
z = (x - t) / m
left = np.where(z <= -1, 1, np.where(z <= 0, 1 - 0.5 * (z + 1) ** 2, np.where(z < 1, 0.5 * (z - 1) ** 2, 0)))
bx.axvspan(t - m, t + m, color="#eeeeee")
bx.plot(x, left, color=CF, label="왼쪽(≤) 소속도")
bx.plot(x, 1 - left, color=CG, label="오른쪽(>) 소속도")
bx.axvline(t, ls=":", color="#555", lw=0.8)
bx.set_xlabel("VAP logit"); bx.set_ylabel("소속도"); bx.set_ylim(-0.03, 1.03)
bx.set_title("(b) 분할 하나의 소속함수\n(VAP ≤ %.2f · 회색 = 전이 구간)" % t, fontsize=9.5)
bx.legend(fontsize=7.5, frameon=False, loc="center left")
bx.spines[["top", "right"]].set_visible(False)
fig.savefig(os.path.join(O, "F04_rule_card.png"), dpi=200, bbox_inches="tight"); plt.close(fig)

# ---------------------------------------------------------------- 그림 17 계산 추적
D = json.load(open(os.path.join(R, "data", "fuzzy_explain", "d1_examples.json"), encoding="utf-8"))
TH = 0.27994
fig, axs = plt.subplots(1, 2, figsize=(10, 3.6), sharey=True)
for a, key, title in ((axs[0], "응답", "(a) 응답 사례"), (axs[1], "시간 규칙 차단", "(b) 시간 규칙에 막힌 사례")):
    e = D[key]; rec = e["기록"]
    ts = [r["t"] - e["e"] for r in rec]
    bottom = np.zeros(len(rec))
    for l in range(8):
        h = np.array([r["기여 w·p"][l] / sum(r["소속도"]) for r in rec])   # 잎 기여 = w_l · p_l / Σw(합 = 판단 확률)
        if np.any(h > 0):
            a.bar(ts, h, bottom=bottom, width=0.08, color=LEAFC[l], edgecolor="white", lw=0.3, label="잎 %d" % l)
        bottom += h
    a.plot(ts, [r["5자리"] for r in rec], color="k", marker="o", ms=3, lw=1, label="판단 점수")
    a.axhline(TH, ls="--", color="#c0392b", lw=1, label="임계값 θ")
    a.axvspan(min(ts) - 0.05, 0.7, color="#f2f2f2", zorder=0)
    a.text(min(ts) - 0.03, 0.605, "대기 구간\n(무음 시작 후 0.7초 미만)", fontsize=7.5, color="#666", va="top")
    for r, tt in zip(rec, ts):
        if r["held"]:
            a.text(tt, 0.02, "보류", fontsize=7, ha="center", color="#7a3")
        if r["첫 응답"]:
            a.annotate("첫 응답", xy=(tt, r["5자리"]), xytext=(tt - 0.25, r["5자리"] + 0.12), fontsize=8, arrowprops=dict(arrowstyle="->", lw=0.8))
    a.set_title(title, fontsize=10); a.set_xlabel("검출 무음 시작 뒤 시간(초)")
    a.set_ylim(0, 0.62); a.spines[["top", "right"]].set_visible(False)
axs[0].set_ylabel("판단 점수 · 잎별 기여")
h, l = axs[0].get_legend_handles_labels(); h2, l2 = axs[1].get_legend_handles_labels()
seen = {}
for hh, ll in list(zip(h, l)) + list(zip(h2, l2)):
    seen.setdefault(ll, hh)
order = ["판단 점수", "임계값 θ"] + ["잎 %d" % i for i in range(8)]
seen = {k: seen[k] for k in order if k in seen}
fig.legend(seen.values(), seen.keys(), loc="lower center", ncol=len(seen), fontsize=7.5, frameon=False, bbox_to_anchor=(0.5, -0.06))
fig.tight_layout(rect=(0, 0.06, 1, 1))
fig.savefig(os.path.join(O, "F17_trace.png"), dpi=200, bbox_inches="tight"); plt.close(fig)

# ---------------------------------------------------------------- 그림 8 운영점별 효용 · 위험(71558 사후 기술)
lam = [0.4, 0.5, 0.6, 0.7, 0.8]
T = {"F": ([6.96, 14.30, 15.70, 16.58, 17.47], [0.29, 0.94, 1.16, 1.37, 1.74], [1.24, 3.65, 5.01, 6.38, 7.58], 0.5),
     "G": ([10.25, 11.90, 17.59, 18.86, 19.62], [0.58, 0.70, 1.54, 1.85, 2.05], [2.73, 3.40, 6.26, 7.46, 7.75], 0.6),
     "B": ([6.96, 7.85, 9.49, 11.14, 13.29], [0.94, 1.12, 1.26, 1.63, 1.96], [4.39, 4.64, 6.13, 6.55, 7.46], 0.6)}
NAME = {"F": "제안(F)", "G": "대체(G)", "B": "기존 1(B)"}
COL = {"F": CF, "G": CG, "B": CB}
fig, axs = plt.subplots(1, 2, figsize=(10, 3.8))
for a, idx, xl, lim in ((axs[0], 2, "R₂(회/시)", 7.64), (axs[1], 1, "R₁(%)", 5.19)):
    for k, (U, R1, R2, ls) in T.items():
        xs = R2 if idx == 2 else R1
        a.plot(xs, U, marker="o", ms=3.5, color=COL[k], lw=1.2, label=NAME[k])
        i = lam.index(ls)
        a.plot(xs[i], U[i], marker="*", ms=12, color=COL[k], mec="k", mew=0.6)
    a.axvline(lim, ls="--", color="#c0392b", lw=1)
    a.text(lim, 1.5, " 참조 상한", color="#c0392b", fontsize=8)
    a.set_xlabel(xl); a.set_ylabel("U1.5(%)"); a.set_ylim(0, 22)
    a.spines[["top", "right"]].set_visible(False)
axs[0].set_title("(a) U1.5와 R₂", fontsize=10); axs[1].set_title("(b) U1.5와 R₁", fontsize=10)
axs[0].legend(fontsize=8, frameon=False, loc="upper left")
fig.text(0.5, -0.02, "점 = λ 0.4 · 0.5 · 0.6 · 0.7 · 0.8의 운영점 · 별 = 등록 판독에 쓰인 운영점", ha="center", fontsize=8.5, color="#444")
fig.tight_layout()
fig.savefig(os.path.join(O, "F08_operating_points.png"), dpi=200, bbox_inches="tight"); plt.close(fig)

# ---------------------------------------------------------------- 그림 10 판단 기회 원인(개발 보정 집합 shift 679)
cats = [("1.5초 미만 판단 시점 없음", 90, "#c7cdd4"), ("보류 신호만", 13, "#e8c9a0"), ("시간 규칙(무음 시작 후 0.7초 미만)", 192, "#d9822b"), ("적격", 384, CF)]
fig, ax = plt.subplots(figsize=(10, 2.3))
left = 0
for name, n, c in cats:
    ax.barh(0, n, left=left, color=c, edgecolor="white", height=0.55)
    if n >= 60:
        ax.text(left + n / 2, 0, "%s\n%d(%.1f%%)" % (name, n, 100 * n / 679), ha="center", va="center", fontsize=8.5,
                color="white" if c in (CF, "#d9822b") else "#222")
    else:
        ax.annotate("%s %d(%.1f%%)" % (name, n, 100 * n / 679), xy=(left + n / 2, 0.28), xytext=(left + n / 2 + 25, 0.6),
                    fontsize=8.5, arrowprops=dict(arrowstyle="-", lw=0.7, color="#666"))
    left += n
ax.set_xlim(0, 679); ax.set_ylim(-0.4, 0.8); ax.set_yticks([]); ax.set_xlabel("shift 사건 수(개발 보정 집합 · 모두 679)")
ax.spines[["top", "right", "left"]].set_visible(False)
fig.tight_layout()
fig.savefig(os.path.join(O, "F10_opportunity.png"), dpi=200, bbox_inches="tight"); plt.close(fig)
print("ok")
