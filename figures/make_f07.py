"""논문용 [그림 7] 세 방법의 확인 결과(71558).
수치 출처: 71558 확인 결과 보고서의 주 표(F · B 행)와 보조 비교(L2@0.7 행).
L2 의 U1.5 구간은 보고서에 없어 그리지 않는다(차이 구간만 있음).
사용: python -I make_f07.py → 같은 폴더에 F07_main_compare.png
"""
import os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

plt.rcParams.update({"font.family": "Malgun Gothic", "axes.unicode_minus": False, "font.size": 11})
O = os.path.dirname(os.path.abspath(__file__))

names = ["기존 1\n(B)", "기존 2\n(L2)", "제안\n(F)"]
U, lo, hi = [9.49, 8.61, 14.30], [6.60, None, 9.72], [12.92, None, 20.03]
R1, R2 = [1.26, 0.92, 0.94], [6.13, 4.35, 3.65]
A1, B2 = 5.19, 7.64          # 참조 상한
col = ["#a7b0ba", "#a7b0ba", "#2f6db5"]

fig, ax = plt.subplots(1, 3, figsize=(10, 3.3))
ax[0].bar(names, U, color=col, width=0.6)
for i, (l, h) in enumerate(zip(lo, hi)):
    if l is not None:
        ax[0].errorbar(i, U[i], yerr=[[U[i] - l], [h - U[i]]], color="k", capsize=4, lw=1)
ax[0].set_title("(a) U1.5(%)"); ax[0].set_ylim(0, 22)
ax[1].bar(names, R1, color=col, width=0.6); ax[1].axhline(A1, ls="--", color="#c0392b", lw=1)
ax[1].set_title("(b) R₁(%)"); ax[1].set_ylim(0, 6)
ax[2].bar(names, R2, color=col, width=0.6); ax[2].axhline(B2, ls="--", color="#c0392b", lw=1)
ax[2].set_title("(c) R₂(회/시)"); ax[2].set_ylim(0, 9)
for a in ax:
    a.spines[["top", "right"]].set_visible(False)
fig.tight_layout()
fig.savefig(os.path.join(O, "F07_main_compare.png"), dpi=200)
print("ok")
