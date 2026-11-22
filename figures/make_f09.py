"""논문용 [그림 9] 제안 F 와 대체 G 의 교환(71558 확인 · Ⅴ장 <표 7> 값).
출처:
- U1.5 · R1 · R2 와 95% 구간: Ⅴ장 <표 7>(71558 확인 결과 보고서 값을 옮긴 표)
- 판단층 파일 크기 1,467 / 84,450 바이트: 같은 표
- S24 1회 계산 시간 약 0.35µs / 1.5~1.6µs: 부품 비용 사후 분석 보고서(이식판 판단층 자산 기준 · 개발 측정)
- 참조 상한 α = 127/2448 · β = 41/5.365361…h(동결 프로토콜)
U1.5 차이(H2 판정)는 본문 <표 7> 아래에 적고, 이 그림은 R1 · R2 를 보고용으로만 보인다(같은 위험 수준으로 맞춘 비교 아님).
사용: python -I make_f09.py → 같은 폴더에 F09_f_vs_g.png
"""
import os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

plt.rcParams.update({"font.family": "Malgun Gothic", "axes.unicode_minus": False, "font.size": 9})
O = os.path.dirname(os.path.abspath(__file__))
CF, CG = "#2f6db5", "#7f8c99"
ALPHA, BETA = 127 / 2448 * 100, 41 / 5.365361

P = [("(a) U1.5(%) · 95% 구간", (14.30, 9.72, 20.03), (17.59, 12.65, 23.58), None, "%.2f"),
     ("(b) R₁(%) · 95% 구간 · 보고용", (0.94, 0.64, 1.29), (1.54, 1.16, 1.96), (ALPHA, "참조 상한 α 5.19%"), "%.2f"),
     ("(c) R₂(회/시) · 95% 구간 · 보고용", (3.65, 2.76, 4.64), (6.26, 4.80, 7.98), (BETA, "참조 상한 β 7.64"), "%.2f")]
fig, axs = plt.subplots(1, 4, figsize=(11, 3.4))
for ax, (title, f, g, ref, fmt) in zip(axs, P):
    for j, (v, c) in enumerate(((f, CF), (g, CG))):
        ax.bar(j, v[0], color=c, width=0.6)
        ax.plot([j, j], [v[1], v[2]], color="k", lw=1)
        ax.text(j + 0.31, v[0], fmt % v[0], va="center", ha="left", fontsize=8.5)
    top = max(f[2], g[2])
    if ref:
        ax.axhline(ref[0], color="#c0392b", ls="--", lw=1)
        ax.text(-0.45, ref[0], ref[1], ha="left", va="bottom", fontsize=7.5, color="#c0392b")
        top = max(top, ref[0])
    ax.set_ylim(0, top * 1.15); ax.set_xlim(-0.5, 1.75)
    ax.set_xticks([0, 1]); ax.set_xticklabels(["제안 F\n(퍼지 · 잎 8)", "대체 G\n(GBDT · 잎 780)"], fontsize=8.5)
    ax.set_title(title, fontsize=9)
    ax.spines[["top", "right"]].set_visible(False)
ax = axs[3]
ax.bar([0, 1], [1467, 84450], color=[CF, CG], width=0.6)
ax.set_yscale("log"); ax.set_ylim(500, 3e5)
for j, (b, t) in enumerate(((1467, "1,467B\nS24 약 0.35µs"), (84450, "84,450B\nS24 1.5~1.6µs"))):
    ax.text(j, b * 1.3, t, ha="center", va="bottom", fontsize=8)
ax.set_xticks([0, 1]); ax.set_xticklabels(["제안 F\n(퍼지 · 잎 8)", "대체 G\n(GBDT · 잎 780)"], fontsize=8.5)
ax.set_title("(d) 판단층 파일 크기(로그 축)", fontsize=9)
ax.set_yticks([1e3, 1e4, 1e5]); ax.set_yticklabels(["1KB", "10KB", "100KB"]); ax.minorticks_off()
ax.spines[["top", "right"]].set_visible(False)
fig.tight_layout()
fig.savefig(os.path.join(O, "F09_f_vs_g.png"), dpi=200, bbox_inches="tight")
print("ok")
