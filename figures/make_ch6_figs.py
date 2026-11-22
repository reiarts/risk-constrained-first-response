"""Ⅵ장 논문용 그림 11 · 12 · 13 · 14.

수치 출처: Ⅵ장 원고 표(부품 비용 · 압축 · 언어 모델 교체 · 휴대폰 실행)와
모의 지연 사후 분석 보고서(모의 지연 · B 3.70%)의 값을 직접 입력한다.
범위가 있는 값은 중앙(또는 대표) 점과 범위 막대로 그린다.
사용: python -I make_ch6_figs.py → 같은 폴더에 F11 · F12 · F13 · F14 png
"""
import os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

plt.rcParams.update({"font.family": "Malgun Gothic", "axes.unicode_minus": False, "font.size": 10})
O = os.path.dirname(os.path.abspath(__file__))
CF, CG, CB, CL = "#2f6db5", "#d9822b", "#8a96a3", "#7a5ea8"
DEV = {"서버 GPU": "#c0392b", "서버 CPU": "#8a96a3", "S24": "#2f6db5"}

# ---------------------------------------------------------------- 그림 11 부품별 1회 계산 시간(로그 축)
items = [  # (이름, 대표값 ms, 최소, 최대, 장치, 정책)
    ("32B 언어 점수(기존 2)", 402, 336, 411, "서버 GPU"),
    ("Llama 3.2 3B 언어 점수(교체)", 44, 44, 46, "서버 GPU"),
    ("2.4B 언어 점수(교체)", 33, 33, 33, "서버 GPU"),
    ("VAP 20초 창 재계산(선 = p50~p99)", 990, 990, 1110, "S24"),
    ("VAP 증분 0.1초 단계(S1 12조각 · 선 = 실행별 중앙)", 22.5, 22.5, 28.604, "S24"),
    ("T8 글 분류기(중간 글 · 선 = 글 길이별 중앙)", 0.83, 0.76, 0.87, "서버 CPU"),
    ("T8 글 분류기(중간 글 · 선 = 글 길이별 중앙)", 0.059, 0.028, 0.074, "S24"),
    ("로지스틱 판단층(기존 2)", 0.12, 0.12, 0.12, "서버 CPU"),
    ("GBDT 판단층(대체)", 0.00155, 0.0015, 0.0016, "S24"),
    ("퍼지 판단층(제안)", 0.00035, 0.00035, 0.00035, "S24"),
]
fig, ax = plt.subplots(figsize=(9, 4.6))
y = np.arange(len(items))[::-1]
for yy, (n, v, lo, hi, d) in zip(y, items):
    ax.barh(yy, v, color=DEV[d], height=0.6, alpha=0.9)
    if hi > lo:
        ax.plot([lo, hi], [yy, yy], color="k", lw=1.2)
    lab = ("%.0fms" % v if v >= 1 else ("%.2fms" % v if v >= 0.1 else "%.2gµs" % (v * 1000)))
    ax.text(hi * 1.25, yy, lab, va="center", fontsize=8.5)
ax.set_yticks(y); ax.set_yticklabels(["%s · %s" % (n, d) for n, _, _, _, d in items], fontsize=8.5)
ax.set_xscale("log"); ax.set_xlim(1e-4, 1e4)
ax.set_xticks([1e-4, 1e-3, 1e-2, 1e-1, 1, 10, 100, 1000, 1e4])
ax.set_xticklabels(["0.1µs", "1µs", "10µs", "100µs", "1ms", "10ms", "100ms", "1s", "10s"])
ax.minorticks_off()
ax.set_xlabel("1회 계산 시간(로그 축 · 막대 = 표시한 대표 조건의 측정치 · 선의 뜻은 항목별)")
from matplotlib.patches import Patch
ax.legend(handles=[Patch(color=c, label=k) for k, c in DEV.items()], fontsize=8, frameon=False, loc="lower right")
ax.spines[["top", "right"]].set_visible(False)
fig.tight_layout(); fig.savefig(os.path.join(O, "F11_component_cost.png"), dpi=200, bbox_inches="tight"); plt.close(fig)

# ---------------------------------------------------------------- 그림 12 압축 전후 · 언어 모델 교체
fig, axs = plt.subplots(1, 2, figsize=(10, 3.6))
pol = ["기존 1(B)", "기존 2(L2)", "제안(F)"]; orig = [109, 106, 135]; q8 = [107, 109, 135]
x = np.arange(3); w = 0.36
axs[0].bar(x - w / 2, orig, w, color="#c7cdd4", label="원판(23.2MB)")
axs[0].bar(x + w / 2, q8, w, color=CF, label="8비트(12.4MB)")
for i in range(3):
    axs[0].text(x[i] - w / 2, orig[i] + 2, str(orig[i]), ha="center", fontsize=8)
    axs[0].text(x[i] + w / 2, q8[i] + 2, str(q8[i]), ha="center", fontsize=8)
axs[0].set_xticks(x); axs[0].set_xticklabels(pol); axs[0].set_ylim(0, 160)
axs[0].set_ylabel("1.5초 안 성공(건 / 663)"); axs[0].set_title("(a) 공유 VAP 8비트 압축(개발 리허설)", fontsize=10)
axs[0].legend(fontsize=8, frameon=False, loc="upper left")
lm = [("32B", 402, 14.86, 14.86), ("2.4B", 33, 14.42, 14.42), ("Llama 3B", 44, 15.72, 13.89)]
for n, lat, u_self, u_com in lm:
    axs[1].scatter(lat, u_com, facecolor="white", edgecolor=CL, s=90, zorder=3, lw=1.2)
    axs[1].scatter(lat, u_self, color=CL, s=30, zorder=4)
    axs[1].plot([lat, lat], [u_self, u_com], color=CL, lw=0.8)
    axs[1].text(lat * 1.12, max(u_self, u_com) + 0.15, n, fontsize=8.5)
axs[1].scatter([], [], color=CL, s=30, label="자기 운영점"); axs[1].scatter([], [], facecolor="white", edgecolor=CL, s=90, label="공통 운영점(λ 0.5) · 같으면 겹침")
axs[1].set_xscale("log"); axs[1].set_xlim(20, 800); axs[1].set_ylim(12, 17.5)
axs[1].set_xticks([20, 50, 100, 200, 500]); axs[1].set_xticklabels(["20", "50", "100", "200", "500"]); axs[1].minorticks_off()
axs[1].set_xlabel("언어 점수 1회 지연(ms · 로그 축)"); axs[1].set_ylabel("기존 2의 U1.5(%)")
axs[1].set_title("(b) 기존 2의 언어 모델 교체(개발 5겹)", fontsize=10); axs[1].legend(fontsize=8, frameon=False, loc="lower right")
for a in axs:
    a.spines[["top", "right"]].set_visible(False)
fig.tight_layout(); fig.savefig(os.path.join(O, "F12_compression.png"), dpi=200, bbox_inches="tight"); plt.close(fig)

# ---------------------------------------------------------------- 그림 13 휴대폰 실행
fig, axs = plt.subplots(1, 2, figsize=(10.5, 3.8), gridspec_kw={"width_ratios": [1.25, 1]})
conds = ["원 재생\n(계산 0)", "2초 격자\n원 점수", "S24 출력\n기준 시각", "S24 출력\n완료 시각"]
vals = {"제안(F)": [17, 4, 4, 0], "대체(G)": [18, 6, 7, 0], "기존 1(B)": [5, 0, 0, 0]}
x = np.arange(4); w = 0.26
for i, (k, c) in enumerate(zip(vals, (CF, CG, CB))):
    axs[0].bar(x + (i - 1) * w, vals[k], w, color=c, label=k)
    for j, v in enumerate(vals[k]):
        axs[0].text(x[j] + (i - 1) * w, v + 0.3, str(v), ha="center", fontsize=7.5)
axs[0].set_xticks(x); axs[0].set_xticklabels(conds, fontsize=8.5); axs[0].set_ylim(0, 21)
axs[0].set_ylabel("1.5초 안 성공(건 / 49)"); axs[0].set_title("(a) 20초 창 재계산(개발 4성분 41조각)", fontsize=10)
axs[0].legend(fontsize=8, frameon=False)
conds2 = ["원 서버\n점수", "서버\n증분", "S24\n논리 공개", "S24\n완료 시각", "통합 실행\nUSB", "분리\n1회차", "분리\n2회차"]
v2 = [4, 4, 4, 3, 3, 3, 2]
cols = ["#c7cdd4", "#c7cdd4", "#86ade0", CF, CF, CF, CF]
axs[1].bar(np.arange(7), v2, color=cols, width=0.6)
for j, v in enumerate(v2):
    axs[1].text(j, v + 0.08, str(v), ha="center", fontsize=8)
axs[1].set_xticks(np.arange(7)); axs[1].set_xticklabels(conds2, fontsize=7.5); axs[1].set_ylim(0, 5)
axs[1].set_ylabel("제안 F의 1.5초 안 성공(건 / 22)"); axs[1].set_title("(b) 증분 VAP · 판단 경로 실행(개발 12조각)", fontsize=10)
for a in axs:
    a.spines[["top", "right"]].set_visible(False)
fig.tight_layout(); fig.savefig(os.path.join(O, "F13_phone.png"), dpi=200, bbox_inches="tight"); plt.close(fig)

# ---------------------------------------------------------------- 그림 14 모의 지연(개발 · 사후 보강)
names = ["기준선\n(재적합)", "지연 반영\n학습", "8초 창 · 1초 갱신\n0.5초 모의 지연", "지연 반영 학습\n+ 8초 창 · 0.5초 모의", "VAP 단독(B)\n(운영점 재선택)", "원 동결 F\n(그대로 적용 · 참고)"]
vals = [20.05, 18.80, 19.57, 20.19, 3.70, 0.96]
cols = [CF, "#86ade0", "#86ade0", CF, CB, "#c7cdd4"]
fig, ax = plt.subplots(figsize=(9, 3.4))
ax.bar(np.arange(6), vals, color=cols, width=0.6)
for j, v in enumerate(vals):
    ax.text(j, v + 0.4, "%.2f%%" % v, ha="center", fontsize=8.5)
ax.set_xticks(np.arange(6)); ax.set_xticklabels(names, fontsize=8.5)
ax.set_ylabel("U1.5(%)"); ax.set_ylim(0, 24)
ax.spines[["top", "right"]].set_visible(False)
fig.tight_layout(); fig.savefig(os.path.join(O, "F14_latency.png"), dpi=200, bbox_inches="tight"); plt.close(fig)
print("ok")
