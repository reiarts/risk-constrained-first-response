"""논문용 [그림 6] 화자 연결 성분 분할과 자료의 역할(개념도 · 성분 수는 Ⅳ장 원고 값).
출처:
- Ⅳ장 1절 (3) · 2절 (1)(2) · <표 4> · <표 4-1>
- 동결 프로토콜의 최종 fit/cal 배정 · 25반분 50평가 규칙
- 개발 교차 평가의 겹 배정(겹 k: outer = 겹 k · 나머지 4겹을 fit 2/3 · cal 1/3 으로 결정적 탐욕 배정)
수치: 71517 clean 132(실시간 115) · 최종 fit 87 · cal 45(실시간 39) · 71558 확인 88성분 1,521파일 · 71631 확인 48성분 148조각
사용: python -I make_f06.py → 같은 폴더에 F06_split.png
"""
import os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, Rectangle

plt.rcParams.update({"font.family": "Malgun Gothic", "axes.unicode_minus": False, "font.size": 9})
O = os.path.dirname(os.path.abspath(__file__))
CFIT, CCAL, COUT, CCONF, CRES, CEXT = "#2f6db5", "#86ade0", "#d9822b", "#3a8a4a", "#cfcfcf", "#8e6bb5"

fig = plt.figure(figsize=(10.5, 6.2))
# ---------------------------------------------------------------- (a) 화자 연결 성분
ax = fig.add_axes([0.02, 0.50, 0.30, 0.45]); ax.axis("off"); ax.set_xlim(0, 4); ax.set_ylim(-1.3, 3.2)
ax.set_title("(a) 화자 연결 성분", loc="left", fontsize=9.5)
files = {"파일 1": (0.6, 2.4), "파일 2": (2.0, 2.4), "파일 3": (1.3, 1.1), "파일 4": (3.3, 1.1)}
spk = {"화자 가": (1.3, 2.9), "화자 나": (0.6, 1.7), "화자 다": (2.0, 1.7), "화자 라": (3.3, 2.2), "화자 마": (3.3, 0.3)}
edges = [("파일 1", "화자 가"), ("파일 2", "화자 가"), ("파일 1", "화자 나"), ("파일 3", "화자 나"),
         ("파일 2", "화자 다"), ("파일 3", "화자 다"), ("파일 4", "화자 라"), ("파일 4", "화자 마")]
for f, s in edges:
    ax.plot([files[f][0], spk[s][0]], [files[f][1], spk[s][1]], color="#999", lw=0.8, zorder=1)
for n, (x, y) in files.items():
    ax.add_patch(Rectangle((x - 0.32, y - 0.17), 0.64, 0.34, fc="white", ec="#444", zorder=2)); ax.text(x, y, n, ha="center", va="center", fontsize=7.5, zorder=3)
for n, (x, y) in spk.items():
    ax.plot(x, y, "o", ms=6, color="#666", zorder=2); ax.text(x - 0.12, y + 0.12, n, fontsize=7, color="#444", ha="right")
ax.add_patch(FancyBboxPatch((0.15, 0.75), 2.3, 2.45, boxstyle="round,pad=0.02,rounding_size=0.15", fc="none", ec=CFIT, lw=1.2, ls="--"))
ax.text(1.3, 0.5, "성분 A(파일 1~3)", ha="center", fontsize=8, color=CFIT)
ax.add_patch(FancyBboxPatch((2.85, 0.05), 0.9, 2.45, boxstyle="round,pad=0.02,rounding_size=0.15", fc="none", ec=COUT, lw=1.2, ls="--"))
ax.text(3.3, -0.2, "성분 B", ha="center", fontsize=8, color=COUT)
ax.text(2.0, -0.5, "같은 화자를 공유하는 파일은 한 성분으로 묶어\n학습 · 보정 · 평가 가운데 같은 쪽에 배정", ha="center", va="top", fontsize=7.5, color="#444")

# ---------------------------------------------------------------- (b) 개발 5겹
ax = fig.add_axes([0.38, 0.55, 0.60, 0.40]); ax.axis("off"); ax.set_xlim(0, 10); ax.set_ylim(0, 6.2)
ax.set_title("(b) 71517 개발: 화자 성분 5겹 교차 평가(clean 132성분 · 실시간 115성분)", loc="left", fontsize=9.5)
X0, W = 1.0, 8.0
for k in range(5):
    y = 5.0 - k * 1.0
    ax.text(0.85, y + 0.3, "겹 %d" % (k + 1), ha="right", va="center", fontsize=8.5)
    # outer = 겹 k(전체의 1/5) · 나머지를 fit 2/3 · cal 1/3(개념 비율)
    seg = W / 5
    rest = [j for j in range(5) if j != k]
    xo = X0 + k * seg
    ax.add_patch(Rectangle((xo, y), seg, 0.6, fc=COUT, ec="white"))
    ax.text(xo + seg / 2, y + 0.3, "평가(outer)", ha="center", va="center", fontsize=7.5, color="white")
    # 나머지 영역을 왼쪽부터 fit · cal 로 칠한다(실제 배정은 성분 단위 탐욕 배정 · 위치는 개념)
    pos = [X0 + j * seg for j in rest]
    tot = 4 * seg; fit_len = tot * 2 / 3
    acc = 0.0
    for p in pos:
        a0, a1 = acc, acc + seg
        if a1 <= fit_len:
            ax.add_patch(Rectangle((p, y), seg, 0.6, fc=CFIT, ec="white"))
        elif a0 >= fit_len:
            ax.add_patch(Rectangle((p, y), seg, 0.6, fc=CCAL, ec="white"))
        else:
            cut = fit_len - a0
            ax.add_patch(Rectangle((p, y), cut, 0.6, fc=CFIT, ec="white"))
            ax.add_patch(Rectangle((p + cut, y), seg - cut, 0.6, fc=CCAL, ec="white"))
        acc = a1
ax.add_patch(Rectangle((X0, 0.05), 0.35, 0.3, fc=CFIT)); ax.text(X0 + 0.45, 0.2, "학습(fit) · 나머지 4겹의 2/3", va="center", fontsize=7.5)
ax.add_patch(Rectangle((X0 + 3.3, 0.05), 0.35, 0.3, fc=CCAL)); ax.text(X0 + 3.75, 0.2, "보정(cal) · 1/3 · θ 선택", va="center", fontsize=7.5)
ax.add_patch(Rectangle((X0 + 6.2, 0.05), 0.35, 0.3, fc=COUT)); ax.text(X0 + 6.65, 0.2, "평가 · 판단층 탐색", va="center", fontsize=7.5)

# ---------------------------------------------------------------- (c) 최종 모형과 확인
ax = fig.add_axes([0.02, 0.03, 0.96, 0.42]); ax.axis("off"); ax.set_xlim(0, 21); ax.set_ylim(0, 4.6)
ax.set_title("(c) 최종 단일 모형과 확인 자료", loc="left", fontsize=9.5)


def bx(x, y, w, h, t, fc, tc="white", fs=8):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.02,rounding_size=0.12", fc=fc, ec="#444", lw=0.8))
    ax.text(x + w / 2, y + h / 2, t, ha="center", va="center", fontsize=fs, color=tc)


def ar(x0, y0, x1, y1, c="#444"):
    ax.annotate("", xy=(x1, y1), xytext=(x0, y0), arrowprops=dict(arrowstyle="-|>", color=c, lw=1))


bx(0.2, 1.7, 2.6, 1.2, "71517 clean\n132성분", "#e8eef6", tc="k")
ar(2.8, 2.6, 3.4, 3.15); ar(2.8, 2.0, 3.4, 1.45)
bx(3.4, 2.75, 3.2, 0.9, "학습(fit) 87성분\n판단층 · 척도 변환", CFIT)
bx(3.4, 1.0, 3.2, 0.9, "보정(cal) 45성분\n(실시간 39성분)", CCAL, tc="k")
ar(6.6, 1.45, 7.2, 1.45)
bx(7.2, 0.9, 3.6, 1.1, "25반분 × 양방향 = 50평가\n초과 5/50 이하인 가장 큰 λ*\n→ 보정용 전체에서 θ", "#f4ead9", tc="k", fs=7.5)
ar(6.6, 3.2, 11.6, 3.2); ar(10.8, 1.45, 11.6, 2.6)
bx(11.6, 2.2, 2.4, 1.4, "동결\n(판단층 · λ* · θ\n· 판독 규칙)", "#555")
ar(14.0, 3.2, 14.7, 3.7); ar(14.0, 2.9, 14.7, 2.45); ar(14.0, 2.5, 14.7, 1.15)
bx(14.7, 3.25, 6.1, 0.9, "71558 확인: 88성분 · 1,521파일 · 1,448.1분\nH1 · H2 판독(한 번)", CCONF)
bx(14.7, 2.0, 6.1, 0.9, "71631 확인: 48성분 · 148조각\n성인 통화 전이(사전 지정 측정 보조)", CEXT)
bx(14.7, 0.7, 6.1, 0.9, "71558 예비분: 이번 분석에 쓰지 않음\n(분할 목록만 보존)", CRES, tc="#333")
ax.text(0.2, 0.15, "개발 5겹은 최종 모형을 고른 근거로만 쓰며 최종 모형의 성능이 아니다. 막대의 칸 위치는 개념이며, 실제 배정은 원천 시간을 맞춘 성분 단위 결정적 탐욕 배정(난수 없음)이다.",
        fontsize=7.5, color="#444")
fig.savefig(os.path.join(O, "F06_split.png"), dpi=200, bbox_inches="tight")
print("ok")
