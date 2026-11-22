"""논문용 [그림 2] 시스템 처리 사슬 · [그림 3] 세 방법의 구성 비교(개념도 · 자료 값 아님).
내용 출처: Ⅲ장 2 · 3절(<표 3> 구성 요소 · <표 3-1> 여섯 특징 · 기존 1/2 · 제안 설명 · 시간 규칙)
          Ⅵ장 <표 16>(부품 실행 위치: 32B = 서버 GPU · T8 · 판단층 = S24 실행 측정)
사용: python -I make_f02_f03.py → 같은 폴더에 F02_pipeline.png · F03_methods.png
"""
import os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch

plt.rcParams.update({"font.family": "Malgun Gothic", "axes.unicode_minus": False, "font.size": 9})
O = os.path.dirname(os.path.abspath(__file__))
C_IN, C_SH, C_F, C_L, C_RULE = "#eef1f5", "#d6e4f5", "#2f6db5", "#c0392b", "#f4ead9"


def box(ax, x, y, w, h, text, fc, ec="#555", tc="k", fs=9, ls="-", bold=False):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.02,rounding_size=0.06",
                                fc=fc, ec=ec, lw=1, ls=ls))
    ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=fs, color=tc,
            fontweight="bold" if bold else "normal")


def arrow(ax, x0, y0, x1, y1):
    ax.annotate("", xy=(x1, y1), xytext=(x0, y0), arrowprops=dict(arrowstyle="-|>", color="#444", lw=1))


# ---------------------------------------------------------------- 그림 2 처리 사슬
fig, ax = plt.subplots(figsize=(10, 3.8))
ax.set_xlim(0, 10.4); ax.set_ylim(0, 3.8); ax.axis("off")
box(ax, 0.1, 1.55, 1.2, 0.8, "두 사람 대화\n(단일 채널 녹음)", C_IN)
box(ax, 1.65, 1.55, 1.2, 0.8, "스트리밍\n화자 분리", C_SH)
box(ax, 3.2, 2.45, 1.35, 0.75, "화자별 스트리밍\n음성 인식", C_SH)
box(ax, 3.2, 0.7, 1.35, 0.75, "VAP\n(말차례 예측)", C_SH)
box(ax, 4.9, 2.45, 1.25, 0.75, "T8 글 점수\n(마지막 8어절)", C_SH)
box(ax, 6.5, 1.3, 1.25, 1.3, "여섯 특징\nVAP logit · T8 logit\n확신도 · 글 나이\n어절 수 · 처리 나이", "white", fs=8)
box(ax, 8.05, 1.55, 1.0, 0.8, "판단층\n→ 점수", "#e3edf9", ec=C_F, bold=True)
box(ax, 9.3, 1.55, 1.0, 0.8, "시간 규칙\n· 임계값 θ\n→ 첫 응답", C_RULE, fs=8)
arrow(ax, 1.3, 1.95, 1.65, 1.95)
arrow(ax, 2.85, 2.1, 3.2, 2.75); arrow(ax, 2.85, 1.8, 3.2, 1.1)
arrow(ax, 4.55, 2.82, 4.9, 2.82)
arrow(ax, 6.15, 2.6, 6.5, 2.25)
arrow(ax, 4.55, 1.07, 6.5, 1.6)
ax.annotate("", xy=(6.5, 2.0), xytext=(4.55, 2.65), arrowprops=dict(arrowstyle="-|>", color="#888", lw=0.8, ls="--"))
ax.text(5.5, 1.95, "확신도 · 글 나이 · 어절 수", fontsize=7, color="#666", ha="center", rotation=-14)
arrow(ax, 7.75, 1.95, 8.05, 1.95)
arrow(ax, 9.05, 1.95, 9.3, 1.95)
ax.text(9.8, 1.25, "검출 무음 시작 뒤 0.7초 대기\n보류 신호 · 결측 시 판단 안 함\n점수가 θ 를 처음 넘으면 응답",
        ha="center", va="top", fontsize=7.2, color="#6b4e16")
ax.text(5.2, 0.15, "판단 시점(0.1초 간격)마다 그때까지 도착한 정보만 쓰는 인과 처리", ha="center", fontsize=8, color="#444")
fig.tight_layout(); fig.savefig(os.path.join(O, "F02_pipeline.png"), dpi=200, bbox_inches="tight"); plt.close(fig)

# ---------------------------------------------------------------- 그림 3 세 방법의 구성
fig, ax = plt.subplots(figsize=(10, 4.2))
ax.set_xlim(0, 10.4); ax.set_ylim(0, 4.6); ax.axis("off")
rows = [
    ("기존 1(B)\nVAP 단독", 3.55, [], "학습 없음\n(VAP 점수 σ(logit))", "white"),
    ("기존 2(L2)\nVAP + 언어 모델", 2.25, [("한국어 언어 모델\nEXAONE 3.5 32B(4비트)\n서버 GPU · 판단 1회 0.34~0.41초", C_L, "white")],
     "로지스틱 회귀\n(VAP · 언어 모델 logit\n· 메타 특징)", "#f3f3f3"),
    ("제안(F)\nVAP + T8 + 퍼지", 0.95, [("T8 글 분류기\n2~4글자 TF-IDF · 로지스틱\nS24 µs 단위", "#9cc0ea", "k")],
     "퍼지 결정 트리(여섯 특징 입력)\n8개 잎 규칙 · 소속함수", "#e3edf9"),
]
for name, y, adds, judge, jfc in rows:
    ax.text(0.05, y + 0.42, name, va="center", fontsize=9, fontweight="bold")
    box(ax, 1.55, y, 1.6, 0.85, "공유 VAP\n(같은 판 · 같은 시간 규칙)", C_SH, fs=8)
    if adds:
        t, fc, tc = adds[0]
        box(ax, 3.5, y - 0.05, 2.6, 0.95, t, fc, tc=tc, fs=8)
    else:
        ax.text(4.8, y + 0.42, "(더하는 부품 없음)", ha="center", va="center", fontsize=8, color="#888")
    ec = C_F if "퍼지" in judge else "#555"
    box(ax, 6.45, y, 2.05, 0.85, judge, jfc, ec=ec, fs=8)
    box(ax, 8.85, y + 0.1, 1.45, 0.65, "시간 규칙 · θ\n→ 첫 응답", C_RULE, fs=8)
    arrow(ax, 3.15, y + 0.42, 3.5, y + 0.42)
    arrow(ax, 6.1, y + 0.42, 6.45, y + 0.42)
    arrow(ax, 8.5, y + 0.42, 8.85, y + 0.42)
ax.text(7.47, 0.45, "대체 G: 같은 입력 · 판단층만 GBDT(깊이 3 · 100개)", ha="center", fontsize=7.5, color="#555", style="italic")
fig.tight_layout(); fig.savefig(os.path.join(O, "F03_methods.png"), dpi=200, bbox_inches="tight"); plt.close(fig)
print("ok")
