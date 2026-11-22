"""논문용 [그림 1] 쉼 하나에서의 최초 응답 결정(개념도 · 자료 값 아님).
정의 출처: Ⅲ장 1절 · Ⅳ장 1절 (4)
- t0 = 참조 사건 시각(어절 끝 · 다음 어절까지 틈 0.35초 이상)
- 성공 = 참조 shift 에 귀속된 첫 응답이 t0 로부터 1.5초 미만 · 대기 0.7초 = 검출 무음 시작 e 기준 · 판단 간격 0.1초
- 판단 시점은 검출 무음 안에만 있다. 무음당 최초 응답은 하나다.
그림 구성: (a) 화자 A→B · 성공 영역 = 귀속 쉼 구간 ∩ 1.5초 창 · (b) 두 응답 = 서로 다른 정책의 대안 · 판단 시점은 검출 무음 안에만(발화 중 응답은 검출 무음이 잘못 이어진 경우로 그림)
사용: python -I make_f01.py → 같은 폴더에 F01_pause.png
"""
import os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

plt.rcParams.update({"font.family": "Malgun Gothic", "axes.unicode_minus": False, "font.size": 9})
O = os.path.dirname(os.path.abspath(__file__))
CA, CB, CS = "#2f6db5", "#d9822b", "#9aa5b1"
E = 0.08                       # 검출 무음 시작 e(t0 보다 조금 늦게 잡히는 예)
Y = {"A": 4.0, "B": 3.2, "sil": 2.4, "tick": 1.6, "fire": 0.7}
LAB = ["화자 A", "화자 B", "검출 무음", "판단 시점", "첫 응답"]


def ticks(ax, end):
    for k in range(1, 40):
        t = E + 0.1 * k
        if t > end + 1e-9:
            break
        ax.plot([t, t], [Y["tick"] - 0.15, Y["tick"] + 0.15], color=CA if k >= 7 else "#aaa", lw=1)


fig, axs = plt.subplots(2, 1, figsize=(9.5, 6.4), sharex=True)
for ax, kind in zip(axs, ("shift", "hold")):
    ax.set_xlim(-1.2, 2.6); ax.set_ylim(0.1, 4.7)
    ax.set_yticks([Y["A"], Y["B"], Y["sil"], Y["tick"], Y["fire"]]); ax.set_yticklabels(LAB)
    ax.tick_params(axis="y", length=0)
    ax.spines[["top", "right", "left"]].set_visible(False)
    ax.barh(Y["A"], 1.2, left=-1.2, height=0.42, color=CA)
    ax.axvline(0, color="k", lw=1); ax.text(0, 4.5, "$t_0$", ha="center", fontsize=9)
    ax.axvline(E, color="#888", lw=0.8, ls="--"); ax.text(E, 4.5, " e", ha="left", fontsize=9, color="#666")
    ax.axvspan(E, E + 0.7, ymin=(Y["tick"] - 0.3 - 0.1) / 4.6, ymax=(Y["tick"] + 0.3 - 0.1) / 4.6, color="#ececec")
    ax.text(E + 0.35, Y["tick"] + 0.38, "대기 0.7초(e 기준)", ha="center", fontsize=7.5, color="#555")
    if kind == "shift":
        ax.barh(Y["B"], 1.4, left=1.2, height=0.42, color=CB)
        ax.barh(Y["sil"], 1.2 - E, left=E, height=0.3, color=CS)
        ticks(ax, 1.2)
        # 성공 영역 = 귀속 쉼 구간(t0 ~ B 시작 1.2) ∩ 1.5초 창
        ax.axvspan(0, 1.2, ymin=(Y["fire"] - 0.35 - 0.1) / 4.6, ymax=(Y["fire"] + 0.35 - 0.1) / 4.6, color="#e3f1dc")
        ax.axvline(1.5, ymin=0.02, ymax=0.3, color="#3a7a2a", lw=1, ls=":")
        ax.text(1.5, Y["fire"] + 0.42, "$t_0$+1.5초 마감", ha="center", fontsize=7.5, color="#3a7a2a")
        ax.plot(0.98, Y["fire"], marker="*", ms=15, color=CB, mec="k", mew=0.5)
        ax.text(1.62, Y["fire"], "쉼 안 · 1.5초 미만의 첫 응답 → 성공(U1.5)", va="center", fontsize=8)
        ax.set_title("(a) shift: A의 말끝 뒤 B가 이어받은 쉼", loc="left", fontsize=9.5)
    else:
        ax.barh(Y["A"], 1.6, left=1.0, height=0.42, color=CA)
        ax.barh(Y["sil"], 1.0 - E, left=E, height=0.3, color=CS)
        ax.barh(Y["sil"], 1.1, left=1.0, height=0.3, color="white", ec=CS, ls="--", lw=1)
        ax.text(1.55, Y["sil"] - 0.33, "검출 무음이 발화 재개 뒤까지 잘못 이어진 경우", ha="center", fontsize=7, color="#666")
        ticks(ax, 2.1)
        for k in range(10, 21):                       # 정상 재개 뒤 눈금은 점선 칸의 경우에만 있음을 옅게
            t = E + 0.1 * k
            ax.plot([t, t], [Y["tick"] - 0.15, Y["tick"] + 0.15], color="white", lw=2.2)
            ax.plot([t, t], [Y["tick"] - 0.15, Y["tick"] + 0.15], color=CA, lw=1, ls=":")
        ax.plot(0.88, Y["fire"], marker="*", ms=15, color="#c0392b", mec="k", mew=0.5)
        ax.text(-1.15, Y["fire"], "정책 ①의 첫 응답: 쉼 안 → 끼어듦($R_1$)", va="center", fontsize=8)
        ax.annotate("", xy=(0.84, Y["fire"]), xytext=(0.25, Y["fire"]), arrowprops=dict(arrowstyle="->", color="#888", lw=0.8))
        ax.plot(1.9, Y["fire"], marker="X", ms=9, color="#c0392b", mec="k", mew=0.4)
        ax.text(2.0, Y["fire"], "정책 ②의 첫 응답:\n말하는 도중($R_2$)", va="center", fontsize=8)
        ax.set_title("(b) hold: A가 쉬었다가 말을 이은 쉼(서로 다른 두 정책의 대안 · 한 정책은 무음당 한 번만 응답)", loc="left", fontsize=9.5)
axs[1].set_xlabel("$t_0$ 기준 시간(초) · 판단 시점 눈금: 회색 = 대기 · 파랑 = 적격(검출 무음 안 · 보류 · 결측 아님)")
fig.tight_layout()
fig.savefig(os.path.join(O, "F01_pause.png"), dpi=200, bbox_inches="tight")
print("ok")
