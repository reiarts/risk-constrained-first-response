"""[그림 16] 오류 사례 시간축(71517 최종 개발 cal · 동결 F · 사례 선택 규칙에 따른 자동 선택).
입력: data/cases/CASE-SELECTION.json(사례 선택 결과 · 조각 이름 · 화자 ID 가 들어 있어 공개하지 않는다)
사용: python -I make_f16.py → 같은 폴더에 F16_cases.png
"""
import json, os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

plt.rcParams.update({"font.family": "Malgun Gothic", "axes.unicode_minus": False, "font.size": 9})
O = os.path.dirname(os.path.abspath(__file__))
R = os.path.normpath(os.path.join(O, "..", "."))
D = json.load(open(os.path.join(R, "data", "cases", "CASE-SELECTION.json"), encoding="utf-8"))
TH = D["정책"]["θ"]
TITLE = {"S1": "(a) 적격 기회가 있었으나 실패(shift)", "S2": "(b) 판단 시점 없음(shift)", "S3": "(c) 보류로 판단 기회 없음(shift)",
         "S4": "(d) 시간 규칙 차단(shift)", "H1": "(e) hold 끼어듦"}
fig, axs = plt.subplots(2, 3, figsize=(11, 6), sharey=True)
axs = axs.ravel()
for a, c in zip(axs, ("S1", "S2", "S3", "S4", "H1")):
    v = D["유형"][c]; s = v["선택"]; t0, gap = s["ref_t"], s["gap"]
    a.axvspan(0, gap, color="#eef3fa" if s["label"] == "shift" else "#fbf0e4", zorder=0)
    a.text(gap / 2, 0.57, "참조 쉼(%.2f초)" % gap, ha="center", fontsize=7.5, color="#555")
    a.axhline(TH, ls="--", color="#c0392b", lw=1)
    if s["label"] == "shift":
        a.axvline(1.5, ls=":", color="#333", lw=1); a.text(1.5, 0.02, " 1.5초", fontsize=7.5)
    T = v["귀속 판단 시점"]
    if T:
        e = T[0]["e"] - t0
        a.axvline(e, color="#888", lw=0.8); a.text(e, 0.50, " 무음 시작", fontsize=7, color="#666")
        a.axvspan(e, e + 0.7, color="#e6e6e6", zorder=0.5, alpha=0.6)
        xs = [z["t"] - t0 for z in T]; ys = [z["s5"] if z["s5"] is not None else float("nan") for z in T]
        a.plot(xs, ys, color="#2f6db5", lw=1)
        for z, x, y in zip(T, xs, ys):
            if z["fire"]:
                a.plot(x, y, marker="*", ms=13, color="#d9822b", mec="k", mew=0.5, zorder=4)
            elif z["held"]:
                a.plot(x, y, marker="x", ms=7, color="#7a3", mew=1.5, zorder=3)
            elif z["tp"]:
                a.plot(x, y, marker="o", ms=5, color="#2f6db5", zorder=3)
            else:
                a.plot(x, y, marker="o", ms=5, mfc="white", mec="#2f6db5", zorder=3)
    else:
        a.text(0.65, 0.3, "귀속 판단 시점 없음", ha="center", fontsize=9, color="#555")
    a.set_title("%s · 후보 %d건 중 첫 사례" % (TITLE[c], v["후보 수"]), fontsize=9)
    a.set_xlim(-0.3, 1.7); a.set_ylim(0, 0.62)
    a.spines[["top", "right"]].set_visible(False)
    a.set_xlabel("참조 사건 시각 $t_0$ 뒤 시간(초)")
for a in (axs[0], axs[3]):
    a.set_ylabel("판단 점수")
ax = axs[5]; ax.axis("off")
H = [plt.Line2D([], [], color="#c0392b", ls="--", label="임계값 θ"),
     plt.Line2D([], [], color="#2f6db5", marker="o", ls="", label="판단 가능(대기 뒤 · 비보류)"),
     plt.Line2D([], [], color="#2f6db5", marker="o", mfc="white", ls="", label="대기 구간(무음 시작 후 0.7초 미만)"),
     plt.Line2D([], [], color="#7a3", marker="x", ls="", mew=1.5, label="보류"),
     plt.Line2D([], [], color="#d9822b", marker="*", ms=12, mec="k", ls="", label="첫 응답"),
     plt.Rectangle((0, 0), 1, 1, color="#e6e6e6", label="대기 구간"),
     plt.Rectangle((0, 0), 1, 1, color="#eef3fa", label="참조 쉼(shift)"),
     plt.Rectangle((0, 0), 1, 1, color="#fbf0e4", label="참조 쉼(hold)")]
ax.legend(handles=H, loc="center", frameon=False, fontsize=8.5)
fig.tight_layout()
fig.savefig(os.path.join(O, "F16_cases.png"), dpi=200, bbox_inches="tight")
print("ok")
