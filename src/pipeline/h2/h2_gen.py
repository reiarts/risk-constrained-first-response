# -*- coding: utf-8 -*-
"""h2_gen — 결합기(′ 판): T8′ 점수로 dev 전체에 head 하나씩 적합(fit) · 저장된 head 를 cal/holdout2 특징에 적용해 스트림 생성(apply). θ 는 여기서 고르지 않는다(cal 에서 따로 고른다).
fit  : python3 h2_gen.py fit <R> <특징 pkl(dev/test)> <t8prime.pkl> <참조 사건 jsonl(dev/test)> <화자 분리 json> <출력 heads.pkl>
       - 학습 행 = 참조 1행: G1′·M1r′ / 정책 행 cont35 · y_now · hold/speech 0 · 기한 뒤·그 밖 mask · 사건당 1 · speech 구간당 1: L6p′·F6p′ · dev 17성분 전체로 fit.
       - F6p′ recipe: include_hard_splits=False · depth 6 · msl 20(가중) · (m,k)∈{0.4,1.0}×{8,16,32} 를 **dev 성분 inner 2-fold(seed 20261103) 가중 log-loss** 로 선택 → recipe 선택 끝 → full-dev fit.
       - M1r′: 참조 1행 LR + F1 recipe FDT((d,m)∈{2,3,4}×{1e-4,0.4} inner 선택 · hard 혼재 가능) 로짓 혼합 λ=0.25(보조).
       - 저장: heads.pkl = {arm: {"sc","clf","fdt","lr","info"}} + heads.json(선택·트리 통계·해시). dev 스트림(full-dev head 적용 · 기록용 · θ 선택에 쓰지 않음)도 <out>_dev_{arm}.jsonl 로.
apply: python3 h2_gen.py apply <heads.pkl> <t8prime.pkl> <feat.pkl(cal 또는 holdout2)> <출력 접두>  → <접두>_{arm}_oof.jsonl(이름은 정책 재생 도구와 맞춤 · 내용은 full-dev head 적용) + <접두>_G0a_raw.jsonl
"""
import sys, json, pickle, collections, pathlib, hashlib, time
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import log_loss
from fuzzydtree import FuzzyTreeClassifier
MODE = sys.argv[1]
F6 = ["logit_s", "logit_t8", "conf", "text_age", "log_words", "proc_age"]
lg = lambda p: np.log(np.clip(p, 1e-4, 1 - 1e-4) / (1 - np.clip(p, 1e-4, 1 - 1e-4)))
lgt6 = lambda p: np.log(np.clip(p, 1e-6, 1 - 1e-6) / (1 - np.clip(p, 1e-6, 1 - 1e-6)))
sig = lambda z: 1 / (1 + np.exp(-z))
ARMS = ("G1", "L6p", "F6p", "M1r"); LAM = 0.25
GRID_S = [(m, k) for k in (8, 16, 32) for m in (0.4, 1.0)]; GRID_F1 = [(d, m) for d in (2, 3, 4) for m in (1e-4, 0.4)]
def mk_s(cfg): return FuzzyTreeClassifier(include_hard_splits=False, max_depth=6, min_samples_leaf=20, random_state=20261103, margin_min_scale=cfg[0], max_leaves=cfg[1])
def mk_f1(cfg): return FuzzyTreeClassifier(max_depth=cfg[0], margin_min_scale=cfg[1], min_samples_leaf=20, random_state=20261103)
def p1(clf, X):
    P = clf.predict_proba(X); j = list(clf.classes_).index(1); return np.clip(P[:, j], 1e-6, 1 - 1e-6)
def t8_scores(T8, texts): return np.r_[0.0, lg(T8["model"].predict_proba(T8["vec"].transform(texts[1:]))[:, 1])]
def row_x(t8z, r):
    t, s, cur, tid, meta = r
    return [float(lg(s)), float(t8z[tid])] + list(meta)
def tree_stats(clf):
    n_int = n_hard = n_leaf = 0; st = [getattr(clf, "tree_", None)]
    while st:
        nd = st.pop()
        if nd is None: continue
        if getattr(nd, "left", None) is None and getattr(nd, "right", None) is None: n_leaf += 1; continue
        n_int += 1; n_hard += int((getattr(nd, "margin", None) or 0) == 0); st += [nd.left, nd.right]
    return {"internal": n_int, "hard(margin=0)": n_hard, "leaves": n_leaf}
def write_stream(pieces, t8z, fn_p, path, pfx=None):
    with open(path, "w", encoding="utf-8") as fo:
        for p in pieces:
            if pfx is not None and p["split"] != pfx: fo.write(json.dumps({"piece": p["piece"], "split": p["split"], "pair": p["pair"], "rows": [[r[0], None, r[2], r[2]] for r in p["rows"]]}) + "\n"); continue
            idx = [i for i, r in enumerate(p["rows"]) if r[1] is not None and r[3] is not None]
            Z = fn_p(np.array([row_x(t8z, p["rows"][i]) for i in idx], dtype=float)) if idx else []
            zmap = dict(zip(idx, Z)); new = [[r[0], round(float(zmap[i]), 5), r[2], r[2]] if i in zmap else [r[0], None, r[2], r[2]] for i, r in enumerate(p["rows"])]
            fo.write(json.dumps({"piece": p["piece"], "split": p["split"], "pair": p["pair"], "spk": p.get("spk"), "rows": new}, ensure_ascii=False) + "\n")
class Head:
    def __init__(self, arm, d): self.arm = arm; self.sc = d.get("sc"); self.lr = d.get("lr"); self.fdt = d.get("fdt")
    def p(self, X):
        if self.arm in ("G1", "L6p"): return p1(self.lr, self.sc.transform(X))
        if self.arm == "F6p": return p1(self.fdt, X)
        return sig((1 - LAM) * lgt6(p1(self.lr, self.sc.transform(X))) + LAM * lgt6(p1(self.fdt, X)))
if MODE == "fit":
    R, FEAT, T8P, REF, DI, OUT = sys.argv[2:8]; here = pathlib.Path(__file__).parent
    D = pickle.load(open(FEAT, "rb")); pieces, texts = D["pieces"], D["texts"]; T8 = pickle.load(open(T8P, "rb")); t8z = t8_scores(T8, texts)
    ref = collections.defaultdict(list)
    for l in open(REF, encoding="utf-8"):
        e = json.loads(l); ref[e["piece"]].append((e["t"], e["gap"], e["label"]))
    # 참조 1행
    train_rows = []
    for p in pieces:
        if p["split"] != "dev": continue
        tt = np.array([r[0] for r in p["rows"]])
        for t0, g, lab in ref.get(p["piece"], []):
            j = int(np.searchsorted(tt, t0 + 0.3 - 1e-9))
            if j < len(tt) and p["rows"][j][1] is not None and p["rows"][j][3] is not None: train_rows.append((p["piece"], p["pair"], p["rows"][j], int(lab == "shift"), 1.0))
    # 정책 행 — a17b_policy.py 본문을 같은 폴더에서 읽어 실행하고 그 분류 · 후보 함수를 쓴다
    src = (here / "a17b_policy.py").read_text(encoding="utf-8"); body = src.split('"""', 2)[2].split("res = {\"skip 조각\"")[0]
    raw_path = OUT + "_G0a_raw.jsonl"
    with open(raw_path, "w", encoding="utf-8") as fo:
        for p in pieces: fo.write(json.dumps({"piece": p["piece"], "split": p["split"], "pair": p["pair"], "rows": [[r[0], r[1], r[2], r[2]] for r in p["rows"]]}) + "\n")
    sys.argv = [sys.argv[0], R, raw_path, DI, REF, "/dev/null", "/dev/null"]; NS = {"__name__": "a17b"}; exec(body, NS)
    rows_by_piece = {p["piece"]: p for p in pieces}; pol_rows = []; cnt = collections.Counter()
    for P in NS["pieces"]:
        if P["split"] != "dev": continue
        pc = rows_by_piece[P["piece"]]; tt = np.array([r[0] for r in pc["rows"]]); refs = P["ref"]
        ev_rows = collections.defaultdict(list); sp_rows = collections.defaultdict(list)
        for sid, e, ct, cs in NS["CAND"]["cont35"][P["piece"]]:
            for x in ct:
                j = int(np.searchsorted(tt, x - 1e-6))
                if j >= len(tt) or abs(tt[j] - x) > 1e-6 or pc["rows"][j][1] is None or pc["rows"][j][3] is None: cnt["특징 없음"] += 1; continue
                if NS["classify"](P, float(x)) == "참조 발화 중": sp_rows[sid].append(j); continue
                ri = next((i for i, (t0, g, lab) in enumerate(refs) if t0 <= x < t0 + g), None)
                if ri is None: cnt["mask(그 밖·검열)"] += 1; continue
                t0, g, lab = refs[ri]
                if lab == "shift":
                    if x - t0 < 1.5: ev_rows[ri].append((j, 1))
                    else: cnt["mask(shift 기한 뒤)"] += 1
                else: ev_rows[ri].append((j, 0))
        for ri, lst in ev_rows.items():
            for j, y in lst: pol_rows.append((P["piece"], pc["pair"], pc["rows"][j], y, 1.0 / len(lst))); cnt["사건 행 y=%d" % y] += 1
        for sid, lst in sp_rows.items():
            for j in lst: pol_rows.append((P["piece"], pc["pair"], pc["rows"][j], 0, 1.0 / len(lst))); cnt["speech 행"] += 1
    def XY(rows): return np.array([row_x(t8z, r[2]) for r in rows], dtype=float), np.array([r[3] for r in rows]), np.array([r[4] for r in rows], dtype=float)
    def inner_choose(rows, grid, maker):
        cs = sorted({r[1] for r in rows}); r2 = np.random.default_rng(20261103); pm = [cs[i] for i in r2.permutation(len(cs))]
        half = [set(pm[: len(pm) // 2]), set(pm[len(pm) // 2:])]; scores = []
        for cfg in grid:
            ll = []
            for h in half:
                tr = [r for r in rows if r[1] not in h]; te = [r for r in rows if r[1] in h]
                Xt, yt, wt = XY(tr); Xe, ye, we = XY(te); ll.append(log_loss(ye, p1(maker(cfg).fit(Xt, yt, sample_weight=wt), Xe), labels=[0, 1], sample_weight=we))
            scores.append(float(np.mean(ll)))
        k = int(np.argmin(scores)); return grid[k], {"grid": [list(g) for g in grid], "inner log-loss": [round(x, 5) for x in scores], "chosen": list(grid[k])}
    heads = {}; info = {"T8′ sha256": hashlib.sha256(open(T8P, "rb").read()).hexdigest(), "feat sha256": hashlib.sha256(open(FEAT, "rb").read()).hexdigest(), "dev 성분": len({r[1] for r in train_rows}),
                        "참조 행": len(train_rows), "정책 행": len(pol_rows), "정책 행 통계": dict(cnt), "fit": {}}
    for arm in ARMS:
        t0 = time.time(); rows = pol_rows if arm in ("L6p", "F6p") else train_rows; X, y, w = XY(rows); d = {}; inf = {"n": len(rows), "가중 합": round(float(w.sum()), 2)}
        if arm in ("G1", "L6p", "M1r"): d["sc"] = StandardScaler().fit(X, sample_weight=w); d["lr"] = LogisticRegression(C=1, max_iter=3000).fit(d["sc"].transform(X), y, sample_weight=w); inf["coef"] = dict(zip(F6, [round(float(c), 4) for c in d["lr"].coef_[0]]))
        if arm == "F6p": cfg, ci = inner_choose(rows, GRID_S, mk_s); d["fdt"] = mk_s(cfg).fit(X, y, sample_weight=w); inf["fdt"] = ci; inf["tree"] = tree_stats(d["fdt"]); inf["importances"] = dict(zip(F6, [round(float(v), 4) for v in d["fdt"].feature_importances_]))
        if arm == "M1r": cfg, ci = inner_choose(rows, GRID_F1, mk_f1); d["fdt"] = mk_f1(cfg).fit(X, y, sample_weight=w); inf["fdt"] = ci; inf["tree"] = tree_stats(d["fdt"])
        inf["fit 초"] = round(time.time() - t0, 1); heads[arm] = d; info["fit"][arm] = inf
        write_stream(pieces, t8z, Head(arm, d).p, f"{OUT}_dev_{arm}.jsonl")
    pickle.dump(heads, open(OUT + ".pkl", "wb")); info["heads sha256"] = hashlib.sha256(open(OUT + ".pkl", "rb").read()).hexdigest(); info["script sha256"] = hashlib.sha256(open(__file__, "rb").read()).hexdigest()
    json.dump(info, open(OUT + ".json", "w", encoding="utf-8"), ensure_ascii=False, indent=1, default=lambda o: o.item() if hasattr(o, "item") else str(o))
    print(json.dumps({k: v for k, v in info.items() if k != "fit"}, ensure_ascii=False)); print(json.dumps(info["fit"], ensure_ascii=False, indent=1, default=str)); print("H2GENFITDONE", flush=True)
elif MODE == "apply":
    HP, T8P, FEAT, OUT = sys.argv[2:6]
    heads = pickle.load(open(HP, "rb")); T8 = pickle.load(open(T8P, "rb")); D = pickle.load(open(FEAT, "rb")); pieces, texts = D["pieces"], D["texts"]; t8z = t8_scores(T8, texts)
    with open(OUT + "_G0a_raw.jsonl", "w", encoding="utf-8") as fo:
        for p in pieces: fo.write(json.dumps({"piece": p["piece"], "split": p["split"], "pair": p["pair"], "rows": [[r[0], r[1], r[2], r[2]] for r in p["rows"]]}) + "\n")
    for arm in ARMS: write_stream(pieces, t8z, Head(arm, heads[arm]).p, f"{OUT}_{arm}_oof.jsonl")
    json.dump({"heads sha256": hashlib.sha256(open(HP, "rb").read()).hexdigest(), "T8′ sha256": hashlib.sha256(open(T8P, "rb").read()).hexdigest(), "feat sha256": hashlib.sha256(open(FEAT, "rb").read()).hexdigest(), "조각": len(pieces), "split": dict(collections.Counter(p["split"] for p in pieces))},
              open(OUT + "_apply.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    print("H2GENAPPLYDONE", len(pieces), flush=True)
