# -*- coding: utf-8 -*-
"""confirm_selectors — 한 합본 pkl 안의 서로 다른 모형 객체를 모델 역할로 고정하는 선택자 descriptor(L2-head / L2m-head).
문제: gate 의 MODEL_ROLES 는 모델 역할끼리 같은 sha 를 막는다. L2 · L2m head 는 같은 `L2_heads.pkl`(671530c3…) 안의 dict 키 "L2" · "L2m" 이다.
     의미 없는 사본 · padding 으로 바깥 sha 만 다르게 만드는 우회는 하지 않는다.
방식: 역할마다 descriptor JSON = {schema · role · container{path, sha256} · selector{type: dict-key, key} · member{type, sha256 = pickle.dumps(객체, protocol=4) 의 sha} · sibling}.
  resolve(): 컨테이너 sha 대조 → 읽기 → 키 선택 → member sha 대조 → 객체 반환(실행기가 이 경로로만 head 를 얻어야 함).
  check_pair(): 두 descriptor 가 같은 컨테이너 · 서로의 sibling · 다른 키 · **다른 member sha** 인지(같은 실체 금지의 의미를 하위 객체에서 지킴).
  gate 는 이 descriptor 를 합본 모델 선택자로 해석해 따로 대조한다(confirm_gate.check_selectors).
사용(phd-vap1-snap · sklearn 필요): python3 -I confirm_selectors.py make <L2_heads.pkl> <컨테이너 ROOT 상대 경로> <출력 폴더>
                                   python3 -I confirm_selectors.py check <ROOT> <L2-head.json> <L2m-head.json>"""
import sys, os, json, pickle, hashlib
def sha(b): return hashlib.sha256(b).hexdigest()
def fsha(p): return sha(open(p, "rb").read())
def stop(m): print("SELSTOP", m, flush=True); sys.exit(2)
PAIR = {"L2-head": "L2", "L2m-head": "L2m"}
def member_sha(obj): return sha(pickle.dumps(obj, protocol=4))
def resolve(root, desc_path):
    d = json.load(open(desc_path, encoding="utf-8"))
    if d.get("schema") != "r1-model-selector-1" or d.get("selector", {}).get("type") != "dict-key": stop(f"descriptor 형식 {desc_path}")
    cp = os.path.realpath(os.path.join(root, d["container"]["path"]))
    if not cp.startswith(os.path.realpath(root) + os.sep) or fsha(cp) != d["container"]["sha256"]: stop(f"컨테이너 sha · 위치 {d['role']}")
    H = pickle.load(open(cp, "rb"))
    if not isinstance(H, dict) or d["selector"]["key"] not in H: stop(f"선택 키 없음 {d['role']}")
    obj = H[d["selector"]["key"]]
    if member_sha(obj) != d["member"]["sha256"] or type(obj).__name__ != d["member"]["type"]: stop(f"member sha · 형 {d['role']}")
    return obj, d
def require_pair(root, a, b):
    """검증이 모두 통과해야만 두 객체를 돌려준다(False 값 dict 를 그대로 쓰는 오용 방지)."""
    ok = check_pair(root, a, b)
    if not all(ok.values()): stop(f"선택자 짝 검증 실패 {[k for k, v in ok.items() if not v]}")
    (oa, da), (ob, db) = resolve(root, a), resolve(root, b)
    return {da["selector"]["key"]: oa, db["selector"]["key"]: ob}
def check_pair(root, a, b):
    (_, da), (_, db) = resolve(root, a), resolve(root, b)
    ok = {"같은 컨테이너": da["container"] == db["container"], "서로 sibling": da["sibling"] == db["role"] and db["sibling"] == da["role"],
          "다른 키": da["selector"]["key"] != db["selector"]["key"], "다른 member sha": da["member"]["sha256"] != db["member"]["sha256"],
          "역할 · 키 짝": PAIR.get(da["role"]) == da["selector"]["key"] and PAIR.get(db["role"]) == db["selector"]["key"]}
    return ok
if __name__ == "__main__":
    m = sys.argv[1]
    if m == "make":
        P, REL, OUT = sys.argv[2:5]; os.makedirs(OUT, exist_ok=True)
        H = pickle.load(open(P, "rb")); cs = fsha(P)
        if not isinstance(H, dict) or not set(PAIR.values()) <= set(H): stop("합본 키")
        for role, key in PAIR.items():
            o = H[key]; sib = [r for r in PAIR if r != role][0]
            d = {"schema": "r1-model-selector-1", "role": role, "container": {"path": REL, "sha256": cs}, "selector": {"type": "dict-key", "key": key},
                 "member": {"type": type(o).__name__, "sha256": member_sha(o), "구성": [type(x).__name__ for x in o] if isinstance(o, tuple) else None}, "sibling": sib,
                 "계약": "같은 컨테이너 공유는 이 L2/L2m 한 쌍에만 · 하위 객체 sha 가 달라야 함 · 실행기는 resolve() 로만 head 를 얻음"}
            p = os.path.join(OUT, f"{role}.json")
            if os.path.exists(p): stop(f"이미 있음 {p}")
            json.dump(d, open(p, "w", encoding="utf-8"), ensure_ascii=False, indent=1, sort_keys=True)
        print("SELMAKEDONE", {r: fsha(os.path.join(OUT, f"{r}.json"))[:16] for r in PAIR}, "컨테이너", cs[:16], flush=True)
    elif m == "check":
        R, a, b = sys.argv[2:5]; ok = check_pair(R, a, b); print("SELCHECK", json.dumps(ok, ensure_ascii=False), flush=True); sys.exit(0 if all(ok.values()) else 1)
    else: stop("모드?")
