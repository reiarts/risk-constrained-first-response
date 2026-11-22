# -*- coding: utf-8 -*-
"""confirm_core — 확인 실행기의 공통 뼈대.
역할: 단계(stage) 실행 · 단계별 완료 identity · 형제 컨테이너 실행/정리 · 이미지 ID 대조 · 조각 집합 검사. 사슬 내용(분리 · ASR · VAP …)은 confirm_run.py 가 정한다.
계약:
  ① 완료 = 산출 파일의 **조각 ID 집합 · 모양 검사 통과** + 완료 기록(<run>/stages/<이름>.done.json) — DONE 문자열 · 파일 개수로 완료를 판정하지 않는다.
     완료 기록 = {단계 · 입력 sha(경로별) · 코드 sha · 이미지 ID · 조각 집합 canon sha · 산출 sha(경로별) · 시각}. 원자적으로 쓴다(임시 → fsync → replace).
  ② 재개(기술 장애): 완료 기록이 있고 **지금 다시 잰 입력 · 코드 · 이미지 · 조각 · 산출 sha 가 모두 같을 때만** 그 단계를 건너뛴다. 하나라도 다르면 멈춘다
     (조용히 다시 계산해 덮지 않음 · 원 산출 보존 · 사람의 기술 판단). 완료 기록이 없는 단계는 산출 폴더를 비운 뒤(이전 시도 파일은 attempt-<n>/ 로 옮겨 보존) 다시 한다.
  ③ 형제 컨테이너: 이름 r1c-<run>-<단계>-<k> · label r1confirm=<run> · 전경 실행(--rm) · 끝나면 **그 호출이 띄운** 컨테이너가 남지 않았는지 확인(병행 단계 오판 방지) ·
     예외 · 신호 때 그 label 컨테이너를 모두 kill. 시작 전 **다른 r1confirm 컨테이너가 하나라도 돌고 있으면 거부**(동시 실행 · 잔존 자식 방지).
  ④ 이미지: 실행 직전 `docker image inspect <참조> --format {{.Id}}` 가 manifest 의 고정 ID 와 같아야 한다(태그만 믿지 않음).
  ⑤ 경로: 실행기 컨테이너는 호스트 작업 폴더(confirm_run 의 H)를 같은 경로로 마운트한다 — 형제 컨테이너 마운트 경로 = 호스트 경로 = 실행기 경로."""
import os, json, hashlib, subprocess, time, shutil, signal

def sha_bytes(b): return hashlib.sha256(b).hexdigest()
def fsha(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for blk in iter(lambda: f.read(1 << 20), b""): h.update(blk)
    return h.hexdigest()
def canon(x): return sha_bytes(json.dumps(x, sort_keys=True, ensure_ascii=False).encode("utf-8"))
class RunStop(Exception): pass
class IntegrityStop(RunStop):
    """전역 무결성 오류(코드 · 모형 · 이미지 해시 · 입력 identity 변경 · 정리 뒤 생존 컨테이너). 경량판 실패 분리에서도 삼키지 않고 원판까지 멈춘다."""
def stop(msg): raise RunStop(msg)
def istop(msg): raise IntegrityStop(msg)
def atomic_json(p, obj):
    tmp = p + ".tmp"; b = json.dumps(obj, ensure_ascii=False, indent=1, sort_keys=True).encode("utf-8")
    with open(tmp, "wb") as f: f.write(b); f.flush(); os.fsync(f.fileno())
    os.replace(tmp, p)
    fd = os.open(os.path.dirname(p), os.O_RDONLY)
    try: os.fsync(fd)
    finally: os.close(fd)
def tree_sha(paths):
    """경로 목록(파일 또는 폴더) → {상대 경로: sha}. 폴더는 안의 일반 파일 전부(정렬 · 링크 거부)."""
    out = {}
    for p in paths:
        if os.path.islink(p): stop(f"링크 산출 {p}")
        if os.path.isdir(p):
            for dd, ds, fs in os.walk(p):
                ds.sort()
                for f in sorted(fs):
                    q = os.path.join(dd, f)
                    if os.path.islink(q): stop(f"링크 산출 {q}")
                    out[q] = fsha(q)
        elif os.path.isfile(p): out[p] = fsha(p)
        else: stop(f"산출 없음 {p}")
    return out

class Terminated(BaseException): pass
def install_signal_handlers():
    """SIGTERM · SIGHUP 을 예외로 바꿔 run_many 의 정리(except BaseException)가 돌게 한다. SIGKILL 은 잡을 수 없다 → 재개 전 guard_idle 이 막는다."""
    def h(sig, frm): raise Terminated(f"신호 {sig}")
    for s in (signal.SIGTERM, signal.SIGHUP): signal.signal(s, h)
# ── 형제 컨테이너 ──
class Docker:
    """형제 컨테이너: 컨테이너마다 --cidfile 로 ID 를 기록(<log>/cid/<이름>.cid · <run>/containers.jsonl) · 자식 docker client 는 새 세션(프로세스 그룹) ·
    정상 · 예외 · 신호 때 **이번 실행의 기록 ID 와 label 컨테이너만** kill → wait → 생존 0 확인(다른 작업자 컨테이너는 건드리지 않음) ·
    시작 · 재개 전 같은 실행 ID 의 살아 있는 컨테이너가 있으면 거부 · 다른 r1confirm 컨테이너가 있으면 거부(부모가 SIGKILL 로 죽어 정리를 못 한 경우)."""
    def __init__(self, run_id, images, log_dir, rec_path):
        # ⚠ 실행 ID 를 self.run 에 두면 run() 메서드를 덮는다→ self.rid
        self.rid, self.images, self.log_dir, self.rec = run_id, images, log_dir, rec_path; self.label = f"r1confirm={run_id}"
        os.makedirs(os.path.join(log_dir, "cid"), exist_ok=True)
    def _ps(self, flt, all_=False):
        r = subprocess.run(["docker", "ps", "-q", "--no-trunc"] + (["-a"] if all_ else []) + ["--filter", f"label={flt}"], capture_output=True, text=True, check=True); return r.stdout.split()
    def recorded(self):
        if not os.path.exists(self.rec): return []
        return [json.loads(l)["cid"] for l in open(self.rec, encoding="utf-8") if l.strip() and json.loads(l).get("cid")]
    def live(self):
        rec = set(self.recorded()); lab = set(self._ps(self.label))
        alive = set()
        for c in rec | lab:
            r = subprocess.run(["docker", "inspect", "-f", "{{.State.Running}}", c], capture_output=True, text=True)
            if r.returncode == 0 and r.stdout.strip() == "true": alive.add(c)
        return sorted(alive)
    def guard_idle(self):
        if self.live(): stop("같은 실행 ID 의 컨테이너가 살아 있음(부모 비정상 종료 뒤 재개 · 정리 확인 전 재실행 거부)")
        if self._ps("r1confirm"): stop("다른 r1confirm 컨테이너가 돌고 있음(동시 실행 · 잔존 자식)")
    def check_image(self, key):
        ref, want = self.images[key]["ref"], self.images[key]["id"]
        r = subprocess.run(["docker", "image", "inspect", ref, "--format", "{{.Id}}"], capture_output=True, text=True)
        if r.returncode != 0 or r.stdout.strip() != want: istop(f"이미지 {key} ID 다름 {r.stdout.strip()[:19]} ≠ {want[:19]}")
        return want
    def kill_all(self, wait_s=60):
        cs = sorted(set(self.recorded()) | set(self._ps(self.label)))
        for c in cs: subprocess.run(["docker", "kill", c], capture_output=True)
        t0 = time.time()
        while self.live() and time.time() - t0 < wait_s: time.sleep(1)
        left = self.live()
        if left: istop(f"정리 뒤에도 살아 있는 컨테이너 {len(left)} — 잠금을 쥔 채 멈춤(사람 확인)")
    def _argv(self, stage, k, ik, cmd, mounts, env, gpus, cpus, ipc):
        img = self.check_image(ik); name = f"r1c-{self.rid}-{stage}-{k}"; cid = os.path.join(self.log_dir, "cid", f"{name}-{time.time_ns()}.cid")   # 시도마다 고유(재개 때 이전 cidfile 과 겹치지 않음 · 같은 이름의 살아 있는 컨테이너는 docker 가 거부)
        if os.path.lexists(cid): stop(f"cidfile 이 이미 있음 {cid}")
        a = ["docker", "run", "--rm", "--name", name, "--label", self.label, "--cidfile", cid, "--entrypoint", "sh"]
        if gpus is not None: a += ["--gpus", f"device={gpus}"]
        if cpus is not None: a += ["--cpus", str(cpus)]
        if ipc: a += ["--ipc=host"]
        for h, c, mode in mounts: a += ["-v", f"{h}:{c}:{mode}"]
        for kk, vv in (env or {}).items(): a += ["-e", f"{kk}={vv}"]
        return a + [img, "-c", cmd], name, cid
    def _note(self, name, cid_path):
        cid = None
        for _ in range(100):
            if os.path.exists(cid_path) and open(cid_path).read().strip(): cid = open(cid_path).read().strip(); break
            time.sleep(0.1)
        with open(self.rec, "a", encoding="utf-8") as f: f.write(json.dumps({"name": name, "cid": cid, "t": time.strftime("%Y-%m-%dT%H:%M:%S%z")}) + "\n"); f.flush(); os.fsync(f.fileno())
        return cid
    @staticmethod
    def _running(c):
        r = subprocess.run(["docker", "inspect", "-f", "{{.State.Running}}", c], capture_output=True, text=True); return r.returncode == 0 and r.stdout.strip() == "true"
    def run_many(self, stage, jobs):
        """jobs = [(k, image_key, cmd, mounts, env, gpus, cpus, ipc)] 동시 실행 · 하나라도 실패 · 예외 · 신호면 이번 실행 컨테이너를 정리하고 RunStop/재발생.
        정상 끝의 생존 검사는 **이 호출이 띄운 컨테이너만** 본다 — 같은 실행의 다른 스레드 단계(ASR ∥ VAP)가 정상으로 도는 중일 수 있다(예:
        VAP 끝 검사가 label 전체를 보고 돌던 ASR 을 '남은 컨테이너'로 오판해 정리 · IntegrityStop). 실패 · 예외 때 정리는 그대로 label 전체(실행 전체를 멈춤)."""
        prs = []; mine = []
        try:
            for (k, ik, cmd, mounts, env, gpus, cpus, ipc) in jobs:
                a, name, cid = self._argv(stage, k, ik, cmd, mounts, env, gpus, cpus, ipc)
                lp = os.path.join(self.log_dir, f"{stage}_{k}.log"); lf = open(lp, "ab")
                lf.write(f"\n# {time.strftime('%Y-%m-%dT%H:%M:%S%z')} {name}\n".encode()); lf.flush()
                pr = subprocess.Popen(a, stdout=lf, stderr=subprocess.STDOUT, start_new_session=True); prs.append((k, pr, lf, lp)); mine.append(self._note(name, cid))
            bad = []; left = list(prs)
            while left:                                    # 주기 확인: 첫 실패 즉시 이번 실행의 나머지 자식을 정리
                for it in list(left):
                    k, pr, lf, lp = it; rc = pr.poll()
                    if rc is None: continue
                    lf.close(); left.remove(it)
                    if rc != 0: bad.append((k, rc, lp))
                if bad: break
                if left: time.sleep(0.5)
            if bad:
                for _, pr, lf, _ in left:
                    try: os.killpg(pr.pid, signal.SIGTERM)
                    except Exception: pass
                self.kill_all()
                for _, pr, lf, _ in left:
                    try: pr.wait(30)
                    except Exception: pass
                    try: lf.close()
                    except Exception: pass
                stop(f"단계 {stage} 실패 {bad}")
        except BaseException:
            for _, pr, lf, _ in prs:
                try: os.killpg(pr.pid, signal.SIGTERM)
                except Exception: pass
            self.kill_all()
            for _, pr, lf, _ in prs:
                try: pr.wait(30)
                except Exception: pass
                try: lf.close()
                except Exception: pass
            raise
        if any(c is None for c in mine): self.kill_all(); istop(f"단계 {stage} 컨테이너 ID 를 기록하지 못함")
        left = [c for c in mine if self._running(c)]
        if left: self.kill_all(); istop(f"단계 {stage} 뒤 이 단계 컨테이너가 남음 {len(left)}")
        return [lp for _, _, _, lp in prs]
    def run(self, stage, k, image_key, cmd, mounts, env=None, gpus=None, cpus=None, ipc_host=False):
        return self.run_many(stage, [(k, image_key, cmd, mounts, env, gpus, cpus, ipc_host)])[0]

# ── 단계 ──
class Stages:
    def __init__(self, run_dir, docker):
        self.run_dir, self.dk = run_dir, docker; self.sdir = os.path.join(run_dir, "stages"); os.makedirs(self.sdir, exist_ok=True)
    @staticmethod
    def code_id(code):
        """code = 파일 경로 목록 또는 호출 가능 객체(동결 묶음 검사 → {묶음: sha})."""
        return code() if callable(code) else {p: fsha(p) for p in code}
    def ident(self, name, inputs, code, images, pieces_sha, outputs, settings):
        return {"단계": name, "입력": tree_sha(inputs), "코드": self.code_id(code), "이미지": {k: self.dk.images[k]["id"] for k in images},
                "조각 집합": pieces_sha, "설정": settings, "산출": tree_sha(outputs)}
    def run(self, name, inputs, code, images, pieces_sha, outputs, body, verify, settings=None):
        """settings = 모델 revision · 샤드 배정 · 환경변수 · 스레드 등(identity 에 포함)."""
        settings = settings or {}
        """body() 가 outputs 를 만들고 verify() 가 조각 집합 · 모양을 검사한다(통과해야 완료 기록). 재개 규칙은 머리말 ②."""
        dp = os.path.join(self.sdir, f"{name}.done.json")
        if os.path.exists(dp):
            rec = json.load(open(dp, encoding="utf-8")); now = self.ident(name, inputs, code, images, pieces_sha, outputs, settings)
            for k in ("입력", "코드", "이미지", "조각 집합", "설정", "산출"):
                if rec[k] != now[k]: istop(f"단계 {name} 완료 기록과 지금이 다름({k}) — 조용히 다시 계산하지 않음")
            verify(); return {"단계": name, "건너뜀": True}
        for o in outputs:
            if os.path.lexists(o):
                n = 1
                while os.path.lexists(os.path.join(self.run_dir, "attempts", f"{name}-{n}")): n += 1
                bk = os.path.join(self.run_dir, "attempts", f"{name}-{n}"); os.makedirs(bk, exist_ok=True); shutil.move(o, os.path.join(bk, os.path.basename(o)))
        pre = {"입력": tree_sha(inputs), "코드": self.code_id(code), "설정": settings}       # 실행 전 스냅샷
        t0 = time.time(); body(); vinfo = verify()
        post = {"입력": tree_sha(inputs), "코드": self.code_id(code), "설정": settings}
        if pre != post: istop(f"단계 {name} 실행 중 입력 · 코드가 바뀜 — 완료로 기록하지 않음")
        rec = self.ident(name, inputs, code, images, pieces_sha, outputs, settings)
        if rec["입력"] != pre["입력"] or rec["코드"] != pre["코드"]: istop(f"단계 {name} 검사 뒤 입력 · 코드가 바뀜")
        rec["검사"] = vinfo; rec["초"] = round(time.time() - t0); rec["시각"] = time.strftime("%Y-%m-%dT%H:%M:%S%z")
        atomic_json(dp, rec); return {"단계": name, "건너뜀": False, "초": rec["초"]}

# ── 조각 집합 검사 ──
def jsonl_keys(p, key="piece"):
    ks = []
    with open(p, encoding="utf-8") as f:
        for i, l in enumerate(f):
            if not l.strip(): stop(f"{p} 빈 줄 {i}")
            ks.append(json.loads(l)[key])
    return ks
def same_set(got, want, where):
    g = list(got)
    if len(set(g)) != len(g): stop(f"{where} 조각 중복")
    if set(g) != set(want): stop(f"{where} 조각 집합 다름 · 빠짐 {len(set(want) - set(g))} · 여분 {len(set(g) - set(want))}")

# ── 동결 묶음 ──
def verify_bundle(root, name, index):
    """index(art/bundles/index.json 내용)의 묶음 하나를 **전부 다시 재어** 확인한다: 묶음 파일 sha = index · schema · root = art/<하위> ·
    하위 폴더의 일반 파일 집합 = 묶음 files(여분 · 누락 · 링크 · 비정규 · root 이탈 거부) · 파일마다 sha. 반환 = 묶음 파일 sha."""
    e = index["묶음"].get(name)
    if e is None: istop(f"묶음 없음 {name}")
    bp = os.path.join(root, e["path"])
    if os.path.islink(bp) or fsha(bp) != e["sha256"]: istop(f"묶음 파일 sha 다름 {name}")
    b = json.load(open(bp, encoding="utf-8"))
    if b.get("schema") != "r1-bundle-1" or not isinstance(b.get("files"), dict) or not str(b.get("root", "")).startswith("art/"): istop(f"묶음 형식 {name}")
    base = os.path.realpath(os.path.join(root, b["root"]))
    if not base.startswith(os.path.realpath(root) + os.sep): istop(f"묶음 root 이탈 {name}")
    seen = {}
    for dd, ds, fs in os.walk(base):
        for d in ds:
            if os.path.islink(os.path.join(dd, d)): istop(f"묶음 안 링크 폴더 {name} {d}")
        for f in fs:
            q = os.path.join(dd, f); st = os.lstat(q)
            if os.path.islink(q) or not (st.st_mode & 0o170000 == 0o100000): istop(f"묶음 안 링크 · 비정규 {name} {f}")
            seen[os.path.relpath(q, base).replace(os.sep, "/")] = q
    want = b["files"]
    if set(seen) != set(want): istop(f"묶음 파일 집합 다름 {name} · 여분 {sorted(set(seen) - set(want))[:3]} · 누락 {sorted(set(want) - set(seen))[:3]}")
    for rel, q in seen.items():
        if fsha(q) != want[rel]: istop(f"묶음 파일 sha 다름 {name} {rel}")
    return e["sha256"]
class Bundles:
    """실행기 전체에서 쓰는 동결 묶음 검사기. index 파일 sha 는 진입점(r1launch)이 외부 기대값과 대조한 뒤 넘긴다."""
    def __init__(self, root, index_sha):
        self.root = os.path.realpath(root); ip = os.path.join(self.root, "art", "bundles", "index.json")
        if fsha(ip) != index_sha: istop("묶음 index sha 가 진입 때 확인한 값과 다름")
        self.index_sha = index_sha; self.index = json.load(open(ip, encoding="utf-8"))
    def ids(self, *names):
        """단계 identity 의 코드 칸: 쓰는 묶음을 모두 다시 재고 {묶음: sha} 를 돌려준다(Stages.run 이 실행 전후 두 번 부름)."""
        def f():
            if fsha(os.path.join(self.root, "art", "bundles", "index.json")) != self.index_sha: istop("묶음 index 가 실행 중 바뀜")
            return {"index": self.index_sha, **{n: verify_bundle(self.root, n, self.index) for n in names}}
        return f
    def path(self, sub): return os.path.join(self.root, "art", sub)

# ── 공통 실행 잠금(목적 간 · 리허설 포함) ──
class RunLock:
    def __init__(self, path): self.path = path; self.fd = None
    def __enter__(self):
        import fcntl
        os.makedirs(os.path.dirname(self.path), exist_ok=True)
        self.fd = os.open(self.path, os.O_RDWR | os.O_CREAT, 0o600)
        try: fcntl.flock(self.fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError: os.close(self.fd); self.fd = None; stop(f"다른 확인 실행기가 잠금을 쥐고 있음 {self.path}")
        os.ftruncate(self.fd, 0); os.write(self.fd, f"{os.getpid()} {time.strftime('%Y-%m-%dT%H:%M:%S%z')}\n".encode()); os.fsync(self.fd); return self
    def __exit__(self, *a):
        import fcntl
        if self.fd is not None: fcntl.flock(self.fd, fcntl.LOCK_UN); os.close(self.fd)

# ── 원자적 게시 ──
def fsync_dir(d):
    fd = os.open(d, os.O_RDONLY)
    try: os.fsync(fd)
    finally: os.close(fd)
def publish_bytes(out_dir, name, b):
    """같은 이름이 이미 있으면 바이트가 같을 때만 재사용(재개) · 다르면 멈춤. 없으면 임시 → fsync → replace → 폴더 fsync. 반환 = 경로."""
    p = os.path.join(out_dir, name)
    if os.path.lexists(p):
        if os.path.islink(p) or not os.path.isfile(p): istop(f"게시 자리가 링크 · 비정규 {p}")
        if fsha(p) != sha_bytes(b): istop(f"게시 자리에 다른 내용이 있음 {p} — 덮지 않음(사람 확인)")
        return p
    tmp = os.path.join(out_dir, f".{name}.partial")
    with open(tmp, "wb") as f: f.write(b); f.flush(); os.fsync(f.fileno())
    os.replace(tmp, p); fsync_dir(out_dir); return p
def jbytes(obj): return json.dumps(obj, ensure_ascii=False, indent=1, sort_keys=True).encode("utf-8")
