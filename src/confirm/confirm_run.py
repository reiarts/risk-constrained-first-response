# -*- coding: utf-8 -*-
"""confirm_run — 사전 등록 확인 실행기.
진입: **고정 이미지 phd-r1launch 의 /opt/r1/r1launch.py 로만**(그 진입점이 ROOT/art 의 모든 묶음을 import 전에 전부 다시 재고 이 파일을 실행).
  rehearse <작업 폴더>
      71517 개발 cal 442조각(art/rehearsal/allow.json 의 조각 · wav/json sha · 정규 경로 허용 목록)을 같은 단계 · 같은 동결 사본 · 같은 고정 이미지로
      처음부터 돌리고, 묶음 안 기대값(art/rehearsal/expect)과 **모든 항목**을 대조한다. 하나라도 다르면 종료 2(fail-closed).
      LLM 의존 정책(L2 · L2m)은 같은 장치에서도 실행마다 점수가 비트 단위로 같지 않아 기대 계수 완전 일치 대신 confirm_l2cmp 계수 층 대조
      (실행 정보 · 점수 층 |Δp| ≤ 0.02 · 같은 점수 R-old/R-new 바이트 재생 · 변화 추적 설명됨)를 통과해야 한다. 나머지 정책은 기대 계수와 완전 일치.
  rehearse31 <작업 폴더>
      71631 탐색 부분집합(art/rehearsal31 · 성분 통째)을 확인과 같은 Chain31 사슬로 돌리고 개발 산출(라벨 · 음성 · 사건 v2 · 정렬 · 분리 · ASR · VAP · tick)과
      시험 A 성분별 계수표(판 3 × 해석 2)를 전부 대조한다(fail-closed).
  confirm --purpose 71558-primary-once | 71631-transfer-once | 71558-primary-correction-once --expect-manifest … --expect-receipt … --expect-sealed … --expect-image … --expect-state … [--resume-reason crash]
      art/confirm_gate.py(진입점이 외부 기대 sha 와 대조함)를 불러 run_gate(loader=…) 로만 진입한다. gate 표준 오류는 <H>/confirm_logs/<목적>.gate.log 에 줄마다 fsync.
단계 배치: 단계마다 산출 폴더 <W>/s/<단계> 하나(중간 산출 · 스크립트 포함 · 재시도 때 통째로 attempts/ 로 옮김) · 임시 <W>/tmp/<단계>(identity 밖).
  형제 컨테이너 마운트 = 동결 사본만: /out /work /pkg = art/code/{out,work,pkg} · /cr = art/confirm · /hfc/hub = art/hf/<모형>/hub · /m = art/st (모두 ro) ·
  /s = <W>/s(ro) 위에 /s/<단계>(rw) · /tmp/r1 (rw). 개발 폴더는 마운트하지 않는다(빠진 의존은 실행 실패로 드러남).
  단계 identity 의 코드 칸 = 쓰는 묶음 전부를 실행 전후 다시 잰 {묶음: sha}(confirm_core.Bundles.ids) · 입력 칸 = 앞 단계 산출 폴더 전체 sha.
실패 분리: 경량판 사슬(vap_q8 → ticks_q8 → onprep_q8)의 지역 오류(Exception)는 정리 확인 뒤 기록하고 원판을 계속한다. IntegrityStop(코드 · 이미지 · identity ·
  정리 실패) · 신호(Terminated) 는 원판까지 멈춘다. 원판 산출은 어느 경우에도 지우지 않는다.
산출(manifest outputs 10개 · 고정 집합): confirm_counts.json · confirm_counts.json.meta.json · stats_main.json · stats_indep.json · stats_cross.json ·
  h3.json · report.json · stages.json · result.json · COMPLETE.json(마지막). 각 파일은 임시 → fsync → replace → 폴더 fsync · 이미 있으면 같은 바이트일 때만 재사용.
  replay 단계: 이번 실행이 저장한 LLM 점수로 계수표를 한 번 더 계산해 바이트 같음을 확인하고 그 sha 들을 stages.json 에 남긴다(새 추론 아님).
  stages.json · result.json 은 완료 기록(done.json)만으로 만든다(재개해도 바이트가 같음 · '건너뜀' 같은 실행마다 다른 값을 넣지 않음).
71631 전이(FILES31 · 12개): counts31_index.json · counts31_v{0,1,2}_r{1,2}.json · stats31.json · report31.json · stages.json · result.json · COMPLETE.json.
  전이 통계는 측정 보조(71558 H1/H2 재검정 아님) — 게시 산출에 H1/H2 판정 칸을 옮기지 않는다. 별도 ROOT(같은 art · 목적 · 자료 · inventory · receipt 만 다름)로 동결한다."""
import sys, os, json, time, shutil, pickle, glob, math, subprocess, threading
from confirm_core import (Docker, Stages, RunStop, IntegrityStop, stop, istop, fsha, canon, atomic_json, same_set, install_signal_handlers,
                          Bundles, RunLock, publish_bytes, jbytes, tree_sha)
H = "/srv/phd_exp"
IMG = {"snap": {"ref": "phd-vap1-snap:20261104", "id": "sha256:ec74765bbe108c3505ea39adfa1c5dab2c708bceb97264ddfa698ecbb5a5a897"},
       "vl": {"ref": "phd-vllm-tf522:20261111", "id": "sha256:e3bb052552c2410b376cd26a03e622d6ad0cd48c00cb926ea9d277543fa66cc4"},
       "st": {"ref": "phd-st-ort:20261111", "id": "sha256:403cdc9492323a0482062e03ec62264c31ee3f1a1bc59baef03d808d7a36a941"},
       "llm": {"ref": "vllm/vllm-openai:v0.11.0", "id": "sha256:ee2917e260bb5037ca93944bfcb845a8f867674c63de2284d28c541f1eaf3f08"}}
LAUNCH_ID = "sha256:3184677ee30c755d7d839c8bbc9a98377a564d26f60e0e2383def6221a8a13c1"          # phd-r1launch 실행기 이미지의 image config ID(ROOT 구성 전에 채움 · 이 실행기가 그 이미지 안에서 도는지 스스로 확인)
REV_ASR = "ea30d66debe3740a08b573244286791d423d6b3e"; REV_DIAR = "f667ed73aee57d40cc39428eb768b4fd87a0a29e"
Q8_HASH = "112fb944165b939ef658c12e3666ecda220e1544db99a51910bb3ef3f0e87251"; F32_HASH = "9475a51c0bf8776dd5699dc37e5c9b5194277c56dd74037b55afdccd65878598"
ARMS = ["G1", "L6p", "F6p", "M1r", "V0"]; POLS = {"cont35", "event", "cont10"}; GPU = "0"; NST = 24
LLM_GPU = "1"       # EXAONE(0.86 × 24GB)는 GPU0 상주 서비스(약 4.4GB)와 함께 못 뜸 → 같은 기종(RTX 3090) GPU1 · 단계 identity 설정 칸에 기록
LLM_ENV = {"B12_UTIL": "0.86", "B12_MAXSEQ": "64", "B12_MAXTOK": "4096"}
ENV0 = {"HOME": "/tmp/r1", "XDG_CACHE_HOME": "/tmp/r1/cache", "HF_HOME": "/tmp/r1/hf", "HF_HUB_CACHE": "/hfc/hub", "HF_HUB_OFFLINE": "1", "TRANSFORMERS_OFFLINE": "1",
        "PYTHONDONTWRITEBYTECODE": "1", "PYTHONIOENCODING": "utf-8", "VLLM_CACHE_ROOT": "/tmp/r1/vllm", "TORCHINDUCTOR_CACHE_DIR": "/tmp/r1/inductor", "MPLCONFIGDIR": "/tmp/r1/mpl"}
H3K = ("① 같은 설명 규모 충실도(G ↔ 8잎 대리)", "② 예측 · 정책 안정성")
ORDER = ["plan", "prep", "events", "diar", "asr_prep", "asr", "vap_S2", "vap_q8", "ticks_S2", "ticks_q8", "onprep", "onprep_q8", "st", "l2dump", "llm", "score", "replay", "stats", "h3", "report"]
Q8_CHAIN = ("vap_q8", "ticks_q8", "onprep_q8")
FILES = ["confirm_counts.json", "confirm_counts.json.meta.json", "stats_main.json", "stats_indep.json", "stats_cross.json", "h3.json", "report.json", "stages.json", "result.json", "COMPLETE.json"]
FROM = {"confirm_counts.json": "score/confirm_counts.json", "confirm_counts.json.meta.json": "score/confirm_counts.json.meta.json", "stats_main.json": "stats/stats_main.json",
        "stats_indep.json": "stats/stats_indep.json", "stats_cross.json": "stats/stats_cross.json", "h3.json": "h3/h3.json", "report.json": "report/report.json"}
def jl(p):
    out = []
    with open(p, encoding="utf-8") as f:
        for i, l in enumerate(f):
            if not l.strip(): stop(f"{p} 빈 줄 {i}")
            out.append(json.loads(l))
    return out
def jr(p): return json.load(open(p, encoding="utf-8"))
def jw(p, o): atomic_json(p, o)
def num(v): return isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v)          # 유한 수(bool · NaN · ±Inf 거부)
def finite01(v): return v is None or (num(v) and 0 <= v <= 1)
def log_has(p, tag, n=1):
    """완료 표지 검사. 실행기 로그(<W>/logs)는 시도마다 머리줄('\n# 시각 이름')을 붙여 덧붙이므로 **마지막 시도 몫**만 센다."""
    s = open(p, encoding="utf-8", errors="replace").read(); s = s.split("\n# ")[-1]
    if s.count(tag) != n or "Traceback" in s: stop(f"완료 표지 {tag} {s.count(tag)}≠{n} 또는 Traceback {os.path.basename(p)}")

class Chain:
    """한 번의 실행(리허설 · 확인) 사슬. P = {dataset · src · inv_c · pieces · (확인) 추가 마운트}."""
    def __init__(self, W, B, run_id, P):
        self.W, self.B, self.P = W, B, P; self.S = f"{W}/s"; os.makedirs(self.S, exist_ok=True); os.makedirs(f"{W}/logs", exist_ok=True)
        self.dk = Docker(run_id, IMG, f"{W}/logs", f"{W}/containers.jsonl"); self.st = Stages(W, self.dk); self.aux_fail = {}
        self.psha = canon(sorted(P["pieces"]))
    # ── 공통 ──
    def d(self, name): return f"{self.S}/{name}"
    def fresh(self, name):
        os.makedirs(self.d(name), exist_ok=False); t = f"{self.W}/tmp/{name}"
        if os.path.lexists(t): shutil.rmtree(t)
        os.makedirs(t)
    def mnt(self, name, hf=None, st=False, extra=()):
        A = self.B.path
        m = [(A("code/out"), "/out", "ro"), (A("code/work"), "/work", "ro"), (A("code/pkg"), "/pkg", "ro"), (A("confirm"), "/cr", "ro"),
             (self.S, "/s", "ro"), (self.d(name), f"/s/{name}", "rw"), (f"{self.W}/tmp/{name}", "/tmp/r1", "rw")]
        if hf: m.append((A(f"hf/{hf}/hub"), "/hfc/hub", "ro"))
        if st: m.append((A("st"), "/m", "ro"))
        return m + list(extra)
    def script(self, name, fn, body):
        p = f"{self.d(name)}/{fn}"; open(p, "w", encoding="utf-8", newline="\n").write(body); return f"/s/{name}/{fn}"
    def stage(self, name, ins, bundles, images, body, verify, settings=None):
        return self.st.run(name, [self.d(i) for i in ins], self.B.ids(*bundles), images, self.psha, [self.d(name)], body, verify, settings)
    def snap(self, name, cmd, cpus=2, env=None, hf=None, extra=()):
        return self.dk.run(name, 0, "snap", cmd, self.mnt(name, hf=hf, extra=extra), env={**ENV0, **(env or {})}, cpus=cpus)
    def aux(self, name, fn):
        """경량판 사슬의 지역 오류 분리: IntegrityStop · 신호는 그대로 올린다. 나머지 예외는 이번 실행 컨테이너 정리(실패하면 IntegrityStop)를 확인한 뒤 기록.
        실패 결과를 <W>/stages/<이름>.fail.json 에 원자적으로 남기고, 같은 작업 폴더의 재개에서는 다시 시도하지 않고 그 결과를 쓴다
        (재시도로 실패 문자열 · 성공 여부가 바뀌어 게시 · 계수 단계 identity 가 흔들리는 것을 막음). 다시 시도하려면 사람이 그 파일을 attempts/ 로 옮기는 명시적 기술 복구."""
        fp = f"{self.W}/stages/{name}.fail.json"
        if os.path.exists(fp): self.aux_fail[name] = jr(fp)["실패"]; return False
        try: fn(); return True
        except IntegrityStop: raise
        except Exception as e:
            self.dk.kill_all(); msg = f"{type(e).__name__}: {e}"; self.aux_fail[name] = msg
            atomic_json(fp, {"단계": name, "실패": msg, "묶음 index": self.B.index_sha, "시각": time.strftime("%Y-%m-%dT%H:%M:%S%z")}); return False
    # ── 단계 ──
    def plan(self, src_note):
        F = self.P["pieces"]
        def body():
            self.fresh("plan"); D = self.d("plan")
            jw(f"{D}/pieces.json", F)
            for k in range(2): jw(f"{D}/pieces_d{k}.json", F[k::2])
            for k in range(8): jw(f"{D}/pieces_v{k}.json", F[k::8])
            jw(f"{D}/plan.json", {"조각": len(F), "조각 canon sha256": self.psha, "출처": src_note, "분리 샤드": "F[k::2]", "VAP 샤드": "F[k::8]"})
        def verify():
            D = self.d("plan"); same_set(jr(f"{D}/pieces.json"), F, "plan")
            if jr(f"{D}/pieces.json") != F or sorted(sum((jr(f"{D}/pieces_v{k}.json") for k in range(8)), [])) != sorted(F): stop("plan 샤드")
            return {"조각": len(F)}
        return self.stage("plan", [], ["confirm"], [], body, verify, {"조각 canon": self.psha})
    def events(self):
        def body():
            self.fresh("events")
            lp = self.snap("events", "python3 /work/h2/h2_events.py /s/prep/d/json /s/prep/d/wav /s/plan/pieces.json /s/prep/d/meta.json /s/events/events.jsonl")
            log_has(lp, "H2EVDONE")
        def verify():
            R = jl(f"{self.d('events')}/events.jsonl"); F = set(self.P["pieces"]); seen = set()
            for r in R:
                if r["piece"] not in F: stop(f"사건 목록 밖 조각 {r['piece']}")
                if r["label"] not in ("shift", "hold") or not (math.isfinite(r["t"]) and r["t"] >= 0 and math.isfinite(r["gap"]) and r["gap"] > 0): stop(f"사건 값 {r['piece']}")
                k = (r["piece"], r["t"], r["label"])
                if k in seen: stop(f"사건 중복 {k}")
                seen.add(k)
            return {"사건": len(R), "사건 있는 조각": len({r['piece'] for r in R}), "shift": sum(r["label"] == "shift" for r in R)}
        return self.stage("events", ["prep", "plan"], ["code"], ["snap"], body, verify)
    def diar(self):
        venv = {"OMP_NUM_THREADS": "4", "MKL_NUM_THREADS": "4"}
        def body():
            self.fresh("diar")
            sh = self.script("diar", "diar.sh", "for k in 0 1; do python3 /out/diar_stream.py /s/prep/d/wav /s/plan/pieces_d$k.json /s/diar/ds_$k.jsonl > /s/diar/ds_$k.log 2>&1 & done; wait\n"
                                                "grep -q DIARSTREAMDONE /s/diar/ds_0.log && grep -q DIARSTREAMDONE /s/diar/ds_1.log || exit 3\n"
                                                "cat /s/diar/ds_0.jsonl /s/diar/ds_1.jsonl > /s/diar/ds.jsonl; cp /s/diar/ds_0.jsonl.config.json /s/diar/ds.jsonl.config.json\n")
            self.dk.run("diar", 0, "vl", f"sh {sh}", self.mnt("diar", hf="diar"), env={**ENV0, **venv}, gpus=GPU, ipc_host=True)
        def verify():
            import soundfile as sf
            D = self.d("diar"); rows = jl(f"{D}/ds.jsonl"); same_set([r["piece"] for r in rows], self.P["pieces"], "분리")
            for k in (0, 1): log_has(f"{D}/ds_{k}.log", "DIARSTREAMDONE")
            for k in (1,):
                if open(f"{D}/ds_{k}.jsonl.config.json", "rb").read() != open(f"{D}/ds_0.jsonl.config.json", "rb").read(): stop("분리 두 샤드 config 다름")
            cfg = open(f"{D}/ds.jsonl.config.json", encoding="utf-8").read()
            if REV_DIAR not in cfg or "ultra_low_latency" not in cfg: stop("분리 config rev · mode")
            mx = 0.0
            for r in rows:
                ce, cf = r["chunk_end"], r["chunk_frames"]
                if not ce or len(ce) != len(cf) or any(b < a for a, b in zip(ce, ce[1:])) or sum(cf) != r["n_frames"] or abs(ce[-1] - r["D"]) > 1e-4: stop(f"분리 구조 {r['piece']}")
                if not r["act"] or not set(map(str, r["act"])) <= {"0", "1", "2", "3"}: stop(f"분리 화자 키 {r['piece']}")       # 분리기는 조각마다 화자 1~3(개발 cal: 1명 73 · 2명 363 · 3명 6 · 리허설에서 정확히 2명 요구가 틀렸음)
                for runs in r["act"].values():
                    if any(not (0 <= a < b <= r["n_frames"]) for a, b in runs) or any(b2 < a2 for (_, a2), (b2, _) in zip(runs, runs[1:])): stop(f"분리 활동 범위 {r['piece']}")
                i = sf.info(f"{self.d('prep')}/d/wav/{r['piece']}.wav"); mx = max(mx, abs(r["D"] - i.frames / i.samplerate))
            if mx > 1e-4: stop(f"분리 D ≠ wav 길이 {mx}")
            return {"조각": len(rows), "D − wav 최대": mx}
        return self.stage("diar", ["prep", "plan"], ["code", "hf-diar"], ["vl"], body, verify, {"rev": REV_DIAR, "샤드": "F[k::2]", "GPU": GPU, **venv})
    def asr_prep(self):
        env = {"ON_FIXED_SLOT": "1", "ON_S0ASR": "none"}
        def body():
            self.fresh("asr_prep")
            self.snap("asr_prep", "python3 /out/fx/asr_prep.py /work S2 /s/diar/ds.jsonl /s/plan/pieces.json /s/asr_prep/a && python3 -I -c \"\n"
                                  "L=open('/s/asr_prep/a/need.jsonl').read().splitlines()\nfor k in range(2): open(f'/s/asr_prep/a/need_{k}.jsonl','w').write(''.join(l+chr(10) for i,l in enumerate(L) if i%2==k))\"", env=env)
        def verify():
            A = f"{self.d('asr_prep')}/a"; need = jl(f"{A}/need.jsonl"); reuse = jl(f"{A}/reuse.jsonl") if os.path.getsize(f"{A}/reuse.jsonl") else []
            n0, n1 = (jl(f"{A}/need_{k}.jsonl") if os.path.getsize(f"{A}/need_{k}.jsonl") else [] for k in (0, 1))
            if need[0::2] != n0 or need[1::2] != n1: stop("ASR need 샤드 순서")
            ch = [(r["piece"], s) for r in need for s in r["spk"]] + [(r["piece"], int(r["spk"])) for r in reuse]
            if len(set(ch)) != len(ch): stop("ASR 대상 채널 중복")
            if set(ch) != {(p, s) for p in self.P["pieces"] for s in (0, 1)}: stop("ASR 대상 채널 ≠ 조각 × 2")
            return {"need 조각": len(need), "reuse 채널": len(reuse), **{k: v for k, v in jr(f"{A}/prep.json").items() if not isinstance(v, (list, dict))}}
        return self.stage("asr_prep", ["diar", "plan"], ["code"], ["snap"], body, verify, env)
    def asr(self):
        venv = {"OMP_NUM_THREADS": "4", "MKL_NUM_THREADS": "4"}
        def body():
            self.fresh("asr")
            sh = self.script("asr", "asr.sh", f"for k in 0 1; do python3 /work/h2/h2_asr.py /s/asr_prep/a/diar_like.json /s/asr_prep/a/need_$k.jsonl /s/asr/new_$k.jsonl /s/prep/d/wav {REV_ASR} > /s/asr/asr_$k.log 2>&1 & done; wait\n"
                                              "grep -q H2ASRDONE /s/asr/asr_0.log && grep -q H2ASRDONE /s/asr/asr_1.log || exit 3\n"
                                              "cat /s/asr_prep/a/reuse.jsonl /s/asr/new_0.jsonl /s/asr/new_1.jsonl > /s/asr/S2_asr.jsonl\n")
            self.dk.run("asr", 0, "vl", f"sh {sh}", self.mnt("asr", hf="asr"), env={**ENV0, **venv}, gpus=GPU, ipc_host=True)
            self.dk.run_many("asrcheck", [(k, "snap", f"python3 /work/h2/h2_check_asr.py /s/asr_prep/a/need_{k}.jsonl /s/asr/new_{k}.jsonl {REV_ASR} /s/prep/d/wav /s/asr/asr_{k}.log /s/asr/asrcheck_{k}.json",
                                          self.mnt("asr"), ENV0, None, 2, False) for k in (0, 1)])
        def verify():
            D = self.d("asr"); A = f"{self.d('asr_prep')}/a"
            want = {(p, s) for p in self.P["pieces"] for s in (0, 1)}; rows = jl(f"{D}/S2_asr.jsonl"); keys = [(r["piece"], int(r["spk"])) for r in rows]
            if len(set(keys)) != len(keys) or set(keys) != want: stop(f"ASR 채널 집합 {len(set(keys))} ≠ {len(want)}")
            for k in (0, 1):
                c = jr(f"{D}/asrcheck_{k}.json"); nk = sum(len(r["spk"]) for r in (jl(f"{A}/need_{k}.jsonl") if os.path.getsize(f"{A}/need_{k}.jsonl") else []))
                bad = [f for f, v in (("OK", c.get("OK") is True), ("누락", c.get("누락") == 0), ("여분", c.get("여분") == 0), ("중복", c.get("중복") == 0), ("깨진 행", c.get("깨진 행") == 0),
                                      ("revision", c.get("revision 일치") is True), ("구조 오류", c.get("구조 오류") == {}), ("chunk 상수", c.get("chunk 상수 단일") is True),
                                      ("완료 기록", (c.get("완료 기록") or {}).get("일치") is True), ("기대 채널", c.get("기대 채널") == nk == c.get("출력 채널")),
                                      ("wav 경로", c.get("wav_root(config)") == "/s/prep/d/wav")) if not v]
                if bad: stop(f"ASR 검사 {k} 실패 {bad}")
                cfg = open(f"{D}/new_{k}.jsonl.config.json", encoding="utf-8").read()
                if REV_ASR not in cfg: stop(f"ASR config rev {k}")
            return {"채널": len(rows), "빈 tokens 채널(허용)": sum(jr(f"{D}/asrcheck_{k}.json").get("tokens=[] 채널(허용)", 0) for k in (0, 1))}
        return self.stage("asr", ["asr_prep", "prep", "plan"], ["code", "hf-asr"], ["vl", "snap"], body, verify, {"rev": REV_ASR, "샤드": "need[i%2]", "GPU": GPU, **venv})
    def vap(self, name):
        q8 = name == "vap_q8"; env = {"ON_FIXED_SLOT": "1", "ON_WAV": "/s/prep/d/wav", **({"Q8": "1"} if q8 else {})}
        pre = "python3 /out/q8/vap_online_q8.py /out/fx/vap_online.py" if q8 else "python3 /out/fx/vap_online.py"
        def body():
            self.fresh(name)
            self.dk.run_many(name, [(k, "snap", f"{pre} /work /pkg S2 /s/diar/ds.jsonl /s/plan/pieces_v{k}.json /s/{name}/npz cpu > /s/{name}/run_{k}.log 2>&1",
                                     self.mnt(name), {**ENV0, **env}, None, 6, False) for k in range(8)])
        def verify():
            import numpy as np
            D = self.d(name); N = f"{D}/npz"; h = fsha(self.B.path("code/out/fx/vap_online.py")); n = 0
            for k in range(8):
                L = jr(f"{N}/_log_pieces_v{k}.json"); nk = len(jr(f"{self.d('plan')}/pieces_v{k}.json"))
                if L.get("script sha256") != h or L.get("조각") != nk or L.get("slot 미형성") != 0 or L.get("조건") != "S2": stop(f"VAP 분할 기록 {name} {k}")
                n += L["조각"]
                if q8:
                    I = jr(f"{N}/_q8_pieces_v{k}.json"); log_has(f"{D}/run_{k}.log", "VAPQ8DONE")
                    if not (I.get("Q8") is True and I.get("q8 모델 해시") == Q8_HASH and I.get("float 모델 해시") == F32_HASH and I.get("엔진") == "fbgemm" and I.get("vap_online sha256") == h
                            and I.get("감싸개 sha256") == fsha(self.B.path("code/out/q8/vap_online_q8.py"))): stop(f"경량판 identity {k}")
            if n != len(self.P["pieces"]): stop(f"VAP 분할 조각 합 {n}")
            npz = sorted(f[:-4] for f in os.listdir(N) if f.endswith(".npz")); same_set(npz, self.P["pieces"], name)
            DS = {r["piece"]: r["D"] for r in jl(f"{self.d('diar')}/ds.jsonl")}; rate = []; nan = tot = 0
            import re, soundfile as sf
            ad = open(self.B.path("code/pkg/turnjudge/vap_adapter.py"), encoding="utf-8").read(); src = open(self.B.path("code/out/fx/vap_online.py"), encoding="utf-8").read()
            m = re.search(r"^SR, FR, W, HOP, STEP, PAD = (\d+), (\d+),", ad, re.M)
            if not m or "nf = int(dur * FR) + 1" not in src or "dur = nn / SR" not in src: istop("VAP 길이 계약(adapter SR · FR · 생성식)을 동결 코드에서 찾지 못함")
            SRv, FRv = int(m.group(1)), int(m.group(2))                      # 기대 길이 = 동결 adapter 의 생성식(중앙 프레임율은 진단용)
            for p in npz:
                z = np.load(f"{N}/{p}.npz")
                if sorted(z.files) != ["p0", "p1", "ready_t", "slots"]: stop(f"VAP 키 {p}")
                a, b, rt, sl = z["p0"], z["p1"], z["ready_t"], z["slots"]
                inf = sf.info(f"{self.d('prep')}/d/wav/{p}.wav")
                if inf.samplerate != SRv: stop(f"VAP wav 표본율 {p} {inf.samplerate}")
                nf = int((inf.frames / SRv) * FRv) + 1
                if a.ndim != 1 or b.ndim != 1 or len(a) != nf or len(b) != nf or a.dtype != np.float32 or b.dtype != np.float32: stop(f"VAP 모양 · 길이(기대 {nf}) {p} {a.shape} {a.dtype}")
                if sl.shape != (2,) or sl.dtype.kind != "i" or list(map(int, sl)) != [0, 1]: stop(f"VAP slots {p}")
                if rt.shape != (1,) or rt.dtype.kind != "f" or not np.isfinite(rt).all() or float(rt[0]) != 0.0: stop(f"VAP ready_t {p}")
                for x in (a, b):
                    f = x[np.isfinite(x)]
                    if len(f) == 0 or (f < 0).any() or (f > 1).any() or np.isinf(x).any(): stop(f"VAP 값 범위 · 전부 NaN {p}")
                nan += int(np.isnan(a).sum() + np.isnan(b).sum()); tot += 2 * len(a); rate.append((p, len(a) / DS[p], len(a)))
            med = float(np.median([r for _, r, _ in rate])); off = max(abs(n_ - med * DS[p]) for p, _, n_ in rate)
            return {"npz": len(npz), "길이 계약": f"nf = int(frames/{SRv}·{FRv}) + 1 · 전 조각 일치", "프레임율 중앙(진단)": round(med, 3), "중앙 기준 최대 어긋남(진단)": round(off, 2), "NaN 프레임 / 전체": [nan, tot]}
        return self.stage(name, ["diar", "prep", "plan"], ["code"], ["snap"], body, verify, {**env, "샤드": "F[k::8]", "cpus": 6})
    def ticks(self, v):
        name = f"ticks_{v}"; env = {"ON_ARMS": ",".join(ARMS), "ON_FIXED_SLOT": "1", "ON_WAV": "/s/prep/d/wav"}
        def body():
            self.fresh(name)
            lp = self.snap(name, f"python3 /out/fx/runner_hold_v0x.py /work /pkg S2 /s/diar/ds.jsonl /s/vap_{v}/npz /s/asr/S2_asr.jsonl /s/plan/pieces.json /s/{name}/ticks.jsonl", cpus=8, env=env)
            log_has(lp, "RUNNERHOLDDONE")
        def verify():
            D = self.d(name); L = jr(f"{D}/ticks.jsonl.log.json")
            if L.get("조각") != len(self.P["pieces"]) or any(k.startswith("기술 실패") and v_ for k, v_ in L.items()) or L.get("script sha256") != fsha(self.B.path("code/out/fx/runner_hold_v0x.py")): stop(f"실행기 기록 {name}")
            DS = {r["piece"]: r["D"] for r in jl(f"{self.d('diar')}/ds.jsonl")}; pp = {}; bad = {}; n = 0
            for r in jl(f"{D}/ticks.jsonl"):
                p, pol = r["piece"], r["pol"]; pp.setdefault(p, set()).add(pol)
                if p not in DS or pol not in POLS: bad["허용 목록 밖"] = bad.get("허용 목록 밖", 0) + 1; continue
                if not num(r.get("e")) or not isinstance(r.get("ticks"), list) or not all(isinstance(q, list) and len(q) == 7 and num(q[0]) for q in r["ticks"]):
                    bad["비유한 · 형 오류 시각"] = bad.get("비유한 · 형 오류 시각", 0) + 1; continue        # 유한성 · 형을 범위 · 정렬보다 먼저
                ts = [q[0] for q in r["ticks"]]
                if not ts or any(b <= a for a, b in zip(ts, ts[1:])) or ts[0] < 0 or ts[-1] > DS[p] + 1e-6: bad["tick 시각"] = bad.get("tick 시각", 0) + 1
                for q in r["ticks"]:
                    n += 1; t, Pq, held, info, a_s, txd = q[:6]
                    if len(q) != 7: bad["tick 칸 수"] = bad.get("tick 칸 수", 0) + 1
                    if set(Pq) != set(ARMS) or not all(finite01(Pq[a]) for a in ARMS): bad["군 점수"] = bad.get("군 점수", 0) + 1
                    if not isinstance(held, bool): bad["held 형"] = bad.get("held 형", 0) + 1
                    if (a_s is not None and not num(a_s)) or (txd is not None and not num(txd)): bad["비유한 시각 칸"] = bad.get("비유한 시각 칸", 0) + 1; continue
                    if (a_s is not None and a_s > t + 1e-9) or (txd is not None and txd > t + 1e-9): bad["미래 시각"] = bad.get("미래 시각", 0) + 1
                    if not isinstance(info, list) or len(info) != 5 or info[2] not in ("현재 무음", "누적", "없음", "최근 없음") or not num(info[0]) or not (info[1] is None or num(info[1])) or not num(info[3]) or not num(info[4]): bad["보류 정보"] = bad.get("보류 정보", 0) + 1
                    if q[6] is not None and (not isinstance(q[6], list) or len(q[6]) != 6 or not all(v is None or num(v) for v in q[6])): bad["특징 칸"] = bad.get("특징 칸", 0) + 1
            if bad: stop(f"tick 구조 {name} {bad}")
            if not set(pp) <= set(self.P["pieces"]) or any(s != POLS for s in pp.values()): stop(f"실행기 tick 정책 {name}")
            return {"조각": L.get("조각"), "tick 있는 조각": len(pp), "tick 없는 조각(무기회 후보 · 보고서에서 가름)": len(self.P["pieces"]) - len(pp), "tick": n}
        return self.stage(name, ["diar", "asr", f"vap_{v}", "prep", "plan"], ["code"], ["snap"], body, verify, env)
    def onprep(self, tag, v):
        def body():
            self.fresh(tag)
            lp = self.snap(tag, f"python3 -I /cr/confirm_onprep.py build {self.P['src']} /s/ticks_{v}/ticks.jsonl /s/events/events.jsonl /s/plan/pieces.json /s/prep/d/json /s/prep/d/wav /s/{tag}/onprep.pkl", cpus=4)
            log_has(lp, "ONPREPDONE")
        def verify():
            import numpy as np
            X = pickle.load(open(f"{self.d(tag)}/onprep.pkl", "rb")); A = X[0] if isinstance(X, tuple) else X
            same_set([x["piece"] for x in A], self.P["pieces"], tag)
            EV = {}
            for e in jl(f"{self.d('events')}/events.jsonl"): EV.setdefault(e["piece"], []).append((e["t"], e["gap"], e["label"]))
            ns = 0
            for x in A:
                if [tuple(r) for r in x["refs"]] != EV.get(x["piece"], []): stop(f"onprep refs ≠ 사건 {x['piece']}")
                if not (math.isfinite(x["min"]) and x["min"] > 0) or set(x["sil"]) != POLS or x["src"] != self.P["src"]: stop(f"onprep 머리 {x['piece']}")
                for pol, L in x["sil"].items():
                    for S in L:
                        t = np.asarray(S["t"]); ns += 1
                        if t.dtype.kind != "f" or not np.isfinite(t).all() or not math.isfinite(S["e"]): stop(f"onprep 비유한 시각 {x['piece']} {pol}")      # 유한성 · 형 먼저
                        if t.ndim != 1 or (len(t) > 1 and (np.diff(t) <= 0).any()) or len(S["held"]) != len(t) or len(S["sp"]) != len(t) or len(S["ri"]) != len(t) or S["X"].shape != (len(t), 6): stop(f"onprep 배열 {x['piece']} {pol}")
                        ri = np.asarray(S["ri"])
                        if len(ri) and (ri.min() < -1 or ri.max() >= len(x["refs"])): stop(f"onprep ri 범위 {x['piece']}")
            info = jr(f"{self.d(tag)}/onprep.pkl.json")
            if info["출력 sha256"] != fsha(f"{self.d(tag)}/onprep.pkl"): stop("onprep 기록 sha")
            return {**info["통계"], "무음": ns}
        def verify_q8():
            r = verify(); r["원판 대비"] = self.q8struct(); return r
        return self.stage(tag, [f"ticks_{v}", "events", "prep", "plan"], ["code", "confirm"], ["snap"], body, verify_q8 if v == "q8" else verify)
    def q8struct(self):
        import numpy as np
        A = pickle.load(open(f"{self.d('onprep')}/onprep.pkl", "rb"))[0]; Bq = pickle.load(open(f"{self.d('onprep_q8')}/onprep.pkl", "rb"))[0]
        if [x["piece"] for x in A] != [x["piece"] for x in Bq]: stop("경량판 onprep 조각 순서")
        def be(a, b): a, b = np.ascontiguousarray(a), np.ascontiguousarray(b); return a.dtype == b.dtype and a.shape == b.shape and a.tobytes() == b.tobytes()
        n = 0
        for a, b in zip(A, Bq):
            if a["refs"] != b["refs"] or a["min"] != b["min"]: stop(f"경량판 refs/분 {a['piece']}")
            for pol in a["sil"]:
                if len(a["sil"][pol]) != len(b["sil"][pol]): stop(f"경량판 무음 수 {a['piece']}")
                for x, y in zip(a["sil"][pol], b["sil"][pol]):
                    if x["sil"] != y["sil"] or x["e"] != y["e"] or not all(be(x[k], y[k]) for k in ("t", "held", "sp", "ri")) or not be(np.isnan(x["X"]), np.isnan(y["X"])) or not be(x["X"][:, 1:], y["X"][:, 1:]): stop(f"경량판 tick 구조 · 비-VAP 열 {a['piece']} {pol}")
                    n += 1
        return {"무음": n, "계약": "tick 구조 · 비-VAP 열 1~5 바이트 동일"}
    def st_stage(self):
        def body():
            self.fresh("st"); os.makedirs(f"{self.d('st')}/user")
            self.snap("st", "python3 -I /cr/confirm_aux.py list /s/onprep/onprep.pkl /s/st/ticks.jsonl")
            sh = self.script("st", "st.sh", f"for i in $(seq 0 {NST - 1}); do OMP_NUM_THREADS=1 python3 /cr/confirm_aux.py st /cr/orig/st_ticks.py $i {NST} /s/st /s/prep/d/wav > /s/st/st_$i.log 2>&1 & done; wait\n"
                                            f"for i in $(seq 0 {NST - 1}); do grep -q STSCOREDONE /s/st/st_$i.log || exit 3; done\n"
                                            f"for i in $(seq 0 {NST - 1}); do OMP_NUM_THREADS=1 python3 /cr/confirm_aux.py stu /cr/orig/st_user.py $i {NST} /s/st /s/prep/d/wav {self.P['src']}=/s/diar/ds.jsonl > /s/st/stu_$i.log 2>&1 & done; wait\n"
                                            f"for i in $(seq 0 {NST - 1}); do grep -q STUSERDONE /s/st/stu_$i.log || exit 3; done\n")
            self.dk.run("st", 0, "st", f"sh {sh}", self.mnt("st", st=True), env={**ENV0, "OMP_NUM_THREADS": "1"}, cpus=NST)
        def verify():
            D = self.d("st"); T = {(r["src"], r["piece"]): r for r in jl(f"{D}/ticks.jsonl")}
            if {p for _, p in T} != set(self.P["pieces"]) or len(T) != len(self.P["pieces"]): stop("Smart Turn tick 목록 조각")
            out = {}
            for tag, pat in (("섞인 입력", f"{D}/score_*.jsonl"), ("사용자 턴", f"{D}/user/score_*.jsonl")):
                fs = sorted(glob.glob(pat))
                if len(fs) != NST: stop(f"Smart Turn {tag} 파일 수 {len(fs)}")
                seen = {}; nsc = 0
                for f in fs:
                    for r in jl(f):
                        k = (r["src"], r["piece"])
                        if k in seen or k not in T: stop(f"Smart Turn {tag} 조각 중복 · 목록 밖 {k}")
                        seen[k] = 1; sil = {j: len(ts) for j, ts, _ in T[k]["sil"]}
                        for j, ps in r["p"]:
                            if j not in sil or len(ps) != sil[j] or not all(finite01(x) for x in ps): stop(f"Smart Turn {tag} 점수 모양 {k} {j}")
                            nsc += sum(x is not None for x in ps)
                need = {k for k, v in T.items() if any(len(ts) for _, ts, _ in v["sil"])}       # tick 없는 조각은 점수 줄이 없을 수 있음
                if not need <= set(seen): stop(f"Smart Turn {tag} 빠진 조각 {len(need - set(seen))}")
                out[tag] = {"조각": len(seen), "점수": nsc}
            return out
        return self.stage("st", ["onprep", "diar", "prep"], ["code", "confirm", "smart-turn"], ["snap", "st"], body, verify, {"N": NST, "OMP": 1, "모델": "smart-turn-v3.2-cpu.onnx"})
    def l2dump(self):
        def body():
            self.fresh("l2dump")
            lp = self.snap("l2dump", f"cp /s/st/ticks.jsonl /s/l2dump/ticks.jsonl && python3 -I /cr/confirm_aux.py l2 /cr/orig/l2_dump.py /s/onprep/onprep.pkl /s/l2dump {self.P['src']}=/s/diar/ds.jsonl:/s/asr/S2_asr.jsonl")
        def verify():
            D = self.d("l2dump")
            if fsha(f"{D}/ticks.jsonl") != fsha(f"{self.d('st')}/ticks.jsonl"): stop("L2 tick 목록 사본")
            N = jl(f"{D}/l2/new_texts.jsonl"); ids = [r["id"] for r in N]
            if len(set(ids)) != len(ids): stop("L2 새 글 id 중복")
            return {"새 글": len(N), "수": jr(f"{D}/l2/dump.json").get("수")}
        return self.stage("l2dump", ["st", "onprep", "diar", "asr"], ["code", "confirm"], ["snap"], body, verify)
    def llm(self):
        def body():
            self.fresh("llm")
            self.dk.run("llm", 0, "llm", "nvidia-smi --query-gpu=index,uuid,name,driver_version --format=csv,noheader > /s/llm/gpu.txt && python3 -c 'import vllm, torch; print(vllm.__version__, torch.__version__, torch.version.cuda)' > /s/llm/runtime.txt && "
                        "python3 /cr/orig/base12_llm_score.py /s/l2dump/l2/new_texts.jsonl 0 1 /s/llm/l2_scores_rt.jsonl", self.mnt("llm", hf="llm"), env={**ENV0, **LLM_ENV}, gpus=LLM_GPU, ipc_host=True)   # GPU UUID · 기종 · 런타임을 산출로 결속
        def verify():
            N = [r["id"] for r in jl(f"{self.d('l2dump')}/l2/new_texts.jsonl")]
            S = jl(f"{self.d('llm')}/l2_scores_rt.jsonl") if os.path.getsize(f"{self.d('llm')}/l2_scores_rt.jsonl") else []
            if sorted(N) != sorted(r["id"] for r in S) or len(S) != len(set(r["id"] for r in S)) or any(not (isinstance(r["p"], (int, float)) and math.isfinite(r["p"]) and 0 <= r["p"] <= 1) for r in S): stop("LLM 채점 줄 · 값")
            g = open(f"{self.d('llm')}/gpu.txt", encoding="utf-8").read().strip()
            if "3090" not in g or len(g.splitlines()) != 1: stop(f"LLM GPU 기록 {g[:80]}")
            return {"새 글": len(N), "GPU": g, "런타임": open(f"{self.d('llm')}/runtime.txt", encoding="utf-8").read().strip()}
        return self.stage("llm", ["l2dump"], ["code", "confirm", "hf-llm"], ["llm"], body, verify, {**LLM_ENV, "GPU": LLM_GPU, "모델": "EXAONE-3.5-32B-Instruct-AWQ@278e4515"})
    def score(self, q8_ok):
        onq = "/s/onprep_q8/onprep.pkl" if q8_ok else "-"
        def body():
            self.fresh("score")
            lp = self.snap("score", f"python3 -I /cr/confirm_score.py /cr/frozen/policies.json /cr/frozen/models /out/fx/fdtx_v4.py /s/onprep/onprep.pkl {onq} {self.P['inv_c']} /s/st /s/l2dump/l2,/s/llm/l2_scores_rt.jsonl "
                                    f"/work/base12/scores_all.jsonl {self.P['dataset']} /s/score/confirm_counts.json", cpus=8)
        def verify():
            D = self.d("score"); C = jr(f"{D}/confirm_counts.json"); M = jr(f"{D}/confirm_counts.json.meta.json")
            keys = {p["키"] for p in jr(self.B.path("confirm/frozen/policies.json"))["정책"]}
            if set(C["policies"]) | set(M.get("미계산", {})) != keys or set(C["policies"]) & set(M.get("미계산", {})): stop("계수 정책 키 ≠ 등록표")
            if not q8_ok and set(M.get("미계산", {})) != {"F@q8"}: stop("경량판 실패인데 미계산이 F@q8 하나가 아님")
            if q8_ok and M.get("미계산"): stop(f"미계산 정책 {sorted(M['미계산'])}")
            comps = sorted(C["components"])
            for k, p in C["policies"].items():
                if sorted(p["counts"]) != comps: stop(f"계수 성분 집합 {k}")
            for k in ("F", "G", "B"):
                if k not in C["policies"]: stop(f"주 정책 계수 없음 {k}")
            return {"정책": len(C["policies"]), "성분": len(comps), "미계산": sorted(M.get("미계산", {}))}
        return self.stage("score", ["onprep", "st", "l2dump", "llm"] + (["onprep_q8"] if q8_ok else []), ["code", "confirm"], ["snap"], body, verify, {"경량판": q8_ok})
    def replay(self, q8_ok):
        """이번 실행이 저장한 LLM 점수 · 글 대응 그대로 동결 confirm_score 를 한 번 더 돌려 계수표와 바이트가 같은지 확인(계수 재생 · 구현 무결성 검사).
        새 추론이 아니다 · 판정 로직 변경 없음 · 결과(sha · 같음)는 게시 stages.json 의 이 단계 기록에 남는다."""
        onq = "/s/onprep_q8/onprep.pkl" if q8_ok else "-"
        def body():
            self.fresh("replay")
            self.snap("replay", f"python3 -I /cr/confirm_score.py /cr/frozen/policies.json /cr/frozen/models /out/fx/fdtx_v4.py /s/onprep/onprep.pkl {onq} {self.P['inv_c']} /s/st /s/l2dump/l2,/s/llm/l2_scores_rt.jsonl "
                                f"/work/base12/scores_all.jsonl {self.P['dataset']} /s/replay/confirm_counts.json", cpus=8)
        def verify():
            a, b = f"{self.d('score')}/confirm_counts.json", f"{self.d('replay')}/confirm_counts.json"
            if open(a, "rb").read() != open(b, "rb").read(): stop("저장 LLM 점수에서 계수 재생 ≠ 계수표")
            L = f"{self.d('l2dump')}/l2"
            return {"계수 재생 바이트 같음": True, "계수표 sha": fsha(a), "LLM 점수 sha": fsha(f"{self.d('llm')}/l2_scores_rt.jsonl"),
                    "새 글 sha": fsha(f"{L}/new_texts.jsonl"), "tick 대응표 sha": fsha(f"{L}/tick_text.jsonl")}
        return self.stage("replay", ["score", "onprep", "st", "l2dump", "llm"] + (["onprep_q8"] if q8_ok else []), ["code", "confirm"], ["snap"], body, verify, {"경량판": q8_ok})
    def stats(self):
        def body():
            self.fresh("stats")
            self.snap("stats", "python3 -I /cr/confirm_stats.py /s/score/confirm_counts.json /s/stats/stats_main.json && python3 -I /cr/stats_indep.py /s/score/confirm_counts.json /s/stats/stats_indep.json && "
                               "python3 -I /cr/stats_cross.py /s/stats/stats_main.json /s/stats/stats_indep.json /s/stats/stats_cross.json")
        def verify():
            x = jr(f"{self.d('stats')}/stats_cross.json")
            if x.get("통과") is not True or x.get("다른 칸") != 0 or not x.get("비교 칸"): stop("두 통계 구현이 다름")
            c = jr(f"{self.d('stats')}/stats_main.json")
            if c["입력 sha256"] != fsha(f"{self.d('score')}/confirm_counts.json"): stop("통계 입력 sha ≠ 계수표")
            return {"비교 칸": x["비교 칸"], "H1": c["H1"]["판독"], "H2": c["H2"]["판독"]}
        return self.stage("stats", ["score"], ["confirm"], ["snap"], body, verify)
    def h3(self):
        def body():
            self.fresh("h3"); lp = self.snap("h3", "python3 -I /cr/confirm_h3.py /out/fx/fdtx_v4.py /s/onprep/onprep.pkl /cr/frozen/models /cr/frozen/h3 /s/h3/h3.json", cpus=8); log_has(lp, "H3DONE")
        def verify():
            r = jr(f"{self.d('h3')}/h3.json")
            for k in H3K:
                if k not in r: stop(f"H3 산출 칸 없음 {k}")
            return {"칸": sorted(r)}
        return self.stage("h3", ["onprep"], ["code", "confirm"], ["snap"], body, verify)
    def report(self, q8_ok):
        onq, vq = ("/s/onprep_q8/onprep.pkl", "/s/vap_q8/npz") if q8_ok else ("-", "-")
        def body():
            self.fresh("report")
            lp = self.snap("report", f"python3 -I /cr/confirm_report.py /out/fx/fdtx_v4.py /s/onprep/onprep.pkl {onq} /s/vap_S2/npz {vq} /cr/frozen/models /cr/frozen/policies.json /s/report/report.json", cpus=4)
            log_has(lp, "REPORTDONE")
        def verify():
            r = jr(f"{self.d('report')}/report.json"); C = jr(f"{self.d('score')}/confirm_counts.json")["policies"]
            for k in ("F", "G", "B"):                                         # 엄격 계수표에는 '합계' 가 없다 → 성분별 계수에서 합산
                tot = sum(int(c["sa1.5"]) for c in C[k]["counts"].values())
                if r["깔때기"][k]["shift"]["ⓕ 1.5초 안 성공"] != tot: stop(f"깔때기 성공 ≠ 계수표 sa1.5 합 {k}")
            if q8_ok != ("상태" not in r["경량판 상세"]): stop("경량판 상세 상태")
            return {"깔때기 성공": {k: r["깔때기"][k]["shift"]["ⓕ 1.5초 안 성공"] for k in ("F", "G", "B")}}
        return self.stage("report", ["onprep", "vap_S2", "score"] + (["onprep_q8", "vap_q8"] if q8_ok else []), ["code", "confirm"], ["snap"], body, verify, {"경량판": q8_ok})
    # ── 사슬 ──
    def run(self):
        """plan · prep 은 호출 전에 끝나 있어야 한다. 반환 = 경량판 완료 여부."""
        self.dk.guard_idle()
        for k in IMG: self.dk.check_image(k)
        self.events(); self.diar(); self.asr_prep()
        res = {}
        def th():
            try: self.asr()
            except BaseException as e: res["e"] = e
        t = threading.Thread(target=th); t.start()
        try: self.vap("vap_S2")
        finally: t.join()
        if "e" in res: raise res["e"]
        q8 = self.aux("vap_q8", lambda: self.vap("vap_q8"))
        self.ticks("S2")
        q8 = q8 and self.aux("ticks_q8", lambda: self.ticks("q8"))
        self.onprep("onprep", "S2")
        q8 = q8 and self.aux("onprep_q8", lambda: self.onprep("onprep_q8", "q8"))
        if not q8:                                                            # 실패한 가지 뒤의 단계는 '하지 않음' 으로 고정(재개해도 같은 결과)
            for n in Q8_CHAIN:
                if n not in self.aux_fail and not os.path.exists(f"{self.W}/stages/{n}.done.json"): self.aux_fail.setdefault(n, "앞 경량판 단계 실패로 하지 않음")
        self.st_stage(); self.l2dump(); self.llm(); self.score(q8); self.replay(q8); self.stats(); self.h3(); self.report(q8)
        self.dk.guard_idle(); return q8
    # ── 게시 ──
    def done_records(self):
        out = []
        for n in ORDER:
            p = f"{self.W}/stages/{n}.done.json"
            if os.path.exists(p): out.append(jr(p))
            elif n in Q8_CHAIN and n in self.aux_fail: out.append({"단계": n, "실패": self.aux_fail[n]})
            elif n in Q8_CHAIN: out.append({"단계": n, "실패": "앞 경량판 단계 실패로 하지 않음"})
            else: stop(f"완료 기록 없음 {n}")
        return out
    def publish(self, OUT, ident, q8_ok):
        os.makedirs(OUT, exist_ok=True); paths = []
        for n in FILES[:7]: paths.append(publish_bytes(OUT, n, open(f"{self.S}/{FROM[n]}", "rb").read()))
        recs = self.done_records(); paths.append(publish_bytes(OUT, "stages.json", jbytes(recs)))
        cl = jr(f"{self.S}/stats/stats_main.json"); h3 = jr(f"{self.S}/h3/h3.json"); rp = jr(f"{self.S}/report/report.json")
        res = {"schema": "r1-confirm-result-2", **ident, "H1": cl["H1"], "H2": cl["H2"], "H3": {k: h3[k] for k in H3K},
               "가용성 깔때기": rp["깔때기"], "경량판": {"완료": q8_ok, "실패": {k: v for k, v in self.aux_fail.items()}, "상세": rp["경량판 상세"]},
               "단계": [{k: r.get(k) for k in ("단계", "초", "실패") if k in r} for r in recs], "산출 파일": FILES}
        paths.append(publish_bytes(OUT, "result.json", jbytes(res)))
        rec = {**ident, "산출": {os.path.basename(p): {"sha256": fsha(p), "size": os.path.getsize(p)} for p in paths}, "경량판 완료": q8_ok, "시각": time.strftime("%Y-%m-%dT%H:%M:%S%z")}
        cp = os.path.join(OUT, "COMPLETE.json")
        if os.path.lexists(cp): istop("COMPLETE.json 이 이미 있음 — 다시 쓰지 않음(gate 의 명시적 기술 복구)")
        paths.append(publish_bytes(OUT, "COMPLETE.json", jbytes(rec)))
        return paths

# ── 71631 전이 ──
ORDER31 = ["plan", "prep", "diar", "asr_prep", "asr", "vap_S2", "ticks_S2", "onprep31", "score31", "stats31", "report31"]
CF31 = [f"counts31_v{v}_r{r}.json" for v in range(3) for r in (1, 2)]
FILES31 = ["counts31_index.json", *CF31, "stats31.json", "report31.json", "stages.json", "result.json", "COMPLETE.json"]
SCOPE31 = {"71631-explore-rehearsal": "탐색", "71631": "확인"}          # 자료 ID ↔ part 고정(rehearse31 = 탐색 · transfer-once = 확인)
def check31_scope(dataset, part):
    if not isinstance(dataset, str) or SCOPE31.get(dataset) != part: istop(f"전이 자료 ID · part 결속 위반 {dataset!r} · {part!r}")
def check31_dataset(want, docs):
    """계수표 6개의 dataset 이 이 실행의 자료 ID 와 **정확히** 같아야 한다(장식 · 접두어 · 다른 허용 ID(71558 등) · 탐색/확인 뒤바뀜 거부)."""
    check31_scope(want, SCOPE31.get(want))
    for name, C in docs:
        if C.get("dataset") != want: stop(f"score31 계수표 dataset {C.get('dataset')!r} ≠ 실행 자료 {want!r} ({name})")
PREP31_TAGS = ("W71631LABELSDONE", "W71631AUDIODONE", "W71631CHECKDONE", "W71631EVENTS2DONE", "W71631ALIGNDONE", "PREP31DONE")
class Chain31(Chain):
    """71631 전이 한 번(리허설31 · 확인 71631-transfer-once). 앞단(분리 · ASR 준비 · ASR · VAP · tick)은 Chain 의 같은 메서드 · 같은 동결 코드 · 같은 이미지.
    prep = 71631 원본 규칙(orig31/w71631_prep.py labels → audio → check → events2 · w71631_align.py) — zip sha 를 내용 해석 전에 대조한다.
    onprep31 = 원 평가 build31(confirm_onprep31) · score31 = 판 3 × 해석 2 계수표(confirm_score31 count · 재보정 θ 는 확인 전에 동결한 frozen/recal_71631.json) ·
    stats31 = 계수표마다 confirm_stats · 독립 재구현 통계 · 교차 대조 · report31 = 게시 요약(H1/H2 판정 칸은 옮기지 않음 · 전이는 확증 가족이 아님).
    P = {dataset · part(탐색 | 확인) · split · zipsha · inv_c(컨테이너 경로) · pieces · zdir(zip 폴더 · ro) · mounts(추가 ro 마운트) · bundles(prep · onprep 묶음)}."""
    def __init__(self, W, B, run_id, P):
        check31_scope(P["dataset"], P["part"]); super().__init__(W, B, run_id, P)
    def prep31(self):
        P = self.P; Q = P["part"]; X = "/cr/orig31/w71631_prep.py"; env = {"W71631_ALLOW_CONFIRM": "1"} if Q == "확인" else {}
        ex = [(P["zdir"], "/z", "ro"), *P["mounts"]]
        def body():
            self.fresh("prep")
            self.script("prep", "stsha.py", "import sys, os, json, hashlib\nD = sys.argv[1]\n"
                                            "json.dump({f[:-4]: hashlib.sha256(open(os.path.join(D, f), 'rb').read()).hexdigest() for f in sorted(os.listdir(D))}, open(sys.argv[2], 'w'), indent=0)\n")
            sh = self.script("prep", "prep.sh", f"set -e\nexec > /s/prep/prep.log 2>&1\nO=/s/prep/d; Q={Q}; S={P['split']}; mkdir -p $O\n"
                                                f"(cd /z && sha256sum -c {P['zipsha']}) > /s/prep/zipcheck.txt\n"
                                                f"python3 -I {X} labels /z/VL_01.실내.zip $S $O $Q\npython3 -I {X} audio /z/VS_01.실내.zip $S $O $Q\n"
                                                f"python3 -I {X} check $O $Q\npython3 -I {X} events2 $O $Q\npython3 -I /cr/orig31/w71631_align.py $O $Q\n"
                                                "python3 -I /s/prep/stsha.py $O/st /s/prep/st_sha.json\nrm -rf $O/st; mv $O/mix $O/wav\necho PREP31DONE\n")
            self.snap("prep", f"sh {sh}", cpus=2, env=env, extra=ex)
        def verify():
            D = f"{self.d('prep')}/d"; F = P["pieces"]; L = open(f"{self.d('prep')}/prep.log", encoding="utf-8", errors="replace").read()
            if "Traceback" in L or any(L.count(t) != 1 for t in PREP31_TAGS): stop("prep 완료 표지 · Traceback")
            Z = [l for l in open(f"{self.d('prep')}/zipcheck.txt", encoding="utf-8").read().splitlines() if l.strip()]
            nz = len([l for l in open(self.B.path("confirm/frozen/w71631_zip.sha256"), encoding="utf-8").read().splitlines() if l.strip()])
            if len(Z) != nz or not all(l.endswith(": OK") for l in Z): istop(f"zip · 분할 sha 대조 {Z}")
            same_set(jr(f"{D}/pieces_{Q}.json"), F, "prep 조각")
            A = jr(f"{D}/audio_{Q}.json")
            if A["없음"] or sorted(A["파일"]) != sorted(F) or any(v.get("건너뜀") for v in A["파일"].values()): stop("prep 음성 변환 기록")
            for sub, ext in (("wav", "wav"), ("lab", "json")): same_set([f[:-len(ext) - 1] for f in os.listdir(f"{D}/{sub}")], F, f"prep {sub}")
            if os.path.exists(f"{D}/st") or os.path.exists(f"{D}/mix"): stop("prep st · mix 폴더가 남음")
            for p in F:
                if fsha(f"{D}/wav/{p}.wav")[:16] != A["파일"][p]["mix sha"]: stop(f"prep wav ≠ 변환 기록 {p}")
            same_set(list(jr(f"{self.d('prep')}/st_sha.json")), F, "prep st sha"); same_set(list(jr(f"{D}/intra_{Q}.json")), F, "prep intra")
            same_set([r["f"] for r in jr(f"{D}/align_{Q}.json")], F, "prep align"); same_set(list(jr(f"{D}/chcheck_{Q}.json")), F, "prep chcheck")
            ev = {}
            for r in jl(f"{D}/events_{Q}.v2.jsonl"):
                if r["piece"] not in set(F) or r["label"] not in ("shift", "hold") or r["kind"] not in ("발화 끝", "발화 안 쉼") or not (num(r["t"]) and r["t"] >= 0 and num(r["gap"]) and r["gap"] > 0): stop(f"prep 사건 값 {r['piece']}")
                ev[f"{r['kind']} · {r['label']}"] = ev.get(f"{r['kind']} · {r['label']}", 0) + 1
            return {"조각": len(F), "음성 초": round(sum(v["초"] for v in A["파일"].values()), 3), "사건 v2": dict(sorted(ev.items()))}
        return self.stage("prep", ["plan"], P["bundles"], ["snap"], body, verify, {"part": Q, "zip sha 파일": P["zipsha"], "분할": P["split"]})
    def onprep31(self):
        P = self.P
        def body():
            self.fresh("onprep31")
            lp = self.snap("onprep31", f"python3 -I /cr/confirm_onprep31.py /cr/orig31/w71631_eval.py /s/prep/d {P['part']} /s/ticks_S2/ticks.jsonl {P['inv_c']} /s/onprep31/onprep31.pkl",
                           cpus=4, env={"TMPDIR": "/tmp/r1"}, extra=P["mounts"])
            log_has(lp, "ONPREP31DONE")
        def verify():
            D = self.d("onprep31"); I = jr(f"{D}/onprep31.pkl.json")
            if I["출력 sha256"] != fsha(f"{D}/onprep31.pkl") or I["part"] != P["part"] or I["입력 sha256"]["ticks"] != fsha(f"{self.d('ticks_S2')}/ticks.jsonl"): stop("onprep31 기록")
            if I["w71631_eval"] != fsha(self.B.path("confirm/orig31/w71631_eval.py")) or I["script"] != fsha(self.B.path("confirm/confirm_onprep31.py")): stop("onprep31 코드 sha")
            V = I["판"]; main = [k for k in V if k.startswith("주")]
            if len(V) != 3 or len(main) != 1 or V[main[0]]["조각"] != len(P["pieces"]): stop(f"onprep31 판 {list(V)}")
            return V
        return self.stage("onprep31", ["ticks_S2", "prep", "plan"], P["bundles"] + ["code"], ["snap"], body, verify)
    def score31(self):
        def body():
            self.fresh("score31")
            lp = self.snap("score31", f"python3 -I /cr/confirm_score31.py count /out/fx/fdtx_v4.py /cr/frozen/policies.json /cr/frozen/models /s/onprep31/onprep31.pkl /cr/frozen/recal_71631.json "
                                      f"{self.P['dataset']} /s/score31/c", cpus=8)
            log_has(lp, "SCORE31DONE")
        def verify():
            D = f"{self.d('score31')}/c"; X = jr(f"{D}/counts31_index.json")
            if sorted(os.listdir(D)) != sorted(["counts31_index.json", *CF31]) or [r["파일"] for r in X["계수표"]] != CF31: stop("score31 산출 목록")
            if X["onprep31"] != fsha(f"{self.d('onprep31')}/onprep31.pkl") or X["recal"] != fsha(self.B.path("confirm/frozen/recal_71631.json")) or X["script"] != fsha(self.B.path("confirm/confirm_score31.py")): stop("score31 입력 · 코드 sha")
            docs = [(r["파일"], jr(f"{D}/{r['파일']}")) for r in X["계수표"]]; check31_dataset(self.P["dataset"], docs)
            for r, (_, C) in zip(X["계수표"], docs):
                if fsha(f"{D}/{r['파일']}") != r["sha256"] or C["schema"] != "r1-confirm-counts-1" or sorted(C["policies"]) != ["B", "F", "G"]: stop(f"score31 계수표 {r['파일']}")
                for k, p in C["policies"].items():
                    if sorted(p["counts"]) != sorted(C["components"]): stop(f"score31 성분 집합 {r['파일']} {k}")
            return {"계수표": len(X["계수표"]), "성분(판별)": [len(jr(f"{D}/{r['파일']}")["components"]) for r in X["계수표"][::2]]}
        return self.stage("score31", ["onprep31"], ["code", "confirm"], ["snap"], body, verify)
    def stats31(self):
        def body():
            self.fresh("stats31")
            cmd = " && ".join(f"mkdir /s/stats31/{f[:-5]} && python3 -I /cr/confirm_stats.py /s/score31/c/{f} /s/stats31/{f[:-5]}/stats_main.json && python3 -I /cr/stats_indep.py /s/score31/c/{f} /s/stats31/{f[:-5]}/stats_indep.json && "
                              f"python3 -I /cr/stats_cross.py /s/stats31/{f[:-5]}/stats_main.json /s/stats31/{f[:-5]}/stats_indep.json /s/stats31/{f[:-5]}/stats_cross.json" for f in CF31)
            self.snap("stats31", cmd)
        def verify():
            out = {}
            for f in CF31:
                d = f"{self.d('stats31')}/{f[:-5]}"; x = jr(f"{d}/stats_cross.json")
                if x.get("통과") is not True or x.get("다른 칸") != 0 or not x.get("비교 칸"): stop(f"두 통계 구현이 다름 {f}")
                if jr(f"{d}/stats_main.json")["입력 sha256"] != fsha(f"{self.d('score31')}/c/{f}"): stop(f"통계 입력 sha ≠ 계수표 {f}")
                out[f] = x["비교 칸"]
            return {"교차 대조 비교 칸": out}
        return self.stage("stats31", ["score31"], ["confirm"], ["snap"], body, verify)
    def report31(self):
        def body():
            self.fresh("report31")
            lp = self.snap("report31", f"python3 -I /cr/confirm_report31.py /s/prep/d {self.P['part']} /s/onprep31/onprep31.pkl.json /s/score31/c /s/stats31 /cr/frozen/recal_71631.json /s/report31/r")
            log_has(lp, "REPORT31DONE")
        def verify():
            R = jr(f"{self.d('report31')}/r/report31.json"); S = jr(f"{self.d('report31')}/r/stats31.json"); X = jr(f"{self.d('score31')}/c/counts31_index.json")
            if [r["파일"] for r in R["판 × 판독"]] != CF31 or sorted(S["계수표"]) != sorted(CF31): stop("report31 계수표 목록")
            for r, x in zip(R["판 × 판독"], X["계수표"]):
                for k in ("F", "G", "B"):
                    if r["정책"][k]["합계"] != x["합계"][k]: stop(f"report31 합계 ≠ 계수 index {r['파일']} {k}")
            if any(k in json.dumps(S, ensure_ascii=False) for k in ('"H1"', '"H2"')): stop("stats31 에 H1/H2 칸이 남음")
            return {"판 × 판독": len(R["판 × 판독"])}
        return self.stage("report31", ["prep", "onprep31", "score31", "stats31"], ["confirm"], ["snap"], body, verify)
    def run(self):
        """plan · prep31 은 호출 전에 끝나 있어야 한다."""
        self.dk.guard_idle()
        for k in ("snap", "vl"): self.dk.check_image(k)
        self.diar(); self.asr_prep()
        res = {}
        def th():
            try: self.asr()
            except BaseException as e: res["e"] = e
        t = threading.Thread(target=th); t.start()
        try: self.vap("vap_S2")
        finally: t.join()
        if "e" in res: raise res["e"]
        self.ticks("S2"); self.onprep31(); self.score31(); self.stats31(); self.report31()
        self.dk.guard_idle()
    def done_records(self):
        out = []
        for n in ORDER31:
            p = f"{self.W}/stages/{n}.done.json"
            if not os.path.exists(p): stop(f"완료 기록 없음 {n}")
            out.append(jr(p))
        return out
    def publish(self, OUT, ident):
        os.makedirs(OUT, exist_ok=True); paths = []
        for n in ["counts31_index.json", *CF31]: paths.append(publish_bytes(OUT, n, open(f"{self.S}/score31/c/{n}", "rb").read()))
        for n in ("stats31.json", "report31.json"): paths.append(publish_bytes(OUT, n, open(f"{self.S}/report31/r/{n}", "rb").read()))
        recs = self.done_records(); paths.append(publish_bytes(OUT, "stages.json", jbytes(recs)))
        rp = jr(f"{self.S}/report31/r/report31.json")
        res = {"schema": "r1-transfer-result-1", **ident, "범위": rp["범위"], "자료 깔때기": rp["자료 깔때기"], "재보정": rp["재보정(71631 탐색 · 확인 전 동결)"],
               "판 × 판독": rp["판 × 판독"], "단계": [{k: r.get(k) for k in ("단계", "초") if k in r} for r in recs], "산출 파일": FILES31}
        paths.append(publish_bytes(OUT, "result.json", jbytes(res)))
        rec = {**ident, "산출": {os.path.basename(p): {"sha256": fsha(p), "size": os.path.getsize(p)} for p in paths}, "시각": time.strftime("%Y-%m-%dT%H:%M:%S%z")}
        cp = os.path.join(OUT, "COMPLETE.json")
        if os.path.lexists(cp): istop("COMPLETE.json 이 이미 있음 — 다시 쓰지 않음(gate 의 명시적 기술 복구)")
        paths.append(publish_bytes(OUT, "COMPLETE.json", jbytes(rec)))
        return paths

def self_image():
    """이 실행기가 고정 진입 이미지 안에서 도는지(hostname = 컨테이너 ID 앞부분 → docker inspect)."""
    h = open("/etc/hostname").read().strip()
    r = subprocess.run(["docker", "inspect", "-f", "{{.Image}}", h], capture_output=True, text=True)
    if r.returncode != 0 or r.stdout.strip() != LAUNCH_ID: istop(f"실행기 이미지가 고정 진입 이미지가 아님 {r.stdout.strip()[:19]}")
    return LAUNCH_ID
def bundles():
    root, isha = os.environ.get("R1_ROOT"), os.environ.get("R1_INDEX_SHA")
    if not root or not isha: istop("진입점(r1launch)을 거치지 않음")
    if os.path.realpath(os.path.abspath(__file__)) != os.path.join(root, "art", "confirm_run.py"): istop("실행 파일이 ROOT/art/confirm_run.py 가 아님")
    return Bundles(root, isha)
def ident_base(B, img):
    return {"묶음 index sha256": B.index_sha, "묶음": {k: v["sha256"] for k, v in B.index["묶음"].items()}, "실행기 sha256": B.index["confirm_run.py"], "실행기 이미지": img,
            "단계 이미지": {k: v["id"] for k, v in IMG.items()}}

# ── 리허설 ──
def rehearse(W):
    img = self_image(); B = bundles()
    if os.path.lexists(W) and os.listdir(W) and not os.path.exists(f"{W}/stages"): stop("작업 폴더가 비어 있지 않은데 실행기 폴더가 아님")
    with RunLock(f"{H}/confirm_logs/r1runner.lock"):
        B.ids("rehearsal", "confirm")(); AL = jr(B.path("rehearsal/allow.json"))
        if AL.get("schema") != "r1-rehearsal-allow-2": istop("허용 목록 형식")
        F = sorted(AL["조각"]); run_id = "reh" + canon([W, B.index_sha])[:8]
        P = {"dataset": AL["자료"], "src": AL["src"], "inv_c": "/s/prep/d/inv.json", "pieces": F}
        os.makedirs(W, exist_ok=True); C = Chain(W, B, run_id, P); C.dk.guard_idle()
        C.plan("art/rehearsal/allow.json")
        def body():                                                   # 정규 경로 · sha 를 내용 해석 전에 대조한 뒤에만 사본을 만든다
            C.fresh("prep"); D = f"{C.d('prep')}/d"
            for sub, key, ext in (("wav", "wav 폴더", "wav"), ("json", "json 폴더", "json")):
                src = AL[key]
                if os.path.realpath(src) != src: istop(f"허용 폴더가 정규 경로가 아님 {src}")
                os.makedirs(f"{D}/{sub}")
                for p in F:
                    s = os.path.join(src, f"{p}.{ext}")
                    if os.path.islink(s) or os.path.realpath(s) != s or fsha(s) != AL["조각"][p][ext]: istop(f"허용 목록 위반 {p}.{ext}")
                    shutil.copyfile(s, f"{D}/{sub}/{p}.{ext}")
                    if fsha(f"{D}/{sub}/{p}.{ext}") != AL["조각"][p][ext]: istop(f"사본 sha 다름 {p}.{ext}")
            jw(f"{D}/meta.json", {p: AL["조각"][p]["meta"] for p in F}); jw(f"{D}/inv.json", [{"component": AL["조각"][p]["comp"], "file": p} for p in F]); jw(f"{D}/pieces.json", F)
            jw(f"{D}/prep.json", {"조각": len(F), "허용 목록": "art/rehearsal/allow.json"})
        def verify():
            D = f"{C.d('prep')}/d"
            for sub, ext in (("wav", "wav"), ("json", "json")):
                same_set([f[:-len(ext) - 1] for f in os.listdir(f"{D}/{sub}")], F, f"prep {sub}")
                for p in F:
                    if fsha(f"{D}/{sub}/{p}.{ext}") != AL["조각"][p][ext]: istop(f"사본 sha {p}.{ext}")
            return {"조각": len(F)}
        C.stage("prep", ["plan"], ["rehearsal"], [], body, verify)
        q8 = C.run()
        ident = {"run_id": run_id, "purpose": "rehearse-71517-cal", "dataset": P["dataset"], "조각 canon sha256": C.psha, **ident_base(B, img)}
        OUT = f"{W}/out"; C.publish(OUT, ident, q8)
        rep = compare(C, B, q8); atomic_json(f"{W}/rehearsal_compare.json", rep)
        print("REHEARSEDONE", json.dumps({k: v for k, v in rep.items() if k != "다름"}, ensure_ascii=False), flush=True)
        if not rep["통과"]: stop(f"리허설 대조 실패 {rep['다름'][:10]}")
def compare(C, B, q8):
    """기대값 대조 — 어느 항목도 빠지거나 다르면 실패. 제외 목록(exempt.json · 지금 0개) 정책은 계수 대조에서 빼되 계수표에는 있어야 한다.
    LLM 의존 정책(등록표 점수 = 'l2')은 새 추론 계수 = 기대 계수를 요구하지 않고 confirm_l2cmp 의 계수 층 대조
    (실행 정보 · 점수 층 · 같은 점수 R-old/R-new 바이트 재생 · 비LLM 계수 · 변화 추적 설명됨)를 통과해야 한다. 나머지 정책은 기대 계수와 완전 일치."""
    import numpy as np
    E = lambda x: B.path(f"rehearsal/expect/{x}"); S = C.S; bad = []; rep = {}
    def rows(p): return sorted(l for l in open(p, encoding="utf-8").read().splitlines() if l.strip())
    rep["사건"] = rows(f"{S}/events/events.jsonl") == rows(E("events.jsonl"))
    def norm_ds(r): r = dict(r); r.pop("gpu_ms", None); return r
    a = {r["piece"]: norm_ds(r) for r in jl(f"{S}/diar/ds.jsonl")}; b = {r["piece"]: norm_ds(r) for r in jl(E("ds.jsonl"))}; rep["분리(gpu_ms 제외)"] = a == b
    def norm_asr(r): r = dict(r); r["chunks"] = [[c[0]] + list(c[3:]) for c in r["chunks"]]; return r
    a = {(r["piece"], r["spk"]): norm_asr(r) for r in jl(f"{S}/asr/S2_asr.jsonl")}; b = {(r["piece"], r["spk"]): norm_asr(r) for r in jl(E("S2_asr.jsonl"))}; rep["ASR(chunk 계산 시간 칸 제외)"] = a == b
    def npz_same(x, y):
        A, Bz = np.load(x), np.load(y); return sorted(A.files) == sorted(Bz.files) and all(A[k].dtype == Bz[k].dtype and A[k].shape == Bz[k].shape and A[k].tobytes() == Bz[k].tobytes() for k in A.files)
    for v in ("S2", "q8"):
        ok = v == "S2" or q8                                          # 리허설에서는 경량판도 끝나야 통과(실패하면 아래 '경량판 완료' 와 함께 실패)
        rep[f"VAP {v} npz 같음"] = ok and all(npz_same(f"{S}/vap_{v}/npz/{p}.npz", E(f"vap_{v}/{p}.npz")) for p in C.P["pieces"])
        rep[f"tick {v} 같음"] = ok and rows(f"{S}/ticks_{v}/ticks.jsonl") == rows(E(f"ticks_{v}.jsonl"))
    rep["경량판 완료"] = q8
    ref = jr(E("counts_cal.json"))["policies"]; new = jr(f"{S}/score/confirm_counts.json")["policies"]; EX = set(jr(E("exempt.json"))["계수 대조 제외"])
    kinds = {p["키"]: p["점수"] for p in jr(B.path("confirm/frozen/policies.json"))["정책"]}
    L2K = {k for k, v in kinds.items() if v == "l2"}                  # LLM 의존 정책은 아래 계수 층 대조(confirm_l2cmp)로 · 새 추론 계수 = 기대 계수를 요구하지 않음
    rep["정책 키 같음"] = set(ref) == set(new) == set(kinds); cd = {}
    for k in sorted(set(ref) - EX - L2K):
        x, y = ref.get(k), new.get(k)
        cd[k] = x is not None and y is not None and x["counts"] == y["counts"] and x.get("lambda") == y.get("lambda") and x.get("theta") == y.get("theta")   # 엄격 스키마엔 합계 없음 · 성분별 계수 전부가 같으면 합도 같음
    rep["계수 같음(비LLM)"] = cd; rep["계수 대조 제외(있어야 함)"] = {k: k in new for k in sorted(EX)}
    L = l2_layer(C, B, q8); rep["계수 층(LLM 정책)"] = {"통과": L.get("통과") is True, "다름": L.get("다름"), "보고서 sha": L.get("보고서 sha")}
    flat = {k: v for k, v in rep.items() if isinstance(v, bool)}
    bad = [k for k, v in flat.items() if not v] + [f"계수 {k}" for k, v in cd.items() if not v] + [f"제외 정책 없음 {k}" for k, v in rep["계수 대조 제외(있어야 함)"].items() if not v]
    if not cd: bad.append("계수 대조 0건")
    if L.get("통과") is not True: bad.append(f"계수 층(LLM 정책) {(L.get('다름') or ['보고서 통과 칸 없음'])[:5]}")
    rep["다름"] = bad; rep["통과"] = not bad; return rep
def l2_layer(C, B, q8):
    """계수 층 대조를 동결 이미지 컨테이너에서 한 번 돌리고 보고서를 읽는다(대조 · 재생 · 추적은 confirm_l2cmp · 동결 confirm_score 를 그대로 부름).
    보고서는 <W>/s/cmp_l2/l2cmp.json(공개 산출 이후 · identity 밖). 컨테이너가 0 이 아닌 종료면 실행기 오류로 멈춘다."""
    onq = "/s/onprep_q8/onprep.pkl" if q8 else "-"
    C.fresh("cmp_l2")
    C.snap("cmp_l2", f"python3 -I /cr/confirm_l2cmp.py /ex /s /ld/llm.done.json /s/cmp_l2/l2cmp.json -- /cr/frozen/policies.json /cr/frozen/models /out/fx/fdtx_v4.py "
                     f"/s/onprep/onprep.pkl {onq} {C.P['inv_c']} /s/st /s/l2dump/l2,- /work/base12/scores_all.jsonl {C.P['dataset']} -", cpus=8,
           extra=[(B.path("rehearsal/expect"), "/ex", "ro"), (f"{C.W}/stages", "/ld", "ro")])
    p = f"{C.d('cmp_l2')}/l2cmp.json"; L = jr(p); L["보고서 sha"] = fsha(p); return L

def rehearse31(W):
    """71631 탐색 부분집합(성분 통째 · art/rehearsal31) 을 확인과 같은 사슬로 돌리고 개발 산출 · 시험 A 성분별 계수와 전부 대조(fail-closed)."""
    img = self_image(); B = bundles()
    if os.path.lexists(W) and os.listdir(W) and not os.path.exists(f"{W}/stages"): stop("작업 폴더가 비어 있지 않은데 실행기 폴더가 아님")
    with RunLock(f"{H}/confirm_logs/r1runner.lock"):
        B.ids("rehearsal31", "confirm")(); AL = jr(B.path("rehearsal31/allow.json"))
        if AL.get("schema") != "r1-rehearsal31-allow-1" or AL.get("part") != "탐색": istop("리허설31 허용 목록 형식")
        F = sorted(AL["조각"]); run_id = "r31" + canon([W, B.index_sha])[:8]
        P = {"dataset": "71631-explore-rehearsal", "part": "탐색", "split": "/r31/split.json", "zipsha": "/cr/frozen/w71631_zip.sha256", "inv_c": "/r31/inv.json",
             "pieces": F, "zdir": f"{H}/data_wide/71631", "mounts": [(B.path("rehearsal31"), "/r31", "ro")], "bundles": ["confirm", "rehearsal31"]}
        os.makedirs(W, exist_ok=True); C = Chain31(W, B, run_id, P); C.dk.guard_idle()
        C.plan("art/rehearsal31/allow.json"); C.prep31(); C.run()
        ident = {"run_id": run_id, "purpose": "rehearse-71631-explore", "dataset": P["dataset"], "조각 canon sha256": C.psha, **ident_base(B, img)}
        C.publish(f"{W}/out", ident)
        rep = compare31(C, B); atomic_json(f"{W}/rehearsal31_compare.json", rep)
        print("REHEARSE31DONE", json.dumps({k: v for k, v in rep.items() if k != "다름"}, ensure_ascii=False), flush=True)
        if not rep["통과"]: stop(f"리허설31 대조 실패 {rep['다름'][:10]}")
def compare31(C, B):
    import numpy as np
    E = lambda x: B.path(f"rehearsal31/expect/{x}"); S = C.S; D = f"{S}/prep/d"; F = C.P["pieces"]; rep = {}
    def rows(p): return sorted(l for l in open(p, encoding="utf-8").read().splitlines() if l.strip())
    rep["조각"] = jr(f"{D}/pieces_탐색.json") == jr(E("pieces.json"))
    LS = jr(E("lab_sha.json")); rep["라벨"] = all(fsha(f"{D}/lab/{p}.json") == LS[p] for p in F)
    rep["음성 변환 기록"] = jr(f"{D}/audio_탐색.json")["파일"] == jr(E("audio.json"))
    rep["채널 점검"] = jr(f"{D}/chcheck_탐색.json") == jr(E("chcheck.json"))
    rep["사건 v2"] = rows(f"{D}/events_탐색.v2.jsonl") == rows(E("events_v2.jsonl"))
    rep["발화 안 쉼"] = jr(f"{D}/intra_탐색.json") == jr(E("intra.json"))
    rep["정렬"] = sorted(jr(f"{D}/align_탐색.json"), key=lambda r: r["f"]) == sorted(jr(E("align.json")), key=lambda r: r["f"])
    def norm_ds(r): r = dict(r); r.pop("gpu_ms", None); return r
    rep["분리(gpu_ms 제외)"] = {r["piece"]: norm_ds(r) for r in jl(f"{S}/diar/ds.jsonl")} == {r["piece"]: norm_ds(r) for r in jl(E("ds.jsonl"))}
    def norm_asr(r): r = dict(r); r["chunks"] = [[c[0]] + list(c[3:]) for c in r["chunks"]]; return r
    rep["ASR(chunk 계산 시간 칸 제외)"] = {(r["piece"], r["spk"]): norm_asr(r) for r in jl(f"{S}/asr/S2_asr.jsonl")} == {(r["piece"], r["spk"]): norm_asr(r) for r in jl(E("S2_asr.jsonl"))}
    def npz_same(x, y):
        A, Bz = np.load(x), np.load(y); return sorted(A.files) == sorted(Bz.files) and all(A[k].dtype == Bz[k].dtype and A[k].shape == Bz[k].shape and A[k].tobytes() == Bz[k].tobytes() for k in A.files)
    rep["VAP S2 npz 같음"] = all(npz_same(f"{S}/vap_S2/npz/{p}.npz", E(f"vap_S2/{p}.npz")) for p in F)
    rep["tick S2 같음"] = rows(f"{S}/ticks_S2/ticks.jsonl") == rows(E("ticks_S2.jsonl"))
    cd = {}
    for f in CF31:                                                    # 성분별 계수는 성분 안 조각만으로 셈 → 부분집합 성분의 값 = 탐색 전체 실행(시험 A)의 같은 성분 값
        x, y = jr(E(f"counts/{f}"))["policies"], jr(f"{S}/score31/c/{f}")["policies"]
        cd[f] = all(x[k]["counts"] == y[k]["counts"] and x[k]["lambda"] == y[k]["lambda"] and x[k]["theta"] == y[k]["theta"] for k in ("F", "G", "B"))
    rep["계수 같음(성분별)"] = cd
    bad = [k for k, v in rep.items() if isinstance(v, bool) and not v] + [f"계수 {k}" for k, v in cd.items() if not v]
    rep["다름"] = bad; rep["통과"] = not bad; return rep
def load31(view, ctx, B, img, a):
    """71631-transfer-once — gate 가 모든 메타 검사를 마친 뒤 부르는 내용 로더(71558 과 같은 순서: guard_idle → inventory → plan → prep)."""
    M = ctx["manifest"]; OD = ctx["outputs"]; run_id = ctx["run_id"]; root = B.root
    if sorted(OD["files"]) != sorted(FILES31) or OD["complete"] != "COMPLETE.json": raise RuntimeError("manifest outputs ≠ 전이 실행기 산출 12개")
    W = f"{H}/confirm_work/{a.purpose}/{run_id}"; os.makedirs(W, exist_ok=True)
    inv_rel = [x["path"] for x in M["artifacts"] if x["role"] == "inventory"][0]; inv = os.path.join(root, *inv_rel.split("/"))
    pieces = sorted(r["file"] for r in jr(inv))
    P = {"dataset": "71631", "part": "확인", "split": "/cr/frozen/w71631_split.json", "zipsha": "/cr/frozen/w71631_zip.sha256", "inv_c": "/cr/frozen/inventory_71631.json",
         "pieces": pieces, "zdir": f"{H}/data_wide/71631", "mounts": [], "bundles": ["confirm"]}
    C = Chain31(W, B, run_id, P); C.dk.guard_idle()
    if fsha(inv) != fsha(B.path("confirm/frozen/inventory_71631.json")): istop("manifest inventory ≠ 동결 사본")
    if fsha(B.path("confirm/frozen/w71631_split.json")) != M["dataset"]["split_sha256"]: istop("동결 분할 sha ≠ manifest dataset.split")
    C.plan(inv_rel); C.prep31(); C.run()
    ident = {"run_id": run_id, "purpose": a.purpose, "dataset": "71631", "조각 canon sha256": C.psha, "manifest_sha256": view["manifest"]["sha256"],
             "receipt_sha256": view["receipt"]["sha256"], "sealed_sha256": view["sealed"]["sha256"], **ident_base(B, img)}
    return {"outputs": C.publish(OD["dir"], ident)}

# ── 확인 ──
CORR_PURPOSE = "71558-primary-correction-once"; CORR_DESC = "confirm/frozen/correction_71558.json"   # gate ⑭ 와 같은 값(정정 목적 · descriptor)
class Tee:
    def __init__(self, path, base): self.f = open(path, "a", encoding="utf-8"); self.base = base
    def write(self, s):
        self.base.write(s); self.f.write(s)
        if "\n" in s: self.f.flush(); os.fsync(self.f.fileno())
    def flush(self): self.base.flush(); self.f.flush()
def confirm(a):
    import importlib.util
    img = self_image(); B = bundles(); root = B.root
    GP = os.path.join(root, "art", "confirm_gate.py")
    if fsha(GP) != os.environ.get("R1_GATE_SHA"): istop("gate sha 가 진입 때 값과 다름")
    with RunLock(f"{H}/confirm_logs/r1runner.lock"):
        spec = importlib.util.spec_from_file_location("confirm_gate", GP); cg = importlib.util.module_from_spec(spec); spec.loader.exec_module(cg)
        os.makedirs(f"{H}/confirm_logs", exist_ok=True); sys.stderr = Tee(f"{H}/confirm_logs/{a.purpose}.gate.log", sys.stderr)
        def loader(view, ctx):
            if fsha(os.path.abspath(__file__)) != view["art:confirm-runner"]["sha256"]: raise RuntimeError("실행기 자기 해시 ≠ manifest confirm-runner")
            if a.purpose == "71631-transfer-once": return load31(view, ctx, B, img, a)
            if a.purpose not in ("71558-primary-once", CORR_PURPOSE): raise RuntimeError(f"목적 {a.purpose}")
            corr = a.purpose == CORR_PURPOSE                                    # 정정 목적 = 같은 71558 사슬 + prep 정정 descriptor(gate 가 부모 결속을 이미 검사)
            if corr and fsha(B.path(CORR_DESC)) != view["corr:descriptor"]["sha256"]: raise RuntimeError("정정 descriptor ≠ gate 가 검사한 사본")
            M = ctx["manifest"]; OD = ctx["outputs"]; run_id = ctx["run_id"]
            if sorted(OD["files"]) != sorted(FILES) or OD["complete"] != "COMPLETE.json": raise RuntimeError("manifest outputs ≠ 실행기 산출 10개")
            W = f"{H}/confirm_work/{a.purpose}/{run_id}"; os.makedirs(W, exist_ok=True)
            inv_rel = [x["path"] for x in M["artifacts"] if x["role"] == "inventory"][0]; inv = os.path.join(root, *inv_rel.split("/"))
            pieces = sorted(r["file"] for r in jr(inv))
            P = {"dataset": "71558", "src": "71558", "inv_c": "/cr/frozen/inventory_71558.json", "pieces": pieces}
            C = Chain(W, B, run_id, P); C.dk.guard_idle()                      # zip · 내용 접근 · 첫 자식 전에
            if fsha(inv) != fsha(B.path("confirm/frozen/inventory_71558.json")): istop("manifest inventory ≠ 동결 사본")
            C.plan(inv_rel)
            def body():
                C.fresh("prep")
                C.snap("prep", "python3 -I /cr/confirm_prep.py extract /z /cr/frozen/h3_71558_zip.sha256 /cr/frozen/h3_71558_split.json /cr/frozen/inventory_71558.json /s/prep/d"
                       + (f" --correction /cr/{CORR_DESC[len('confirm/'):]}" if corr else ""), extra=[(f"{H}/data_71558", "/z", "ro")])
            def verify():
                D = f"{C.d('prep')}/d"; same_set(jr(f"{D}/pieces.json"), pieces, "prep")
                for sub, ext in (("wav", "wav"), ("json", "json")): same_set([f[:-len(ext) - 1] for f in os.listdir(f"{D}/{sub}")], pieces, f"prep {sub}")
                pj = jr(f"{D}/prep.json")
                if corr != (pj.get("정정") is not None): stop("prep 정정 기록 유무가 목적과 다름")
                if corr and (pj["정정"]["descriptor sha256"] != fsha(B.path(CORR_DESC)) or pj["정정"]["새 헤더"][0] != 16000): stop("prep 정정 기록")
                return {k: v for k, v in pj.items() if k != "파일"}
            C.stage("prep", ["plan"], ["confirm"], ["snap"], body, verify, {"정정": CORR_DESC} if corr else None)
            q8 = C.run()
            ident = {"run_id": run_id, "purpose": a.purpose, "dataset": "71558", "조각 canon sha256": C.psha, "manifest_sha256": view["manifest"]["sha256"],
                     "receipt_sha256": view["receipt"]["sha256"], "sealed_sha256": view["sealed"]["sha256"], **ident_base(B, img)}
            return {"outputs": C.publish(OD["dir"], ident, q8)}
        ex = {"manifest": a.expect_manifest, "receipt": a.expect_receipt, "sealed": a.expect_sealed, "image": a.expect_image, "state": a.expect_state}
        r = cg.run_gate(root, a.purpose, ex, loader, resume_reason=a.resume_reason)
        print("CONFIRMRUNDONE", json.dumps({k: v for k, v in r.items() if k != "결과"}, ensure_ascii=False, default=str), flush=True)
if __name__ == "__main__":
    install_signal_handlers()
    try:
        m = sys.argv[1] if len(sys.argv) > 1 else ""
        if m == "rehearse": rehearse(sys.argv[2])
        elif m == "rehearse31": rehearse31(sys.argv[2])
        elif m == "confirm":
            import argparse
            ap = argparse.ArgumentParser(); ap.add_argument("mode"); ap.add_argument("--purpose", required=True)
            for k in ("manifest", "receipt", "sealed", "image", "state"): ap.add_argument(f"--expect-{k}", required=True)
            ap.add_argument("--resume-reason"); confirm(ap.parse_args())
        else: stop("모드?")
    except IntegrityStop as e: print("INTEGRITYSTOP", e, flush=True); sys.exit(4)
    except RunStop as e: print("RUNSTOP", e, flush=True); sys.exit(2)
