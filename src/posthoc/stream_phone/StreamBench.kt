// S2s 증분 VAP 한 단계(0.1초) ONNX 의 S24 실행 점검(개발 전용) — ONNX Runtime Android 1.20.0(Java API · CPU)
// 그래프: vap_step_first.onnx(창의 첫 단계) · vap_step_steady.onnx(이후). 상태는 앞 단계 출력 텐서를 그대로 다음 입력으로 넘긴다(복사 없음).
// 일정: 20초 창이 10초마다 시작 → 0.1초마다 활성 창 1~2개의 단계를 실행(실제 연구 창 일정과 같음).
// 모드: parity <dir> <threads> | bench <dir> <threads> <audio_sec> | rt <dir> <threads> <audio_sec> <trace.jsonl>
import ai.onnxruntime.OnnxTensor
import ai.onnxruntime.OnnxTensorLike
import ai.onnxruntime.OrtEnvironment
import ai.onnxruntime.OrtSession
import java.io.File
import java.nio.ByteBuffer
import java.nio.ByteOrder
import java.nio.FloatBuffer

const val L = 320000
const val STEP = 1600
const val NSTEP = 200
const val HOPSTEP = 100

fun f32(p: String): FloatArray { val b = ByteBuffer.wrap(File(p).readBytes()).order(ByteOrder.LITTLE_ENDIAN).asFloatBuffer(); return FloatArray(b.remaining()).also { b.get(it) } }
fun rssKb(): Long = File("/proc/self/status").readLines().firstOrNull { it.startsWith("VmRSS") }?.filter { it.isDigit() }?.toLong() ?: -1
fun q(a: DoubleArray, p: Double): Double { val s = a.sortedArray(); return s[Math.min(s.size - 1, Math.round(p * (s.size - 1)).toInt())] }

class Stepper(dir: String, threads: Int) {
    val env: OrtEnvironment = OrtEnvironment.getEnvironment()
    val first: OrtSession; val steady: OrtSession
    val names: List<String>; val stateNames: List<String>
    init {
        fun mk(p: String): OrtSession {
            val o = OrtSession.SessionOptions(); o.setIntraOpNumThreads(threads); o.setInterOpNumThreads(1)
            o.setOptimizationLevel(OrtSession.SessionOptions.OptLevel.ALL_OPT); return env.createSession(p, o)
        }
        first = mk("$dir/vap_step_first.onnx"); steady = mk("$dir/vap_step_steady.onnx")
        names = first.inputNames.toList().let { n -> listOf("a", "b") + n.filter { it != "a" && it != "b" } }
        stateNames = names.drop(2)
    }
    /** 창 시작 상태(첫 그래프 입력 모양 · 가변 축은 0). */
    fun initState(): MutableList<OnnxTensorLike> {
        val info = first.inputInfo
        return stateNames.map { n ->
            val shp = (info[n]!!.info as ai.onnxruntime.TensorInfo).shape.map { if (it < 0) 0L else it }.toLongArray()
            val sz = shp.fold(1L) { x, y -> x * y }.toInt()
            OnnxTensor.createTensor(env, FloatBuffer.allocate(sz), shp) as OnnxTensorLike
        }.toMutableList()
    }
}

class Win(val st: Stepper, val start: Int) {
    var k = 0; var state: MutableList<OnnxTensorLike> = st.initState(); var last: OrtSession.Result? = null
    /** 한 단계 실행 → (p0 5개, p1 5개). x = 두 채널 오디오(채널마다 L 길이 배열) · off = 이 창 안 표본 위치. */
    fun step(a: FloatArray, b: FloatArray, aoff: Int): Pair<FloatArray, FloatArray> {
        val ta = OnnxTensor.createTensor(st.env, FloatBuffer.wrap(a, aoff, STEP).slice(), longArrayOf(1, 1, STEP.toLong()))
        val tb = OnnxTensor.createTensor(st.env, FloatBuffer.wrap(b, aoff, STEP).slice(), longArrayOf(1, 1, STEP.toLong()))
        val feed = HashMap<String, OnnxTensorLike>(); feed["a"] = ta; feed["b"] = tb
        for ((i, n) in st.stateNames.withIndex()) feed[n] = state[i]
        val r = (if (k == 0) st.first else st.steady).run(feed)
        ta.close(); tb.close()
        if (k == 0) state.forEach { it.close() }
        last?.close(); last = r
        @Suppress("UNCHECKED_CAST")
        val p0 = (r.get("p0").get().value as FloatArray); val p1 = (r.get("p1").get().value as FloatArray)
        state = MutableList(st.stateNames.size) { r.get("n_" + st.stateNames[it]).get() as OnnxTensor }
        k += 1
        return Pair(p0, p1)
    }
    fun close() { last?.close() }
}

object StreamBench {
    @JvmStatic fun main(arg: Array<String>) {
        val dir = arg[1]; val th = arg[2].toInt()
        val x = f32("$dir/step_in.f32")  // (2 창, 2 채널, L)
        val chans = Array(2) { w -> Array(2) { c -> x.copyOfRange((w * 2 + c) * L, (w * 2 + c + 1) * L) } }
        val rss0 = rssKb(); val t0 = System.nanoTime(); val st = Stepper(dir, th); val loadMs = (System.nanoTime() - t0) / 1e6
        println("LOAD ms=$loadMs rss0_kb=$rss0 rss_kb=${rssKb()} inputs=${st.names.size}")
        when (arg[0]) {
            "parity" -> {
                val ref = f32("$dir/step_ref_w0.f32"); val w = Win(st, 0); var mx = 0.0; var eq = 0; var n = 0
                for (k in 0 until NSTEP) {
                    val (p0, p1) = w.step(chans[0][0], chans[0][1], k * STEP)
                    for (j in 0 until 5) {
                        for ((p, base) in listOf(Pair(p0, 0), Pair(p1, 1000))) {
                            val r = ref[base + k * 5 + j]; mx = Math.max(mx, Math.abs((p[j] - r).toDouble())); if (Math.round(p[j] * 1e4) == Math.round(r * 1e4)) eq++; n++
                        }
                    }
                }
                w.close(); println("PARITY threads=$th max_abs=$mx eq4=${eq.toDouble() / n} n=$n rss_kb=${rssKb()}")
            }
            "pieces" -> {
                // ②층: 묶음 조각을 실제 시간으로 공급 · 연구 창 일정(20초 창 · 10초마다 시작 · 첫 창 전부 · 이후 창 뒤 10초 보관)
                // 입력 = bundle_in.f32(조각마다 a 전체 · b 전체) · bundle_n.txt(조각별 표본 수) · 음성 끝 뒤 0 채움 단계는 실행하지 않음(인과 · 끝 프레임은 정책이 쓰지 않음)
                // 시간: avail(g) = 조각 시작 + min((g+1)·1600, n)/16000 · svc 는 창 생성 포함 · 출력 = out_<i>.f32(p0 nf 개 · p1 nf 개) · pieces_trace.jsonl
                // 선택 인자(D칸): [접두어=bundle] [일정=0|1] [꼬리표=''] — 일정 1 이면 단계 g 를 <접두어>_sched.txt 의 r_g(조각 시작 기준 초) 전에는 계산하지 않는다(마스크 준비 전 사용 금지).
                val pre = if (arg.size > 3) arg[3] else "bundle"; val useSched = arg.size > 4 && arg[4] == "1"; val tag = if (arg.size > 5) arg[5] else ""
                val ns = File("$dir/${pre}_n.txt").readLines().filter { it.isNotBlank() }.map { it.trim().toInt() }
                val sched = if (useSched) File("$dir/${pre}_sched.txt").readLines().filter { it.isNotBlank() }.map { l -> l.trim().split(" ").map { it.toDouble() } } else null
                if (sched != null && sched.size != ns.size) throw IllegalStateException("sched 조각 수 ${sched.size} != ${ns.size}")
                val raf = java.io.RandomAccessFile("$dir/${pre}_in.f32", "r"); val tw = File("$dir/pieces_trace$tag.jsonl").printWriter(); var off = 0L
                for ((pi, n) in ns.withIndex()) {
                    fun rd(cnt: Int): FloatArray { val bb = ByteArray(cnt * 4); raf.seek(off * 4); raf.readFully(bb); off += cnt; val fb = ByteBuffer.wrap(bb).order(ByteOrder.LITTLE_ENDIAN).asFloatBuffer(); return FloatArray(cnt).also { fb.get(it) } }
                    val a0 = rd(n); val b0 = rd(n); val nsteps = (n + STEP - 1) / STEP
                    val a = a0.copyOf(nsteps * STEP + STEP); val b = b0.copyOf(nsteps * STEP + STEP)
                    val dur = n / 16000.0; val nf = (dur * 50).toInt() + 1
                    val starts = ArrayList<Int>(); starts.add(0); var s = 100; while (s <= Math.max(100.0, (dur - 10.0) * 10 + 1e-6)) { starts.add(s); s += 100 }
                    val p0 = FloatArray(nf) { Float.NaN }; val p1 = FloatArray(nf) { Float.NaN }
                    val wins = HashMap<Int, Win>(); val T0 = System.nanoTime() + 300_000_000L
                    for (g in 0 until nsteps) {
                        if (sched != null && sched[pi].size != nsteps) throw IllegalStateException("sched 조각 $pi 단계 ${sched[pi].size} != $nsteps")
                        val avail = if (sched != null) T0 + Math.round(sched[pi][g] * 1e9) else T0 + (Math.min((g + 1L) * STEP, n.toLong()) * 1_000_000_000L) / 16000L
                        while (System.nanoTime() < avail) { val d = (avail - System.nanoTime()) / 1_000_000L; if (d > 1) Thread.sleep(d - 1) }
                        val t1 = System.nanoTime(); var nw = 0; var initNs = 0L
                        for (st0 in starts) {
                            if (g < st0 || g >= st0 + NSTEP) continue
                            val w = wins.getOrPut(st0) { val ti = System.nanoTime(); val ww = Win(st, st0); initNs += System.nanoTime() - ti; ww }; val (q0, q1) = w.step(a, b, g * STEP); nw++
                            val lk = (g - st0) * 5
                            for (j in 0 until 5) { val loc = lk + j; if (st0 == 0 || loc >= 500) { val f = st0 * 5 + loc; if (f < nf) { p0[f] = q0[j]; p1[f] = q1[j] } } }
                            if (w.k == NSTEP) { w.close(); wins.remove(st0) }
                        }
                        val t2 = System.nanoTime()
                        tw.println("{\"p\":$pi,\"g\":$g,\"avail_ms\":${"%.3f".format((avail - T0) / 1e6)},\"start_ms\":${"%.3f".format((t1 - T0) / 1e6)},\"done_ms\":${"%.3f".format((t2 - T0) / 1e6)},\"svc_ms\":${"%.3f".format((t2 - t1) / 1e6)},\"init_ms\":${"%.3f".format(initNs / 1e6)},\"nwin\":$nw}")
                    }
                    wins.values.forEach { it.close() }
                    val ob = ByteBuffer.allocate(nf * 8).order(ByteOrder.LITTLE_ENDIAN); ob.asFloatBuffer().put(p0).put(p1); File("$dir/out$tag" + "_$pi.f32").writeBytes(ob.array())
                    println("PIECE $pi n=$n steps=$nsteps nf=$nf windows=${starts.size} rss_kb=${rssKb()}")
                }
                tw.close(); raf.close(); println("PIECESDONE")
            }
            "bench", "rt" -> {
                val sec = arg[3].toInt(); val G = sec * 10; val rt = arg[0] == "rt"
                val out = if (rt) File(arg[4]).printWriter() else null
                val wins = HashMap<Int, Win>(); val tot = DoubleArray(G); val lat = DoubleArray(G); var maxQ = 0; var peakRss = 0L
                // 오디오: 40초(창 두 개 분량)를 이어 반복 · 창 s 는 전역 단계 s*100 에서 시작
                fun src(c: Int, g: Int): Pair<FloatArray, Int> { val sIdx = (g / NSTEP) % 2; return Pair(chans[sIdx][c], (g % NSTEP) * STEP) }
                val T0 = System.nanoTime() + 200_000_000L
                for (g in 0 until G) {
                    val avail = T0 + (g + 1) * 100_000_000L  // 이 0.1초 덩어리의 마지막 표본이 들어온 시각
                    if (rt) { while (System.nanoTime() < avail) { val d = (avail - System.nanoTime()) / 1_000_000L; if (d > 1) Thread.sleep(d - 1) } }
                    if (g % HOPSTEP == 0) wins[g] = Win(st, g)
                    val s = System.nanoTime()
                    val it = wins.entries.iterator()
                    while (it.hasNext()) {
                        val (start, w) = it.next(); val lg = g - start
                        // 창 안 오디오는 창 시작부터 이어지는 전역 오디오
                        val ga = (start + lg); val (aa, ao) = src(0, ga); val (bb, _) = src(1, ga)
                        w.step(aa, bb, ao)
                        if (w.k == NSTEP) { w.close(); it.remove() }
                    }
                    val e = System.nanoTime(); tot[g] = (e - s) / 1e6; lat[g] = (e - avail) / 1e6
                    if (rt) { val behind = ((e - avail) / 100_000_000L).toInt(); if (behind > maxQ) maxQ = behind }
                    if (g % 50 == 0) peakRss = Math.max(peakRss, rssKb())
                    out?.println("{\"g\":$g,\"svc_ms\":${"%.3f".format(tot[g])},\"lat_ms\":${"%.3f".format(lat[g])},\"nwin\":${wins.size}}")
                }
                out?.close(); wins.values.forEach { it.close() }
                val sum = tot.sum(); val rho = sum / (G * 100.0)
                val steady = tot.copyOfRange(Math.min(200, G - 1), G)
                println("${arg[0].uppercase()} threads=$th audio_s=$sec rho=${"%.4f".format(rho)} svc_p50=${"%.2f".format(q(tot, .5))} p95=${"%.2f".format(q(tot, .95))} p99=${"%.2f".format(q(tot, .99))} max=${"%.2f".format(tot.max())} steady_p50=${"%.2f".format(q(steady, .5))}" +
                        (if (rt) " lat_p50=${"%.2f".format(q(lat, .5))} lat_p95=${"%.2f".format(q(lat, .95))} lat_p99=${"%.2f".format(q(lat, .99))} lat_max=${"%.2f".format(lat.max())} miss100=${lat.count { it > 100.0 }} max_behind_steps=$maxQ" else "") +
                        " peak_rss_kb=$peakRss")
            }
        }
    }
}
