// PathRun — P1 폰 판단 경로 통합 실행기(개발 71517 · S24 · dalvikvm · ORT Android 1.20.0 CPU).
// 한 프로세스 · 한 스레드(표본 스레드 1개 별도): 증분 VAP(인과 일정) + 관측 상태(state.py · 고정 slot) + 글 상태(features.TextState) + T8′ v2 + 보류 신호(hold_energy)
//   + 동결 F(E3_F8[k=1,m=0.7] · F.json) + 시간 규칙[1, 0.7] + 첫 응답(cont35 · θ 0.27994). 원 runner_hold_v0x.py 의 cont35 경로와 같은 논리.
// 외부 입력(기록된 서버 관측 · 그 기록상 가용 시각에만 반영): 화자 act · commit 일정 · ASR 청크(가용 = max(e, 마스크 준비(e), 앞 청크) 논리 일정 · 통신 0).
// 모드: path <dir> <threads> <reps> <tag> [vaponly]   (vaponly = 같은 일정의 VAP 단계만 · tick 처리 없음)
//       idle <dir> <sec> <tag>                         (대기 기준선 · 표본 스레드만)
//       t8check <dir>                                   (T8 이식판 점검: t8_ref.jsonl 최대 차)
// 산출: trace<tag>_r<rep>.jsonl(step · tick 줄 · 조각 끝에 한 번에 씀) · out<tag>_r<rep>_<i>.f32(VAP 출력) · sampler<tag>.jsonl(1초 표본) · 화면 요약.
import ai.onnxruntime.OnnxTensor
import ai.onnxruntime.OnnxTensorLike
import ai.onnxruntime.OrtEnvironment
import ai.onnxruntime.OrtSession
import java.io.BufferedInputStream
import java.io.DataInputStream
import java.io.File
import java.io.FileInputStream
import java.math.BigDecimal
import java.math.RoundingMode
import java.nio.ByteBuffer
import java.nio.ByteOrder
import java.nio.FloatBuffer

const val STEP = 1600
const val NSTEP = 200

// ── 최소 JSON 해석기(X1Eval 과 같음) ──
class Json(private val s: String) {
    private var i = 0
    fun parse(): Any? { ws(); val v = value(); ws(); return v }
    private fun ws() { while (i < s.length && s[i].isWhitespace()) i++ }
    private fun value(): Any? {
        ws()
        return when (s[i]) {
            '{' -> obj(); '[' -> arr(); '"' -> str()
            't' -> { i += 4; true }; 'f' -> { i += 5; false }; 'n' -> { i += 4; null }
            else -> num()
        }
    }
    private fun obj(): Map<String, Any?> {
        val m = LinkedHashMap<String, Any?>(); i++; ws()
        if (s[i] == '}') { i++; return m }
        while (true) { ws(); val k = str(); ws(); i++; m[k] = value(); ws(); if (s[i] == ',') { i++; continue }; i++; return m }
    }
    private fun arr(): List<Any?> {
        val a = ArrayList<Any?>(); i++; ws()
        if (s[i] == ']') { i++; return a }
        while (true) { a.add(value()); ws(); if (s[i] == ',') { i++; continue }; i++; return a }
    }
    private fun str(): String {
        val b = StringBuilder(); i++
        while (true) {
            val c = s[i++]
            if (c == '"') return b.toString()
            if (c == '\\') {
                when (val e = s[i++]) {
                    'n' -> b.append('\n'); 't' -> b.append('\t'); 'r' -> b.append('\r'); 'b' -> b.append('\b'); 'f' -> b.append('\u000c')
                    'u' -> { b.append(s.substring(i, i + 4).toInt(16).toChar()); i += 4 }
                    else -> b.append(e)
                }
            } else b.append(c)
        }
    }
    private fun num(): Double { val st = i; while (i < s.length && (s[i].isDigit() || s[i] in "+-.eE")) i++; return s.substring(st, i).toDouble() }
}
@Suppress("UNCHECKED_CAST") fun Any?.o() = this as Map<String, Any?>
@Suppress("UNCHECKED_CAST") fun Any?.a() = this as List<Any?>
fun hx(x: Any?): Double = when (val t = x as String) { "nan" -> Double.NaN; "inf" -> Double.POSITIVE_INFINITY; "-inf" -> Double.NEGATIVE_INFINITY; else -> java.lang.Double.parseDouble(t) }
fun Any?.num() = (this as Double)
fun Any?.int() = (this as Double).toInt()

// ── numpy 와 같은 합(pairwise · 8 누산 · 블록 128) ──
fun pwSum(a: DoubleArray, lo: Int, n: Int): Double {
    if (n < 8) { var r = 0.0; for (i in 0 until n) r += a[lo + i]; return r }
    if (n <= 128) {
        val r = DoubleArray(8) { a[lo + it] }; var i = 8
        while (i < n - (n % 8)) { for (k in 0 until 8) r[k] += a[lo + i + k]; i += 8 }
        var res = ((r[0] + r[1]) + (r[2] + r[3])) + ((r[4] + r[5]) + (r[6] + r[7]))
        while (i < n) { res += a[lo + i]; i++ }
        return res
    }
    var n2 = n / 2; n2 -= n2 % 8
    return pwSum(a, lo, n2) + pwSum(a, lo + n2, n - n2)
}
fun npMean(a: DoubleArray, lo: Int, n: Int) = pwSum(a, lo, n) / n
fun npMedian(v: DoubleArray): Double { val s = v.sortedArray(); val n = s.size; return if (n % 2 == 1) s[n / 2] else (s[n / 2 - 1] + s[n / 2]) / 2.0 }
fun round6(x: Double): Double = BigDecimal(x).setScale(6, RoundingMode.HALF_EVEN).toDouble()
fun round4(x: Double): Double = BigDecimal(x).setScale(4, RoundingMode.HALF_EVEN).toDouble()
fun logitS(s: Double): Double { val p = Math.min(Math.max(s, 1e-4), 1 - 1e-4); return Math.log(p / (1 - p)) }

// ── state.py(Commit · Observed fixed=True) ──
class Commit(val ce: DoubleArray, frames: IntArray) {
    val cum = IntArray(frames.size).also { var s = 0; for (i in frames.indices) { s += frames[i]; it[i] = s } }
    val n = cum.last()
    fun timeOf(i: Int): Double { var lo = 0; var hi = cum.size; while (lo < hi) { val m = (lo + hi) / 2; if (cum[m] <= i) lo = m + 1 else hi = m }; return ce[Math.min(lo, ce.size - 1)] }
    fun C(t: Double): Double { val x = t + 1e-12; var lo = 0; var hi = ce.size; while (lo < hi) { val m = (lo + hi) / 2; if (ce[m] <= x) lo = m + 1 else hi = m }; return (if (lo > 0) cum[lo - 1] else 0) * 0.01 }
    fun readyTime(v: Double): Double { val i = Math.ceil((v + 0.05) / 0.01 - 1e-9).toInt() - 1; if (i < 0) return 0.0; if (i >= n) return ce.last(); return timeOf(i) }
}
class SilI(val e: Double, val ae: Double, val end: Double?, val eo: Double?)
class Observed(act: Map<Int, BooleanArray>, val cm: Commit) {
    val slots = intArrayOf(0, 1); val readyT = 0.0; val sil = ArrayList<SilI>(); val ends = ArrayList<Triple<Double, Double, Int>>()
    init {
        val n = cm.n; val uni = BooleanArray(n)
        for (a in act.values) for (i in 0 until n) if (a[i]) uni[i] = true
        var i = uni.indexOfFirst { it }
        if (i >= 0) while (i < n) {
            if (uni[i]) { i++; continue }
            var j = i; while (j < n && !uni[j]) j++
            sil.add(SilI(i * 0.01, cm.timeOf(i), if (j < n) j * 0.01 else null, if (j < n) cm.timeOf(j) else null)); i = j
        }
        for (c in slots) {
            val a = act[c] ?: BooleanArray(n)
            for (s in 0..n) { val prev = if (s > 0 && a[s - 1]) 1 else 0; val nx = if (s < n && a[s]) 1 else 0; if (nx - prev == -1 && s < n) ends.add(Triple(cm.timeOf(s), s * 0.01, c)) }
        }
        ends.sortWith(compareBy<Triple<Double, Double, Int>>({ it.first }, { it.second }, { it.third }))
    }
    fun cur(t: Double): Int {
        var bestE = 0.0; var bestC = -1
        for ((known, end, c) in ends) { if (known > t + 1e-12) break; if (bestC < 0 || end >= bestE) { bestE = end; bestC = c } }
        return if (bestC >= 0) bestC else slots[0]
    }
}

// ── features.TextState ──
val TAGRE = Regex("<[^<>\\s]+>")
val CLEANRE = java.util.regex.Pattern.compile("[^\\w\\s]")   // Android(ICU) 정규식은 \w · \s 가 기본 유니코드(UNICODE_CHARACTER_CLASS 미지원)
fun cleanTxt(s: String) = CLEANRE.matcher(s).replaceAll("").trim()
class Tok(val cum: Int, val pc: String, val pr: Double)
class Word(var a: Double, var b: Double, var txt: String, val pr: ArrayList<Double>, var done: Double)
class TextState {
    private val q = ArrayList<Triple<Double, Double, List<Tok>>>(); private var qi = 0; val W = ArrayList<Word>(); var lastE: Double? = null
    fun feed(e: Double, done: Double, toks: List<Tok>) { if (q.isNotEmpty() && done < q.last().second) throw IllegalStateException("done 단조"); q.add(Triple(e, done, toks)) }
    private fun advance(t: Double) {
        while (qi < q.size && q[qi].second <= t) {
            val (e, done, toks) = q[qi]; qi++
            for (tk in toks) {
                val st = tk.pc.trimStart('▁')
                if (TAGRE.matches(st)) continue
                val tt = Math.min((tk.cum + 1) * 0.08, e)
                if (tk.pc.startsWith("▁") || W.isEmpty()) W.add(Word(tt, tt, st, arrayListOf(tk.pr), done))
                else { val w = W.last(); w.b = tt; w.txt += tk.pc; w.pr.add(tk.pr); w.done = Math.max(w.done, done) }
            }
            lastE = e
        }
        var k = 0; while (k < W.size - 1 && W[k].b < t - 20.0) k++
        if (k > 0) W.subList(0, k).clear()
    }
    fun query(t: Double): Pair<String, DoubleArray> {
        advance(t)
        val w = W.filter { it.b >= t - 20.0 && it.txt.isNotEmpty() }
        val txt = cleanTxt(w.takeLast(8).joinToString(" ") { it.txt })
        val conf = if (w.isNotEmpty()) { val l3 = w.takeLast(3); val m = DoubleArray(l3.size) { val p = l3[it].pr.toDoubleArray(); npMean(p, 0, p.size) }; npMean(m, 0, m.size) } else 0.0
        val age = if (w.isNotEmpty()) t - w.last().b else 20.0
        val proc = if (lastE != null) t - lastE!! else 20.0
        return Pair(txt, doubleArrayOf(round6(conf), round6(age), round6(Math.log1p(w.size.toDouble())), round6(proc)))
    }
}

// ── hold_energy ──
fun loF(v: Double) = Math.ceil(v / 0.01 - 1e-9).toInt()
fun hiF(v: Double) = Math.floor(v / 0.01 + 1e-9).toInt()
class Rms(val x: FloatArray) {
    val nfr = x.size / 160; val r = DoubleArray(nfr); var have = 0; private val buf = DoubleArray(160)
    fun upTo(m: Int) { while (have < Math.min(m, nfr)) { for (k in 0 until 160) { val v = x[have * 160 + k].toDouble(); buf[k] = v * v }; r[have] = Math.max(Math.sqrt(npMean(buf, 0, 160)), 1e-6); have++ } }
}
fun holdSig(R: Rms, Ct: Double, sil: List<SilI>, t: Double, e: Double): Boolean {
    val C = Ct - 0.05; val lo = loF(t - 0.15); R.upTo(hiF(t)); val hi = Math.min(hiF(t), R.nfr)
    if (lo < 0 || hi <= lo) return false
    val recent = 20 * Math.log10(npMean(R.r, lo, hi - lo))
    val a0 = loF(e); val a1 = Math.min(hiF(C), R.nfr)
    val base: Double
    if (a1 - a0 >= 10) base = npMedian(DoubleArray(a1 - a0) { 20 * Math.log10(R.r[a0 + it]) })
    else {
        val fr = ArrayList<Double>()
        for (s in sil) { if (s.e >= C) break; val b0 = loF(s.e); val b1 = Math.min(hiF(Math.min(C, s.end ?: C)), R.nfr); for (k in b0 until b1) fr.add(20 * Math.log10(R.r[k])) }
        if (fr.isEmpty()) return false
        base = npMedian(fr.toDoubleArray())
    }
    if (!(recent.isFinite() && base.isFinite())) throw IllegalStateException("비유한 에너지")
    return recent - base > 10.0
}

// ── T8′ v2 이식판(T8Bench 와 같음) ──
class T8(path: String) {
    val vocab: HashMap<String, Int>; val idf: DoubleArray; val coef: DoubleArray; val b0: Double
    private fun isWs(c: Int) = Character.isWhitespace(c) || c == 0xA0 || c == 0x2007 || c == 0x202F || c == 0x85
    private fun collapse(t: String): IntArray {
        val a = t.codePoints().toArray(); val o = IntArray(a.size); var k = 0; var i = 0
        while (i < a.size) { if (isWs(a[i])) { var j = i; while (j < a.size && isWs(a[j])) j++; o[k++] = if (j - i >= 2) 0x20 else a[i]; i = j } else o[k++] = a[i++] }
        return o.copyOf(k)
    }
    init {
        DataInputStream(BufferedInputStream(FileInputStream(path), 1 shl 16)).use { d ->
            val mg = ByteArray(4); d.readFully(mg); require(String(mg, Charsets.US_ASCII) == "T8B1")
            val n = d.readInt(); b0 = d.readDouble(); vocab = HashMap(n * 2); idf = DoubleArray(n); coef = DoubleArray(n)
            for (j in 0 until n) { val b = ByteArray(d.readShort().toInt()); d.readFully(b); vocab[String(b, Charsets.UTF_8)] = j; idf[j] = d.readDouble(); coef[j] = d.readDouble() }
        }
    }
    fun score(text: String): Double {
        if (text.isEmpty()) return 0.0
        val cp = collapse(text.lowercase()); val cnt = HashMap<Int, Int>()
        for (n in 2..4) { if (n > cp.size) break; for (i in 0..cp.size - n) { val j = vocab[String(cp, i, n)] ?: continue; cnt[j] = (cnt[j] ?: 0) + 1 } }
        var nn = 0.0; var dot = 0.0
        for ((j, c) in cnt) { val w = (1.0 + Math.log(c.toDouble())) * idf[j]; nn += w * w; dot += w * coef[j] }
        val z = b0 + (if (nn > 0) dot / Math.sqrt(nn) else 0.0)
        var p = 1.0 / (1.0 + Math.exp(-z)); p = Math.min(Math.max(p, 1e-4), 1 - 1e-4); return Math.log(p / (1 - p))
    }
}

// ── 동결 F(X1Eval FModel · 잎 합 seq) ──
class FModel(j: Map<String, Any?>) {
    val pos = j["pos"].int(); val nLeaves = j["n_leaves"].int()
    val leaf: IntArray; val f: IntArray; val thr: DoubleArray; val mar: DoubleArray; val nanL: BooleanArray; val L: IntArray; val R: IntArray; val lp: Array<DoubleArray>
    init {
        val N = j["nodes"].a(); val n = N.size
        leaf = IntArray(n) { -1 }; f = IntArray(n); thr = DoubleArray(n); mar = DoubleArray(n); nanL = BooleanArray(n); L = IntArray(n); R = IntArray(n)
        for ((k, x) in N.withIndex()) { val d = x.o(); if (d.containsKey("leaf")) { leaf[k] = d["leaf"].int(); continue }; f[k] = d["f"].int(); thr[k] = hx(d["thr"]); mar[k] = hx(d["mar"]); nanL[k] = d["nanL"] as Boolean; L[k] = d["L"].int(); R[k] = d["R"].int() }
        lp = j["leaf_probs"].a().map { r -> r.a().map { hx(it) }.toDoubleArray() }.toTypedArray()
    }
    private val sI = IntArray(4096); private val sW = DoubleArray(4096); val w = DoubleArray(nLeaves)
    fun mu(v: Double, t: Double, m: Double, nl: Boolean): Double {
        if (v.isNaN()) return if (nl) 1.0 else 0.0
        if (m < 1e-12) return if (v <= t) 1.0 else 0.0
        val z = (v - t) / m
        return if (z <= -1.0) 1.0 else if (z <= 0.0) 1.0 - 0.5 * (z + 1.0) * (z + 1.0) else if (z < 1.0) 0.5 * (z - 1.0) * (z - 1.0) else 0.0
    }
    fun prob(x: DoubleArray): Double {
        var sp: Int; sI[0] = 0; sW[0] = 1.0; sp = 1
        while (sp > 0) { sp--; val i = sI[sp]; val wt = sW[sp]; if (leaf[i] >= 0) { w[leaf[i]] = wt; continue }; val m = mu(x[f[i]], thr[i], mar[i], nanL[i]); sI[sp] = R[i]; sW[sp] = wt * (1.0 - m); sp++; sI[sp] = L[i]; sW[sp] = wt * m; sp++ }
        var p0 = 0.0; var p1 = 0.0; for (l in 0 until nLeaves) { p0 += w[l] * lp[l][0]; p1 += w[l] * lp[l][1] }
        val s = p0 + p1; val ps = if (pos == 1) p1 else p0; return if (s > 1e-15) ps / s else ps
    }
}

// ── 증분 VAP 한 단계(StreamBench 와 같음) ──
class Stepper(dir: String, threads: Int) {
    val env: OrtEnvironment = OrtEnvironment.getEnvironment(); val first: OrtSession; val steady: OrtSession; val stateNames: List<String>
    init {
        fun mk(p: String): OrtSession { val o = OrtSession.SessionOptions(); o.setIntraOpNumThreads(threads); o.setInterOpNumThreads(1); o.setOptimizationLevel(OrtSession.SessionOptions.OptLevel.ALL_OPT); return env.createSession(p, o) }
        first = mk("$dir/vap_step_first.onnx"); steady = mk("$dir/vap_step_steady.onnx"); stateNames = first.inputNames.toList().filter { it != "a" && it != "b" }
    }
    fun initState(): MutableList<OnnxTensorLike> {
        val info = first.inputInfo
        return stateNames.map { n -> val shp = (info[n]!!.info as ai.onnxruntime.TensorInfo).shape.map { if (it < 0) 0L else it }.toLongArray(); val sz = shp.fold(1L) { x, y -> x * y }.toInt(); OnnxTensor.createTensor(env, FloatBuffer.allocate(sz), shp) as OnnxTensorLike }.toMutableList()
    }
}
class Win(val st: Stepper) {
    var k = 0; var state: MutableList<OnnxTensorLike> = st.initState(); var last: OrtSession.Result? = null
    fun step(a: FloatArray, b: FloatArray, aoff: Int): Pair<FloatArray, FloatArray> {
        val ta = OnnxTensor.createTensor(st.env, FloatBuffer.wrap(a, aoff, STEP).slice(), longArrayOf(1, 1, STEP.toLong()))
        val tb = OnnxTensor.createTensor(st.env, FloatBuffer.wrap(b, aoff, STEP).slice(), longArrayOf(1, 1, STEP.toLong()))
        val feed = HashMap<String, OnnxTensorLike>(); feed["a"] = ta; feed["b"] = tb
        for ((i, n) in st.stateNames.withIndex()) feed[n] = state[i]
        val r = (if (k == 0) st.first else st.steady).run(feed); ta.close(); tb.close()
        if (k == 0) state.forEach { it.close() }
        last?.close(); last = r
        val p0 = (r.get("p0").get().value as FloatArray); val p1 = (r.get("p1").get().value as FloatArray)
        state = MutableList(st.stateNames.size) { r.get("n_" + st.stateNames[it]).get() as OnnxTensor }; k += 1
        return Pair(p0, p1)
    }
    fun close() { last?.close() }
}

fun rssKb(): Long = File("/proc/self/status").readLines().firstOrNull { it.startsWith("VmRSS") }?.filter { it.isDigit() }?.toLong() ?: -1
fun f32at(raf: java.io.RandomAccessFile, off: Long, cnt: Int): FloatArray { val bb = ByteArray(cnt * 4); raf.seek(off * 4); raf.readFully(bb); val fb = ByteBuffer.wrap(bb).order(ByteOrder.LITTLE_ENDIAN).asFloatBuffer(); return FloatArray(cnt).also { fb.get(it) } }
fun d(x: Double) = if (x.isFinite()) x.toString() else "null"
fun ms(ns: Long) = "%.3f".format(ns / 1e6)

// ── 표본 스레드(RSS 1초 · dumpsys battery / thermalservice 5초 · 셸 권한으로 /sys 배터리 · 열 노드는 읽을 수 없음) ──
class Sampler(path: String) : Thread() {
    @Volatile var run = true; @Volatile var phase = "start"; private val w = File(path).printWriter(); val t0 = System.nanoTime()
    private fun sh(c: String): List<String> = try { val p = ProcessBuilder("sh", "-c", c).redirectErrorStream(true).start(); val o = p.inputStream.bufferedReader().readLines(); p.waitFor(); o } catch (e: Exception) { listOf("ERR " + e) }
    private fun js(x: String) = "\"" + x.replace("\\", "\\\\").replace("\"", "\\\"") + "\""
    override fun run() {
        var n = 0
        while (run) {
            val s = StringBuilder("{\"s\":${ms(System.nanoTime() - t0)},\"ph\":\"$phase\",\"rss_kb\":${rssKb()}")
            if (n % 5 == 0) {
                val b = sh("dumpsys battery").map { it.trim() }.filter { l -> listOf("AC powered", "USB powered", "level:", "voltage:", "temperature:", "current now", "charge counter", "status:").any { l.startsWith(it) } }
                val th = sh("dumpsys thermalservice"); val i = th.indexOfFirst { it.startsWith("Current temperatures from HAL") }
                val tl = th.filter { it.startsWith("Thermal Status") } + (if (i >= 0) th.drop(i + 1).takeWhile { it.contains("Temperature{") }.map { it.trim() } else emptyList())
                s.append(",\"bat\":[" + b.joinToString(",") { js(it) } + "],\"th\":[" + tl.joinToString(",") { js(it) } + "]")
            }
            s.append("}"); w.println(s); w.flush(); n++
            try { Thread.sleep(1000) } catch (e: InterruptedException) { break }
        }
        w.close()
    }
}

object PathRun {
    @JvmStatic fun main(arg: Array<String>) {
        val dir = arg[1]
        if (arg[0] == "t8check") {
            val t8 = T8("$dir/t8.bin"); var mx = 0.0; var n = 0
            for (l in File("$dir/t8_ref.jsonl").readLines(Charsets.UTF_8)) { if (l.isBlank()) continue; val o = Json(l).parse().o(); val v = t8.score(o["t"] as String); mx = Math.max(mx, Math.abs(v - hx(o["s"]))); n++ }
            println("T8CHECK n=$n max_abs=$mx"); return
        }
        if (arg[0] == "idle") {   // 대기 기준선(충전 분리 세션): 표본 스레드만 <sec> 초 · 모형 적재 없음
            val sec = arg[2].toInt(); val sm = Sampler("$dir/sampler${arg[3]}.jsonl"); sm.phase = "idle"; sm.isDaemon = true; sm.start()
            Thread.sleep(sec * 1000L); sm.run = false; sm.interrupt(); Thread.sleep(200); println("IDLEDONE $sec"); return
        }
        val th = arg[2].toInt(); val reps = arg[3].toInt(); val tag = arg[4]; val vapOnly = arg.size > 5 && arg[5] == "vaponly"
        val smp = Sampler("$dir/sampler$tag.jsonl"); smp.isDaemon = true; smp.start()
        val tl0 = System.nanoTime(); val st = Stepper(dir, th); val tVap = System.nanoTime(); val t8 = T8("$dir/t8.bin"); val tT8 = System.nanoTime()
        val Fm = FModel(Json(File("$dir/F.json").readText(Charsets.UTF_8)).parse().o()); val tF = System.nanoTime(); val TH = 0.27994
        println("LOAD vap_ms=${ms(tVap - tl0)} t8_ms=${ms(tT8 - tVap)} f_ms=${ms(tF - tT8)} rss_kb=${rssKb()} vaponly=$vapOnly")
        val ns = File("$dir/bundle_n.txt").readLines().filter { it.isNotBlank() }.map { it.trim().toInt() }
        val sched = File("$dir/bundle_sched.txt").readLines().filter { it.isNotBlank() }.map { l -> l.trim().split(" ").map { it.toDouble() }.toDoubleArray() }
        val rawN = File("$dir/path_n.txt").readLines().filter { it.isNotBlank() }.map { it.trim().toInt() }
        require(sched.size == ns.size && rawN == ns) { "입력 조각 수 · 길이 불일치" }
        val rafIn = java.io.RandomAccessFile("$dir/bundle_in.f32", "r"); val rafRaw = java.io.RandomAccessFile("$dir/path_raw.f32", "r")
        for (rep in 0 until reps) {
            smp.phase = "${if (vapOnly) "vap" else "path"}$tag r$rep"
            val tw = File("$dir/trace${tag}_r$rep.jsonl").printWriter(); var offIn = 0L; var offRaw = 0L
            for ((pi, n) in ns.withIndex()) {
                val a0 = f32at(rafIn, offIn, n); val b0 = f32at(rafIn, offIn + n, n); offIn += 2L * n; val raw = f32at(rafRaw, offRaw, n); offRaw += n
                val J = Json(File("$dir/path_$pi.json").readText(Charsets.UTF_8)).parse().o()
                val nsteps = (n + STEP - 1) / STEP; val a = a0.copyOf(nsteps * STEP + STEP); val b = b0.copyOf(nsteps * STEP + STEP)
                val sc = sched[pi]; require(sc.size == nsteps) { "sched 단계 수 $pi" }
                val dur = n / 16000.0; val nf = (dur * 50).toInt() + 1
                val starts = ArrayList<Int>(); starts.add(0); var s = 100; while (s <= Math.max(100.0, (dur - 10.0) * 10 + 1e-6)) { starts.add(s); s += 100 }
                val p0 = FloatArray(nf) { Float.NaN }; val p1 = FloatArray(nf) { Float.NaN }; val doneOf = DoubleArray(nsteps) { Double.POSITIVE_INFINITY }
                // 관측 상태 · 글 상태(외부 기록 · 가용 시각으로만 반영)
                val cm = Commit(J["chunk_end"].a().map { it.num() }.toDoubleArray(), J["chunk_frames"].a().map { it.int() }.toIntArray())
                val act = HashMap<Int, BooleanArray>()
                for ((c, rr) in J["act"].o()) { val arr = BooleanArray(cm.n); for (ab in rr.a()) { val q = ab.a(); for (i in q[0].int() until Math.min(q[1].int(), cm.n)) arr[i] = true }; act[c.toInt()] = arr }
                val ob = Observed(act, cm); val TS = HashMap<Int, TextState>()
                for (c in ob.slots) {
                    val rec = J["asr"].o()[c.toString()] ?: continue; val ro = rec.o(); val tb = HashMap<Int, ArrayList<Tok>>()
                    for (tk in ro["tokens"].a()) { val q = tk.a(); tb.getOrPut(q[1].int()) { ArrayList() }.add(Tok(q[0].int(), q[2] as String, q[3].num())) }
                    val ts = TextState(); var dprev = 0.0
                    for ((k, e) in ro["chunks"].a().withIndex()) { val ev = e.num(); val dd = Math.max(Math.max(ev, cm.readyTime(ev)), dprev); dprev = dd; ts.feed(ev, dd, tb[k] ?: emptyList()) }
                    TS[c] = ts
                }
                val R = Rms(raw); val D = J["D"].num(); val grid = ArrayList<Double>(); var gi = 0
                while (true) { val t = BigDecimal(gi * 0.1).setScale(2, RoundingMode.HALF_EVEN).toDouble(); if (!(gi * 0.1 < D)) break; grid.add(t); gi++ }
                val lines = ArrayList<String>(nsteps + grid.size); val wins = HashMap<Int, Win>()
                var k = 0; var openI = -1; val fired = HashSet<Int>()
                val T0 = System.nanoTime() + 300_000_000L; var g = 0; var ti = 0
                fun now() = (System.nanoTime() - T0) / 1e9
                while (g < nsteps || (!vapOnly && ti < grid.size)) {
                    val tn = now()
                    if (g < nsteps && sc[g] <= tn) {
                        val t1 = System.nanoTime(); var nw = 0; var initNs = 0L
                        for (st0 in starts) {
                            if (g < st0 || g >= st0 + NSTEP) continue
                            val w = wins.getOrPut(st0) { val q = System.nanoTime(); val ww = Win(st); initNs += System.nanoTime() - q; ww }
                            val (q0, q1) = w.step(a, b, g * STEP); nw++
                            val lk = (g - st0) * 5
                            for (j in 0 until 5) { val loc = lk + j; if (st0 == 0 || loc >= 500) { val f = st0 * 5 + loc; if (f < nf) { p0[f] = q0[j]; p1[f] = q1[j] } } }
                            if (w.k == NSTEP) { w.close(); wins.remove(st0) }
                        }
                        val t2 = System.nanoTime(); doneOf[g] = (t2 - T0) / 1e9
                        lines.add("{\"k\":\"step\",\"p\":$pi,\"g\":$g,\"avail_ms\":${"%.3f".format(sc[g] * 1000)},\"start_ms\":${ms(t1 - T0)},\"done_ms\":${ms(t2 - T0)},\"svc_ms\":${ms(t2 - t1)},\"init_ms\":${ms(initNs)},\"nwin\":$nw}")
                        g++; continue
                    }
                    if (!vapOnly && ti < grid.size && grid[ti] <= tn) {
                        val t = grid[ti]; ti++; val w0 = System.nanoTime()
                        if (openI >= 0) { val so = ob.sil[openI]; if (so.eo != null && so.eo <= t + 1e-12) openI = -1 }
                        while (k < ob.sil.size && ob.sil[k].ae <= t + 1e-12) { val so = ob.sil[k]; val ki = k; k++; if (so.eo != null && so.eo <= t + 1e-12) continue; if (so.ae < ob.readyT - 1e-12) continue; openI = ki }
                        if (openI < 0) continue
                        val so = ob.sil[openI]
                        if (t < so.e + 0.35 - 1e-9) continue
                        var X: DoubleArray? = null; var jj = -1; val wa = System.nanoTime(); var wb = wa
                        val fmax = Math.min(nf - 1, (t * 50).toInt()) - 1
                        if (t >= ob.readyT && fmax >= 0) {
                            var lo = 0; var hi = fmax + 1; val x = t + 1e-12
                            while (lo < hi) { val m = (lo + hi) / 2; if (doneOf[Math.min(m / 5, nsteps - 1)] <= x) lo = m + 1 else hi = m }
                            jj = lo - 1
                            val cur = ob.cur(t); val o = if (cur == ob.slots[0]) 0 else 1; val ts = TS[cur]
                            if (jj >= 0 && ts != null) {
                                val pv = (if (o == 0) p0[jj] else p1[jj]).toDouble()
                                if (!pv.isNaN()) { val sv = round4(pv); val (txt, meta) = ts.query(t); val t8v = t8.score(txt); X = doubleArrayOf(logitS(sv), t8v, meta[0], meta[1], meta[2], meta[3]) }
                            }
                            wb = System.nanoTime()
                        }
                        val held = holdSig(R, cm.C(t), ob.sil, t, so.e); val wc = System.nanoTime()
                        var s5 = Double.NaN
                        if (X != null && X.all { it.isFinite() }) { val pr = Fm.prob(X); val c = Math.min(Math.max(pr, 1e-6), 1 - 1e-6); s5 = Math.rint(c * 100000.0) / 100000.0 }
                        // 시간 규칙 [k=1, m=0.7] · held → NaN · NaN 은 창을 비움 · 첫 응답
                        var rv = Double.NaN; var fire = false
                        if (t >= so.e + 0.7 - 1e-9) { val v = if (held) Double.NaN else s5; if (!v.isNaN()) { rv = v; if (!fired.contains(openI) && rv >= TH) { fire = true; fired.add(openI) } } }
                        val w1 = System.nanoTime()
                        lines.add("{\"k\":\"tick\",\"p\":$pi,\"sil\":$openI,\"e\":${so.e},\"t\":$t,\"j\":$jj,\"X\":${if (X == null) "null" else X.joinToString(",", "[", "]") { d(it) }},\"held\":$held,\"s5\":${d(s5)},\"rv\":${d(rv)},\"fire\":$fire," +
                            "\"w0_ms\":${ms(w0 - T0)},\"w1_ms\":${ms(w1 - T0)},\"vap_txt_ns\":${wb - wa},\"hold_ns\":${wc - wb},\"f_ns\":${w1 - wc}}")
                        continue
                    }
                    val nx = Math.min(if (g < nsteps) sc[g] else Double.POSITIVE_INFINITY, if (!vapOnly && ti < grid.size) grid[ti] else Double.POSITIVE_INFINITY)
                    val dl = ((nx - now()) * 1000).toLong(); if (dl > 1) Thread.sleep(dl - 1)
                }
                wins.values.forEach { it.close() }
                for (l in lines) tw.println(l); tw.flush()
                val obb = ByteBuffer.allocate(nf * 8).order(ByteOrder.LITTLE_ENDIAN); obb.asFloatBuffer().put(p0).put(p1); File("$dir/out${tag}_r${rep}_$pi.f32").writeBytes(obb.array())
                println("PIECE r$rep $pi steps=$nsteps ticks=${lines.size - nsteps} fires=${fired.size} rss_kb=${rssKb()}")
            }
            tw.close()
        }
        rafIn.close(); rafRaw.close(); smp.run = false; smp.interrupt(); Thread.sleep(200); println("PATHDONE")
    }
}
