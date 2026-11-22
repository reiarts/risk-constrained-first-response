// X1Eval — 이식 평가기: ML 런타임 없이 F(퍼지 나무) · G(GBDT) 전체 모형과 first-fire 정책을 재생한다(개발 자료만).
// 순수 Kotlin/JVM · binary64 · 한 스레드 · 표준 라이브러리만(서버 JVM · S24 같은 소스).
// 계약(x1_export.py 머리말과 같음): 6열 모두 유한할 때만 점수 · p = clip(P[pos], 1e-6, 1−1e-6) · s5 = rint(p·1e5)/1e5(np.round) · held → NaN ·
//   시간 규칙 [k=1, m=0.7] → 시작 지연 st = max(대기 0.35, m) · t < e + st − 1e-9 는 건너뜀 · NaN 은 창을 비움 · 최근 k 개 최솟값 ·
//   무음마다 첫 응답 = 규칙 뒤 값(NaN → −1) ≥ θ 인 첫 tick · 9계수(h · s · min · fires · speech · hi · sa1.0 · sa1.5 · sa2.0 · OnRegion.count 와 같은 정의).
// 사용: java -cp x1eval.jar:<stdlib> X1EvalKt run <F.json> <G.json> <ticks.jsonl> <θF> <θG> <출력 접두> [--mut <이름>] [--fsum fma|seq(기본 seq)]
//       java ... X1EvalKt bench <F.json> <G.json> <ticks.jsonl> <반복> <출력 json>
// 변이(검출 시험용 · 기본 없음): featswap · ineq · posflip · thetaineq · noround · noheld · noreset · dropfirst
import java.io.File
import java.io.PrintWriter

// ── 최소 JSON 해석기(객체 · 배열 · 문자열 · 수 · true/false/null) ──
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
fun Any?.int() = (this as Double).toInt()

var MUT = ""
var FSUM = "seq"
// ── 모형 ──
class FModel(j: Map<String, Any?>) {
    val pos = j["pos"].int(); val nLeaves = j["n_leaves"].int()
    val leaf: IntArray; val f: IntArray; val thr: DoubleArray; val mar: DoubleArray; val nanL: BooleanArray; val L: IntArray; val R: IntArray
    val lp: Array<DoubleArray>
    init {
        val N = j["nodes"].a(); val n = N.size
        leaf = IntArray(n) { -1 }; f = IntArray(n); thr = DoubleArray(n); mar = DoubleArray(n); nanL = BooleanArray(n); L = IntArray(n); R = IntArray(n)
        for ((k, x) in N.withIndex()) {
            val d = x.o()
            if (d.containsKey("leaf")) { leaf[k] = d["leaf"].int(); continue }
            f[k] = d["f"].int(); thr[k] = hx(d["thr"]); mar[k] = hx(d["mar"]); nanL[k] = d["nanL"] as Boolean; L[k] = d["L"].int(); R[k] = d["R"].int()
        }
        lp = j["leaf_probs"].a().map { r -> r.a().map { hx(it) }.toDoubleArray() }.toTypedArray()
    }
    private val sI = IntArray(4096); private val sW = DoubleArray(4096); val w = DoubleArray(nLeaves)
    fun mu(v: Double, t: Double, m: Double, nl: Boolean): Double {
        if (v.isNaN()) return if (nl) 1.0 else 0.0
        if (m < 1e-12) return if (MUT == "ineq") (if (v < t) 1.0 else 0.0) else (if (v <= t) 1.0 else 0.0)
        val z = (v - t) / m
        if (MUT == "ineq") return if (z < -1.0) 1.0 else if (z < 0.0) 1.0 - 0.5 * (z + 1.0) * (z + 1.0) else if (z <= 1.0) 0.5 * (z - 1.0) * (z - 1.0) else 0.0   // 퍼지 구간 부등호도 바꿈(연속이면 등가)
        return if (z <= -1.0) 1.0 else if (z <= 0.0) 1.0 - 0.5 * (z + 1.0) * (z + 1.0) else if (z < 1.0) 0.5 * (z - 1.0) * (z - 1.0) else 0.0
    }
    fun prob(x: DoubleArray): Double {
        var sp = 0; sI[0] = 0; sW[0] = 1.0; sp = 1
        while (sp > 0) {
            sp--; val i = sI[sp]; val wt = sW[sp]
            if (leaf[i] >= 0) { w[leaf[i]] = wt; continue }
            val m = mu(x[f[i]], thr[i], mar[i], nanL[i])
            sI[sp] = R[i]; sW[sp] = wt * (1.0 - m); sp++
            sI[sp] = L[i]; sW[sp] = wt * m; sp++
        }
        var p0 = 0.0; var p1 = 0.0
        // 잎 합 순서: FSUM = "fma"(원 구현 numpy 행렬곱 비트에 가장 가까움 · x1_sumorder 진단) | "seq"(곱 뒤 더함)
        if (FSUM == "fma") for (l in 0 until nLeaves) { p0 = Math.fma(w[l], lp[l][0], p0); p1 = Math.fma(w[l], lp[l][1], p1) }
        else for (l in 0 until nLeaves) { p0 += w[l] * lp[l][0]; p1 += w[l] * lp[l][1] }
        val s = p0 + p1; val ps = if (pos == 1) p1 else p0
        val pp = if (MUT == "posflip") (if (pos == 1) p0 else p1) else ps
        return if (s > 1e-15) pp / s else pp
    }
}
class GModel(j: Map<String, Any?>) {
    val pos = j["pos"].int(); val init = hx(j["init_raw"]); val lr = hx(j["lr"])
    val TL: Array<IntArray>; val TR: Array<IntArray>; val TF: Array<IntArray>; val TT: Array<DoubleArray>; val TV: Array<DoubleArray>
    init {
        val T = j["trees"].a().map { it.o() }
        TL = T.map { t -> t["L"].a().map { it.int() }.toIntArray() }.toTypedArray(); TR = T.map { t -> t["R"].a().map { it.int() }.toIntArray() }.toTypedArray()
        TF = T.map { t -> t["f"].a().map { it.int() }.toIntArray() }.toTypedArray(); TT = T.map { t -> t["thr"].a().map { hx(it) }.toDoubleArray() }.toTypedArray()
        TV = T.map { t -> t["v"].a().map { hx(it) }.toDoubleArray() }.toTypedArray()
    }
    private val xf = DoubleArray(6)
    fun prob(x: DoubleArray): Double {
        for (k in 0 until 6) xf[k] = x[k].toFloat().toDouble()
        var out = init
        for (t in TL.indices) {
            val l = TL[t]; val r = TR[t]; val f = TF[t]; val th = TT[t]; var i = 0
            while (l[i] != -1) i = if (if (MUT == "ineq") xf[f[i]] < th[i] else xf[f[i]] <= th[i]) l[i] else r[i]
            out += lr * TV[t][i]
        }
        val p = 1.0 / (1.0 + Math.exp(-out))
        val q = if (pos == 1) p else 1.0 - p
        return if (MUT == "posflip") 1.0 - q else q
    }
}
// ── 자료 ──
class Sil(val t: DoubleArray, val e: Double, val held: BooleanArray, val sp: BooleanArray, val ri: IntArray, val X: Array<DoubleArray>)
class Piece(val src: String, val piece: String, val comp: String, val min: Double, val rt0: DoubleArray, val rlab: Array<String>, val sil: List<Sil>)
fun readPieces(p: String): List<Piece> = File(p).readLines(Charsets.UTF_8).filter { it.isNotBlank() }.map { line ->
    val d = Json(line).parse().o()
    val refs = d["refs"].a()
    val sil = d["sil"].a().map { s0 ->
        val s = s0.o()
        Sil(s["t"].a().map { hx(it) }.toDoubleArray(), hx(s["e"]), s["held"].a().map { it as Boolean }.toBooleanArray(), s["sp"].a().map { it as Boolean }.toBooleanArray(),
            s["ri"].a().map { it.int() }.toIntArray(), s["X"].a().map { r -> r.a().map { hx(it) }.toDoubleArray() }.toTypedArray())
    }
    Piece(d["src"] as String, d["piece"] as String, d["comp"] as String, hx(d["min"]), refs.map { hx(it.a()[0]) }.toDoubleArray(), refs.map { it.a()[2] as String }.toTypedArray(), sil)
}
// ── 정책 ──
const val WAIT = 0.35; const val K = 1; const val M = 0.7
class SilOut(val p: DoubleArray, val s5: DoubleArray, val fire: Int)
fun evalSil(S: Sil, prob: (DoubleArray) -> Double, theta: Double): SilOut {
    val n = S.t.size; val p = DoubleArray(n) { Double.NaN }; val s5 = DoubleArray(n) { Double.NaN }
    for (q in 0 until n) {
        var x = S.X[q]
        if (MUT == "featswap") x = doubleArrayOf(x[1], x[0], x[2], x[3], x[4], x[5])
        if (x.all { it.isFinite() }) {
            val r = prob(x); val c = Math.min(Math.max(r, 1e-6), 1 - 1e-6); p[q] = c
            s5[q] = if (MUT == "noround") c else Math.rint(c * 100000.0) / 100000.0
        }
    }
    val st = Math.max(WAIT, M); val run = ArrayList<Double>(); var fire = -1; var dropped = false
    for (q in 0 until n) {
        if (S.t[q] < S.e + st - 1e-9) continue
        if (MUT == "dropfirst" && !dropped) { dropped = true; continue }
        val v = if (S.held[q] && MUT != "noheld") Double.NaN else s5[q]
        if (v.isNaN()) { run.clear(); continue }
        run.add(v); while (run.size > K) run.removeAt(0)
        if (run.size == K) {
            val z = run.min()
            val hit = if (MUT == "thetaineq") z > theta else z >= theta
            if (hit) { fire = q; break }
        }
    }
    return SilOut(p, s5, fire)
}
val KEYS = listOf("h", "s", "min", "fires", "speech", "hi", "sa1.0", "sa1.5", "sa2.0")
fun counts(ps: List<Piece>, outs: Map<Piece, List<SilOut>>): Map<String, Any> {
    var h = 0; var s = 0; var mn = 0.0; var fires = 0; var speech = 0
    val hiSet = HashSet<Long>(); val best = HashMap<Long, Double>()
    for ((pi, P) in ps.withIndex()) {
        mn += P.min; val nh = P.rlab.count { it == "hold" }; h += nh; s += P.rlab.size - nh
        var pieceFired = false
        for ((j, S) in P.sil.withIndex()) {
            var f = outs[P]!![j].fire
            if (MUT == "noreset" && pieceFired) f = -1
            if (f < 0) continue
            pieceFired = true; fires++; if (S.sp[f]) speech++
            val k = S.ri[f]
            if (k < 0) continue
            val key = pi.toLong() * 1_000_000L + k
            if (P.rlab[k] == "hold") hiSet.add(key) else { val lat = S.t[f] - P.rt0[k]; val b = best[key]; if (b == null || lat < b) best[key] = lat }
        }
    }
    return mapOf("h" to h, "s" to s, "min" to java.lang.Double.toHexString(mn), "fires" to fires, "speech" to speech, "hi" to hiSet.size,
        "sa1.0" to best.values.count { it < 1.0 }, "sa1.5" to best.values.count { it < 1.5 }, "sa2.0" to best.values.count { it < 2.0 })
}
fun jstr(x: Any?): String = when (x) {
    null -> "null"; is String -> "\"" + x.replace("\\", "\\\\").replace("\"", "\\\"") + "\""; is Map<*, *> -> x.entries.joinToString(",", "{", "}") { jstr(it.key) + ":" + jstr(it.value) }
    is List<*> -> x.joinToString(",", "[", "]") { jstr(it) }; is Double -> if (x.isNaN()) "null" else java.lang.Double.toHexString(x).let { "\"$it\"" }; else -> x.toString()
}
fun main(args: Array<String>) {
    val mi = args.indexOf("--mut"); if (mi >= 0) MUT = args[mi + 1]
    val fi = args.indexOf("--fsum"); if (fi >= 0) FSUM = args[fi + 1]
    val Fm = FModel(Json(File(args[1]).readText(Charsets.UTF_8)).parse().o()); val Gm = GModel(Json(File(args[2]).readText(Charsets.UTF_8)).parse().o())
    val ps = readPieces(args[3])
    if (args[0] == "run") {
        val th = mapOf("F" to args[4].toDouble(), "G" to args[5].toDouble()); val pre = args[6]
        val models = mapOf<String, (DoubleArray) -> Double>("F" to { x -> Fm.prob(x) }, "G" to { x -> Gm.prob(x) })
        val res = LinkedHashMap<String, Any>(); val outsAll = HashMap<String, Map<Piece, List<SilOut>>>()
        for ((k, fn) in models) {
            val outs = LinkedHashMap<Piece, List<SilOut>>(); for (P in ps) outs[P] = P.sil.map { evalSil(it, fn, th[k]!!) }; outsAll[k] = outs
            val c = LinkedHashMap<String, Any>(); c["전체"] = counts(ps, outs)
            for (cp in ps.map { it.comp }.toSortedSet()) c[cp] = counts(ps.filter { it.comp == cp }, outs)
            res[k] = c
        }
        File("$pre.counts.json").writeText(jstr(res), Charsets.UTF_8)
        PrintWriter(File("$pre.ticks.jsonl"), "UTF-8").use { w ->
            for (P in ps) {
                val sil = P.sil.indices.map { j -> mapOf("F" to outsAll["F"]!![P]!![j], "G" to outsAll["G"]!![P]!![j]).mapValues { (_, o) -> mapOf("p" to o.p.toList(), "s5" to o.s5.toList(), "fire" to o.fire) } }
                w.println(jstr(mapOf("src" to P.src, "piece" to P.piece, "sil" to sil)))
            }
        }
        println("X1EVALDONE mut=$MUT fsum=$FSUM 조각 ${ps.size} F 전체 ${jstr((res["F"] as Map<*, *>)["전체"])} G 전체 ${jstr((res["G"] as Map<*, *>)["전체"])}")
    } else if (args[0] == "bench") {
        // head 벤치(서버 측 기준): 유한 6열 tick 전부 · F/G 교대 · 반복 R 회 · warm 뒤 ns/tick 중앙 · 첫 호출(cold) 따로
        val xs = ps.flatMap { P -> P.sil.flatMap { S -> S.X.filter { r -> r.all { it.isFinite() } } } }
        val R = args[4].toInt(); val out = LinkedHashMap<String, Any>(); var sink = 0.0
        for (k in listOf("F", "G")) {
            val fn: (DoubleArray) -> Double = if (k == "F") { x -> Fm.prob(x) } else { x -> Gm.prob(x) }
            val t0 = System.nanoTime(); sink += fn(xs[0]); val cold = System.nanoTime() - t0
            val per = ArrayList<Double>()
            for (r in 0 until R) { val a = System.nanoTime(); for (x in xs) sink += fn(x); per.add((System.nanoTime() - a).toDouble() / xs.size) }
            per.sort(); out[k] = mapOf("tick" to xs.size, "반복" to R, "첫 호출 ns" to cold.toDouble(), "ns/tick 중앙" to per[per.size / 2], "ns/tick 최소" to per[0])
        }
        out["sink"] = sink; File(args[5]).writeText(out.entries.joinToString(",", "{", "}") { "\"${it.key}\":" + (if (it.value is Map<*, *>) (it.value as Map<*, *>).entries.joinToString(",", "{", "}") { e -> "\"${e.key}\":${e.value}" } else it.value.toString()) }, Charsets.UTF_8)
        println("X1BENCHDONE " + File(args[5]).readText())
    }
}
