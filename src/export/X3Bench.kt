// X3Bench — 판단층 단독 벤치. X1Eval.kt 의 FModel · GModel 을 그대로 쓴다(같은 소스 · 같은 계약).
// 계측 방식: ① mem 은 그 모형만 적재(none = 모형 없음 · 벡터만) ② cold 는 호출 쪽에서 각 30회 · 순서 기록 ③ workload 두 판:
//   합성(synthetic: 해시로 섞은 tick · 50개마다 상태 초기화 — 실제 무음 연속 재생 아님) / 무음 순서(10번째 칸 = 무음 키 · 키가 바뀔 때만 초기화)
//   ④ 모든 호출 결과를 checksum(blackhole)에 넣고, head 와 head+policy 를 **별도 루프**로 재며 블록마다 두 루프 순서를 바꾼다.
// 모드: warm <F.json> <G.json> <vec 파일> <출력 json> · cold <F|G> <F.json> <G.json> <vec 파일> · mem <F|G|none> <F.json> <G.json> <vec 파일>
import java.io.File

class Vec(val x: DoubleArray, val held: Boolean, val t: Double, val e: Double, val key: String?)
fun readVecs(p: String): List<Vec> = File(p).readLines(Charsets.UTF_8).filter { it.isNotBlank() }.map { l ->
    val a = l.trim().split(" "); Vec(DoubleArray(6) { hx(a[it]) }, a[6] == "1", hx(a[7]), hx(a[8]), if (a.size > 9) a[9] else null)
}
class Pol(val theta: Double) { var fired = false; val run = DoubleArray(1); var n = 0
    fun step(v: Vec, s5: Double): Boolean {
        if (fired) return false
        if (v.t < v.e + Math.max(WAIT, M) - 1e-9) return false
        val z = if (v.held) Double.NaN else s5
        if (z.isNaN()) { n = 0; return false }
        run[0] = z; n = 1
        if (n == K && run[0] >= theta) { fired = true; return true }
        return false
    }
}
fun status(): Map<String, String> = try { File("/proc/self/status").readLines().filter { it.startsWith("VmRSS") || it.startsWith("VmHWM") }.associate { val p = it.split(Regex("\\s+")); p[0].trimEnd(':') to p[1] + " " + p.getOrElse(2) { "" } } } catch (e: Exception) { mapOf("오류" to e.toString()) }
fun pct(a: LongArray, q: Double): Long { val i = Math.min(a.size - 1, Math.max(0, Math.ceil(q * a.size).toInt() - 1)); return a[i] }
fun stats(a: LongArray): Map<String, Any> { val s = a.copyOf(); s.sort(); return mapOf("n" to s.size, "p50" to pct(s, .5), "p90" to pct(s, .9), "p99" to pct(s, .99), "max" to s[s.size - 1]) }
fun js(x: Any?): String = when (x) { is Map<*, *> -> x.entries.joinToString(",", "{", "}") { "\"${it.key}\":" + js(it.value) }; is List<*> -> x.joinToString(",", "[", "]") { js(it) }; is String -> "\"$x\""; else -> x.toString() }
fun s5of(p: Double): Double { val c = Math.min(Math.max(p, 1e-6), 1 - 1e-6); return Math.rint(c * 100000.0) / 100000.0 }
object X3 {
    @JvmStatic fun main(args: Array<String>) {
        val mode = args[0]
        if (mode == "cold") {
            val t0 = System.nanoTime(); val which = args[1]; val v = readVecs(args[4])[0]; val t1 = System.nanoTime()
            val r = if (which == "F") FModel(Json(File(args[2]).readText(Charsets.UTF_8)).parse().o()).prob(v.x) else GModel(Json(File(args[3]).readText(Charsets.UTF_8)).parse().o()).prob(v.x)
            val t2 = System.nanoTime(); println("X3COLD $which 읽기·해석·구성·첫호출 ns ${t2 - t1} 벡터읽기 ns ${t1 - t0} sink $r"); return
        }
        if (mode == "mem") {                                                     // 그 모형만 적재(none = 공통 런타임 · 벡터만)
            val which = args[1]; val vs = readVecs(args[4]); var sink = 0.0
            if (which == "F") { val m = FModel(Json(File(args[2]).readText(Charsets.UTF_8)).parse().o()); for (v in vs) sink += s5of(m.prob(v.x)) }
            if (which == "G") { val m = GModel(Json(File(args[3]).readText(Charsets.UTF_8)).parse().o()); for (v in vs) sink += s5of(m.prob(v.x)) }
            if (which == "none") for (v in vs) sink += v.x[0]
            println("X3MEM $which ${js(status())} 벡터 ${vs.size} sink $sink"); return
        }
        val Fm = FModel(Json(File(args[1]).readText(Charsets.UTF_8)).parse().o()); val Gm = GModel(Json(File(args[2]).readText(Charsets.UTF_8)).parse().o())
        val vs = readVecs(args[3]); val keyed = vs.all { it.key != null }
        val head: Map<String, (DoubleArray) -> Double> = mapOf("F" to { x -> Fm.prob(x) }, "G" to { x -> Gm.prob(x) })
        val th = mapOf("F" to 0.27994, "G" to 0.33612); var sink = 0.0
        for (k in listOf("F", "G")) for (v in vs) sink += s5of(head[k]!!(v.x))                       // 1 pass warmup
        fun loopHead(k: String, out: LongArray, off: Int): Int {
            var q = off; val h = head[k]!!
            for (v in vs) { val a = System.nanoTime(); val s = s5of(h(v.x)); val b = System.nanoTime(); out[q++] = b - a; sink += s }
            return q
        }
        fun loopPol(k: String, out: LongArray, off: Int): Int {
            var q = off; val h = head[k]!!; var pol = Pol(th[k]!!); var prev: String? = null
            for ((i, v) in vs.withIndex()) {
                if (keyed) { if (v.key != prev) { pol = Pol(th[k]!!); prev = v.key } } else if (i % 50 == 0) pol = Pol(th[k]!!)
                val a = System.nanoTime(); val s = s5of(h(v.x)); val f = pol.step(v, s); val b = System.nanoTime(); out[q++] = b - a; sink += s + (if (f) 1.0 else 0.0)
            }
            return q
        }
        val out = LinkedHashMap<String, Any>(); val all = HashMap<String, ArrayList<LongArray>>(); val blocks = ArrayList<Any>()
        for (b in 0 until 5) {
            val order = if (b % 2 == 0) listOf("F", "G") else listOf("G", "F"); val headFirst = b % 2 == 0
            val bl = LinkedHashMap<String, Any>(); bl["순서"] = order.joinToString("") + (if (headFirst) " · head 먼저" else " · head+policy 먼저")
            for (k in order) {
                val h = LongArray(10 * vs.size); val hp = LongArray(10 * vs.size); var qh = 0; var qp = 0
                for (pass in 0 until 10) { if (headFirst) { qh = loopHead(k, h, qh); qp = loopPol(k, hp, qp) } else { qp = loopPol(k, hp, qp); qh = loopHead(k, h, qh) } }
                bl[k] = mapOf("head" to stats(h), "head+policy" to stats(hp))
                all.getOrPut("$k head") { ArrayList() }.add(h); all.getOrPut("$k head+policy") { ArrayList() }.add(hp)
            }
            blocks.add(bl)
        }
        val e0 = LongArray(100000); for (i in e0.indices) { val a = System.nanoTime(); val b = System.nanoTime(); e0[i] = b - a }
        for ((k, L) in all) { val cat = LongArray(L.sumOf { it.size }); var o = 0; for (a in L) { System.arraycopy(a, 0, cat, o, a.size); o += a.size }; out[k] = stats(cat) }
        out["빈 호출(시계 2회)"] = stats(e0); out["workload"] = if (keyed) "무음 순서(실제 무음 키로 상태 초기화)" else "합성(해시로 섞은 tick · 50개마다 초기화)"
        out["블록"] = blocks; out["벡터"] = vs.size; out["상태"] = status(); out["checksum"] = sink.toString()
        File(args[4]).writeText(js(out), Charsets.UTF_8); println("X3WARMDONE " + js(out.filterKeys { it != "블록" }))
    }
}
