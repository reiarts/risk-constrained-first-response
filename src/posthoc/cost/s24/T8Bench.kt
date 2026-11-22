// T8 이식판(글자 2~4그램 TF-IDF + 로지스틱) · 휴대폰(S24) 층 ② 측정
// sklearn TfidfVectorizer(analyzer=char · lowercase · sublinear_tf · l2) + LogisticRegression 과 같은 계산 · 캐시 없음.
// 모드: parity <t8.bin> <ref.jsonl> | warm <t8.bin> <ref.jsonl> <passes> | cold <t8.bin> <ref.jsonl> | mem none|t8 <t8.bin>
import java.io.BufferedInputStream
import java.io.DataInputStream
import java.io.File
import java.io.FileInputStream

class T8(path: String) {
    val vocab: HashMap<String, Int>
    val idf: DoubleArray
    val coef: DoubleArray
    val b0: Double
    // Python re 의 공백(str.isspace 와 같은 Unicode 공백) 2개 이상 연속 → " " · 1개는 그대로(sklearn _white_spaces)
    private fun isWs(c: Int) = Character.isWhitespace(c) || c == 0xA0 || c == 0x2007 || c == 0x202F || c == 0x85
    private fun collapse(t: String): IntArray {
        val a = t.codePoints().toArray(); val o = IntArray(a.size); var k = 0; var i = 0
        while (i < a.size) {
            if (isWs(a[i])) { var j = i; while (j < a.size && isWs(a[j])) j++; o[k++] = if (j - i >= 2) 0x20 else a[i]; i = j }
            else o[k++] = a[i++]
        }
        return o.copyOf(k)
    }

    init {
        DataInputStream(BufferedInputStream(FileInputStream(path), 1 shl 16)).use { d ->
            val mg = ByteArray(4); d.readFully(mg); require(String(mg, Charsets.US_ASCII) == "T8B1")
            val n = d.readInt(); b0 = d.readDouble()
            vocab = HashMap(n * 2); idf = DoubleArray(n); coef = DoubleArray(n)
            for (j in 0 until n) {
                val b = ByteArray(d.readShort().toInt()); d.readFully(b)
                vocab[String(b, Charsets.UTF_8)] = j; idf[j] = d.readDouble(); coef[j] = d.readDouble()
            }
        }
    }

    fun score(text: String): Double {
        if (text.isEmpty()) return 0.0
        val cp = collapse(text.lowercase())
        val cnt = HashMap<Int, Int>()
        for (n in 2..4) {
            if (n > cp.size) break
            for (i in 0..cp.size - n) {
                val j = vocab[String(cp, i, n)] ?: continue
                cnt[j] = (cnt[j] ?: 0) + 1
            }
        }
        var nn = 0.0; var dot = 0.0
        for ((j, c) in cnt) { val w = (1.0 + Math.log(c.toDouble())) * idf[j]; nn += w * w; dot += w * coef[j] }
        val z = b0 + (if (nn > 0) dot / Math.sqrt(nn) else 0.0)
        var p = 1.0 / (1.0 + Math.exp(-z))
        p = Math.min(Math.max(p, 1e-4), 1 - 1e-4)
        return Math.log(p / (1 - p))
    }
}

class Ref(val b: String, val t: String, val s: Double)
fun readRef(p: String): List<Ref> = File(p).readLines(Charsets.UTF_8).filter { it.isNotBlank() }.map {
    val o = Json(it).parse().o(); Ref(o["b"] as String, o["t"] as String, hx(o["s"]))
}
fun rss(): Long = File("/proc/self/status").readLines().firstOrNull { it.startsWith("VmRSS") }?.filter { it.isDigit() }?.toLong() ?: -1
fun q(a: LongArray, p: Double): Long { val s = a.sortedArray(); return s[Math.min(s.size - 1, Math.round(p * (s.size - 1)).toInt())] }

object T8Bench {
    @JvmStatic fun main(args: Array<String>) {
        when (args[0]) {
            "parity" -> {
                val m = T8(args[1]); val R = readRef(args[2]); var mx = 0.0; var eq5 = 0
                for (r in R) { val v = m.score(r.t); mx = Math.max(mx, Math.abs(v - r.s)); if (String.format("%.5f", v) == String.format("%.5f", r.s)) eq5++ }
                println("PARITY n=${R.size} maxabs=$mx eq5=$eq5")
            }
            "warm" -> {
                val m = T8(args[1]); val R = readRef(args[2]); val passes = args[3].toInt(); var sink = 0.0
                for (r in R) sink += m.score(r.t)
                val by = R.groupBy { it.b }
                val out = StringBuilder("{")
                for ((b, rs) in by) {
                    val a = LongArray(rs.size * passes); var k = 0
                    for (p in 0 until passes) for (r in rs) { val t0 = System.nanoTime(); sink += m.score(r.t); a[k++] = System.nanoTime() - t0 }
                    out.append("\"$b\":{\"n\":${a.size},\"p50\":${q(a, .5)},\"p90\":${q(a, .9)},\"p99\":${q(a, .99)},\"max\":${a.max()}},")
                }
                val a = LongArray(20000); for (i in a.indices) { val t0 = System.nanoTime(); a[i] = System.nanoTime() - t0 }
                out.append("\"빈호출\":{\"p50\":${q(a, .5)},\"p99\":${q(a, .99)}},\"sink\":$sink}")
                println("WARM ns $out")
            }
            "cold" -> {
                val t0 = System.nanoTime(); val m = T8(args[1]); val t1 = System.nanoTime()
                val r = readRef(args[2])[0]; val v = m.score(r.t); val t2 = System.nanoTime()
                println("COLD load_ms=${(t1 - t0) / 1e6} first_ms=${(t2 - t1) / 1e6} v=$v")
            }
            "mem" -> {
                System.gc(); val r0 = rss()
                val m = if (args[1] == "t8") T8(args[2]) else null
                System.gc(); Thread.sleep(300); println("MEM ${args[1]} rss_kB_before=$r0 after=${rss()} vocab=${m?.vocab?.size ?: 0}")
            }
        }
    }
}
