// VAP ONNX 원판 · 휴대폰(S24) 층 ② — ONNX Runtime Android 1.20.0(Java API · CPU) · 20초 창 · 배치 1 · 4스레드(주) · 1스레드(공학 보조)
// 모드: parity <onnx> <in.f32> <torch.f32> <threads> | warm <onnx> <in.f32> <threads> <n> | cold <onnx> <in.f32> <threads>
//       | mem none|vap <onnx> <threads> | rt <onnx> <in.f32> <threads> <windows>
import ai.onnxruntime.OnnxTensor
import ai.onnxruntime.OrtEnvironment
import ai.onnxruntime.OrtSession
import java.io.File
import java.nio.ByteBuffer
import java.nio.ByteOrder

const val L = 320000

fun f32(p: String): FloatArray { val b = ByteBuffer.wrap(File(p).readBytes()).order(ByteOrder.LITTLE_ENDIAN).asFloatBuffer(); return FloatArray(b.remaining()).also { b.get(it) } }
fun rssKb(): Long = File("/proc/self/status").readLines().firstOrNull { it.startsWith("VmRSS") }?.filter { it.isDigit() }?.toLong() ?: -1
fun q(a: LongArray, p: Double): Long { val s = a.sortedArray(); return s[Math.min(s.size - 1, Math.round(p * (s.size - 1)).toInt())] }

class Vap(path: String, threads: Int) {
    val env: OrtEnvironment = OrtEnvironment.getEnvironment()
    val s: OrtSession
    init {
        val o = OrtSession.SessionOptions(); o.setIntraOpNumThreads(threads); o.setInterOpNumThreads(1)
        o.setOptimizationLevel(OrtSession.SessionOptions.OptLevel.ALL_OPT)
        s = env.createSession(path, o)
    }
    fun run(x: FloatArray, off: Int): FloatArray {
        val buf = java.nio.FloatBuffer.wrap(x, off, 2 * L).slice()
        OnnxTensor.createTensor(env, buf, longArrayOf(1, 2, L.toLong())).use { t ->
            s.run(mapOf("x" to t)).use { r -> @Suppress("UNCHECKED_CAST") return (r[0].value as Array<FloatArray>)[0] }
        }
    }
}

object VapBench {
    @JvmStatic fun main(a: Array<String>) {
        when (a[0]) {
            "parity" -> {
                val v = Vap(a[1], a[4].toInt()); val x = f32(a[2]); val ref = f32(a[3]); var mx = 0.0; var eq = 0; var n = 0
                for (w in 0 until 2) {
                    val o = v.run(x, w * 2 * L)
                    for (k in o.indices) { val r = ref[w * o.size + k]; mx = Math.max(mx, Math.abs((o[k] - r).toDouble())); if (Math.round(o[k] * 1e4) == Math.round(r * 1e4)) eq++; n++ }
                }
                println("PARITY frames=$n maxabs=$mx eq4=$eq")
            }
            "warm" -> {
                val v = Vap(a[1], a[3].toInt()); val x = f32(a[2]); val n = a[4].toInt()
                for (i in 0 until 5) v.run(x, (i % 2) * 2 * L)
                val t = LongArray(n)
                for (i in 0 until n) { val t0 = System.nanoTime(); v.run(x, (i % 2) * 2 * L); t[i] = System.nanoTime() - t0 }
                println("WARM threads=${a[3]} n=$n ms p50=${q(t, .5) / 1e6} p90=${q(t, .9) / 1e6} p99=${q(t, .99) / 1e6} max=${t.max() / 1e6}")
            }
            "cold" -> {
                val t0 = System.nanoTime(); val v = Vap(a[1], a[3].toInt()); val t1 = System.nanoTime(); val x = f32(a[2]); val t2 = System.nanoTime()
                v.run(x, 0); val t3 = System.nanoTime()
                println("COLD threads=${a[3]} session_ms=${(t1 - t0) / 1e6} first_run_ms=${(t3 - t2) / 1e6}")
            }
            "mem" -> {
                System.gc(); val r0 = rssKb(); val v = if (a[1] == "vap") Vap(a[2], a[3].toInt()) else null
                Thread.sleep(300); val r1 = rssKb()
                if (v != null) { val x = FloatArray(2 * L); v.run(x, 0) }
                Thread.sleep(300); println("MEM ${a[1]} rss_kB_before=$r0 after_load=$r1 after_run=${rssKb()}")
            }
            "rt" -> {                                   // 10초 이동 · 창마다 연산 시간 · 작업/hop 비
                val v = Vap(a[1], a[3].toInt()); val x = f32(a[2]); val n = a[4].toInt(); var tot = 0L; val t = LongArray(n)
                for (i in 0 until n) { val t0 = System.nanoTime(); v.run(x, (i % 2) * 2 * L); t[i] = System.nanoTime() - t0; tot += t[i] }
                println("RT threads=${a[3]} windows=$n audio_s=${n * 10} compute_s=${tot / 1e9} ratio_per_10s_hop=${tot / 1e9 / (n * 10)} p50_ms=${q(t, .5) / 1e6} max_ms=${t.max() / 1e6}")
            }
        }
    }
}
