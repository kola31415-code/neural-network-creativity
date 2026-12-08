package com.neurocreate

import java.io.DataInputStream
import java.io.DataOutputStream
import java.io.InputStream
import java.io.OutputStream
import kotlin.math.exp
import kotlin.random.Random

/**
 * Small supervised image-to-image network.
 * Images are represented as 16x16 RGB arrays normalized to [0,1].
 * This is a learnable baseline, not a general image generator or diffusion model.
 */
class ImagePairNetwork private constructor(
    private val hidden: Int,
    private val w1: Array<DoubleArray>,
    private val b1: DoubleArray,
    private val w2: Array<DoubleArray>,
    private val b2: DoubleArray
) {
    companion object {
        const val SIDE = 16
        const val CHANNELS = 3
        const val INPUTS = SIDE * SIDE * CHANNELS
        private const val MAGIC = 0x4E434931
        fun create(hidden: Int = 64, seed: Int = Random.nextInt()): ImagePairNetwork {
            require(hidden in 16..256)
            val r = Random(seed)
            return ImagePairNetwork(hidden,
                Array(hidden) { DoubleArray(INPUTS) { r.nextDouble(-0.04, 0.04) } },
                DoubleArray(hidden),
                Array(INPUTS) { DoubleArray(hidden) { r.nextDouble(-0.04, 0.04) } },
                DoubleArray(INPUTS))
        }
    }

    /** Train on paired downsampled images. Each pair is input image -> target image. */
    fun train(pairs: List<Pair<FloatArray, FloatArray>>, epochs: Int, learningRate: Double = 0.01,
              onEpoch: (Int, Double) -> Unit = { _, _ -> }) {
        require(pairs.isNotEmpty()) { "Добавьте хотя бы одну пару изображений" }
        require(epochs in 1..300)
        require(learningRate.isFinite() && learningRate in 0.0001..0.1)
        pairs.forEach { (x, y) ->
            require(x.size == INPUTS && y.size == INPUTS) { "Ожидается изображение 16×16 RGB" }
            require(x.all { it.isFinite() && it in 0f..1f } && y.all { it.isFinite() && it in 0f..1f })
        }
        repeat(epochs) { epoch ->
            var loss = 0.0
            pairs.shuffled(Random(epoch + 101)).forEach { (x, y) ->
                val input = DoubleArray(INPUTS) { x[it].toDouble() }
                val target = DoubleArray(INPUTS) { y[it].toDouble() }
                val h = forwardHidden(input)
                val prediction = forwardOutput(h)
                val deltaOut = DoubleArray(INPUTS) { i -> (prediction[i] - target[i]) * prediction[i] * (1.0 - prediction[i]) }
                val deltaHidden = DoubleArray(hidden)
                for (j in 0 until hidden) {
                    var sum = 0.0
                    for (i in 0 until INPUTS) sum += w2[i][j] * deltaOut[i]
                    deltaHidden[j] = sum * (1.0 - h[j] * h[j])
                }
                val rate = learningRate / INPUTS
                for (i in 0 until INPUTS) {
                    loss += (prediction[i] - target[i]) * (prediction[i] - target[i])
                    for (j in 0 until hidden) w2[i][j] -= (deltaOut[i] * h[j] * rate).coerceIn(-0.02, 0.02)
                    b2[i] -= (deltaOut[i] * rate).coerceIn(-0.02, 0.02)
                }
                for (j in 0 until hidden) {
                    for (i in 0 until INPUTS) w1[j][i] -= (deltaHidden[j] * input[i] * rate).coerceIn(-0.02, 0.02)
                    b1[j] -= (deltaHidden[j] * rate).coerceIn(-0.02, 0.02)
                }
            }
            onEpoch(epoch + 1, loss / (pairs.size * INPUTS))
        }
    }

    fun predict(input: FloatArray): FloatArray {
        require(input.size == INPUTS && input.all { it.isFinite() && it in 0f..1f })
        val result = forwardOutput(forwardHidden(DoubleArray(INPUTS) { input[it].toDouble() }))
        return FloatArray(INPUTS) { result[it].toFloat().coerceIn(0f, 1f) }
    }

    private fun forwardHidden(x: DoubleArray) = DoubleArray(hidden) { j ->
        var sum = b1[j]
        for (i in 0 until INPUTS) sum += w1[j][i] * x[i]
        kotlin.math.tanh(sum)
    }
    private fun forwardOutput(h: DoubleArray) = DoubleArray(INPUTS) { i ->
        var sum = b2[i]
        for (j in 0 until hidden) sum += w2[i][j] * h[j]
        1.0 / (1.0 + exp(-sum.coerceIn(-30.0, 30.0)))
    }

    fun writeTo(output: OutputStream) {
        val d = DataOutputStream(output)
        d.writeInt(MAGIC); d.writeInt(1); d.writeInt(hidden)
        fun matrix(m: Array<DoubleArray>) { d.writeInt(m.size); d.writeInt(m[0].size); m.forEach { row -> row.forEach(d::writeDouble) } }
        fun vector(v: DoubleArray) { d.writeInt(v.size); v.forEach(d::writeDouble) }
        matrix(w1); vector(b1); matrix(w2); vector(b2); d.flush()
    }

    fun readFrom(input: InputStream): ImagePairNetwork {
        val d = DataInputStream(input)
        require(d.readInt() == MAGIC && d.readInt() == 1) { "Неверный формат визуальной модели" }
        val size = d.readInt()
        require(size in 16..256)
        fun matrix(rows: Int, cols: Int): Array<DoubleArray> {
            require(d.readInt() == rows && d.readInt() == cols)
            return Array(rows) { DoubleArray(cols) { d.readDouble().also { v -> require(v.isFinite()) } } }
        }
        fun vector(n: Int): DoubleArray {
            require(d.readInt() == n)
            return DoubleArray(n) { d.readDouble().also { v -> require(v.isFinite()) } }
        }
        val a = matrix(size, INPUTS); val ab = vector(size)
        val b = matrix(INPUTS, size); val bb = vector(INPUTS)
        return ImagePairNetwork(size, a, ab, b, bb)
    }
}
