package com.neurocreate

import kotlin.math.exp
import kotlin.math.max
import kotlin.math.pow
import kotlin.random.Random

enum class Optimizer { SGD, MOMENTUM, ADAM, RMSPROP, ADAGRAD }
enum class Activation { RELU, SIGMOID, TANH, LINEAR }

data class TrainingConfig(
    val hiddenLayers: List<Int> = listOf(8, 8),
    val epochs: Int = 1000,
    val learningRate: Double = 0.03,
    val optimizer: Optimizer = Optimizer.ADAM,
    val activation: Activation = Activation.RELU
)

data class TrainingPoint(val epoch: Int, val loss: Double)
data class TrainingResult(val history: List<TrainingPoint>, val predictions: List<DoubleArray>)

class DenseNetwork(
    inputSize: Int,
    private val outputSize: Int,
    private val config: TrainingConfig,
    seed: Int = 42
) {
    private val sizes = listOf(inputSize) + config.hiddenLayers + outputSize
    private val weights = mutableListOf<Array<DoubleArray>>()
    private val biases = mutableListOf<DoubleArray>()
    private val mW = mutableListOf<Array<DoubleArray>>()
    private val vW = mutableListOf<Array<DoubleArray>>()
    private val mB = mutableListOf<DoubleArray>()
    private val vB = mutableListOf<DoubleArray>()
    private var step = 0

    init {
        require(inputSize > 0 && outputSize > 0)
        require(config.hiddenLayers.isNotEmpty() && config.hiddenLayers.all { it in 1..512 })
        val random = Random(seed)
        for (l in 0 until sizes.lastIndex) {
            val fanIn = sizes[l]
            val fanOut = sizes[l + 1]
            val scale = kotlin.math.sqrt(2.0 / fanIn)
            weights += Array(fanOut) { DoubleArray(fanIn) { (random.nextDouble() * 2.0 - 1.0) * scale } }
            biases += DoubleArray(fanOut)
            mW += Array(fanOut) { DoubleArray(fanIn) }
            vW += Array(fanOut) { DoubleArray(fanIn) }
            mB += DoubleArray(fanOut)
            vB += DoubleArray(fanOut)
        }
    }

    private fun activate(x: Double): Double = when (config.activation) {
        Activation.RELU -> max(0.0, x)
        Activation.SIGMOID -> 1.0 / (1.0 + exp(-x.coerceIn(-40.0, 40.0)))
        Activation.TANH -> kotlin.math.tanh(x)
        Activation.LINEAR -> x
    }

    private fun derivative(z: Double, a: Double): Double = when (config.activation) {
        Activation.RELU -> if (z > 0.0) 1.0 else 0.0
        Activation.SIGMOID -> a * (1.0 - a)
        Activation.TANH -> 1.0 - a * a
        Activation.LINEAR -> 1.0
    }

    fun predict(input: DoubleArray): DoubleArray {
        require(input.size == sizes.first())
        var a = input
        for (l in weights.indices) {
            val z = DoubleArray(weights[l].size) { j ->
                biases[l][j] + weights[l][j].indices.sumOf { i -> weights[l][j][i] * a[i] }
            }
            a = if (l == weights.lastIndex) z else DoubleArray(z.size) { j -> activate(z[j]) }
        }
        return a
    }

    fun train(
        inputs: List<DoubleArray>,
        targets: List<DoubleArray>,
        epochs: Int,
        onProgress: (Int, Double) -> Unit
    ): TrainingResult {
        require(inputs.isNotEmpty() && inputs.size == targets.size)
        require(inputs.all { it.size == sizes.first() } && targets.all { it.size == outputSize })
        val history = mutableListOf<TrainingPoint>()
        val batchSize = minOf(16, inputs.size)
        val totalEpochs = epochs.coerceIn(1, 100_000)

        for (epoch in 1..totalEpochs) {
            var epochLoss = 0.0
            val order = inputs.indices.shuffled()
            for (start in order.indices step batchSize) {
                val batch = order.drop(start).take(batchSize)
                val gW = weights.map { layer -> Array(layer.size) { DoubleArray(layer[0].size) } }
                val gB = biases.map { DoubleArray(it.size) }

                for (idx in batch) {
                    val activations = mutableListOf(inputs[idx])
                    val zs = mutableListOf<DoubleArray>()
                    var a = inputs[idx]
                    for (l in weights.indices) {
                        val z = DoubleArray(weights[l].size) { j ->
                            biases[l][j] + weights[l][j].indices.sumOf { i -> weights[l][j][i] * a[i] }
                        }
                        zs += z
                        a = if (l == weights.lastIndex) z else DoubleArray(z.size) { j -> activate(z[j]) }
                        activations += a
                    }

                    val target = targets[idx]
                    val output = activations.last()
                    epochLoss += output.indices.sumOf { (output[it] - target[it]).pow(2) } / outputSize
                    var delta = DoubleArray(outputSize) { j -> 2.0 * (output[j] - target[j]) / outputSize }

                    for (l in weights.indices.reversed()) {
                        for (j in delta.indices) {
                            gB[l][j] += delta[j]
                            for (i in activations[l].indices) gW[l][j][i] += delta[j] * activations[l][i]
                        }
                        if (l > 0) {
                            delta = DoubleArray(sizes[l]) { i ->
                                (0 until sizes[l + 1]).sumOf { j -> weights[l][j][i] * delta[j] } *
                                    derivative(zs[l - 1][i], activations[l][i])
                            }
                        }
                    }
                }
                applyGradients(gW, gB, batch.size)
            }

            epochLoss /= inputs.size
            if (!epochLoss.isFinite()) error("Ошибка: значение Loss стало бесконечным")
            if (epoch == 1 || epoch % 10 == 0 || epoch == totalEpochs) {
                history += TrainingPoint(epoch, epochLoss)
                onProgress(epoch, epochLoss)
            }
        }
        return TrainingResult(history, inputs.map { predict(it) })
    }

    private fun applyGradients(gW: List<Array<DoubleArray>>, gB: List<DoubleArray>, count: Int) {
        step++
        val lr = config.learningRate.coerceIn(1e-6, 1.0)
        val beta1 = 0.9
        val beta2 = 0.999

        fun update(g: Double, m: DoubleArray, v: DoubleArray, index: Int): Double = when (config.optimizer) {
            Optimizer.SGD -> g
            Optimizer.MOMENTUM -> {
                m[index] = 0.9 * m[index] + g
                m[index]
            }
            Optimizer.ADAM -> {
                m[index] = beta1 * m[index] + (1.0 - beta1) * g
                v[index] = beta2 * v[index] + (1.0 - beta2) * g * g
                (m[index] / (1.0 - beta1.pow(step.toDouble()))) /
                    (kotlin.math.sqrt(v[index] / (1.0 - beta2.pow(step.toDouble()))) + 1e-8)
            }
            Optimizer.RMSPROP -> {
                v[index] = 0.99 * v[index] + 0.01 * g * g
                g / (kotlin.math.sqrt(v[index]) + 1e-8)
            }
            Optimizer.ADAGRAD -> {
                v[index] += g * g
                g / (kotlin.math.sqrt(v[index]) + 1e-8)
            }
        }

        for (l in weights.indices) {
            val flatM = mW[l].flatMap { it.toList() }.toMutableList()
            val flatV = vW[l].flatMap { it.toList() }.toMutableList()
            var k = 0
            for (j in weights[l].indices) {
                val gb = gB[l][j] / count
                biases[l][j] -= lr * update(gb, mB[l], vB[l], j)
                for (i in weights[l][j].indices) {
                    val g = gW[l][j][i] / count
                    val m = doubleArrayOf(flatM[k])
                    val v = doubleArrayOf(flatV[k])
                    weights[l][j][i] -= lr * update(g, m, v, 0)
                    flatM[k] = m[0]
                    flatV[k] = v[0]
                    k++
                }
            }
            k = 0
            for (j in mW[l].indices) for (i in mW[l][j].indices) {
                mW[l][j][i] = flatM[k]
                vW[l][j][i] = flatV[k]
                k++
            }
        }
    }
}

object ExampleData {
    fun xor() = listOf(
        doubleArrayOf(0.0, 0.0) to doubleArrayOf(0.0),
        doubleArrayOf(0.0, 1.0) to doubleArrayOf(1.0),
        doubleArrayOf(1.0, 0.0) to doubleArrayOf(1.0),
        doubleArrayOf(1.0, 1.0) to doubleArrayOf(0.0)
    )

    fun and() = listOf(
        doubleArrayOf(0.0, 0.0) to doubleArrayOf(0.0),
        doubleArrayOf(0.0, 1.0) to doubleArrayOf(0.0),
        doubleArrayOf(1.0, 0.0) to doubleArrayOf(0.0),
        doubleArrayOf(1.0, 1.0) to doubleArrayOf(1.0)
    )
}
