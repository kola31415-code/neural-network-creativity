package com.neurocreate

import kotlin.math.exp
import kotlin.math.max
import kotlin.math.pow
import kotlin.random.Random

enum class Optimizer { SGD, MOMENTUM, ADAM, ADAMW, NADAM, RMSPROP, ADAGRAD, ADADELTA, LION }
enum class Activation { RELU, SIGMOID, TANH, LINEAR }

data class TrainingConfig(
    val hiddenLayers: List<Int> = listOf(8, 8),
    val epochs: Int = 1000,
    val learningRate: Double = 0.03,
    val optimizer: Optimizer = Optimizer.ADAM,
    val activation: Activation = Activation.RELU
)

data class TrainingPoint(val epoch: Int, val loss: Double)
data class TrainingResult(val history: List<TrainingPoint>, val predictions: List<DoubleArray>, val expected: List<DoubleArray>)

enum class ArithmeticOperation { ADD, SUBTRACT, MULTIPLY, DIVIDE }
data class CalculatorDataset(
    val training: List<Pair<DoubleArray, DoubleArray>>,
    val validation: List<Pair<DoubleArray, DoubleArray>>,
    val outputScale: Double
)

/**
 * Deterministically reserves a holdout subset that is never used for gradient updates.
 * The caller should use the returned first list for training and the second for evaluation.
 */
internal fun splitTrainingValidation(
    data: List<Pair<DoubleArray, DoubleArray>>,
    validationFraction: Double = 0.2,
    seed: Int = 42
): Pair<List<Pair<DoubleArray, DoubleArray>>, List<Pair<DoubleArray, DoubleArray>>> {
    require(data.size >= 2) { "Для независимой проверки нужны минимум два примера." }
    require(validationFraction.isFinite() && validationFraction in 0.1..0.5)
    val validationCount = (data.size * validationFraction).toInt().coerceIn(1, data.size - 1)
    val indices = data.indices.toMutableList()
    indices.shuffle(Random(seed))
    val validationIndices = indices.take(validationCount).toSet()
    val training = data.filterIndexed { index, _ -> index !in validationIndices }
    val validation = data.filterIndexed { index, _ -> index in validationIndices }
    return training to validation
}

class DenseNetwork(
    inputSize: Int,
    internal val outputSize: Int,
    internal val config: TrainingConfig,
    seed: Int = 42
) {
    private val sizes = listOf(inputSize) + config.hiddenLayers + outputSize
    private val weights = mutableListOf<Array<DoubleArray>>()
    private val biases = mutableListOf<DoubleArray>()
    private val mW = mutableListOf<Array<DoubleArray>>()
    private val vW = mutableListOf<Array<DoubleArray>>()
    private val mB = mutableListOf<DoubleArray>()
    private val vB = mutableListOf<DoubleArray>()
    private val sW = mutableListOf<Array<DoubleArray>>()
    private val sB = mutableListOf<DoubleArray>()
    private var step = 0

    init {
        require(inputSize in 1..256 && outputSize in 1..128)
        require(config.hiddenLayers.size in 1..8 && config.hiddenLayers.all { it in 1..256 })
        require(config.epochs in 1..100_000)
        require(config.learningRate.isFinite() && config.learningRate in 1e-6..1.0)
        require(sizes.zipWithNext().sumOf { (a, b) -> a.toLong() * b + b } <= 500_000L)
        val random = Random(seed)
        for (l in 0 until sizes.lastIndex) {
            val fanIn = sizes[l]
            val fanOut = sizes[l + 1]
            // Uniform[-limit, limit] has variance limit²/3; these bounds give He/Xavier variance.
            val limit = when (config.activation) {
                Activation.RELU -> kotlin.math.sqrt(6.0 / fanIn)
                Activation.SIGMOID, Activation.TANH, Activation.LINEAR ->
                    kotlin.math.sqrt(6.0 / (fanIn + fanOut))
            }
            weights += Array(fanOut) { DoubleArray(fanIn) { (random.nextDouble() * 2.0 - 1.0) * limit } }
            biases += DoubleArray(fanOut)
            mW += Array(fanOut) { DoubleArray(fanIn) }
            vW += Array(fanOut) { DoubleArray(fanIn) }
            mB += DoubleArray(fanOut)
            vB += DoubleArray(fanOut)
            sW += Array(fanOut) { DoubleArray(fanIn) }
            sB += DoubleArray(fanOut)
        }
    }


    internal fun inputSizeForStorage(): Int = sizes.first()
    internal fun outputSizeForStorage(): Int = outputSize
    internal fun configForStorage(): TrainingConfig = config
    internal fun exportParameters(): List<DoubleArray> = weights.indices.map { layer ->
        val flat = ArrayList<Double>()
        weights[layer].forEach { row -> row.forEach { flat += it } }
        biases[layer].forEach { flat += it }
        flat.toDoubleArray()
    }
    internal fun importParameters(parameters: List<DoubleArray>) {
        require(parameters.size == weights.size)
        weights.indices.forEach { layer ->
            val expected = weights[layer].sumOf { it.size } + biases[layer].size
            require(parameters[layer].size == expected && parameters[layer].all(Double::isFinite))
            var cursor = 0
            weights[layer].forEach { row -> row.indices.forEach { i -> row[i] = parameters[layer][cursor++] } }
            biases[layer].indices.forEach { i -> biases[layer][i] = parameters[layer][cursor++] }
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
        require(input.size == sizes.first() && input.all(Double::isFinite))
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
        onProgress: (Int, Double) -> Unit,
        validationInputs: List<DoubleArray> = inputs,
        validationTargets: List<DoubleArray> = targets,
        shouldStop: () -> Boolean = { false }
    ): TrainingResult {
        require(inputs.isNotEmpty() && inputs.size <= 20_000 && inputs.size == targets.size)
        require(epochs in 1..100_000)
        val parameterCount = sizes.zipWithNext().sumOf { (a, b) -> a.toLong() * b + b }
        require(parameterCount <= 500_000L)
        require(epochs.toLong() * inputs.size * parameterCount <= 250_000_000L) {
            "Слишком большой объём вычислений для одного запуска"
        }
        require(inputs.all { it.size == sizes.first() && it.all(Double::isFinite) })
        require(outputSize in 1..128 && targets.all { it.size == outputSize && it.all(Double::isFinite) })
        require(validationInputs.size <= 5_000 && validationInputs.size == validationTargets.size)
        require(validationInputs.size.toLong() * parameterCount <= 25_000_000L) {
            "Слишком большой объём проверочных вычислений"
        }
        require(validationInputs.all { it.size == sizes.first() && it.all(Double::isFinite) })
        require(validationTargets.all { it.size == outputSize && it.all(Double::isFinite) })
        val history = mutableListOf<TrainingPoint>()
        val batchSize = minOf(16, inputs.size)
        val totalEpochs = epochs.coerceIn(1, 100_000)

        val progressInterval = maxOf(1, totalEpochs / 100)
        for (epoch in 1..totalEpochs) {
            if (shouldStop()) {
                require(history.isNotEmpty()) { "Обучение остановлено до первой эпохи. Результат не сформирован." }
                break
            }
            var epochLoss = 0.0
            var processedEpoch = 0
            var stopped = false
            val order = inputs.indices.shuffled()
            for (start in order.indices step batchSize) {
                val batchEnd = minOf(start + batchSize, order.size)
                val gW = weights.map { layer -> Array(layer.size) { DoubleArray(layer[0].size) } }
                val gB = biases.map { DoubleArray(it.size) }
                var processedBatch = 0

                for (position in start until batchEnd) {
                    if (shouldStop()) {
                        stopped = true
                        break
                    }
                    val idx = order[position]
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
                    processedBatch++
                    processedEpoch++
                }
                if (processedBatch > 0) {
                    applyGradients(gW, gB, processedBatch)
                }
                if (stopped) break
            }

            if (processedEpoch == 0) {
                require(history.isNotEmpty()) { "Обучение остановлено до первого обновления весов." }
                break
            }
            epochLoss /= processedEpoch
            if (!epochLoss.isFinite()) error("Ошибка: значение Loss стало бесконечным")
            if (epoch == 1 || epoch % progressInterval == 0 || epoch == totalEpochs || stopped) {
                history += TrainingPoint(epoch, epochLoss)
                onProgress(epoch, epochLoss)
            }
            if (stopped) break
        }
        return TrainingResult(history, validationInputs.map { predict(it) }, validationTargets)
    }

    private fun applyGradients(gW: List<Array<DoubleArray>>, gB: List<DoubleArray>, count: Int) {
        step++
        val lr = config.learningRate.coerceIn(1e-6, 1.0)
        val beta1 = 0.9
        val beta2 = 0.999

        fun update(g: Double, m: DoubleArray, v: DoubleArray, acc: DoubleArray, index: Int): Double =
            when (config.optimizer) {
                Optimizer.SGD -> g
                Optimizer.MOMENTUM -> { m[index] = 0.9 * m[index] + g; m[index] }
                Optimizer.ADAM, Optimizer.ADAMW -> {
                    m[index] = beta1 * m[index] + (1.0 - beta1) * g
                    v[index] = beta2 * v[index] + (1.0 - beta2) * g * g
                    (m[index] / (1.0 - beta1.pow(step.toDouble()))) /
                        (kotlin.math.sqrt(v[index] / (1.0 - beta2.pow(step.toDouble()))) + 1e-8)
                }
                Optimizer.NADAM -> {
                    m[index] = beta1 * m[index] + (1.0 - beta1) * g
                    v[index] = beta2 * v[index] + (1.0 - beta2) * g * g
                    val biasCorrection1 = 1.0 - beta1.pow(step.toDouble())
                    val biasCorrection2 = 1.0 - beta2.pow(step.toDouble())
                    val mHat = m[index] / biasCorrection1
                    val vHat = v[index] / biasCorrection2
                    val nesterovMoment = beta1 * mHat + (1.0 - beta1) * g / biasCorrection1
                    nesterovMoment / (kotlin.math.sqrt(vHat) + 1e-8)
                }
                Optimizer.RMSPROP -> { v[index] = 0.99 * v[index] + 0.01 * g * g; g / (kotlin.math.sqrt(v[index]) + 1e-8) }
                Optimizer.ADAGRAD -> { v[index] += g * g; g / (kotlin.math.sqrt(v[index]) + 1e-8) }
                Optimizer.ADADELTA -> {
                    v[index] = 0.95 * v[index] + 0.05 * g * g
                    val delta = kotlin.math.sqrt(acc[index] + 1e-6) / kotlin.math.sqrt(v[index] + 1e-6) * g
                    acc[index] = 0.95 * acc[index] + 0.05 * delta * delta
                    delta
                }
                Optimizer.LION -> {
                    val direction = kotlin.math.sign(0.9 * m[index] + 0.1 * g)
                    m[index] = 0.99 * m[index] + 0.01 * g
                    direction
                }
            }

        for (l in weights.indices) {
            for (j in weights[l].indices) {
                val gb = gB[l][j] / count
                val biasUpdate = update(gb, mB[l], vB[l], sB[l], j)
                biases[l][j] -= lr * biasUpdate
                for (i in weights[l][j].indices) {
                    val g = gW[l][j][i] / count
                    val weightUpdate = update(g, mW[l][j], vW[l][j], sW[l][j], i)
                    val decay = if (config.optimizer == Optimizer.ADAMW) 0.01 * weights[l][j][i] else 0.0
                    weights[l][j][i] -= lr * (weightUpdate + decay)
                }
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

    fun calculator(operation: ArithmeticOperation, trainingCount: Int = 512, validationCount: Int = 64): CalculatorDataset {
        val scale = when (operation) {
            ArithmeticOperation.ADD, ArithmeticOperation.SUBTRACT -> 20.0
            ArithmeticOperation.MULTIPLY -> 100.0
            ArithmeticOperation.DIVIDE -> 20.0
        }
        fun make(count: Int, seed: Int): List<Pair<DoubleArray, DoubleArray>> {
            val random = Random(seed)
            return List(count) {
                val a = random.nextDouble(-10.0, 10.0)
                val b = if (operation == ArithmeticOperation.DIVIDE) {
                    val magnitude = random.nextDouble(0.5, 10.0)
                    if (random.nextBoolean()) magnitude else -magnitude
                } else random.nextDouble(-10.0, 10.0)
                val result = when (operation) {
                    ArithmeticOperation.ADD -> a + b
                    ArithmeticOperation.SUBTRACT -> a - b
                    ArithmeticOperation.MULTIPLY -> a * b
                    ArithmeticOperation.DIVIDE -> a / b
                }
                doubleArrayOf(a / 10.0, b / 10.0) to doubleArrayOf(result / scale)
            }
        }
        return CalculatorDataset(make(trainingCount, 101), make(validationCount, 202), scale)
    }
}
