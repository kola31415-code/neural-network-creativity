package com.neurocreate

import java.io.DataInputStream
import java.io.DataOutputStream
import java.io.InputStream
import java.io.OutputStream
import java.util.concurrent.CancellationException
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
    val activation: Activation = Activation.RELU,
    val batchSize: Int = 16
)

data class TrainingPoint(val epoch: Int, val loss: Double, val validationLoss: Double, val validationMae: Double)
data class TrainingResult(val history: List<TrainingPoint>, val predictions: List<DoubleArray>, val expected: List<DoubleArray>)

enum class ArithmeticOperation { ADD, SUBTRACT, MULTIPLY, DIVIDE }
data class CalculatorDataset(
    val training: List<Pair<DoubleArray, DoubleArray>>,
    val validation: List<Pair<DoubleArray, DoubleArray>>,
    val outputScale: Double
)

class DenseNetwork(
    val inputSize: Int,
    val outputSize: Int,
    val config: TrainingConfig,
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
    private var featureMeans: DoubleArray? = null
    private var featureScales: DoubleArray? = null

    init {
        require(inputSize in 1..256 && outputSize in 1..32)
        require(config.hiddenLayers.size in 1..8 && config.hiddenLayers.all { it in 1..256 })
        require(config.learningRate.isFinite() && config.learningRate in 1e-6..1.0)
        require(config.batchSize in 1..512)
        require(sizes.zipWithNext().sumOf { (a, b) -> a.toLong() * b + b } <= 500_000L)
        val random = Random(seed)
        for (l in 0 until sizes.lastIndex) {
            val fanIn = sizes[l]
            val fanOut = sizes[l + 1]
            val scale = when (config.activation) {
                Activation.RELU -> kotlin.math.sqrt(2.0 / fanIn)
                Activation.SIGMOID, Activation.TANH, Activation.LINEAR -> kotlin.math.sqrt(2.0 / (fanIn + fanOut))
            }
            weights += Array(fanOut) { DoubleArray(fanIn) { (random.nextDouble() * 2.0 - 1.0) * scale } }
            biases += DoubleArray(fanOut)
            mW += Array(fanOut) { DoubleArray(fanIn) }
            vW += Array(fanOut) { DoubleArray(fanIn) }
            mB += DoubleArray(fanOut)
            vB += DoubleArray(fanOut)
            sW += Array(fanOut) { DoubleArray(fanIn) }
            sB += DoubleArray(fanOut)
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
        val means = featureMeans
        val scales = featureScales
        var a = if (means != null && scales != null) DoubleArray(input.size) { (input[it] - means[it]) / scales[it] } else input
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
        ensureActive: () -> Unit = { if (Thread.currentThread().isInterrupted) throw CancellationException("Обучение отменено") }
    ): TrainingResult {
        require(inputs.isNotEmpty() && inputs.size <= 20_000 && inputs.size == targets.size)
        require(epochs in 1..100_000)
        val parameterCount = sizes.zipWithNext().sumOf { (a, b) -> a.toLong() * b + b }
        require(parameterCount <= 500_000L)
        require(epochs.toLong() * inputs.size * parameterCount <= 250_000_000L) {
            "Слишком большой объём вычислений для одного запуска"
        }
        require(inputs.all { it.size == sizes.first() && it.all(Double::isFinite) })
        if (featureMeans == null) {
            featureMeans = DoubleArray(sizes.first()) { column -> inputs.sumOf { it[column] } / inputs.size }
            featureScales = DoubleArray(sizes.first()) { column ->
                val mean = featureMeans!![column]
                kotlin.math.sqrt(inputs.sumOf { (it[column] - mean) * (it[column] - mean) } / inputs.size).takeIf { it > 1e-12 } ?: 1.0
            }
        }
        val normalizedInputs = inputs.map { row -> DoubleArray(row.size) { (row[it] - featureMeans!![it]) / featureScales!![it] } }
        require(targets.all { it.size == outputSize && it.all(Double::isFinite) })
        require(validationInputs.isNotEmpty() && validationInputs.size <= 5_000 && validationInputs.size == validationTargets.size)
        require(validationInputs.size.toLong() * parameterCount <= 25_000_000L) {
            "Слишком большой объём проверочных вычислений"
        }
        require(validationInputs.all { it.size == sizes.first() && it.all(Double::isFinite) })
        require(validationTargets.all { it.size == outputSize && it.all(Double::isFinite) })
        val history = mutableListOf<TrainingPoint>()
        val actualBatchSize = minOf(config.batchSize, inputs.size)
        val totalEpochs = epochs.coerceIn(1, 100_000)

        val progressInterval = maxOf(1, totalEpochs / 100)
        for (epoch in 1..totalEpochs) {
            ensureActive()
            var epochLoss = 0.0
            val order = inputs.indices.shuffled()
            for (start in order.indices step actualBatchSize) {
                ensureActive()
                val batchEnd = minOf(start + actualBatchSize, order.size)
                val gW = weights.map { layer -> Array(layer.size) { DoubleArray(layer[0].size) } }
                val gB = biases.map { DoubleArray(it.size) }

                for (position in start until batchEnd) {
                    ensureActive()
                    val idx = order[position]
                    val activations = mutableListOf(normalizedInputs[idx])
                    val zs = mutableListOf<DoubleArray>()
                    var a = normalizedInputs[idx]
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
                applyGradients(gW, gB, batchEnd - start)
            }

            epochLoss /= inputs.size
            if (!epochLoss.isFinite()) error("Ошибка: значение Loss стало бесконечным")
            if (epoch == 1 || epoch % progressInterval == 0 || epoch == totalEpochs) {
                val metrics = validationMetrics(validationInputs, validationTargets, ensureActive)
                history += TrainingPoint(epoch, epochLoss, metrics.first, metrics.second)
                onProgress(epoch, epochLoss)
            }
        }
        ensureActive()
        return TrainingResult(history, validationInputs.map { predict(it) }, validationTargets)
    }

    private fun validationMetrics(inputs: List<DoubleArray>, targets: List<DoubleArray>, ensureActive: () -> Unit): Pair<Double, Double> {
        var squaredError = 0.0
        var absoluteError = 0.0
        var count = 0
        inputs.indices.forEach { index ->
            ensureActive()
            val prediction = predict(inputs[index])
            for (j in prediction.indices) {
                val error = prediction[j] - targets[index][j]
                squaredError += error * error
                absoluteError += kotlin.math.abs(error)
                count++
            }
        }
        return (squaredError / count) to (absoluteError / count)
    }

    /** Defensive copy for model inspection and weight visualizations. */
    fun weightMatricesSnapshot(): List<Array<DoubleArray>> =
        weights.map { layer -> Array(layer.size) { row -> layer[row].copyOf() } }

    fun writeTo(output: OutputStream) {
        val data = DataOutputStream(output)
        data.writeInt(MODEL_MAGIC); data.writeInt(MODEL_VERSION)
        data.writeInt(sizes.first()); data.writeInt(outputSize)
        data.writeInt(config.hiddenLayers.size); config.hiddenLayers.forEach(data::writeInt)
        data.writeInt(config.epochs); data.writeDouble(config.learningRate)
        data.writeInt(config.optimizer.ordinal); data.writeInt(config.activation.ordinal)
        data.writeInt(config.batchSize); data.writeInt(step)
        data.writeBoolean(featureMeans != null && featureScales != null)
        featureMeans?.let { values -> values.forEach(data::writeDouble) }
        featureScales?.let { values -> values.forEach(data::writeDouble) }
        fun writeVector(values: DoubleArray) { values.forEach(data::writeDouble) }
        fun writeMatrices(values: List<Array<DoubleArray>>) { values.forEach { layer -> layer.forEach { writeVector(it) } } }
        fun writeVectors(values: List<DoubleArray>) { values.forEach { writeVector(it) } }
        writeMatrices(weights); writeVectors(biases)
        writeMatrices(mW); writeMatrices(vW); writeVectors(mB); writeVectors(vB); writeMatrices(sW); writeVectors(sB)
        data.flush()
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
                    val mHat = (beta1 * m[index] + (1.0 - beta1) * g) / (1.0 - beta1.pow(step.toDouble()))
                    val vHat = v[index] / (1.0 - beta2.pow(step.toDouble()))
                    mHat / (kotlin.math.sqrt(vHat) + 1e-8)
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

    companion object {
        private const val MODEL_MAGIC = 0x4E43524D
        private const val MODEL_VERSION = 1

        fun readFrom(input: InputStream): DenseNetwork {
            val data = DataInputStream(input)
            require(data.readInt() == MODEL_MAGIC) { "Неверный формат файла модели" }
            require(data.readInt() == MODEL_VERSION) { "Версия файла модели не поддерживается" }
            val inputSize = data.readInt()
            val outputSize = data.readInt()
            val hiddenCount = data.readInt()
            require(inputSize in 1..256 && outputSize in 1..32 && hiddenCount in 1..8) { "Некорректная архитектура модели" }
            val hidden = List(hiddenCount) { data.readInt().also { value -> require(value in 1..256) } }
            val epochs = data.readInt()
            val learningRate = data.readDouble()
            val optimizer = Optimizer.entries.getOrNull(data.readInt()) ?: error("Неизвестный оптимизатор")
            val activation = Activation.entries.getOrNull(data.readInt()) ?: error("Неизвестная функция активации")
            val batchSize = data.readInt()
            val step = data.readInt()
            val hasScaler = data.readBoolean()
            require(epochs in 1..100_000 && learningRate.isFinite() && learningRate in 1e-6..1.0 && batchSize in 1..512 && step >= 0)
            val model = DenseNetwork(inputSize, outputSize, TrainingConfig(hidden, epochs, learningRate, optimizer, activation, batchSize))
            if (hasScaler) {
                model.featureMeans = DoubleArray(inputSize) { data.readDouble().also { value -> require(value.isFinite()) } }
                model.featureScales = DoubleArray(inputSize) { data.readDouble().also { value -> require(value.isFinite() && value > 0.0) } }
            }
            fun readVector(expected: Int): DoubleArray = DoubleArray(expected) {
                data.readDouble().also { value -> require(value.isFinite()) { "Файл модели содержит некорректные числа" } }
            }
            fun readMatrices(target: List<Array<DoubleArray>>) {
                target.forEach { layer -> layer.forEach { row -> readVector(row.size).copyInto(row) } }
            }
            fun readVectors(target: List<DoubleArray>) {
                target.forEach { row -> readVector(row.size).copyInto(row) }
            }
            readMatrices(model.weights); readVectors(model.biases)
            readMatrices(model.mW); readMatrices(model.vW); readVectors(model.mB); readVectors(model.vB)
            readMatrices(model.sW); readVectors(model.sB)
            model.step = step
            return model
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

    fun or() = listOf(
        doubleArrayOf(0.0, 0.0) to doubleArrayOf(0.0),
        doubleArrayOf(0.0, 1.0) to doubleArrayOf(1.0),
        doubleArrayOf(1.0, 0.0) to doubleArrayOf(1.0),
        doubleArrayOf(1.0, 1.0) to doubleArrayOf(1.0)
    )

    fun nand() = listOf(
        doubleArrayOf(0.0, 0.0) to doubleArrayOf(1.0),
        doubleArrayOf(0.0, 1.0) to doubleArrayOf(1.0),
        doubleArrayOf(1.0, 0.0) to doubleArrayOf(1.0),
        doubleArrayOf(1.0, 1.0) to doubleArrayOf(0.0)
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
