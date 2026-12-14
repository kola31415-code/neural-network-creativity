package com.neurocreate

import kotlin.math.exp
import kotlin.math.ln
import kotlin.math.sqrt
import kotlin.random.Random

/**
 * One image in channel-first (CHW) layout. Pixel values must be finite and normalized to [0, 1].
 */
data class CnnImage(val pixels: DoubleArray, val label: Int)

data class CnnConfig(
    val imageWidth: Int,
    val imageHeight: Int,
    val inputChannels: Int = 1,
    val filters: Int = 8,
    val kernelSize: Int = 3,
    val poolSize: Int = 2,
    val classes: Int = 10,
    val learningRate: Double = 0.01,
    val seed: Int = 42
)

data class CnnTrainingPoint(
    val epoch: Int,
    val loss: Double,
    val accuracyPercent: Double,
    val validationAccuracyPercent: Double
)

/**
 * Small trainable CNN for on-device image classification.
 *
 * Architecture: valid convolution -> ReLU -> non-overlapping max-pooling -> linear classifier.
 * Input layout is CHW; callers should resize/normalize images before constructing CnnImage.
 * This intentionally has no network or native-runtime dependency.
 */
class ConvolutionalClassifier(val config: CnnConfig) {
    private val convWidth = config.imageWidth - config.kernelSize + 1
    private val convHeight = config.imageHeight - config.kernelSize + 1
    private val poolWidth = convWidth / config.poolSize
    private val poolHeight = convHeight / config.poolSize
    private val featureCount = config.filters * poolWidth * poolHeight
    private val parameterCount: Long
    private val random = Random(config.seed)

    private val kernels: Array<Array<Array<DoubleArray>>>
    private val convBias = DoubleArray(config.filters)
    private val denseWeights: Array<DoubleArray>
    private val denseBias = DoubleArray(config.classes)

    private data class ForwardPass(
        val probabilities: DoubleArray,
        val pooled: DoubleArray,
        val maxIndices: IntArray,
        val convActivated: Array<DoubleArray>
    )

    init {
        require(config.imageWidth in 8..256 && config.imageHeight in 8..256)
        require(config.inputChannels in 1..4)
        require(config.filters in 1..32)
        require(config.kernelSize in 1..7 && config.kernelSize <= minOf(config.imageWidth, config.imageHeight))
        require(config.poolSize in 2..4)
        require(config.classes in 2..128)
        require(config.learningRate.isFinite() && config.learningRate in 1e-5..0.2)
        require(poolWidth >= 1 && poolHeight >= 1)
        require(config.imageWidth.toLong() * config.imageHeight * config.inputChannels <= 262_144L)

        val convolutionParameters = config.filters.toLong() *
            (config.inputChannels.toLong() * config.kernelSize * config.kernelSize + 1L)
        val denseParameters = config.classes.toLong() * featureCount + config.classes
        parameterCount = convolutionParameters + denseParameters
        require(parameterCount <= MAX_PARAMETERS) { "Архитектура содержит слишком много параметров." }

        val kernelScale = sqrt(2.0 / (config.inputChannels * config.kernelSize * config.kernelSize))
        kernels = Array(config.filters) {
            Array(config.inputChannels) {
                Array(config.kernelSize) {
                    DoubleArray(config.kernelSize) { (random.nextDouble() * 2.0 - 1.0) * kernelScale }
                }
            }
        }
        val denseScale = sqrt(2.0 / featureCount)
        denseWeights = Array(config.classes) {
            DoubleArray(featureCount) { (random.nextDouble() * 2.0 - 1.0) * denseScale }
        }
    }

    fun probabilities(image: CnnImage): DoubleArray {
        validateImage(image)
        return forward(image.pixels).probabilities.copyOf()
    }

    fun predict(image: CnnImage): Int {
        val output = probabilities(image)
        return output.indices.maxByOrNull { output[it] } ?: 0
    }

    fun train(
        training: List<CnnImage>,
        validation: List<CnnImage> = training,
        epochs: Int,
        onProgress: (CnnTrainingPoint) -> Unit = {},
        shouldStop: () -> Boolean = { false }
    ): List<CnnTrainingPoint> {
        require(training.isNotEmpty() && training.size <= MAX_TRAINING_IMAGES)
        require(validation.isNotEmpty() && validation.size <= MAX_VALIDATION_IMAGES)
        require(epochs in 1..MAX_EPOCHS)
        training.forEach(::validateImage)
        validation.forEach(::validateImage)
        val estimatedWork = epochs.toLong() * training.size *
            (config.filters.toLong() * convWidth * convHeight * config.inputChannels *
                config.kernelSize * config.kernelSize + featureCount.toLong() * config.classes)
        require(estimatedWork <= MAX_TRAINING_WORK) {
            "Слишком большой объём вычислений для одного запуска. Уменьши размер набора, эпохи или сеть."
        }

        val history = mutableListOf<CnnTrainingPoint>()
        val order = training.indices.toList()
        for (epoch in 1..epochs) {
            if (shouldStop()) break
            var lossSum = 0.0
            var correct = 0
            var processed = 0
            val shuffled = order.shuffled(random)
            for (index in shuffled) {
                if (shouldStop()) break
                val sample = training[index]
                val pass = forward(sample.pixels)
                val target = sample.label
                lossSum += -ln(pass.probabilities[target].coerceAtLeast(1e-12))
                if (pass.probabilities.indices.maxByOrNull { pass.probabilities[it] } == target) correct++

                val denseGradient = DoubleArray(config.classes) { pass.probabilities[it] - if (it == target) 1.0 else 0.0 }
                val pooledGradient = DoubleArray(featureCount)
                // Backpropagate through the classifier using the pre-update weights.
                for (classIndex in 0 until config.classes) {
                    val delta = denseGradient[classIndex]
                    for (feature in 0 until featureCount) {
                        pooledGradient[feature] += denseWeights[classIndex][feature] * delta
                    }
                }
                for (classIndex in 0 until config.classes) {
                    val delta = denseGradient[classIndex]
                    denseBias[classIndex] -= config.learningRate * delta
                    for (feature in 0 until featureCount) {
                        denseWeights[classIndex][feature] -= config.learningRate * delta * pass.pooled[feature]
                    }
                }

                val convGradient = Array(config.filters) { DoubleArray(convWidth * convHeight) }
                for (feature in 0 until featureCount) {
                    val filter = feature / (poolWidth * poolHeight)
                    val pooledPosition = feature % (poolWidth * poolHeight)
                    val pooledY = pooledPosition / poolWidth
                    val pooledX = pooledPosition % poolWidth
                    val convIndex = pass.maxIndices[feature]
                    val convY = convIndex / convWidth
                    val convX = convIndex % convWidth
                    val z = pass.convActivated[filter][convIndex]
                    if (z > 0.0) convGradient[filter][convY * convWidth + convX] += pooledGradient[feature]
                }

                for (filter in 0 until config.filters) {
                    for (y in 0 until convHeight) {
                        for (x in 0 until convWidth) {
                            val delta = convGradient[filter][y * convWidth + x]
                            if (delta == 0.0) continue
                            convBias[filter] -= config.learningRate * delta
                            for (channel in 0 until config.inputChannels) {
                                for (ky in 0 until config.kernelSize) {
                                    for (kx in 0 until config.kernelSize) {
                                        val inputIndex = (channel * config.imageHeight + y + ky) * config.imageWidth + x + kx
                                        kernels[filter][channel][ky][kx] -=
                                            config.learningRate * delta * sample.pixels[inputIndex]
                                    }
                                }
                            }
                        }
                    }
                }
                processed++
            }

            if (processed == 0) break
            val accuracy = 100.0 * correct / processed
            val validationCorrect = validation.count { sample ->
                val output = forward(sample.pixels).probabilities
                output.indices.maxByOrNull { output[it] } == sample.label
            }
            val point = CnnTrainingPoint(
                epoch = epoch,
                loss = lossSum / processed,
                accuracyPercent = accuracy,
                validationAccuracyPercent = 100.0 * validationCorrect / validation.size
            )
            require(point.loss.isFinite() && point.accuracyPercent.isFinite() &&
                point.validationAccuracyPercent.isFinite()) { "Обучение получило некорректные числовые значения." }
            history += point
            onProgress(point)
            if (shouldStop()) break
        }
        return history
    }

    private fun validateImage(image: CnnImage) {
        require(image.pixels.size == config.imageWidth * config.imageHeight * config.inputChannels)
        require(image.pixels.all { it.isFinite() && it in 0.0..1.0 }) {
            "Пиксели должны быть конечными числами в диапазоне от 0 до 1."
        }
        require(image.label in 0 until config.classes)
    }

    private fun forward(input: DoubleArray): ForwardPass {
        val conv = Array(config.filters) { DoubleArray(convWidth * convHeight) }
        for (filter in 0 until config.filters) {
            for (y in 0 until convHeight) {
                for (x in 0 until convWidth) {
                    var sum = convBias[filter]
                    for (channel in 0 until config.inputChannels) {
                        for (ky in 0 until config.kernelSize) {
                            for (kx in 0 until config.kernelSize) {
                                val inputIndex = (channel * config.imageHeight + y + ky) * config.imageWidth + x + kx
                                sum += input[inputIndex] * kernels[filter][channel][ky][kx]
                            }
                        }
                    }
                    conv[filter][y * convWidth + x] = if (sum > 0.0) sum else 0.0
                }
            }
        }

        val pooled = DoubleArray(featureCount)
        val maxIndices = IntArray(featureCount)
        for (filter in 0 until config.filters) {
            for (py in 0 until poolHeight) {
                for (px in 0 until poolWidth) {
                    var maximum = Double.NEGATIVE_INFINITY
                    var maximumIndex = -1
                    for (dy in 0 until config.poolSize) {
                        for (dx in 0 until config.poolSize) {
                            val y = py * config.poolSize + dy
                            val x = px * config.poolSize + dx
                            val index = y * convWidth + x
                            val value = conv[filter][index]
                            if (value > maximum) {
                                maximum = value
                                maximumIndex = index
                            }
                        }
                    }
                    val feature = filter * poolWidth * poolHeight + py * poolWidth + px
                    pooled[feature] = maximum
                    maxIndices[feature] = maximumIndex
                }
            }
        }

        val logits = DoubleArray(config.classes) { classIndex ->
            var sum = denseBias[classIndex]
            for (feature in 0 until featureCount) sum += denseWeights[classIndex][feature] * pooled[feature]
            sum
        }
        val maxLogit = logits.maxOrNull() ?: 0.0
        val exponents = DoubleArray(config.classes) { exp((logits[it] - maxLogit).coerceIn(-60.0, 0.0)) }
        val total = exponents.sum().coerceAtLeast(1e-300)
        for (i in exponents.indices) exponents[i] /= total
        return ForwardPass(exponents, pooled, maxIndices, conv)
    }

    companion object {
        private const val MAX_PARAMETERS = 1_000_000L
        private const val MAX_TRAINING_IMAGES = 2_000
        private const val MAX_VALIDATION_IMAGES = 5_000
        private const val MAX_EPOCHS = 20_000
        private const val MAX_TRAINING_WORK = 200_000_000L
    }
}
