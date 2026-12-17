package com.neurocreate

import java.io.DataInputStream
import java.io.DataOutputStream
import java.io.File
import java.io.FileInputStream
import java.io.FileOutputStream
import java.nio.file.AtomicMoveNotSupportedException
import java.nio.file.Files
import java.nio.file.StandardCopyOption
import kotlin.math.exp
import kotlin.math.ln
import kotlin.math.sqrt
import kotlin.random.Random

/**
 * One image in channel-first (CHW) layout. Pixel values must be finite and normalized to [0, 1].
 */
data class CnnImage(val pixels: DoubleArray, val label: Int = 0)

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
class ConvolutionalClassifier(config: CnnConfig) {
    val config: CnnConfig = validateConfig(config)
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

    /** Classifies several views of one source photo by averaging their class probabilities. */
    fun predictViews(images: List<CnnImage>): Int {
        require(images.isNotEmpty()) { "Для распознавания нужен хотя бы один фрагмент изображения." }
        val combined = DoubleArray(config.classes)
        images.forEach { image ->
            val output = probabilities(image)
            for (index in combined.indices) combined[index] += output[index]
        }
        return combined.indices.maxByOrNull { combined[it] } ?: 0
    }

    /** Saves the complete architecture and learned parameters to a local file. */
    fun save(file: File) {
        val parent = file.absoluteFile.parentFile ?: error("Не удалось определить папку модели.")
        if (!parent.exists() && !parent.mkdirs()) error("Не удалось создать папку модели.")
        require(parent.isDirectory) { "Папка моделей недоступна." }
        val temporary = File.createTempFile("cnn-model-", ".tmp", parent)
        try {
            FileOutputStream(temporary).use { stream ->
                DataOutputStream(stream.buffered()).use { output ->
                    output.writeInt(MAGIC)
                    output.writeInt(FORMAT_VERSION)
                    output.writeInt(config.imageWidth)
                    output.writeInt(config.imageHeight)
                    output.writeInt(config.inputChannels)
                    output.writeInt(config.filters)
                    output.writeInt(config.kernelSize)
                    output.writeInt(config.poolSize)
                    output.writeInt(config.classes)
                    output.writeDouble(config.learningRate)
                    output.writeInt(config.seed)
                    kernels.forEach { filter ->
                        filter.forEach { channel ->
                            channel.forEach { row -> row.forEach(output::writeDouble) }
                        }
                    }
                    convBias.forEach(output::writeDouble)
                    denseWeights.forEach { row -> row.forEach(output::writeDouble) }
                    denseBias.forEach(output::writeDouble)
                    output.flush()
                    stream.fd.sync()
                }
            }
            require(temporary.length() in 32..MAX_MODEL_FILE_SIZE) { "Файл модели имеет недопустимый размер." }
            try {
                Files.move(temporary.toPath(), file.toPath(), StandardCopyOption.ATOMIC_MOVE, StandardCopyOption.REPLACE_EXISTING)
            } catch (_: AtomicMoveNotSupportedException) {
                Files.move(temporary.toPath(), file.toPath(), StandardCopyOption.REPLACE_EXISTING)
            }
        } finally {
            if (temporary.exists()) temporary.delete()
        }
    }

    fun train(
        training: List<CnnImage>,
        validation: List<CnnImage> = training,
        epochs: Int,
        onProgress: (CnnTrainingPoint) -> Unit = {},
        shouldStop: () -> Boolean = { false },
        cooldownMillis: () -> Long = { 0L }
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
        val validationWork = validation.size.toLong() *
            (config.filters.toLong() * convWidth * convHeight * config.inputChannels *
                config.kernelSize * config.kernelSize + featureCount.toLong() * config.classes)
        require(validationWork in 1..MAX_VALIDATION_WORK) {
            "Проверочная выборка слишком велика для выбранной архитектуры."
        }
        // Full validation on every epoch can dominate CPU time on mobile. Adapt
        // the interval so the total validation work stays within a fixed budget.
        val maxValidationRuns = maxOf(1L, MAX_VALIDATION_WORK / validationWork)
        val validationInterval = ((epochs.toLong() + maxValidationRuns - 1L) / maxValidationRuns).toInt()
        var lastValidationAccuracy = 0.0

        val history = mutableListOf<CnnTrainingPoint>()
        // Reuse one index buffer instead of allocating a new shuffled List each epoch.
        val order = IntArray(training.size) { it }
        for (epoch in 1..epochs) {
            if (shouldStop()) break
            var lossSum = 0.0
            var correct = 0
            var processed = 0
            // Fisher-Yates shuffle in-place to avoid allocating a temporary list.
            for (i in order.lastIndex downTo 1) {
                val j = random.nextInt(i + 1)
                val value = order[i]
                order[i] = order[j]
                order[j] = value
            }
            for (index in order) {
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
            if (epoch % validationInterval == 0 || epoch == epochs || shouldStop()) {
                val validationCorrect = validation.count { sample ->
                    val output = forward(sample.pixels).probabilities
                    output.indices.maxByOrNull { output[it] } == sample.label
                }
                lastValidationAccuracy = 100.0 * validationCorrect / validation.size
            }
            val point = CnnTrainingPoint(
                epoch = epoch,
                loss = lossSum / processed,
                accuracyPercent = accuracy,
                validationAccuracyPercent = lastValidationAccuracy
            )
            require(point.loss.isFinite() && point.accuracyPercent.isFinite() &&
                point.validationAccuracyPercent.isFinite()) { "Обучение получило некорректные числовые значения." }
            history += point
            onProgress(point)
            // Thermal-aware pacing keeps long training runs responsive on phones.
            val cooldown = cooldownMillis().coerceIn(0L, 500L)
            if (cooldown > 0L && !shouldStop()) Thread.sleep(cooldown)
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
        private const val MAGIC = 0x4E43434E
        private const val FORMAT_VERSION = 1
        private const val MAX_MODEL_FILE_SIZE = 32L * 1024 * 1024
        private const val MAX_PARAMETERS = 1_000_000L
        private const val MAX_VALIDATION_WORK = 100_000_000L

        private fun validateConfig(config: CnnConfig): CnnConfig {
            require(config.imageWidth in 8..256 && config.imageHeight in 8..256)
            require(config.inputChannels in 1..4)
            require(config.filters in 1..32)
            require(config.kernelSize in 1..7 && config.kernelSize <= minOf(config.imageWidth, config.imageHeight))
            require(config.poolSize in 2..4)
            require(config.classes in 2..128)
            require(config.learningRate.isFinite() && config.learningRate in 1e-5..0.2)
            require(config.imageWidth.toLong() * config.imageHeight * config.inputChannels <= 262_144L)
            require((config.imageWidth - config.kernelSize + 1) / config.poolSize >= 1)
            require((config.imageHeight - config.kernelSize + 1) / config.poolSize >= 1)
            return config
        }
        private const val MAX_TRAINING_IMAGES = 2_000
        private const val MAX_VALIDATION_IMAGES = 5_000
        private const val MAX_EPOCHS = 20_000
        private const val MAX_TRAINING_WORK = 200_000_000L

        /** Loads a validated CNN checkpoint saved by [save]. */
        fun load(file: File): ConvolutionalClassifier {
            require(file.isFile && file.length() in 32..MAX_MODEL_FILE_SIZE) {
                "Файл модели не найден, повреждён или слишком велик."
            }
            DataInputStream(FileInputStream(file).buffered()).use { input ->
                require(input.readInt() == MAGIC) { "Неизвестный формат CNN-модели." }
                require(input.readInt() == FORMAT_VERSION) { "Версия CNN-модели не поддерживается." }
                val config = CnnConfig(
                    imageWidth = input.readInt(),
                    imageHeight = input.readInt(),
                    inputChannels = input.readInt(),
                    filters = input.readInt(),
                    kernelSize = input.readInt(),
                    poolSize = input.readInt(),
                    classes = input.readInt(),
                    learningRate = input.readDouble(),
                    seed = input.readInt()
                )
                val model = ConvolutionalClassifier(config)
                model.kernels.forEach { filter ->
                    filter.forEach { channel ->
                        channel.forEach { row ->
                            row.indices.forEach { index ->
                                row[index] = input.readDouble().also { require(it.isFinite()) }
                            }
                        }
                    }
                }
                model.convBias.indices.forEach { index ->
                    model.convBias[index] = input.readDouble().also { require(it.isFinite()) }
                }
                model.denseWeights.forEach { row ->
                    row.indices.forEach { index ->
                        row[index] = input.readDouble().also { require(it.isFinite()) }
                    }
                }
                model.denseBias.indices.forEach { index ->
                    model.denseBias[index] = input.readDouble().also { require(it.isFinite()) }
                }
                require(input.read() == -1) { "В файле CNN-модели есть лишние данные." }
                return model
            }
        }
    }
}
