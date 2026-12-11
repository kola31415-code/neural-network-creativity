package com.neurocreate

import java.io.DataInputStream
import java.io.DataOutputStream
import java.io.File
import kotlin.math.exp
import kotlin.math.ln
import kotlin.math.pow
import kotlin.math.tanh
import kotlin.random.Random

object CharacterTokens {
    val alphabet: List<Char> = (" абвгдеёжзийклмнопрстуфхцчшщъыьэюя" +
        "abcdefghijklmnopqrstuvwxyz" + "0123456789" +
        ".,!?;:-_()[]{}<>/\\@#$%&*+=\"'\n\t").toList().distinct()
    private val indices = alphabet.withIndex().associate { it.value to it.index }
    fun id(char: Char): Int = indices[char] ?: indices[' ']!!
    fun encode(text: String): IntArray = IntArray(text.length) { index -> id(text[index].lowercaseChar()) }
}

data class LanguageTrainingPoint(val epoch: Int, val loss: Double, val errorPercent: Double)

class CharacterLanguageModel private constructor(
    private val hiddenSize: Int,
    private val optimizer: Optimizer,
    private val learningRate: Double,
    private val wx: Array<DoubleArray>,
    private val wh: Array<DoubleArray>,
    private val bh: DoubleArray,
    private val wy: Array<DoubleArray>,
    private val by: DoubleArray,
    val history: List<LanguageTrainingPoint>
) {
    private val vocab = CharacterTokens.alphabet.size

    private fun step(token: Int, previous: DoubleArray): Pair<DoubleArray, DoubleArray> {
        val h = DoubleArray(hiddenSize) { j ->
            tanh(bh[j] + wx[j][token] + (0 until hiddenSize).sumOf { k -> wh[j][k] * previous[k] })
        }
        val logits = DoubleArray(vocab) { j ->
            by[j] + (0 until hiddenSize).sumOf { k -> wy[j][k] * h[k] }
        }
        val maxLogit = logits.maxOrNull() ?: 0.0
        val probabilities = DoubleArray(vocab) { index ->
            exp((logits[index] - maxLogit).coerceIn(-60.0, 0.0))
        }
        val total = probabilities.sum().coerceAtLeast(1e-300)
        for (index in probabilities.indices) probabilities[index] /= total
        return h to probabilities
    }

    fun generate(prompt: String, maxChars: Int): String {
        val prefix = CharacterTokens.encode("вопрос: $prompt\nответ:")
        var state = DoubleArray(hiddenSize)
        for (i in 0 until prefix.lastIndex) state = step(prefix[i], state).first
        var lastToken = prefix.last()
        val result = StringBuilder()
        repeat(maxChars.coerceIn(1, 500)) {
            val (nextState, probabilities) = step(lastToken, state)
            val next = probabilities.indices.maxByOrNull { probabilities[it] } ?: return@repeat
            val ch = CharacterTokens.alphabet[next]
            if (ch == '\n' && result.isNotEmpty()) return result.toString().trim()
            result.append(ch)
            state = nextState
            lastToken = next
        }
        return result.toString().trim()
    }

    internal fun save(file: File) {
        val parent = file.parentFile ?: error("Не удалось определить папку модели.")
        if (!parent.exists() && !parent.mkdirs()) error("Не удалось создать папку модели.")
        val temp = File(parent, file.name + ".tmp")
        try {
            DataOutputStream(temp.outputStream().buffered()).use { out ->
                out.writeInt(MAGIC)
                out.writeInt(hiddenSize)
                out.writeInt(optimizer.ordinal)
                out.writeDouble(learningRate)
                fun writeMatrix(matrix: Array<DoubleArray>) {
                    out.writeInt(matrix.size)
                    out.writeInt(matrix.firstOrNull()?.size ?: 0)
                    matrix.forEach { row -> row.forEach(out::writeDouble) }
                }
                writeMatrix(wx); writeMatrix(wh); out.writeInt(bh.size); bh.forEach(out::writeDouble)
                writeMatrix(wy); out.writeInt(by.size); by.forEach(out::writeDouble)
                out.writeInt(history.size)
                history.forEach { out.writeInt(it.epoch); out.writeDouble(it.loss); out.writeDouble(it.errorPercent) }
                out.flush()
            }
            try {
                java.nio.file.Files.move(
                    temp.toPath(), file.toPath(),
                    java.nio.file.StandardCopyOption.ATOMIC_MOVE,
                    java.nio.file.StandardCopyOption.REPLACE_EXISTING
                )
            } catch (_: java.nio.file.AtomicMoveNotSupportedException) {
                java.nio.file.Files.move(
                    temp.toPath(), file.toPath(),
                    java.nio.file.StandardCopyOption.REPLACE_EXISTING
                )
            }
        } finally {
            if (temp.exists()) temp.delete()
        }
    }

    companion object {
        private const val MAGIC = 0x4E435232
        private const val MAX_FILE_SIZE = 16L * 1024 * 1024

        fun train(
            data: List<Pair<String, String>>,
            hiddenSize: Int,
            learningRate: Double,
            optimizer: Optimizer,
            targetErrorPercent: Double,
            onProgress: (Int, Double, Double) -> Unit,
            shouldStop: () -> Boolean,
            validationData: List<Pair<String, String>> = emptyList()
        ): CharacterLanguageModel {
            require(data.isNotEmpty() && data.size <= 300)
            require(validationData.size <= 300)
            require(hiddenSize in 8..128 && learningRate.isFinite() && learningRate in 1e-6..1.0)
            require(targetErrorPercent.isFinite() && targetErrorPercent in 0.0..100.0)
            val sequences = data.map { (q, a) ->
                val ids = CharacterTokens.encode("вопрос: $q\nответ:") + CharacterTokens.encode(a + "\n")
                ids.take(512).toIntArray()
            }.filter { it.size >= 3 }
            require(sequences.isNotEmpty()) { "Добавь хотя бы один непустой ответ." }
            require(sequences.sumOf { it.size } <= 30_000) { "Слишком много символов. Сократи обучающую выборку." }

            val evaluationSequences = (validationData.ifEmpty { data }).map { (q, a) ->
                val ids = CharacterTokens.encode("вопрос: $q\nответ:") + CharacterTokens.encode(a + "\n")
                ids.take(512).toIntArray()
            }.filter { it.size >= 3 }
            require(evaluationSequences.isNotEmpty()) { "Проверочная выборка пуста." }
            require(evaluationSequences.sumOf { it.size } <= 30_000) {
                "Слишком много символов в проверочной выборке."
            }

            val vocab = CharacterTokens.alphabet.size
            val random = Random.Default
            val wx = Array(hiddenSize) { DoubleArray(vocab) { random.nextDouble(-0.08, 0.08) } }
            val wh = Array(hiddenSize) { DoubleArray(hiddenSize) { random.nextDouble(-0.04, 0.04) } }
            val bh = DoubleArray(hiddenSize)
            val wy = Array(vocab) { DoubleArray(hiddenSize) { random.nextDouble(-0.08, 0.08) } }
            val by = DoubleArray(vocab)
            val params = mutableListOf<DoubleArray>()
            wx.forEach { params += it }; wh.forEach { params += it }; params += bh
            wy.forEach { params += it }; params += by
            val m = params.map { DoubleArray(it.size) }
            val v = params.map { DoubleArray(it.size) }
            val deltaAvg = params.map { DoubleArray(it.size) }
            var optimizerStep = 0

            fun update(grads: List<DoubleArray>) {
                optimizerStep++
                params.indices.forEach { p ->
                    for (i in params[p].indices) {
                        val g = grads[p][i].coerceIn(-5.0, 5.0)
                        params[p][i] -= when (optimizer) {
                            Optimizer.SGD -> learningRate * g
                            Optimizer.MOMENTUM -> {
                                m[p][i] = 0.9 * m[p][i] + g
                                learningRate * m[p][i]
                            }
                            Optimizer.RMSPROP -> {
                                v[p][i] = 0.99 * v[p][i] + 0.01 * g * g
                                learningRate * g / (kotlin.math.sqrt(v[p][i]) + 1e-8)
                            }
                            Optimizer.ADAGRAD -> {
                                v[p][i] += g * g
                                learningRate * g / (kotlin.math.sqrt(v[p][i]) + 1e-8)
                            }
                            Optimizer.ADADELTA -> {
                                v[p][i] = 0.95 * v[p][i] + 0.05 * g * g
                                val delta = kotlin.math.sqrt(deltaAvg[p][i] + 1e-6) /
                                    kotlin.math.sqrt(v[p][i] + 1e-6) * g
                                deltaAvg[p][i] = 0.95 * deltaAvg[p][i] + 0.05 * delta * delta
                                delta
                            }
                            Optimizer.LION -> {
                                val direction = kotlin.math.sign(0.9 * m[p][i] + 0.1 * g)
                                m[p][i] = 0.99 * m[p][i] + 0.01 * g
                                learningRate * direction
                            }
                            Optimizer.NADAM -> {
                                m[p][i] = 0.9 * m[p][i] + 0.1 * g
                                v[p][i] = 0.999 * v[p][i] + 0.001 * g * g
                                val mh = (0.9 * m[p][i] + 0.1 * g) / (1.0 - 0.9.pow(optimizerStep))
                                val vh = v[p][i] / (1.0 - 0.999.pow(optimizerStep))
                                learningRate * mh / (kotlin.math.sqrt(vh) + 1e-8)
                            }
                            Optimizer.ADAMW, Optimizer.ADAM -> {
                                m[p][i] = 0.9 * m[p][i] + 0.1 * g
                                v[p][i] = 0.999 * v[p][i] + 0.001 * g * g
                                val mh = m[p][i] / (1.0 - 0.9.pow(optimizerStep))
                                val vh = v[p][i] / (1.0 - 0.999.pow(optimizerStep))
                                val adam = learningRate * mh / (kotlin.math.sqrt(vh) + 1e-8)
                                if (optimizer == Optimizer.ADAMW) adam + learningRate * 0.01 * params[p][i] else adam
                            }
                        }
                    }
                }
            }

            val history = mutableListOf<LanguageTrainingPoint>()
            val zeroTarget = targetErrorPercent == 0.0
            val blockSize = if (zeroTarget) 10_000 else 100
            val maxBlocks = if (zeroTarget) 6 else Int.MAX_VALUE
            var epoch = 0
            var finalLoss = Double.POSITIVE_INFINITY
            var finalError = 100.0
            var blocks = 0
            val sequenceOrder = sequences.indices.toMutableList()

            fun evaluate(): Pair<Double, Double> {
                var totalLoss = 0.0
                var correct = 0
                var count = 0
                evaluationSequences.forEach { sequence ->
                    var state = DoubleArray(hiddenSize)
                    for (t in 1 until sequence.size) {
                        val token = sequence[t - 1]
                        val hidden = DoubleArray(hiddenSize) { j ->
                            tanh(bh[j] + wx[j][token] +
                                (0 until hiddenSize).sumOf { k -> wh[j][k] * state[k] })
                        }
                        val logits = DoubleArray(vocab) { j ->
                            by[j] + (0 until hiddenSize).sumOf { k -> wy[j][k] * hidden[k] }
                        }
                        val maxLogit = logits.maxOrNull() ?: 0.0
                        val probabilities = DoubleArray(vocab) { j ->
                            exp((logits[j] - maxLogit).coerceIn(-60.0, 0.0))
                        }
                        val probabilitySum = probabilities.sum().coerceAtLeast(1e-300)
                        for (j in probabilities.indices) probabilities[j] /= probabilitySum
                        val target = sequence[t]
                        totalLoss -= ln(probabilities[target].coerceAtLeast(1e-12))
                        if (probabilities.indices.maxByOrNull { probabilities[it] } == target) correct++
                        count++
                        state = hidden
                    }
                }
                val safeCount = count.coerceAtLeast(1)
                return (totalLoss / safeCount) to (100.0 * (1.0 - correct.toDouble() / safeCount))
            }

            while (blocks < maxBlocks) {
                repeat(blockSize) {
                    if (shouldStop()) return CharacterLanguageModel(hiddenSize, optimizer, learningRate, wx, wh, bh, wy, by, history)
                    epoch++
                    sequenceOrder.shuffle(random)
                    sequenceOrder.forEach { sequenceIndex ->
                        val sequence = sequences[sequenceIndex]
                        if (shouldStop()) return CharacterLanguageModel(hiddenSize, optimizer, learningRate, wx, wh, bh, wy, by, history)
                        val states = Array(sequence.size) { DoubleArray(hiddenSize) }
                        val probs = Array(sequence.size) { DoubleArray(vocab) }
                        for (t in 1 until sequence.size) {
                            // states[0] is already a zero vector; reuse it for the first token.
                            val prev = states[t - 1]
                            val (h, p) = run {
                                val hidden = DoubleArray(hiddenSize) { j ->
                                    tanh(bh[j] + wx[j][sequence[t - 1]] +
                                        (0 until hiddenSize).sumOf { k -> wh[j][k] * prev[k] })
                                }
                                val logits = DoubleArray(vocab) { j ->
                                    by[j] + (0 until hiddenSize).sumOf { k -> wy[j][k] * hidden[k] }
                                }
                                val mx = logits.maxOrNull() ?: 0.0
                                val probabilities = DoubleArray(vocab) { j ->
                                    exp((logits[j] - mx).coerceIn(-60.0, 0.0))
                                }
                                val sum = probabilities.sum().coerceAtLeast(1e-300)
                                for (j in probabilities.indices) probabilities[j] /= sum
                                hidden to probabilities
                            }
                            states[t] = h; probs[t] = p
                        }

                        val gwx = Array(hiddenSize) { DoubleArray(vocab) }
                        val gwh = Array(hiddenSize) { DoubleArray(hiddenSize) }
                        val gbh = DoubleArray(hiddenSize)
                        val gwy = Array(vocab) { DoubleArray(hiddenSize) }
                        val gby = DoubleArray(vocab)
                        var future = DoubleArray(hiddenSize)
                        for (t in sequence.lastIndex downTo 1) {
                            val target = sequence[t]
                            val dlogits = DoubleArray(vocab) { j -> probs[t][j] - if (j == target) 1.0 else 0.0 }
                            for (j in 0 until vocab) {
                                gby[j] += dlogits[j]
                                for (k in 0 until hiddenSize) gwy[j][k] += dlogits[j] * states[t][k]
                            }
                            val dh = DoubleArray(hiddenSize) { k ->
                                future[k] + (0 until vocab).sumOf { j -> wy[j][k] * dlogits[j] }
                            }
                            val dz = DoubleArray(hiddenSize) { k -> dh[k] * (1.0 - states[t][k] * states[t][k]) }
                            for (j in 0 until hiddenSize) {
                                gbh[j] += dz[j]
                                gwx[j][sequence[t - 1]] += dz[j]
                                for (k in 0 until hiddenSize) {
                                    val prev = if (t == 1) 0.0 else states[t - 1][k]
                                    gwh[j][k] += dz[j] * prev
                                }
                            }
                            future = DoubleArray(hiddenSize) { k ->
                                (0 until hiddenSize).sumOf { j -> wh[j][k] * dz[j] }
                            }
                        }
                        val scale = 1.0 / (sequence.size - 1)
                        val grads = mutableListOf<DoubleArray>()
                        gwx.forEach { grads += DoubleArray(it.size) { i -> it[i] * scale } }
                        gwh.forEach { grads += DoubleArray(it.size) { i -> it[i] * scale } }
                        grads += DoubleArray(gbh.size) { i -> gbh[i] * scale }
                        gwy.forEach { grads += DoubleArray(it.size) { i -> it[i] * scale } }
                        grads += DoubleArray(gby.size) { i -> gby[i] * scale }
                        update(grads)
                    }
                }
                // Evaluate once per block, not once per epoch, to keep mobile training efficient.
                val metrics = evaluate()
                finalLoss = metrics.first
                finalError = metrics.second
                blocks++
                history += LanguageTrainingPoint(epoch, finalLoss, finalError)
                onProgress(epoch, finalLoss, finalError)
                val stopThreshold = if (zeroTarget) 0.1 else targetErrorPercent
                if (finalError <= stopThreshold) break
                if (zeroTarget && blocks >= 6) break
            }
            return CharacterLanguageModel(hiddenSize, optimizer, learningRate, wx, wh, bh, wy, by, history)
        }

        fun load(file: File): CharacterLanguageModel {
            require(file.isFile && file.length() in 64..MAX_FILE_SIZE) { "Файл модели отсутствует, слишком большой или повреждён." }
            DataInputStream(file.inputStream().buffered()).use { input ->
                require(input.readInt() == MAGIC) { "Неизвестный формат модели." }
                val hidden = input.readInt().also { require(it in 8..128) }
                val optimizer = Optimizer.entries[input.readInt().also { require(it in Optimizer.entries.indices) }]
                val rate = input.readDouble().also { require(it.isFinite() && it in 1e-6..1.0) }
                fun readMatrix(rows: Int, cols: Int): Array<DoubleArray> {
                    require(input.readInt() == rows && input.readInt() == cols)
                    return Array(rows) { DoubleArray(cols) { input.readDouble().also { value -> require(value.isFinite()) } } }
                }
                val vocab = CharacterTokens.alphabet.size
                val wx = readMatrix(hidden, vocab)
                val wh = readMatrix(hidden, hidden)
                require(input.readInt() == hidden)
                val bh = DoubleArray(hidden) { input.readDouble().also { require(it.isFinite()) } }
                val wy = readMatrix(vocab, hidden)
                require(input.readInt() == vocab)
                val by = DoubleArray(vocab) { input.readDouble().also { require(it.isFinite()) } }
                val historyCount = input.readInt().also { require(it in 0..100_000) }
                val history = List(historyCount) {
                    LanguageTrainingPoint(input.readInt(), input.readDouble(), input.readDouble())
                        .also {
                            require(it.epoch >= 0 && it.loss.isFinite() && it.loss >= 0.0)
                            require(it.errorPercent.isFinite() && it.errorPercent in 0.0..100.0)
                        }
                }
                require(input.read() == -1) { "Файл модели содержит лишние или повреждённые данные." }
                return CharacterLanguageModel(hidden, optimizer, rate, wx, wh, bh, wy, by, history)
            }
        }
    }
}

data class StoredCharacterModel(
    val name: String,
    val fileName: String,
    val tokenCount: Int,
    internal val model: CharacterLanguageModel? = null
)

class CharacterModelStore(private val directory: File) {
    init {
        if (!directory.exists() && !directory.mkdirs()) error("Не удалось создать папку моделей.")
        require(directory.isDirectory) { "Путь хранилища моделей не является папкой." }
    }

    fun save(name: String, model: CharacterLanguageModel): StoredCharacterModel {
        val safeName = name.trim().take(48)
        require(safeName.isNotEmpty()) { "Название модели не может быть пустым." }
        val fileName = "model_" + java.util.UUID.randomUUID().toString().replace("-", "") + ".ncr"
        val file = File(directory, fileName)
        model.save(file)
        val meta = File(directory, "$fileName.name")
        val tempMeta = File(directory, "$fileName.name.tmp")
        try {
            tempMeta.writeText(safeName, Charsets.UTF_8)
            try {
                java.nio.file.Files.move(
                    tempMeta.toPath(), meta.toPath(),
                    java.nio.file.StandardCopyOption.ATOMIC_MOVE,
                    java.nio.file.StandardCopyOption.REPLACE_EXISTING
                )
            } catch (_: java.nio.file.AtomicMoveNotSupportedException) {
                java.nio.file.Files.move(
                    tempMeta.toPath(), meta.toPath(),
                    java.nio.file.StandardCopyOption.REPLACE_EXISTING
                )
            }
        } catch (e: Exception) {
            file.delete()
            throw IllegalStateException("Не удалось сохранить название модели.", e)
        } finally {
            if (tempMeta.exists()) tempMeta.delete()
        }
        return StoredCharacterModel(safeName, fileName, CharacterTokens.alphabet.size, model)
    }

    // Listing is metadata-only: do not deserialize every network into RAM just to show names.
    // The full file is validated only when the user opens a model.
    fun list(): List<StoredCharacterModel> = directory.listFiles { f ->
        f.name.matches(Regex("model_[a-f0-9]{32}\\.ncr"))
    }?.filter { file -> file.isFile && file.length() in 64L..(16L * 1024L * 1024L) }
        ?.mapNotNull { file ->
            runCatching {
                val nameFile = File(directory, "${file.name}.name")
                val storedName = if (nameFile.isFile && nameFile.length() <= 256) {
                    nameFile.readText(Charsets.UTF_8).trim().take(48)
                } else ""
                StoredCharacterModel(
                    storedName.ifBlank { file.nameWithoutExtension },
                    file.name,
                    CharacterTokens.alphabet.size
                )
            }.getOrNull()
        }?.sortedBy { it.name.lowercase() } ?: emptyList()

    fun load(fileName: String): StoredCharacterModel {
        require(fileName.matches(Regex("model_[a-f0-9]{32}\\.ncr"))) { "Недопустимое имя файла модели." }
        val file = File(directory, fileName)
        require(file.isFile && file.canonicalFile.parentFile == directory.canonicalFile) { "Модель не найдена." }
        val nameFile = File(directory, "$fileName.name")
        val name = if (nameFile.isFile && nameFile.length() <= 256) nameFile.readText().take(48) else file.nameWithoutExtension
        return StoredCharacterModel(name, fileName, CharacterTokens.alphabet.size, CharacterLanguageModel.load(file))
    }

    fun delete(fileName: String) {
        require(fileName.matches(Regex("model_[a-f0-9]{32}\\.ncr")))
        File(directory, fileName).delete()
        File(directory, "$fileName.name").delete()
    }
}
