package com.neurocreate

import java.io.DataInputStream
import java.io.DataOutputStream
import java.io.File
import kotlin.math.max

private const val CHAR_CONTEXT = 2

object CharacterTokens {
    val alphabet: List<Char> = (" абвгдеёжзийклмнопрстуфхцчшщъыьэюя" +
        "abcdefghijklmnopqrstuvwxyz" + "0123456789" +
        ".,!?;:-_()[]{}<>/\\@#$%&*+=\"'\n\t").toList().distinct()
    private val indices = alphabet.withIndex().associate { it.value to it.index }
    fun id(char: Char): Int = indices[char] ?: indices[' ']!!
    fun encode(text: String): List<Int> = text.lowercase().map(::id)
    fun vector(context: List<Int>): DoubleArray {
        val result = DoubleArray(CHAR_CONTEXT * alphabet.size)
        val padded = (List(CHAR_CONTEXT) { indices[' ']!! } + context).takeLast(CHAR_CONTEXT)
        padded.forEachIndexed { i, token -> result[i * alphabet.size + token] = 1.0 }
        return result
    }
}

class CharacterLanguageModel private constructor(
    private val network: DenseNetwork,
    val history: List<TrainingPoint>
) {
    fun generate(prompt: String, maxChars: Int): String {
        val prefix = "вопрос: ${prompt.lowercase()}\nответ:"
        val tokens = CharacterTokens.encode(prefix).toMutableList()
        val out = StringBuilder()
        repeat(maxChars.coerceIn(1, 240)) {
            val scores = network.predict(CharacterTokens.vector(tokens.takeLast(CHAR_CONTEXT)))
            val next = scores.indices.maxByOrNull { scores[it] } ?: return@repeat
            val ch = CharacterTokens.alphabet[next]
            if (ch == '\n' && out.isNotEmpty()) return out.toString().trim()
            out.append(ch)
            tokens += next
            if (out.length >= 24 && out.endsWith("  ")) return out.toString().trim()
        }
        return out.toString().trim()
    }

    internal fun save(file: File) {
        DataOutputStream(file.outputStream().buffered()).use { out ->
            out.writeInt(0x4E435231)
            out.writeInt(network.inputSizeForStorage())
            out.writeInt(network.outputSizeForStorage())
            val cfg = network.configForStorage()
            out.writeInt(cfg.hiddenLayers.size); cfg.hiddenLayers.forEach(out::writeInt)
            out.writeInt(cfg.epochs); out.writeDouble(cfg.learningRate)
            out.writeInt(cfg.optimizer.ordinal); out.writeInt(cfg.activation.ordinal)
            val params = network.exportParameters()
            out.writeInt(params.size)
            params.forEach { layer -> out.writeInt(layer.size); layer.forEach(out::writeDouble) }
            out.writeInt(history.size)
            history.forEach { out.writeInt(it.epoch); out.writeDouble(it.loss) }
        }
    }

    companion object {
        fun train(data: List<Pair<String, String>>, epochs: Int, neurons: Int, progress: (Int, Double) -> Unit): CharacterLanguageModel {
            val samples = ArrayList<Pair<DoubleArray, DoubleArray>>()
            data.forEach { (question, response) ->
                val sequence = CharacterTokens.encode("вопрос: ${question.lowercase()}\nответ:")
                val answer = CharacterTokens.encode(response + "\n")
                val all = sequence + answer
                for (i in sequence.size until all.size) {
                    if (samples.size >= 4000) break
                    val context = all.subList(max(0, i - CHAR_CONTEXT), i)
                    val target = DoubleArray(CharacterTokens.alphabet.size)
                    target[all[i]] = 1.0
                    samples += CharacterTokens.vector(context) to target
                }
            }
            require(samples.size >= 2) { "Добавь хотя бы два символа ожидаемого ответа." }
            require(samples.size.toLong() * (CHAR_CONTEXT * CharacterTokens.alphabet.size + neurons * 2L + CharacterTokens.alphabet.size) * epochs <= 250_000_000L) {
                "Слишком много символов и эпох для одного запуска. Сократи выборку или число эпох."
            }
            val config = TrainingConfig(listOf(neurons), epochs, 0.025, Optimizer.ADAM, Activation.TANH)
            val network = DenseNetwork(CHAR_CONTEXT * CharacterTokens.alphabet.size, CharacterTokens.alphabet.size, config)
            val result = network.train(samples.map { it.first }, samples.map { it.second }, epochs, progress)
            return CharacterLanguageModel(network, result.history)
        }

        fun load(file: File): CharacterLanguageModel {
            require(file.isFile && file.length() in 32..(16L * 1024 * 1024)) { "Файл модели слишком большой или повреждён." }
            DataInputStream(file.inputStream().buffered()).use { input ->
                require(input.readInt() == 0x4E435231) { "Файл модели повреждён или имеет неизвестный формат." }
                val inputSize = input.readInt(); val outputSize = input.readInt()
                require(inputSize == CHAR_CONTEXT * CharacterTokens.alphabet.size && outputSize == CharacterTokens.alphabet.size)
                val layerCount = input.readInt().coerceIn(1, 8)
                val layers = List(layerCount) { input.readInt().coerceIn(1, 256) }
                val epochs = input.readInt().coerceIn(1, 100000)
                val lr = input.readDouble().also { require(it.isFinite() && it in 1e-6..1.0) { "Некорректная скорость обучения." } }
                val optimizer = Optimizer.entries[input.readInt().coerceIn(0, Optimizer.entries.lastIndex)]
                val activation = Activation.entries[input.readInt().coerceIn(0, Activation.entries.lastIndex)]
                val network = DenseNetwork(inputSize, outputSize, TrainingConfig(layers, epochs, lr, optimizer, activation))
                val count = input.readInt().also { require(it == layerCount) { "Повреждена структура параметров." } }
                val params = List(count) {
                    val size = input.readInt().also { require(it in 1..1_000_000) { "Некорректный размер слоя." } }
                    DoubleArray(size) { input.readDouble() }
                }
                network.importParameters(params)
                val historyCount = input.readInt().also { require(it in 0..100_000) { "Повреждена история обучения." } }
                val history = List(historyCount) { TrainingPoint(input.readInt(), input.readDouble()) }
                return CharacterLanguageModel(network, history)
            }
        }
    }
}

data class StoredCharacterModel(val name: String, val fileName: String, val tokenCount: Int, internal val model: CharacterLanguageModel)

class CharacterModelStore(private val directory: File) {
    init { directory.mkdirs() }
    fun save(name: String, model: CharacterLanguageModel): StoredCharacterModel {
        val fileName = "model_" + java.util.UUID.randomUUID().toString().replace("-", "") + ".ncr"
        model.save(File(directory, fileName))
        File(directory, "$fileName.name").writeText(name)
        return StoredCharacterModel(name, fileName, CharacterTokens.alphabet.size, model)
    }
    fun list(): List<StoredCharacterModel> = directory.listFiles { f -> f.name.matches(Regex("model_[a-f0-9]{32}\\.ncr")) }?.mapNotNull { file ->
        runCatching {
            require(file.length() in 32..(16L * 1024 * 1024))
            val nameFile = File(directory, "${file.name}.name")
            val name = if (nameFile.isFile && nameFile.length() <= 256) nameFile.readText().take(48) else file.nameWithoutExtension
            StoredCharacterModel(name, file.name, CharacterTokens.alphabet.size, CharacterLanguageModel.load(file))
        }.getOrNull()
    }?.sortedBy { it.name.lowercase() } ?: emptyList()
    fun load(fileName: String): StoredCharacterModel {
        require(fileName.matches(Regex("model_[a-f0-9]{32}\\.ncr"))) { "Недопустимое имя файла модели." }
        val file = File(directory, fileName)
        require(file.isFile && file.canonicalFile.parentFile == directory.canonicalFile) { "Модель не найдена." }
        val name = File(directory, "$fileName.name").takeIf { it.exists() }?.readText()?.take(48) ?: file.nameWithoutExtension
        return StoredCharacterModel(name, fileName, CharacterTokens.alphabet.size, CharacterLanguageModel.load(file))
    }
    fun delete(fileName: String) {
        require(fileName.matches(Regex("model_[a-f0-9]{32}\\.ncr")))
        File(directory, fileName).delete()
        File(directory, "$fileName.name").delete()
    }
}
