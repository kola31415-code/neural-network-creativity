package com.neurocreate

import java.io.DataInputStream
import java.io.DataOutputStream
import java.io.InputStream
import java.io.OutputStream
import kotlin.math.exp
import kotlin.math.sqrt
import kotlin.random.Random

/** Character-level Elman RNN. Every supported Unicode Char is one token. */
class CharacterLanguageModel private constructor(
    val hiddenSize: Int, val embeddingSize: Int,
    private val embeddings: Array<DoubleArray>,
    private val inputWeights: Array<DoubleArray>,
    private val recurrentWeights: Array<DoubleArray>,
    private val hiddenBias: DoubleArray,
    private val outputWeights: Array<DoubleArray>,
    private val outputBias: DoubleArray
) {
    val vocabularySize: Int get() = CharacterTokenizer.size
    fun train(examples: List<Pair<String, String>>, epochs: Int, learningRate: Double = 0.025, onEpoch: (Int, Double) -> Unit = { _, _ -> }) {
        require(examples.isNotEmpty()) { "Добавь хотя бы один пример «Вход → Выход»" }
        require(epochs in 1..500) { "Количество эпох должно быть от 1 до 500" }
        require(learningRate.isFinite() && learningRate in 0.0001..0.2) { "Недопустимая скорость обучения" }
        val sequences = examples.map { (input, output) ->
            require(input.isNotBlank() && output.isNotBlank()) { "Вход и выход не должны быть пустыми" }
            CharacterTokenizer.encode("Вход: $input\nВыход: $output\n\n") + CharacterTokenizer.endToken
        }.filter { it.size >= 2 }
        require(sequences.isNotEmpty()) { "Недостаточно символов для обучения" }
        require(sequences.sumOf { it.size.toLong() } <= 200_000L) { "Набор слишком велик для одного запуска обучения" }
        repeat(epochs) { epoch ->
            var totalLoss = 0.0; var totalTargets = 0
            for (sequence in sequences.shuffled(Random(epoch + 17))) {
                val (loss, count) = trainSequence(sequence, learningRate)
                totalLoss += loss; totalTargets += count
            }
            onEpoch(epoch + 1, totalLoss / totalTargets.coerceAtLeast(1))
        }
    }
    private fun trainSequence(tokens: IntArray, learningRate: Double): Pair<Double, Int> {
        val steps = tokens.size - 1
        val states = Array(steps) { DoubleArray(hiddenSize) }
        val probabilities = Array(steps) { DoubleArray(vocabularySize) }
        var previous = DoubleArray(hiddenSize); var loss = 0.0
        for (t in 0 until steps) {
            val current = forward(tokens[t], previous)
            states[t] = current; previous = current
            val probs = softmax(logits(current)); probabilities[t] = probs
            loss -= kotlin.math.ln(probs[tokens[t + 1]].coerceAtLeast(1e-12))
        }
        val gEmb = zerosLike(embeddings); val gWx = zerosLike(inputWeights)
        val gWh = zerosLike(recurrentWeights); val gBh = DoubleArray(hiddenSize)
        val gWy = zerosLike(outputWeights); val gBy = DoubleArray(vocabularySize)
        var futureGradient = DoubleArray(hiddenSize)
        for (t in steps - 1 downTo 0) {
            val dLogits = probabilities[t].copyOf(); dLogits[tokens[t + 1]] -= 1.0
            for (v in 0 until vocabularySize) {
                gBy[v] += dLogits[v]
                for (h in 0 until hiddenSize) gWy[v][h] += dLogits[v] * states[t][h]
            }
            val dHidden = futureGradient.copyOf()
            for (h in 0 until hiddenSize) for (v in 0 until vocabularySize) dHidden[h] += outputWeights[v][h] * dLogits[v]
            val dRaw = DoubleArray(hiddenSize)
            for (h in 0 until hiddenSize) {
                dRaw[h] = dHidden[h] * (1.0 - states[t][h] * states[t][h]); gBh[h] += dRaw[h]
            }
            val token = tokens[t]
            for (h in 0 until hiddenSize) {
                for (e in 0 until embeddingSize) {
                    gWx[h][e] += dRaw[h] * embeddings[token][e]
                    gEmb[token][e] += inputWeights[h][e] * dRaw[h]
                }
                if (t > 0) for (k in 0 until hiddenSize) gWh[h][k] += dRaw[h] * states[t - 1][k]
            }
            val previousGradient = DoubleArray(hiddenSize)
            for (k in 0 until hiddenSize) for (h in 0 until hiddenSize) previousGradient[k] += recurrentWeights[h][k] * dRaw[h]
            futureGradient = previousGradient
        }
        val rate = learningRate / steps
        applyGradient(embeddings, gEmb, rate); applyGradient(inputWeights, gWx, rate)
        applyGradient(recurrentWeights, gWh, rate); applyGradient(outputWeights, gWy, rate)
        applyGradient(hiddenBias, gBh, rate); applyGradient(outputBias, gBy, rate)
        return loss to steps
    }
    private fun forward(token: Int, previous: DoubleArray): DoubleArray = DoubleArray(hiddenSize) { h ->
        var sum = hiddenBias[h]
        for (e in 0 until embeddingSize) sum += inputWeights[h][e] * embeddings[token][e]
        for (k in 0 until hiddenSize) sum += recurrentWeights[h][k] * previous[k]
        kotlin.math.tanh(sum)
    }
    private fun logits(state: DoubleArray): DoubleArray = DoubleArray(vocabularySize) { v ->
        var sum = outputBias[v]
        for (h in 0 until hiddenSize) sum += outputWeights[v][h] * state[h]
        sum
    }
    fun generate(prompt: String, maxCharacters: Int = 240, temperature: Double = 0.85): String {
        require(maxCharacters in 1..2_000 && temperature.isFinite() && temperature in 0.1..2.0)
        var state = DoubleArray(hiddenSize)
        for (token in CharacterTokenizer.encode(prompt)) state = forward(token, state)
        val output = StringBuilder()
        repeat(maxCharacters) {
            val next = sample(softmax(logits(state).map { it / temperature }.toDoubleArray()))
            if (next == CharacterTokenizer.endToken) return output.toString()
            output.append(CharacterTokenizer.decode(next)); state = forward(next, state)
            if (output.endsWith("\n\n")) return output.toString().trim()
        }
        return output.toString().trim()
    }
    private fun sample(probabilities: DoubleArray): Int {
        val random = Random.nextDouble(); var cumulative = 0.0
        for (i in probabilities.indices) { cumulative += probabilities[i]; if (random <= cumulative) return i }
        return probabilities.lastIndex
    }
    fun writeTo(output: OutputStream) {
        val data = DataOutputStream(output)
        data.writeInt(MAGIC); data.writeInt(VERSION); data.writeInt(hiddenSize); data.writeInt(embeddingSize)
        data.writeInt(vocabularySize); data.writeUTF(CharacterTokenizer.signature)
        writeMatrix(data, embeddings); writeMatrix(data, inputWeights); writeMatrix(data, recurrentWeights)
        writeVector(data, hiddenBias); writeMatrix(data, outputWeights); writeVector(data, outputBias); data.flush()
    }
    companion object {
        private const val MAGIC = 0x4E435231
        private const val VERSION = 1
        fun create(hiddenSize: Int = 64, embeddingSize: Int = 32, seed: Int = Random.nextInt()): CharacterLanguageModel {
            require(hiddenSize in 8..256) { "Скрытый слой должен содержать 8–256 нейронов" }
            require(embeddingSize in 8..128) { "Размер эмбеддинга должен быть 8–128" }
            val random = Random(seed)
            fun matrix(rows: Int, columns: Int, scale: Double) = Array(rows) { DoubleArray(columns) { random.nextDouble(-scale, scale) } }
            val vocab = CharacterTokenizer.size
            return CharacterLanguageModel(hiddenSize, embeddingSize,
                matrix(vocab, embeddingSize, sqrt(1.0 / embeddingSize)),
                matrix(hiddenSize, embeddingSize, sqrt(1.0 / embeddingSize)),
                matrix(hiddenSize, hiddenSize, sqrt(1.0 / hiddenSize)), DoubleArray(hiddenSize),
                matrix(vocab, hiddenSize, sqrt(1.0 / hiddenSize)), DoubleArray(vocab))
        }
        fun readFrom(input: InputStream): CharacterLanguageModel {
            val data = DataInputStream(input)
            require(data.readInt() == MAGIC && data.readInt() == VERSION) { "Неверный формат или версия символьной модели" }
            val hidden = data.readInt(); val embedding = data.readInt(); val vocab = data.readInt()
            require(hidden in 8..256 && embedding in 8..128 && vocab == CharacterTokenizer.size) { "Недопустимые размеры или словарь модели" }
            require(data.readUTF() == CharacterTokenizer.signature) { "Алфавит модели не совпадает с текущим" }
            return CharacterLanguageModel(hidden, embedding, readMatrix(data, vocab, embedding),
                readMatrix(data, hidden, embedding), readMatrix(data, hidden, hidden), readVector(data, hidden),
                readMatrix(data, vocab, hidden), readVector(data, vocab))
        }
        private fun writeMatrix(out: DataOutputStream, matrix: Array<DoubleArray>) {
            out.writeInt(matrix.size); out.writeInt(matrix.firstOrNull()?.size ?: 0); matrix.forEach { row -> row.forEach(out::writeDouble) }
        }
        private fun writeVector(out: DataOutputStream, vector: DoubleArray) { out.writeInt(vector.size); vector.forEach(out::writeDouble) }
        private fun readMatrix(input: DataInputStream, rows: Int, columns: Int): Array<DoubleArray> {
            require(input.readInt() == rows && input.readInt() == columns) { "Повреждённая матрица весов" }
            return Array(rows) { DoubleArray(columns) { input.readDouble().also { value -> require(value.isFinite()) } } }
        }
        private fun readVector(input: DataInputStream, size: Int): DoubleArray {
            require(input.readInt() == size) { "Повреждённый вектор весов" }
            return DoubleArray(size) { input.readDouble().also { value -> require(value.isFinite()) } }
        }
        private fun zerosLike(source: Array<DoubleArray>) = Array(source.size) { DoubleArray(source[it].size) }
        private fun applyGradient(weights: Array<DoubleArray>, gradient: Array<DoubleArray>, rate: Double) {
            for (r in weights.indices) for (c in weights[r].indices) weights[r][c] -= gradient[r][c].coerceIn(-5.0, 5.0) * rate
        }
        private fun applyGradient(weights: DoubleArray, gradient: DoubleArray, rate: Double) {
            for (i in weights.indices) weights[i] -= gradient[i].coerceIn(-5.0, 5.0) * rate
        }
        private fun softmax(values: DoubleArray): DoubleArray {
            val max = values.maxOrNull() ?: 0.0
            val exps = DoubleArray(values.size) { exp((values[it] - max).coerceIn(-60.0, 60.0)) }
            val sum = exps.sum().coerceAtLeast(1e-300)
            return DoubleArray(values.size) { exps[it] / sum }
        }
    }
}

internal object CharacterTokenizer {
    private const val ALPHABET =
        " абвгдеёжзийклмнопрстуфхцчшщъыьэюя" +
        "АБВГДЕЁЖЗИЙКЛМНОПРСТУФХЦЧШЩЪЫЬЭЮЯ" +
        "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ" +
        "0123456789.,!?;:-_+=*/\\()[]{}<>\"'~@#$%^&|№€₽…—–\n\r\t"
    private val characters = ALPHABET.toList().distinct()
    private val indices = characters.withIndex().associate { it.value to it.index }
    val size: Int = characters.size + 2
    val unknownToken: Int = size - 2
    val endToken: Int = size - 1
    val signature: String = ALPHABET
    fun encode(text: String): IntArray = text.map { indices[it] ?: unknownToken }.toIntArray()
    fun decode(token: Int): Char = characters.getOrNull(token) ?: '�'
}
