package com.neurocreate

import java.io.DataInputStream
import java.io.DataOutputStream
import java.io.File
import kotlin.math.exp
import kotlin.math.ln
import kotlin.math.pow
import kotlin.math.tanh
import kotlin.random.Random

private fun dotProduct(left: DoubleArray, right: DoubleArray): Double {
    var sum = 0.0
    for (i in left.indices) sum += left[i] * right[i]
    return sum
}

object CharacterTokens {
    val alphabet: List<Char> = (" абвгдеёжзийклмнопрстуфхцчшщъыьэюя" +
        "abcdefghijklmnopqrstuvwxyz" + "0123456789" +
        ".,!?;:-_()[]{}<>/\\@#$%&*+=\"'\n\t").toList().distinct()
    private val indices = alphabet.withIndex().associate { it.value to it.index }
    fun id(char: Char): Int = indices[char] ?: indices[' ']!!
    fun encode(text: String): IntArray = text.lowercase().map(::id).toIntArray()
    fun questionPrompt(question: String): String = "вопрос: ${question.lowercase()}\nответ:"
}

data class LanguageTrainingPoint(val epoch: Int, val loss: Double, val errorPercent: Double)

/** Teacher-forced quality metrics on a dataset that was not used for training. */
data class LanguageEvaluationMetrics(
    val meanLoss: Double,
    val tokenAccuracyPercent: Double,
    val exactAnswerAccuracyPercent: Double,
    val examples: Int,
    val tokens: Int
)

private data class LanguageTrainingSequence(val tokens: IntArray, val answerStart: Int)

class CharacterLanguageModel private constructor(
    private val hiddenSize: Int,
    private val optimizer: Optimizer,
    private val learningRate: Double,
    private val wx: Array<DoubleArray>,
    private val wh: Array<DoubleArray>,
    private val bh: DoubleArray,
    private val tau: DoubleArray,
    private val equilibrium: DoubleArray,
    val usesLiquidLayer: Boolean,
    private val wy: Array<DoubleArray>,
    private val by: DoubleArray,
    val history: List<LanguageTrainingPoint>,
    private val tokenizer: BpeTokenizer
) {
    private val vocab = tokenizer.vocabSize
    val tokenCount: Int get() = vocab

    private fun step(token: Int, previous: DoubleArray): Pair<DoubleArray, DoubleArray> {
        val h = DoubleArray(hiddenSize) { j ->
            run { val z = bh[j] + wx[j][token] + dotProduct(wh[j], previous); if (!usesLiquidLayer) tanh(z) else { val gate = 1.0 / (1.0 + exp(-z.coerceIn(-40.0, 40.0))); previous[j] + 0.1 * (-previous[j] / tau[j] + gate * (equilibrium[j] - previous[j])) } }
        }
        val logits = DoubleArray(vocab) { j ->
            if (!tokenizer.isLegacy && j < BpeTokenizer.BOS_ID + 1) -60.0 else by[j] + dotProduct(wy[j], h)
        }
        val maxLogit = logits.maxOrNull() ?: 0.0
        val probs = logits.map { exp((it - maxLogit).coerceIn(-60.0, 0.0)) }
        val total = probs.sum().coerceAtLeast(1e-300)
        return h to DoubleArray(vocab) { probs[it] / total }
    }

    fun generate(
        prompt: String,
        maxChars: Int,
        temperature: Double = 0.85,
        topK: Int = 16,
        repetitionPenalty: Double = 1.12,
        seed: Long? = null,
        onToken: ((Char) -> Unit)? = null
    ): String {
        val normalizedPrompt = prompt.trim()
        require(normalizedPrompt.isNotBlank())
        require(normalizedPrompt.length <= 1_900) { "Запрос не должен превышать 1 900 символов." }
        require(temperature.isFinite() && temperature in 0.1..2.0)
        require(topK in 1..vocab)
        require(repetitionPenalty.isFinite() && repetitionPenalty in 1.0..2.0)
        val limit = maxChars.coerceIn(1, 500)
        val prefix = tokenizer.encode(CharacterTokens.questionPrompt(normalizedPrompt))
        require(prefix.isNotEmpty())
        var state = DoubleArray(hiddenSize)
        for (i in 0 until prefix.lastIndex) state = step(prefix[i], state).first
        var lastToken = prefix.last()
        val result = StringBuilder()
        val recentTokens = ArrayDeque<Int>()
        val generatedIds = ArrayList<Int>()
        val random = seed?.let { Random(it) } ?: Random.Default
        val maxSteps = if (tokenizer.isLegacy) limit else limit * 4 + 8
        repeat(maxSteps) {
            val (nextState, probabilities) = step(lastToken, state)
            val samplingProbabilities = probabilities.copyOf()
            if (!tokenizer.isLegacy) {
                samplingProbabilities[BpeTokenizer.PAD_ID] = 0.0
                samplingProbabilities[BpeTokenizer.UNK_ID] = 0.0
                samplingProbabilities[BpeTokenizer.BOS_ID] = 0.0
            }
            // Do not let a weakly learned EOS marker truncate a useful answer at its start.
            if (result.length < MIN_GENERATED_CHARS) {
                samplingProbabilities[tokenizer.endTokenId] = 0.0
            }
            val next = sampleToken(samplingProbabilities, recentTokens, temperature, topK, repetitionPenalty, random)
            if (next == tokenizer.endTokenId) return result.toString().trim()
            recentTokens.addLast(next)
            if (recentTokens.size > 48) recentTokens.removeFirst()
            if (tokenizer.isLegacy) {
                val ch = tokenizer.decode(intArrayOf(next)).firstOrNull() ?: ' '
                if (ch == '\n' && result.isNotEmpty()) return result.toString().trim()
                result.append(ch)
                onToken?.invoke(ch)
            } else {
                generatedIds += next
                val decoded = tokenizer.decode(generatedIds.toIntArray())
                // Keep only complete UTF-8 sequences at the end; malformed bytes inside a
                // generated stream become spaces instead of suppressing the whole response.
                val completeDecoded = decoded.trimEnd('\uFFFD').replace('\uFFFD', ' ')
                if (completeDecoded.length > result.length && result.length < limit) {
                    val added = completeDecoded.substring(result.length).take(limit - result.length)
                    result.append(added)
                    added.forEach { onToken?.invoke(it) }
                }
                if (result.length >= limit) return result.toString().trim()
            }
            state = nextState
            lastToken = next
        }
        return result.toString().trim()
    }

    internal fun sampleToken(
        probabilities: DoubleArray,
        recentTokens: Collection<Int>,
        temperature: Double,
        topK: Int,
        repetitionPenalty: Double,
        random: Random
    ): Int {
        require(probabilities.isNotEmpty() && probabilities.all { it.isFinite() && it >= 0.0 })
        require(temperature.isFinite() && temperature in 0.1..2.0)
        require(topK in 1..probabilities.size)
        require(repetitionPenalty.isFinite() && repetitionPenalty in 1.0..2.0)
        val candidates = probabilities.indices
            .filter { probabilities[it] > 0.0 }
            .sortedByDescending { probabilities[it] }
            .take(topK)
        if (candidates.isEmpty()) return tokenizer.endTokenId
        val recent = recentTokens.toSet()
        val adjusted = candidates.map { token ->
            var logit = ln(probabilities[token].coerceAtLeast(1e-12)) / temperature
            if (token in recent) logit -= ln(repetitionPenalty)
            token to logit
        }
        val maxLogit = adjusted.maxOf { it.second }
        val weights = adjusted.map { exp((it.second - maxLogit).coerceIn(-60.0, 0.0)) }
        val total = weights.sum().coerceAtLeast(1e-300)
        var choice = random.nextDouble() * total
        for (index in adjusted.indices) {
            choice -= weights[index]
            if (choice <= 0.0) return adjusted[index].first
        }
        return adjusted.last().first
    }

    /**
     * Evaluates answer-token predictions without changing model weights.
     * Use a held-out dataset; evaluating on training examples measures memorization, not generalization.
     */
    fun evaluate(data: List<Pair<String, String>>): LanguageEvaluationMetrics {
        require(data.isNotEmpty() && data.size <= 300) {
            "Проверочная выборка должна содержать от 1 до 300 примеров."
        }
        val normalized = data.map { (question, answer) ->
            require(question.isNotBlank() && answer.isNotBlank()) {
                "Проверочные запросы и ответы не должны быть пустыми."
            }
            require(question.length <= 1_900) { "Проверочный запрос не должен превышать 1 900 символов." }
            require(answer.length <= 500) { "Проверочный ответ не должен превышать 500 символов." }
            question.trim() to answer.trim()
        }
        val conflictingPrompts = normalized.groupBy { it.first.lowercase() }
            .filterValues { rows -> rows.map { it.second.lowercase() }.distinct().size > 1 }
        require(conflictingPrompts.isEmpty()) {
            "Проверочная выборка содержит одинаковые вопросы с разными эталонными ответами."
        }
        val uniqueExamples = normalized.distinctBy { it.first.lowercase() to it.second.lowercase() }
        var lossTotal = 0.0
        var correctTokens = 0
        var totalTokens = 0
        var exactAnswers = 0
        for ((question, answer) in uniqueExamples) {
            val promptIds = tokenizer.encode(CharacterTokens.questionPrompt(question))
            val answerIds = if (tokenizer.isLegacy) tokenizer.encode(answer + "\n") else tokenizer.encode(answer) + intArrayOf(BpeTokenizer.EOS_ID)
            val sequence = promptIds + answerIds
            var state = DoubleArray(hiddenSize)
            var exact = true
            for (t in 1 until sequence.size) {
                val (nextState, probabilities) = step(sequence[t - 1], state)
                if (t >= promptIds.size) {
                    val target = sequence[t]
                    lossTotal -= ln(probabilities[target].coerceAtLeast(1e-12))
                    if (probabilities.indices.maxByOrNull { probabilities[it] } == target) {
                        correctTokens++
                    } else {
                        exact = false
                    }
                    totalTokens++
                }
                state = nextState
            }
            if (exact) exactAnswers++
        }
        require(totalTokens > 0) { "В проверочной выборке нет токенов ответа." }
        return LanguageEvaluationMetrics(
            meanLoss = lossTotal / totalTokens,
            tokenAccuracyPercent = 100.0 * correctTokens / totalTokens,
            exactAnswerAccuracyPercent = 100.0 * exactAnswers / uniqueExamples.size,
            examples = uniqueExamples.size,
            tokens = totalTokens
        )
    }

    internal fun save(file: File) {
        val parent = file.absoluteFile.parentFile ?: error("Не удалось определить папку модели.")
        if (!parent.exists() && !parent.mkdirs()) error("Не удалось создать папку модели.")
        require(parent.isDirectory) { "Папка моделей недоступна." }
        val temp = File.createTempFile("neuro-model-", ".tmp", parent)
        try {
            java.io.FileOutputStream(temp).use { stream ->
                DataOutputStream(stream.buffered()).use { out ->
                    out.writeInt(MAGIC)
                    out.writeInt(hiddenSize)
                    out.writeInt(optimizer.ordinal)
                    out.writeDouble(learningRate)
                    tokenizer.writeTo(out)
                    fun writeMatrix(matrix: Array<DoubleArray>) {
                        out.writeInt(matrix.size)
                        out.writeInt(matrix.firstOrNull()?.size ?: 0)
                        matrix.forEach { row -> row.forEach(out::writeDouble) }
                    }
                    writeMatrix(wx); writeMatrix(wh); out.writeInt(bh.size); bh.forEach(out::writeDouble)
                    out.writeBoolean(usesLiquidLayer); tau.forEach(out::writeDouble); equilibrium.forEach(out::writeDouble)
                    writeMatrix(wy); out.writeInt(by.size); by.forEach(out::writeDouble)
                    out.writeInt(history.size)
                    history.forEach { out.writeInt(it.epoch); out.writeDouble(it.loss); out.writeDouble(it.errorPercent) }
                    out.flush()
                    stream.fd.sync()
                }
            }
            require(temp.length() in 64..MAX_FILE_SIZE) { "Файл модели имеет недопустимый размер." }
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
        private const val MAGIC = 0x4E435234
        private const val PREVIOUS_MAGIC = 0x4E435233
        private const val LEGACY_MAGIC = 0x4E435232
        private const val MAX_FILE_SIZE = 16L * 1024 * 1024
        private const val MIN_GENERATED_CHARS = 12

        fun train(
            data: List<Pair<String, String>>,
            hiddenSize: Int,
            learningRate: Double,
            optimizer: Optimizer,
            targetErrorPercent: Double,
            useLiquidLayer: Boolean = true,
            onProgress: (Int, Double, Double) -> Unit,
            shouldStop: () -> Boolean,
            cooldownMillis: Long = 0L,
            thermalCooldownMillis: () -> Long = { 0L },
            validationData: List<Pair<String, String>> = emptyList(),
            onStrategyChanged: (TrainingStrategyStatus) -> Unit = {}
        ): CharacterLanguageModel {
            require(data.isNotEmpty() && data.size <= 300)
            require(hiddenSize in 8..128 && learningRate.isFinite() && learningRate in 1e-6..1.0)
            require(targetErrorPercent.isFinite() && targetErrorPercent in 0.0..100.0)
            require(cooldownMillis in 0L..100L)
            // Keep the full prompt and answer together. The generation path accepts the same
            // 1,900-character prompt, while answer length is bounded to keep memory predictable.
            val normalizedData = data.map { (question, answer) ->
                require(question.isNotBlank()) { "Каждый пример должен содержать непустой запрос." }
                require(answer.isNotBlank()) { "Каждый пример должен содержать непустой ответ." }
                require(question.length <= 1_900) { "Запрос не должен превышать 1 900 символов." }
                question.trim() to answer.trim()
            }
            // A prompt with several target answers is ambiguous for this single-turn model.
            // Reject contradictory targets and collapse exact duplicates to avoid overweighting them.
            val conflictingPrompts = normalizedData.groupBy { it.first.lowercase() }
                .filterValues { rows -> rows.map { it.second.lowercase() }.distinct().size > 1 }
            require(conflictingPrompts.isEmpty()) {
                "Найдены одинаковые запросы с разными ответами. Уточни запросы или оставь один ожидаемый ответ для каждого."
            }
            val cleanData = normalizedData.distinctBy { it.first.lowercase() to it.second.lowercase() }
            require(cleanData.all { (_, answer) -> answer.length <= 500 }) {
                "Ответ не должен превышать 500 символов. Сократи ответ, чтобы он не обрезался при обучении."
            }
            val rawCharacterCount = cleanData.sumOf { (question, answer) -> CharacterTokens.questionPrompt(question).length + answer.length }
            require(rawCharacterCount <= 30_000) { "Слишком много исходного текста для построения BPE-словаря. Сократи набор до 30 000 символов." }
            val tokenizer = BpeTokenizer.train(
                cleanData.flatMap { (question, answer) -> listOf(CharacterTokens.questionPrompt(question), answer) }
            )
            val sequences = cleanData.map { (question, answer) ->
                val promptIds = tokenizer.encode(CharacterTokens.questionPrompt(question))
                val answerIds = tokenizer.encode(answer) + intArrayOf(BpeTokenizer.EOS_ID)
                LanguageTrainingSequence(promptIds + answerIds, promptIds.size)
            }.filter { it.tokens.size >= 3 }
            require(sequences.isNotEmpty()) { "Добавь хотя бы один непустой ответ." }
            require(sequences.all { it.answerStart in 1 until it.tokens.size }) {
                "Не удалось выделить ответ в обучающих данных."
            }
            require(sequences.all { it.tokens.size <= 5_000 }) {
                "Один пример слишком длинный для безопасного обучения на телефоне."
            }
            require(sequences.sumOf { it.tokens.size } <= 30_000) { "Слишком много токенов. Сократи обучающую выборку." }

            require(validationData.size <= 300) { "Проверочная выборка не должна превышать 300 примеров." }
            val normalizedValidation = validationData.map { (question, answer) ->
                require(question.isNotBlank() && answer.isNotBlank()) {
                    "Проверочные запросы и ответы не должны быть пустыми."
                }
                require(question.length <= 1_900 && answer.length <= 500) {
                    "Проверочный запрос или ответ превышает допустимую длину."
                }
                question.trim() to answer.trim()
            }
            require(normalizedValidation.none { validation ->
                cleanData.any { trained -> trained.first.equals(validation.first, ignoreCase = true) }
            }) { "Проверочные вопросы должны отличаться от обучающих." }
            val metricData = if (normalizedValidation.isEmpty()) cleanData else
                normalizedValidation.distinctBy { it.first.lowercase() to it.second.lowercase() }
            val evaluationSequences = metricData.map { (question, answer) ->
                val promptIds = tokenizer.encode(CharacterTokens.questionPrompt(question))
                val answerIds = tokenizer.encode(answer) +
                    intArrayOf(if (tokenizer.isLegacy) tokenizer.endTokenId else BpeTokenizer.EOS_ID)
                LanguageTrainingSequence(promptIds + answerIds, promptIds.size)
            }
            require(evaluationSequences.isNotEmpty() && evaluationSequences.all { it.answerStart in 1 until it.tokens.size }) {
                "Не удалось подготовить независимую проверочную выборку."
            }
            require(evaluationSequences.sumOf { it.tokens.size } <= 30_000) {
                "Проверочная выборка слишком велика."
            }

            val vocab = tokenizer.vocabSize
            val random = Random.Default
            val wx = Array(hiddenSize) { DoubleArray(vocab) { random.nextDouble(-0.08, 0.08) } }
            val wh = Array(hiddenSize) { DoubleArray(hiddenSize) { random.nextDouble(-0.04, 0.04) } }
            val bh = DoubleArray(hiddenSize)
            val tau = DoubleArray(hiddenSize) { 1.0 }
            val equilibrium = DoubleArray(hiddenSize) { random.nextDouble(-0.1, 0.1) }
            val wy = Array(vocab) { DoubleArray(hiddenSize) { random.nextDouble(-0.08, 0.08) } }
            val by = DoubleArray(vocab)
            val params = mutableListOf<DoubleArray>()
            wx.forEach { params += it }; wh.forEach { params += it }; params += bh
            params += tau; params += equilibrium
            wy.forEach { params += it }; params += by
            val m = params.map { DoubleArray(it.size) }
            val v = params.map { DoubleArray(it.size) }
            val deltaAvg = params.map { DoubleArray(it.size) }
            var optimizerStep = 0
            val autoSelector = if (optimizer == Optimizer.AUTO) {
                EvolutionaryTrainingSelector(seed = cleanData.hashCode())
            } else null
            var activeStrategy = autoSelector?.currentStrategy
                ?: TrainingStrategy(
                    optimizer, 1.0, 0.9,
                    if (optimizer == Optimizer.ADAMW) 0.01 else 0.0,
                    1.0
                )
            var activeOptimizer = activeStrategy.optimizer
            var activeLearningRate = learningRate * activeStrategy.learningRateScale
            val history = mutableListOf<LanguageTrainingPoint>()

            fun resetOptimizerState() {
                m.forEach { it.fill(0.0) }
                v.forEach { it.fill(0.0) }
                deltaAvg.forEach { it.fill(0.0) }
                optimizerStep = 0
            }

            fun buildModel(): CharacterLanguageModel {
                val savedStrategy = autoSelector?.bestStrategy
                return CharacterLanguageModel(
                    hiddenSize, savedStrategy?.optimizer ?: optimizer,
                    if (savedStrategy != null) learningRate * savedStrategy.learningRateScale else learningRate,
                    wx, wh, bh, tau, equilibrium, useLiquidLayer, wy, by, history, tokenizer
                )
            }

            fun update(grads: List<DoubleArray>) {
                require(grads.all { row -> row.all(Double::isFinite) }) {
                    "Обучение получило нечисловые градиенты. Веса модели не обновлены."
                }
                optimizerStep++
                val normSquared = grads.sumOf { row -> row.sumOf { value -> value * value } }
                val gradientNorm = kotlin.math.sqrt(normSquared)
                val clipScale = if (gradientNorm.isFinite() && gradientNorm > activeStrategy.gradientClipNorm) activeStrategy.gradientClipNorm / gradientNorm else 1.0
                params.indices.forEach { p ->
                    for (i in params[p].indices) {
                        val g = (grads[p][i] * clipScale).coerceIn(-5.0, 5.0)
                        params[p][i] -= when (activeOptimizer) {
                            Optimizer.SGD -> activeLearningRate * g
                            Optimizer.MOMENTUM -> {
                                m[p][i] = activeStrategy.momentum * m[p][i] + g
                                activeLearningRate * m[p][i]
                            }
                            Optimizer.RMSPROP -> {
                                v[p][i] = 0.99 * v[p][i] + 0.01 * g * g
                                activeLearningRate * g / (kotlin.math.sqrt(v[p][i]) + 1e-8)
                            }
                            Optimizer.ADAGRAD -> {
                                v[p][i] += g * g
                                activeLearningRate * g / (kotlin.math.sqrt(v[p][i]) + 1e-8)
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
                                activeLearningRate * direction
                            }
                            Optimizer.NADAM -> {
                                // NAdam uses the bias-corrected first moment plus the
                                // current-gradient look-ahead term. Do not add the current
                                // gradient to an already-updated moment a second time.
                                m[p][i] = 0.9 * m[p][i] + 0.1 * g
                                v[p][i] = 0.999 * v[p][i] + 0.001 * g * g
                                val bias1 = 1.0 - 0.9.pow(optimizerStep)
                                val bias2 = 1.0 - 0.999.pow(optimizerStep)
                                val mHat = m[p][i] / bias1
                                val vHat = v[p][i] / bias2
                                val nesterovMoment = 0.9 * mHat + 0.1 * g / bias1
                                activeLearningRate * nesterovMoment / (kotlin.math.sqrt(vHat) + 1e-8)
                            }
                            Optimizer.ADAMW, Optimizer.ADAM -> {
                                m[p][i] = 0.9 * m[p][i] + 0.1 * g
                                v[p][i] = 0.999 * v[p][i] + 0.001 * g * g
                                val mh = m[p][i] / (1.0 - 0.9.pow(optimizerStep))
                                val vh = v[p][i] / (1.0 - 0.999.pow(optimizerStep))
                                val adam = activeLearningRate * mh / (kotlin.math.sqrt(vh) + 1e-8)
                                if (activeOptimizer == Optimizer.ADAMW) adam + activeLearningRate * activeStrategy.weightDecay * params[p][i] else adam
                            }
                            Optimizer.AUTO -> error("AUTO нельзя использовать как конкретный оптимизатор.")
                        }
                    }
                }
                tau.indices.forEach { tau[it] = tau[it].coerceIn(0.05, 20.0) }
                equilibrium.indices.forEach { equilibrium[it] = equilibrium[it].coerceIn(-10.0, 10.0) }
            }

            // Measure the complete dataset after all parameter updates for the epoch.
            // The previous metric mixed predictions from different intermediate weights,
            // making the stopping check noisy and misleading.
            fun evaluateAfterEpoch(): Pair<Double, Double> {
                var lossTotal = 0.0
                var correctTotal = 0
                var tokenTotal = 0
                for (trainingSequence in evaluationSequences) {
                    val sequence = trainingSequence.tokens
                    val answerStart = trainingSequence.answerStart
                    var state = DoubleArray(hiddenSize)
                    for (t in 1 until sequence.size) {
                        val hidden = DoubleArray(hiddenSize) { j ->
                            val z = bh[j] + wx[j][sequence[t - 1]] + dotProduct(wh[j], state)
                            if (!useLiquidLayer) tanh(z) else {
                                val gate = 1.0 / (1.0 + exp(-z.coerceIn(-40.0, 40.0)))
                                state[j] + 0.1 * (-state[j] / tau[j] + gate * (equilibrium[j] - state[j]))
                            }
                        }
                        if (t >= answerStart) {
                            val logits = DoubleArray(vocab) { j ->
                                if (!tokenizer.isLegacy && j < BpeTokenizer.BOS_ID + 1) -60.0 else by[j] + dotProduct(wy[j], hidden)
                            }
                            val maxLogit = logits.maxOrNull() ?: 0.0
                            val expValues = logits.map { exp((it - maxLogit).coerceIn(-60.0, 0.0)) }
                            val total = expValues.sum().coerceAtLeast(1e-300)
                            val probabilities = DoubleArray(vocab) { expValues[it] / total }
                            val target = sequence[t]
                            lossTotal -= ln(probabilities[target].coerceAtLeast(1e-12))
                            if (probabilities.indices.maxByOrNull { probabilities[it] } == target) correctTotal++
                            tokenTotal++
                        }
                        state = hidden
                    }
                }
                if (tokenTotal == 0) return Double.POSITIVE_INFINITY to 100.0
                return (lossTotal / tokenTotal) to (100.0 * (1.0 - correctTotal.toDouble() / tokenTotal))
            }

            val zeroTarget = targetErrorPercent == 0.0
            // For a zero target, evaluate every 1,000 epochs and repeat
            // only if the measured answer-token error is still above 0.1%.
            // The six-round ceiling keeps the workload bounded on mobile devices.
            val blockSize = if (autoSelector != null) 100 else if (zeroTarget) 1_000 else 100
            val maxEpochs = if (zeroTarget) 60_000 else 5_000
            val maxBlocks = (maxEpochs + blockSize - 1) / blockSize
            var epoch = 0
            var finalLoss = Double.POSITIVE_INFINITY
            var finalError = 100.0
            var blocks = 0
            var autoWindowStart = if (autoSelector != null) evaluateAfterEpoch() else (Double.POSITIVE_INFINITY to 100.0)
            var lastAutoEvaluation: Pair<Double, Double>? = null
            while (blocks < maxBlocks) {
                repeat(blockSize) {
                    if (shouldStop()) {
                        require(epoch > 0 || history.isNotEmpty()) {
                            "Обучение остановлено до первой эпохи. Случайные веса не сохранены."
                        }
                        return buildModel()
                    }
                    epoch++
                    var count = 0
                    var stopRequested = false
                    val miniBatchSize = 4
                    var pendingGradients: MutableList<DoubleArray>? = null
                    var pendingExamples = 0
                    for (trainingSequence in sequences.shuffled(random)) {
                        val sequence = trainingSequence.tokens
                        val answerStart = trainingSequence.answerStart
                        if (shouldStop()) {
                            stopRequested = true
                            break
                        }
                        val states = Array(sequence.size) { DoubleArray(hiddenSize) }
                        // Prompt states are retained for BPTT, but only answer-token
                        // distributions are needed for supervised loss and gradients.
                        val probs = Array(sequence.size) {
                            if (it >= answerStart) DoubleArray(vocab) else DoubleArray(0)
                        }
                        val gates = Array(sequence.size) { DoubleArray(hiddenSize) }
                        for (t in 1 until sequence.size) {
                            val prev = if (t == 1) DoubleArray(hiddenSize) else states[t - 1]
                            val hidden = DoubleArray(hiddenSize) { j ->
                                val z = bh[j] + wx[j][sequence[t - 1]] + dotProduct(wh[j], prev)
                                if (!useLiquidLayer) tanh(z) else {
                                    val gate = 1.0 / (1.0 + exp(-z.coerceIn(-40.0, 40.0)))
                                    gates[t][j] = gate
                                    prev[j] + 0.1 * (-prev[j] / tau[j] + gate * (equilibrium[j] - prev[j]))
                                }
                            }
                            states[t] = hidden
                            if (t >= answerStart) {
                                val logits = DoubleArray(vocab) { j ->
                                    if (!tokenizer.isLegacy && j < BpeTokenizer.BOS_ID + 1) -60.0 else by[j] + dotProduct(wy[j], hidden)
                                }
                                val mx = logits.maxOrNull() ?: 0.0
                                val exps = logits.map { exp((it - mx).coerceIn(-60.0, 0.0)) }
                                val sum = exps.sum().coerceAtLeast(1e-300)
                                probs[t] = DoubleArray(vocab) { exps[it] / sum }
                            }
                        }

                        // Loss and accuracy are evaluated once per block using final weights.
                        count += sequence.size - answerStart
                        val gwx = Array(hiddenSize) { DoubleArray(vocab) }
                        val gwh = Array(hiddenSize) { DoubleArray(hiddenSize) }
                        val gbh = DoubleArray(hiddenSize)
                        val gTau = DoubleArray(hiddenSize)
                        val gEquilibrium = DoubleArray(hiddenSize)
                        val gwy = Array(vocab) { DoubleArray(hiddenSize) }
                        val gby = DoubleArray(vocab)
                        var future = DoubleArray(hiddenSize)
                        for (t in sequence.lastIndex downTo 1) {
                            val target = sequence[t]
                            // Prompt tokens build the recurrent context, but only answer tokens
                            // contribute a supervised loss. Gradients still flow backward through
                            // prompt states via 'future'.
                            val isAnswerToken = t >= answerStart
                            val dh = future.copyOf()
                            if (isAnswerToken) {
                                for (j in 0 until vocab) {
                                    val delta = probs[t][j] - if (j == target) 1.0 else 0.0
                                    gby[j] += delta
                                    for (k in 0 until hiddenSize) {
                                        gwy[j][k] += delta * states[t][k]
                                        dh[k] += wy[j][k] * delta
                                    }
                                }
                            }
                            val previousState = if (t == 1) DoubleArray(hiddenSize) else states[t - 1]
                            val dz = DoubleArray(hiddenSize) { k -> if (!useLiquidLayer) dh[k] * (1.0 - states[t][k] * states[t][k]) else dh[k] * 0.1 * (equilibrium[k] - previousState[k]) * gates[t][k] * (1.0 - gates[t][k]) }
                            for (j in 0 until hiddenSize) {
                                gbh[j] += dz[j]
                                gwx[j][sequence[t - 1]] += dz[j]
                                for (k in 0 until hiddenSize) {
                                    gwh[j][k] += dz[j] * previousState[k]
                                }
                            }
                            if (useLiquidLayer) for (k in 0 until hiddenSize) {
                                gTau[k] += dh[k] * 0.1 * previousState[k] / (tau[k] * tau[k])
                                gEquilibrium[k] += dh[k] * 0.1 * gates[t][k]
                            }
                            future = DoubleArray(hiddenSize) { k ->
                                var recurrentGradient = 0.0
                                for (j in 0 until hiddenSize) recurrentGradient += wh[j][k] * dz[j]
                                recurrentGradient + if (useLiquidLayer) dh[k] * (1.0 - 0.1 / tau[k] - 0.1 * gates[t][k]) else 0.0
                            }
                        }
                        val answerTokenCount = sequence.size - answerStart
                        val scale = 1.0 / answerTokenCount
                        val grads = mutableListOf<DoubleArray>()
                        gwx.forEach { grads += DoubleArray(it.size) { i -> it[i] * scale } }
                        gwh.forEach { grads += DoubleArray(it.size) { i -> it[i] * scale } }
                        grads += DoubleArray(gbh.size) { i -> gbh[i] * scale }
                        grads += DoubleArray(gTau.size) { i -> gTau[i] * scale }
                        grads += DoubleArray(gEquilibrium.size) { i -> gEquilibrium[i] * scale }
                        gwy.forEach { grads += DoubleArray(it.size) { i -> it[i] * scale } }
                        grads += DoubleArray(gby.size) { i -> gby[i] * scale }
                        val pending = pendingGradients
                        if (pending == null) {
                            pendingGradients = grads.map { it.copyOf() }.toMutableList()
                        } else {
                            pending.indices.forEach { parameterIndex ->
                                for (valueIndex in pending[parameterIndex].indices) {
                                    pending[parameterIndex][valueIndex] += grads[parameterIndex][valueIndex]
                                }
                            }
                        }
                        pendingExamples++
                        if (pendingExamples >= miniBatchSize) {
                            val batch = requireNotNull(pendingGradients)
                            update(batch.map { row -> DoubleArray(row.size) { index -> row[index] / pendingExamples } })
                            pendingGradients = null
                            pendingExamples = 0
                        }
                        val thermalPause = thermalCooldownMillis().coerceIn(0L, 100L)
                        if (thermalPause > 0L) Thread.sleep(thermalPause)
                    }
                    if (pendingExamples > 0) {
                        val batch = requireNotNull(pendingGradients)
                        update(batch.map { row -> DoubleArray(row.size) { index -> row[index] / pendingExamples } })
                    }
                    if (count == 0) {
                        require(epoch > 1 || history.isNotEmpty()) {
                            "Обучение остановлено до первого обновления весов. Модель не сохранена."
                        }
                        return buildModel()
                    }
                    if (cooldownMillis > 0L) Thread.sleep(cooldownMillis)
                    if (stopRequested || shouldStop()) {
                        // Evaluate the partially completed epoch before returning the model.
                        val evaluated = evaluateAfterEpoch()
                        finalLoss = evaluated.first
                        finalError = evaluated.second
                        history += LanguageTrainingPoint(epoch, finalLoss, finalError)
                        onProgress(epoch, finalLoss, finalError)
                        return buildModel()
                    }
                    if (autoSelector != null && epoch % autoSelector.trialEpochs == 0) {
                        val evaluated = evaluateAfterEpoch()
                        val score = (autoWindowStart.first - evaluated.first) +
                            (autoWindowStart.second - evaluated.second) / 100.0 * 0.02
                        val selected = autoSelector.completeTrial(score)
                        autoWindowStart = evaluated
                        lastAutoEvaluation = evaluated
                        activeStrategy = selected.strategy
                        activeOptimizer = activeStrategy.optimizer
                        activeLearningRate = learningRate * activeStrategy.learningRateScale
                        resetOptimizerState()
                        history += LanguageTrainingPoint(epoch, evaluated.first, evaluated.second)
                        onProgress(epoch, evaluated.first, evaluated.second)
                        onStrategyChanged(selected)
                    }
                }
                // Evaluate once per block, using one consistent set of updated weights.
                // This avoids doubling the cost of every individual epoch on mobile.
                val evaluated = if (autoSelector != null && lastAutoEvaluation != null && epoch % autoSelector.trialEpochs == 0) {
                    requireNotNull(lastAutoEvaluation)
                } else {
                    evaluateAfterEpoch()
                }
                finalLoss = evaluated.first
                finalError = evaluated.second
                blocks++
                if (autoSelector == null || epoch % autoSelector.trialEpochs != 0) {
                    history += LanguageTrainingPoint(epoch, finalLoss, finalError)
                    onProgress(epoch, finalLoss, finalError)
                }
                val stopThreshold = if (zeroTarget) 0.1 else targetErrorPercent
                val isEvaluationRound = !zeroTarget || blocks % 10 == 0
                if (isEvaluationRound && finalError <= stopThreshold) break
                if (zeroTarget && epoch >= maxEpochs) break
            }
            return buildModel()
        }

        fun load(file: File): CharacterLanguageModel {
            require(file.isFile && file.length() in 64..MAX_FILE_SIZE) { "Файл модели отсутствует, слишком большой или повреждён." }
            DataInputStream(file.inputStream().buffered()).use { input ->
                val magic = input.readInt()
                require(magic == MAGIC || magic == PREVIOUS_MAGIC || magic == LEGACY_MAGIC) { "Неизвестный формат модели." }
                val hidden = input.readInt().also { require(it in 8..128) }
                val optimizer = Optimizer.entries[input.readInt().also { require(it in Optimizer.entries.indices) }]
                val rate = input.readDouble().also { require(it.isFinite() && it in 1e-6..1.0) }
                val tokenizer = if (magic == MAGIC) BpeTokenizer.readFrom(input) else BpeTokenizer.legacy(CharacterTokens.alphabet.joinToString(""))
                fun readMatrix(rows: Int, cols: Int): Array<DoubleArray> {
                    require(input.readInt() == rows && input.readInt() == cols)
                    return Array(rows) { DoubleArray(cols) { input.readDouble().also { value -> require(value.isFinite()) } } }
                }
                val vocab = tokenizer.vocabSize
                val wx = readMatrix(hidden, vocab)
                val wh = readMatrix(hidden, hidden)
                require(input.readInt() == hidden)
                val bh = DoubleArray(hidden) { input.readDouble().also { require(it.isFinite()) } }
                val useLiquidLayer: Boolean
                val tau: DoubleArray
                val equilibrium: DoubleArray
                if (magic == MAGIC || magic == PREVIOUS_MAGIC) {
                    useLiquidLayer = input.readBoolean()
                    tau = DoubleArray(hidden) { input.readDouble().also { require(it.isFinite() && it in 0.05..20.0) } }
                    equilibrium = DoubleArray(hidden) { input.readDouble().also { require(it.isFinite()) } }
                } else { useLiquidLayer = false; tau = DoubleArray(hidden) { 1.0 }; equilibrium = DoubleArray(hidden) }
                val wy = readMatrix(vocab, hidden)
                require(input.readInt() == vocab)
                val by = DoubleArray(vocab) { input.readDouble().also { require(it.isFinite()) } }
                val historyCount = input.readInt().also { require(it in 0..100_000) }
                val history = List(historyCount) {
                    LanguageTrainingPoint(input.readInt(), input.readDouble(), input.readDouble())
                        .also { require(it.loss.isFinite() && it.errorPercent.isFinite() && it.errorPercent in 0.0..100.0) }
                }
                require(input.read() == -1) { "Файл модели содержит лишние данные." }
                return CharacterLanguageModel(hidden, optimizer, rate, wx, wh, bh, tau, equilibrium, useLiquidLayer, wy, by, history, tokenizer)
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
            tempMeta.writeText("$safeName\n${model.tokenCount}", Charsets.UTF_8)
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
        return StoredCharacterModel(safeName, fileName, model.tokenCount, model)
    }

    // Listing reads only bounded metadata. Neural weights are loaded only when a model is opened.
    fun list(): List<StoredCharacterModel> = directory.listFiles { file ->
        file.name.matches(FILE_PATTERN)
    }?.mapNotNull { file ->
        runCatching {
            require(file.isFile && file.length() in 64L..MAX_MODEL_FILE_SIZE)
            require(file.canonicalFile.parentFile == directory.canonicalFile)
            val nameFile = File(directory, "${file.name}.name")
            val metadata = if (nameFile.isFile && nameFile.length() <= 256L) nameFile.readLines(Charsets.UTF_8) else emptyList()
            val storedName = metadata.firstOrNull().orEmpty().trim().take(48)
            val storedTokenCount = metadata.getOrNull(1)?.toIntOrNull()?.takeIf { it in 1..2_048 } ?: CharacterTokens.alphabet.size
            StoredCharacterModel(
                storedName.ifBlank { file.nameWithoutExtension },
                file.name,
                storedTokenCount
            )
        }.getOrNull()
    }?.sortedBy { it.name.lowercase() } ?: emptyList()

    fun load(fileName: String): StoredCharacterModel {
        require(fileName.matches(FILE_PATTERN)) { "Недопустимое имя файла модели." }
        val file = File(directory, fileName)
        require(file.isFile && file.canonicalFile.parentFile == directory.canonicalFile) { "Модель не найдена." }
        val nameFile = File(directory, "$fileName.name")
        val metadata = if (nameFile.isFile && nameFile.length() <= 256L) nameFile.readLines(Charsets.UTF_8) else emptyList()
        val name = metadata.firstOrNull().orEmpty().trim().take(48).ifBlank { file.nameWithoutExtension }
        val loadedModel = CharacterLanguageModel.load(file)
        return StoredCharacterModel(name, fileName, loadedModel.tokenCount, loadedModel)
    }

    fun delete(fileName: String) {
        require(fileName.matches(FILE_PATTERN)) { "Недопустимое имя файла модели." }
        val file = File(directory, fileName)
        require(!file.exists() || file.canonicalFile.parentFile == directory.canonicalFile)
        if (file.exists() && !file.delete()) error("Не удалось удалить модель.")
        File(directory, "$fileName.name").delete()
    }

    companion object {
        private const val MAX_MODEL_FILE_SIZE = 16L * 1024L * 1024L
        private val FILE_PATTERN = Regex("model_[a-f0-9]{32}\\.ncr")
    }
}
