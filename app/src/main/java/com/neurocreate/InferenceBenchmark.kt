package com.neurocreate

/**
 * Small, bounded on-device inference benchmark inspired by the latency and throughput
 * measurements shown by AI Edge Gallery. It measures this app's character model only.
 */
data class InferenceBenchmarkResult(
    val runs: Int,
    val medianFirstTokenMs: Double,
    val medianTotalMs: Double,
    val medianCharsPerSecond: Double
)

object InferenceBenchmark {
    fun run(
        model: CharacterLanguageModel,
        prompt: String = "Привет! Расскажи, что ты умеешь.",
        runs: Int = 3,
        maxChars: Int = 96
    ): InferenceBenchmarkResult {
        require(runs in 1..5) { "Количество запусков должно быть от 1 до 5." }
        require(maxChars in 1..200) { "Длина ответа должна быть от 1 до 200 символов." }
        require(prompt.isNotBlank()) { "Тестовый запрос не должен быть пустым." }

        // Warm-up separates initial runtime/JIT costs from the measured iterations.
        model.generate(prompt, maxChars.coerceAtMost(24))

        val firstTokenTimes = ArrayList<Double>(runs)
        val totalTimes = ArrayList<Double>(runs)
        val throughputs = ArrayList<Double>(runs)

        repeat(runs) {
            var firstTokenNanos: Long? = null
            val start = System.nanoTime()
            val output = model.generate(prompt, maxChars, onToken = {
                if (firstTokenNanos == null) firstTokenNanos = System.nanoTime()
            })
            val end = System.nanoTime()
            val elapsedNanos = (end - start).coerceAtLeast(1L)
            val firstElapsed = ((firstTokenNanos ?: end) - start).coerceAtLeast(0L)
            firstTokenTimes += firstElapsed / 1_000_000.0
            totalTimes += elapsedNanos / 1_000_000.0
            throughputs += output.length / (elapsedNanos / 1_000_000_000.0)
        }

        fun median(values: List<Double>): Double {
            val sorted = values.sorted()
            val middle = sorted.size / 2
            return if (sorted.size % 2 == 0) {
                (sorted[middle - 1] + sorted[middle]) / 2.0
            } else sorted[middle]
        }

        return InferenceBenchmarkResult(
            runs = runs,
            medianFirstTokenMs = median(firstTokenTimes),
            medianTotalMs = median(totalTimes),
            medianCharsPerSecond = median(throughputs)
        )
    }
}
