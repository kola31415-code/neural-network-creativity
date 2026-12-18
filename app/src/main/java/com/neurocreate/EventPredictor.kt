package com.neurocreate

/** Offline next-event prediction using observed transitions and context backoff. */
data class EventPrediction(val event: String, val probability: Double, val observations: Int)

class EventPredictor(private val maxContext: Int = 3) {
    init { require(maxContext in 1..8) }

    fun predict(history: List<String>, limit: Int = 3): List<EventPrediction> {
        require(limit in 1..20)
        val events = history.map { it.trim() }.filter { it.isNotEmpty() }
        require(events.size >= 3) { "Нужно минимум три события." }
        require(events.size <= 10_000) { "Слишком много событий (максимум 10 000)." }
        val normalized = events.map { it.lowercase() }
        for (contextSize in minOf(maxContext, normalized.size - 1) downTo 1) {
            val context = normalized.takeLast(contextSize)
            val counts = linkedMapOf<String, Pair<String, Int>>()
            for (index in contextSize until normalized.size) {
                if (normalized.subList(index - contextSize, index) == context) {
                    val key = normalized[index]
                    val current = counts[key]
                    counts[key] = (current?.first ?: events[index]) to ((current?.second ?: 0) + 1)
                }
            }
            if (counts.isNotEmpty()) {
                val total = counts.values.sumOf { it.second }
                return counts.values
                    .sortedWith(compareByDescending<Pair<String, Int>> { it.second }.thenBy { it.first })
                    .take(limit)
                    .map { (label, count) -> EventPrediction(label, count.toDouble() / total, count) }
            }
        }
        return emptyList()
    }
}
