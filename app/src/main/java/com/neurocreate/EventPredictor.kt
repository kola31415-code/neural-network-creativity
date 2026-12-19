package com.neurocreate

import java.time.Instant
import java.time.OffsetDateTime
import kotlin.math.sqrt

data class EventPrediction(val event: String, val probability: Double, val observations: Int, val medianDelayMillis: Long?)
data class EventForecast(val predictions: List<EventPrediction>, val contextLength: Int, val matchedTransitions: Int, val timingRegularityPercent: Double?)

/** Offline sequence forecaster with context backoff and robust time-to-event estimates. */
class EventPredictor(private val maxContext: Int = 4) {
    private companion object {
        const val MIN_CONTEXT_SUPPORT = 2
        const val MAX_INPUT_CHARACTERS = 1_000_000L
    }
    private data class Observation(val label: String, val timestampMillis: Long?)
    init { require(maxContext in 1..8) }

    fun predict(history: List<String>, limit: Int = 3): EventForecast {
        require(limit in 1..10)
        require(history.size <= 10_000) { "Слишком много событий (максимум 10 000)." }
        require(history.sumOf { it.length.toLong() } <= MAX_INPUT_CHARACTERS) {
            "Слишком большой объём текста для истории событий."
        }
        val observations = history.mapNotNull { parseObservation(it) }
        require(observations.size >= 3) { "Нужно минимум три непустых события." }
        val timestampCount = observations.count { it.timestampMillis != null }
        require(timestampCount == 0 || timestampCount == observations.size) {
            "Нельзя смешивать события с временными метками и без них. Добавь дату ко всем строкам или убери даты."
        }
        val knownTimes = observations.mapNotNull { it.timestampMillis }
        require(knownTimes.zipWithNext().all { (a, b) -> b >= a }) { "Временные метки должны идти в хронологическом порядке." }
        require(knownTimes.zipWithNext().all { (a, b) ->
            runCatching { Math.subtractExact(b, a) }.isSuccess
        }) { "Интервал между временными метками слишком велик для расчёта в миллисекундах." }
        val normalized = observations.map { it.label.lowercase() }

        var selected: Pair<Int, List<Int>>? = null
        var fallback: Pair<Int, List<Int>>? = null
        for (contextSize in minOf(maxContext, normalized.size - 1) downTo 1) {
            val context = normalized.takeLast(contextSize)
            val matches = (contextSize until normalized.size).filter { index ->
                normalized.subList(index - contextSize, index) == context
            }
            if (matches.isEmpty()) continue
            if (fallback == null) fallback = contextSize to matches
            // Prefer a longer context when it has repeat evidence. If it occurs only once,
            // back off to a shorter context with multiple observations instead of reporting
            // a misleading 100% frequency from a single example.
            if (matches.size >= MIN_CONTEXT_SUPPORT) {
                selected = contextSize to matches
                break
            }
        }

        val (selectedContextLength, matches) = selected ?: fallback
            ?: return EventForecast(emptyList(), 0, 0, null)
        val grouped = matches.groupBy { normalized[it] }
        val predictions = grouped.entries
            .sortedWith(compareByDescending<Map.Entry<String, List<Int>>> { it.value.size }.thenBy { it.key })
            .take(limit)
            .map { (_, indices) ->
                val delays = indices.mapNotNull { index ->
                    val before = observations[index - 1].timestampMillis
                    val after = observations[index].timestampMillis
                    if (before != null && after != null && after >= before) after - before else null
                }
                EventPrediction(observations[indices.first()].label, indices.size.toDouble() / matches.size, indices.size, median(delays))
            }
        val allDelays = matches.mapNotNull { index ->
            val before = observations[index - 1].timestampMillis
            val after = observations[index].timestampMillis
            if (before != null && after != null && after >= before) after - before else null
        }
        return EventForecast(predictions, selectedContextLength, matches.size, regularity(allDelays))
    }

    private fun parseObservation(raw: String): Observation? {
        val line = raw.trim()
        if (line.isEmpty()) return null
        val separator = line.indexOf('|')
        if (separator < 0) return Observation(line, null)
        val timestampText = line.substring(0, separator).trim()
        val label = line.substring(separator + 1).trim()
        require(timestampText.isNotEmpty() && label.isNotEmpty()) { "Строка с датой должна иметь формат «дата-время | событие»." }
        val timestamp = try { Instant.parse(timestampText).toEpochMilli() } catch (_: Exception) {
            try { OffsetDateTime.parse(timestampText).toInstant().toEpochMilli() } catch (_: Exception) {
                throw IllegalArgumentException("Не удалось распознать дату: $timestampText. Используй ISO-8601.")
            }
        }
        return Observation(label, timestamp)
    }

    private fun median(values: List<Long>): Long? {
        if (values.isEmpty()) return null
        val sorted = values.sorted()
        val middle = sorted.size / 2
        return if (sorted.size % 2 == 1) sorted[middle] else sorted[middle - 1] + (sorted[middle] - sorted[middle - 1]) / 2
    }

    private fun regularity(delays: List<Long>): Double? {
        if (delays.size < 2) return null
        val mean = delays.average()
        if (mean <= 0.0) return null
        val variance = delays.map { (it - mean) * (it - mean) }.average()
        return (100.0 * (1.0 - sqrt(variance) / mean)).coerceIn(0.0, 100.0)
    }
}
