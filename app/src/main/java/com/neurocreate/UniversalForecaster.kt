package com.neurocreate

import kotlin.math.sqrt

data class NumericForecastPoint(
    val step: Int,
    val value: Double,
    val lowerBound: Double,
    val upperBound: Double
)

data class NumericForecast(
    val points: List<NumericForecastPoint>,
    val modelWeights: Map<String, Double>,
    val validationMae: Double,
    val observations: Int
)

data class UniversalForecast(
    val numeric: NumericForecast? = null,
    val events: EventForecast? = null
)

/**
 * Offline router for numeric series and categorical event sequences.
 * Numeric ensemble weights are learned from past-only errors; reported MAE is prequential.
 */
class UniversalForecaster {
    fun predict(lines: List<String>, horizon: Int = 5): UniversalForecast {
        require(horizon in 1..20) { "Горизонт прогноза должен быть от 1 до 20 шагов." }
        require(lines.sumOf { it.length.toLong() } <= MAX_INPUT_CHARACTERS) {
            "Слишком большой объём текста для одного прогноза."
        }
        val clean = expandNumericInput(lines)
        require(clean.size in 3..10_000) { "Нужно от 3 до 10 000 наблюдений." }

        val numericValues = clean.map(::numericValue)
        return when {
            numericValues.all { it != null } -> {
                require(clean.none { '|' in it }) {
                    "Временные метки для числовых рядов пока не поддерживаются. Укажи только числа по одному на строку."
                }
                UniversalForecast(numeric = forecastNumbers(numericValues.filterNotNull(), horizon))
            }
            numericValues.all { it == null } -> UniversalForecast(events = EventPredictor().predict(clean))
            else -> throw IllegalArgumentException(
                "Смешаны числа и текстовые события. Используй один тип данных за один прогноз."
            )
        }
    }

    // Accept a pasted series as well as one observation per line.
    // A comma followed by whitespace is a separator; a decimal comma stays intact.
    private fun expandNumericInput(lines: List<String>): List<String> {
        val clean = lines.map { it.trim() }.filter { it.isNotEmpty() }
        if (clean.isEmpty()) return clean
        val tokens = clean.flatMap { it.split(Regex("[;\\\\s]+|,(?=\\\\s)")).filter { part -> part.isNotBlank() } }
        return if (tokens.isNotEmpty() && tokens.all { numericValue(it) != null }) tokens else clean
    }

    private fun numericValue(line: String): Double? {
        val rawValue = if ('|' in line) line.substringAfterLast('|').trim() else line
        val parsed = rawValue.replace(',', '.').toDoubleOrNull() ?: return null
        require(parsed.isFinite()) { "Числовой ряд не должен содержать NaN или бесконечность." }
        return parsed
    }

    private fun forecastNumbers(values: List<Double>, horizon: Int): NumericForecast {
        require(values.all { it.isFinite() && kotlin.math.abs(it) <= MAX_ABSOLUTE_VALUE }) {
            "Значения должны быть конечными числами по модулю не больше 1e100."
        }

        val names = listOf(
            "Последнее значение",
            "Среднее",
            "Линейный тренд",
            "Экспоненциальное сглаживание"
        )
        val historicalErrors = names.associateWith { ErrorStats() }
        val ensembleResiduals = mutableListOf<Double>()
        var absoluteSum = kotlin.math.abs(values[0]) + kotlin.math.abs(values[1])

        var prefixSum = values[0] + values[1]
        var smoothed = 0.3 * values[1] + 0.7 * values[0]

        // Prequential walk-forward: each validation prediction only uses errors observed earlier.
        for (origin in 2 until values.size) {
            val last = values[origin - 1]
            val modelPredictions = linkedMapOf(
                names[0] to last,
                names[1] to prefixSum / origin,
                names[2] to (last + (last - values[0]) / (origin - 1)),
                names[3] to smoothed
            )
            val weightsBeforeObservation = calculateWeights(names, historicalErrors, (absoluteSum / origin).coerceAtLeast(1.0))
            val ensemblePrediction = names.sumOf { name ->
                modelPredictions.getValue(name) * weightsBeforeObservation.getValue(name)
            }
            val actual = values[origin]
            ensembleResiduals += kotlin.math.abs(ensemblePrediction - actual)
            names.forEach { name ->
                historicalErrors.getValue(name).add(kotlin.math.abs(modelPredictions.getValue(name) - actual))
            }

            absoluteSum += kotlin.math.abs(actual)
            prefixSum += actual
            smoothed = 0.3 * actual + 0.7 * smoothed
        }

        val weights = calculateWeights(names, historicalErrors, (absoluteSum / values.size).coerceAtLeast(1.0))
        val last = values.last()
        val average = prefixSum / values.size
        val drift = (last - values.first()) / (values.size - 1)
        val candidates = linkedMapOf(
            names[0] to List(horizon) { last },
            names[1] to List(horizon) { average },
            names[2] to List(horizon) { step -> last + drift * (step + 1) },
            names[3] to List(horizon) { smoothed }
        )
        val combined = (1..horizon).map { step ->
            names.sumOf { name -> candidates.getValue(name)[step - 1] * weights.getValue(name) }
        }

        val mae = ensembleResiduals.average().takeIf { it.isFinite() } ?: 0.0
        val points = combined.mapIndexed { index, value ->
            val radius = 1.96 * mae * sqrt((index + 1).toDouble())
            NumericForecastPoint(index + 1, value, value - radius, value + radius)
        }
        return NumericForecast(points, weights, mae, values.size)
    }

    private class ErrorStats {
        private var sum = 0.0
        private var count = 0
        val mean: Double get() = if (count == 0) 0.0 else sum / count
        fun add(error: Double) { sum += error; count++ }
    }

    private fun calculateWeights(
        names: List<String>,
        errors: Map<String, ErrorStats>,
        magnitude: Double
    ): Map<String, Double> {
        val uniform = 1.0 / names.size
        val meanErrors = names.associateWith { name ->
            errors.getValue(name).mean
        }
        val stabilizer = (magnitude * 0.01).coerceAtLeast(1e-9)
        val raw = names.associateWith { name -> 1.0 / (meanErrors.getValue(name) + stabilizer) }
        val total = raw.values.sum().takeIf { it.isFinite() && it > 0.0 } ?: return names.associateWith { uniform }
        // A small uniform prior prevents one short or lucky validation sample from dominating.
        return raw.mapValues { (_, value) -> 0.8 * (value / total) + 0.2 * uniform }
    }

    companion object {
        private const val MAX_ABSOLUTE_VALUE = 1e100
        private const val MAX_INPUT_CHARACTERS = 1_000_000L
    }
}
