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
 * Routes a simple input series to a suitable offline forecaster.
 * Numeric series use a validation-weighted ensemble; categorical sequences use EventPredictor.
 */
class UniversalForecaster {
    fun predict(lines: List<String>, horizon: Int = 5): UniversalForecast {
        require(horizon in 1..20) { "Горизонт прогноза должен быть от 1 до 20 шагов." }
        val clean = lines.map { it.trim() }.filter { it.isNotEmpty() }
        require(clean.size in 3..10_000) { "Нужно от 3 до 10 000 наблюдений." }

        val numericValues = clean.map(::numericValue)
        return when {
            numericValues.all { it != null } -> UniversalForecast(
                numeric = forecastNumbers(numericValues.filterNotNull(), horizon)
            )
            numericValues.all { it == null } -> UniversalForecast(
                events = EventPredictor().predict(clean)
            )
            else -> throw IllegalArgumentException(
                "Смешаны числа и текстовые события. Используй один тип данных за один прогноз."
            )
        }
    }

    private fun numericValue(line: String): Double? {
        val value = if ('|' in line) line.substringAfterLast('|').trim() else line
        return value.replace(',', '.').toDoubleOrNull()?.takeIf { it.isFinite() }
    }

    private fun forecastNumbers(values: List<Double>, horizon: Int): NumericForecast {
        require(values.all { it.isFinite() }) { "Числа должны быть конечными значениями." }
        val names = listOf("Последнее значение", "Среднее", "Линейный тренд", "Экспоненциальное сглаживание")
        val validationPredictions = names.associateWith { mutableListOf<Double>() }
        val actuals = mutableListOf<Double>()

        // Walk-forward validation in O(n): never shuffle a time series or repeatedly scan its prefixes.
        var prefixSum = values[0] + values[1]
        var smoothed = 0.3 * values[1] + 0.7 * values[0]
        for (origin in 2 until values.size) {
            val last = values[origin - 1]
            val average = prefixSum / origin
            val drift = (last - values[0]) / (origin - 1)
            validationPredictions.getValue(names[0]).add(last)
            validationPredictions.getValue(names[1]).add(average)
            validationPredictions.getValue(names[2]).add(last + drift)
            validationPredictions.getValue(names[3]).add(smoothed)
            actuals.add(values[origin])

            prefixSum += values[origin]
            smoothed = 0.3 * values[origin] + 0.7 * smoothed
        }

        val errors = names.associateWith { name ->
            validationPredictions.getValue(name).indices.map { index ->
                kotlin.math.abs(validationPredictions.getValue(name)[index] - actuals[index])
            }
        }
        val meanError = errors.values.flatten().average().takeIf { it.isFinite() } ?: 0.0
        val stabilizer = (meanError * 0.05).coerceAtLeast(1e-9)
        val rawWeights = names.associateWith { name ->
            1.0 / ((errors.getValue(name).average().takeIf { it.isFinite() } ?: meanError) + stabilizer)
        }
        val weightSum = rawWeights.values.sum().coerceAtLeast(1e-12)
        val weights = rawWeights.mapValues { it.value / weightSum }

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

        val ensembleResiduals = actuals.indices.map { index ->
            names.sumOf { name ->
                validationPredictions.getValue(name)[index] * weights.getValue(name)
            }.let { prediction -> kotlin.math.abs(prediction - actuals[index]) }
        }
        val mae = ensembleResiduals.average().takeIf { it.isFinite() } ?: 0.0
        val points = combined.mapIndexed { index, value ->
            val radius = 1.96 * mae * sqrt((index + 1).toDouble())
            NumericForecastPoint(index + 1, value, value - radius, value + radius)
        }
        return NumericForecast(points, weights, mae, values.size)
    }
}
