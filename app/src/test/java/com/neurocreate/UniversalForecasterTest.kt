package com.neurocreate

import org.junit.Assert.assertEquals
import org.junit.Assert.assertNotNull
import org.junit.Assert.assertTrue
import org.junit.Test

class UniversalForecasterTest {
    @Test fun automaticallySelectsNumericForecasting() {
        val result = UniversalForecaster().predict(listOf("10", "12", "14", "16", "18"))
        val numeric = result.numeric!!
        assertEquals(5, numeric.observations)
        assertEquals(5, numeric.points.size)
        assertTrue(numeric.points.first().value > 18.0)
        assertEquals(1.0, numeric.modelWeights.values.sum(), 1e-9)
    }

    @Test fun automaticallySelectsEventForecasting() {
        val result = UniversalForecaster().predict(listOf("A", "B", "A", "B", "A"))
        assertNotNull(result.events)
        assertEquals("B", result.events!!.predictions.first().event)
    }

    @Test fun reportsPastOnlyPrequentialError() {
        // First forecast is made with equal weights, before any validation errors exist.
        val result = UniversalForecaster().predict(listOf("0", "10", "0"), horizon = 1)
        assertEquals(9.5, result.numeric!!.validationMae, 1e-9)
    }

    @Test fun weightsRemainNormalizedAndHaveUniformPrior() {
        val result = UniversalForecaster().predict(listOf("1", "2", "3", "4", "5"))
        assertEquals(1.0, result.numeric!!.modelWeights.values.sum(), 1e-9)
        assertTrue(result.numeric!!.modelWeights.values.all { it >= 0.05 })
    }

    @Test fun constantSeriesProducesFiniteForecast() {
        val result = UniversalForecaster().predict(listOf("4", "4", "4", "4"))
        assertTrue(result.numeric!!.points.all {
            it.value.isFinite() && it.lowerBound.isFinite() && it.upperBound.isFinite()
        })
    }

    @Test(expected = IllegalArgumentException::class)
    fun rejectsMixedNumericAndEventRows() {
        UniversalForecaster().predict(listOf("10", "11", "meeting"))
    }

    @Test(expected = IllegalArgumentException::class)
    fun rejectsTimestampedNumericSeriesUntilTimeAwareSupportExists() {
        UniversalForecaster().predict(listOf(
            "2026-01-01T10:00:00Z | 10",
            "2026-01-01T10:01:00Z | 11",
            "2026-01-01T10:02:00Z | 12"
        ))
    }

    @Test(expected = IllegalArgumentException::class)
    fun rejectsNonFiniteNumericRowsInsteadOfTreatingThemAsEvents() {
        UniversalForecaster().predict(listOf("1", "NaN", "3"))
    }

    @Test(expected = IllegalArgumentException::class)
    fun rejectsInfiniteNumericRows() {
        UniversalForecaster().predict(listOf("1", "Infinity", "3"))
    }

    @Test(expected = IllegalArgumentException::class)
    fun rejectsUnreasonablyLargeValues() {
        UniversalForecaster().predict(listOf("1e200", "1e200", "1e200"))
    }

    @Test(expected = IllegalArgumentException::class)
    fun rejectsExcessiveTotalInputText() {
        UniversalForecaster().predict(listOf("1".repeat(500_001), "2".repeat(500_001), "3"))
    }

    @Test(expected = IllegalArgumentException::class)
    fun rejectsTooShortSeries() {
        UniversalForecaster().predict(listOf("1", "2"))
    }

    @Test(expected = IllegalArgumentException::class)
    fun rejectsInvalidHorizon() {
        UniversalForecaster().predict(listOf("1", "2", "3"), 21)
    }
}
