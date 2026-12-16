package com.neurocreate

import org.junit.Assert.assertEquals
import org.junit.Assert.assertTrue
import org.junit.Assert.assertThrows
import org.junit.Test

class InferenceBenchmarkTest {
    private fun trainedModel(): CharacterLanguageModel =
        CharacterLanguageModel.train(
            data = listOf("привет" to "здравствуй"),
            hiddenSize = 8,
            learningRate = 0.01,
            optimizer = Optimizer.ADAM,
            targetErrorPercent = 100.0,
            onProgress = { _, _, _ -> },
            shouldStop = { false }
        )

    @Test
    fun benchmarkReturnsFiniteNonNegativeMetrics() {
        val result = InferenceBenchmark.run(trainedModel(), runs = 2, maxChars = 16)
        assertEquals(2, result.runs)
        assertTrue(result.medianFirstTokenMs.isFinite() && result.medianFirstTokenMs >= 0.0)
        assertTrue(result.medianTotalMs.isFinite() && result.medianTotalMs >= 0.0)
        assertTrue(result.medianCharsPerSecond.isFinite() && result.medianCharsPerSecond >= 0.0)
        assertTrue(result.medianFirstTokenMs <= result.medianTotalMs)
    }

    @Test
    fun benchmarkRejectsUnboundedOrInvalidSettings() {
        val model = trainedModel()
        assertThrows(IllegalArgumentException::class.java) {
            InferenceBenchmark.run(model, runs = 0)
        }
        assertThrows(IllegalArgumentException::class.java) {
            InferenceBenchmark.run(model, maxChars = 201)
        }
        assertThrows(IllegalArgumentException::class.java) {
            InferenceBenchmark.run(model, prompt = " ")
        }
    }
}
