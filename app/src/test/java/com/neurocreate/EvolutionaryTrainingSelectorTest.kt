package com.neurocreate

import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertNotEquals
import org.junit.Assert.assertTrue
import org.junit.Test

class EvolutionaryTrainingSelectorTest {
    @Test
    fun testsFiveCandidatesInTwentyEpochWindows() {
        val selector = EvolutionaryTrainingSelector(seed = 123)
        val initial = selector.populationSnapshot()

        repeat(4) { index ->
            val status = selector.completeTrial(index.toDouble())
            assertFalse(status.generationCompleted)
            assertEquals(index + 2, status.candidate)
            assertEquals(1, status.generation)
            assertEquals(initial, selector.populationSnapshot())
        }
    }

    @Test
    fun keepsTwoBestCandidatesUntilHundredEpochGenerationBoundary() {
        val selector = EvolutionaryTrainingSelector(seed = 123)
        val initial = selector.populationSnapshot()

        repeat(4) { selector.completeTrial(it.toDouble()) }
        val status = selector.completeTrial(10.0)
        val next = selector.populationSnapshot()

        assertTrue(status.generationCompleted)
        assertEquals(2, status.generation)
        assertEquals(1, status.candidate)
        assertEquals(initial[4], next[0])
        assertEquals(initial[3], next[1])
        assertEquals(initial[4], selector.bestStrategy)
    }

    @Test
    fun globalBestSurvivesLaterGenerationsWithWorseScores() {
        val selector = EvolutionaryTrainingSelector(seed = 123)
        val firstGeneration = selector.populationSnapshot()
        repeat(4) { selector.completeTrial(it.toDouble()) }
        selector.completeTrial(10.0)
        val champion = firstGeneration[4]

        repeat(4) { selector.completeTrial(-20.0 - it) }
        selector.completeTrial(-30.0)

        assertEquals(champion, selector.bestStrategy)
        assertEquals(champion, selector.populationSnapshot().first())
    }

    @Test
    fun offspringAreValidAndAutoIsNeverSelectedAsConcreteOptimizer() {
        val selector = EvolutionaryTrainingSelector(seed = 7)
        repeat(5) { selector.completeTrial(it.toDouble()) }

        assertEquals(5, selector.populationSnapshot().size)
        assertTrue(selector.populationSnapshot().all { it.optimizer != Optimizer.AUTO })
        assertTrue(selector.populationSnapshot().all { it.learningRateScale in 0.25..2.0 })
        assertTrue(selector.populationSnapshot().all { it.gradientClipNorm in 0.5..20.0 })
    }

    @Test
    fun rejectsInvalidScores() {
        val selector = EvolutionaryTrainingSelector(seed = 1)
        try {
            selector.completeTrial(Double.NaN)
            throw AssertionError("Expected invalid score to be rejected.")
        } catch (_: IllegalArgumentException) {
            assertEquals(1, selector.currentCandidate)
        }
    }

    @Test
    fun generationDoesNotMixElitesBeforeOneHundredEpochs() {
        val selector = EvolutionaryTrainingSelector(seed = 99)
        val initial = selector.populationSnapshot()
        repeat(4) { selector.completeTrial(it.toDouble()) }

        assertEquals(1, selector.generation)
        assertNotEquals(emptyList<TrainingStrategy>(), initial)
        assertEquals(initial, selector.populationSnapshot())
    }
}
