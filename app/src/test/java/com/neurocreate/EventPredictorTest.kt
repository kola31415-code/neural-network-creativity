package com.neurocreate

import org.junit.Assert.assertEquals
import org.junit.Assert.assertTrue
import org.junit.Test

class EventPredictorTest {
    @Test fun predictsNextEventFromRepeatedContext() {
        val result = EventPredictor(maxContext = 2).predict(listOf("A", "B", "C", "A", "B"))
        assertEquals(1, result.predictions.size)
        assertEquals("C", result.predictions.first().event)
        assertEquals(1.0, result.predictions.first().probability, 1e-9)
        assertEquals(1, result.predictions.first().observations)
        assertEquals(2, result.contextLength)
    }
    @Test fun backsOffToShorterContext() {
        val result = EventPredictor(maxContext = 3).predict(listOf("A", "B", "C", "D", "C"))
        assertTrue(result.predictions.isNotEmpty())
        assertEquals("D", result.predictions.first().event)
        assertEquals(1, result.contextLength)
    }

    @Test fun backsOffWhenLongContextHasOnlyOneMatch() {
        val result = EventPredictor(maxContext = 3).predict(
            listOf("P", "Q", "R", "X", "Q", "R", "Y", "Q", "R", "P", "Q", "R")
        )
        assertEquals(2, result.contextLength)
        assertEquals(3, result.matchedTransitions)
        assertEquals("P", result.predictions.first().event)
    }

    @Test fun returnsNoGuessWhenNoTransitionMatches() {
        assertTrue(EventPredictor(maxContext = 2).predict(listOf("A", "B", "C", "X", "Y")).predictions.isEmpty())
    }
    @Test fun calculatesMedianTimeToNextEvent() {
        val result = EventPredictor(maxContext = 1).predict(listOf(
            "2026-01-01T10:00:00Z | A", "2026-01-01T10:05:00Z | B",
            "2026-01-01T10:10:00Z | A", "2026-01-01T10:16:00Z | B",
            "2026-01-01T10:20:00Z | A"
        ))
        assertEquals(330_000L, result.predictions.first { it.event == "B" }.medianDelayMillis)
        assertTrue(result.timingRegularityPercent != null)
    }
    @Test fun acceptsOffsetTimestampsAndCaseInsensitiveEvents() {
        val result = EventPredictor(maxContext = 1).predict(listOf(
            "2026-01-01T10:00:00+02:00 | Start", "2026-01-01T10:01:00+02:00 | Work",
            "2026-01-01T10:02:00+02:00 | start", "2026-01-01T10:03:00+02:00 | Work",
            "2026-01-01T10:04:00+02:00 | START"
        ))
        assertEquals("Work", result.predictions.first().event)
        assertEquals(1.0, result.predictions.first().probability, 1e-9)
    }
    @Test(expected = IllegalArgumentException::class) fun rejectsMixedTimestampedAndUntimestampedEvents() {
        EventPredictor().predict(listOf(
            "2026-01-01T10:00:00Z | A", "B", "2026-01-01T10:02:00Z | C"
        ))
    }
    @Test(expected = IllegalArgumentException::class) fun rejectsTimestampIntervalsThatOverflowMillis() {
        val first = java.time.Instant.ofEpochMilli(Long.MIN_VALUE)
        val middle = java.time.Instant.EPOCH
        val last = java.time.Instant.ofEpochMilli(Long.MAX_VALUE)
        EventPredictor().predict(listOf(
            "$first | A", "$middle | B", "$last | C"
        ))
    }
    @Test(expected = IllegalArgumentException::class) fun rejectsOutOfOrderTimestamps() {
        EventPredictor().predict(listOf("2026-01-01T10:02:00Z | A", "2026-01-01T10:01:00Z | B", "2026-01-01T10:03:00Z | C"))
    }
    @Test(expected = IllegalArgumentException::class) fun rejectsInvalidTimestamp() {
        EventPredictor().predict(listOf("not-a-date | A", "B", "C"))
    }
    @Test(expected = IllegalArgumentException::class) fun rejectsExcessiveEventText() {
        EventPredictor().predict(listOf("A".repeat(500_001), "B".repeat(500_001), "C"))
    }
    @Test(expected = IllegalArgumentException::class) fun rejectsTooFewEvents() { EventPredictor().predict(listOf("A", "B")) }

    @Test fun medianPreservesOddMillisecondIntervals() {
        val result = EventPredictor().predict(listOf(
            "2026-01-01T00:00:00.000Z | A",
            "2026-01-01T00:00:00.001Z | B",
            "2026-01-01T00:00:00.002Z | A",
            "2026-01-01T00:00:00.003Z | B",
            "2026-01-01T00:00:00.004Z | A"
        ))
        org.junit.Assert.assertEquals(1L, result.predictions.first().medianDelayMillis!!.toLong())
    }
}
