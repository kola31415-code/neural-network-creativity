package com.neurocreate

import org.junit.Assert.assertEquals
import org.junit.Assert.assertTrue
import org.junit.Test

class EventPredictorTest {
    @Test fun predictsNextEventFromRepeatedContext() {
        val result = EventPredictor(maxContext = 2).predict(listOf("A", "B", "C", "A", "B"))
        assertEquals(1, result.size)
        assertEquals("C", result.first().event)
        assertEquals(1.0, result.first().probability, 1e-9)
        assertEquals(1, result.first().observations)
    }

    @Test fun backsOffToShorterContext() {
        val result = EventPredictor(maxContext = 3).predict(listOf("A", "B", "C", "D", "C"))
        assertTrue(result.isNotEmpty())
        assertEquals("D", result.first().event)
    }

    @Test fun returnsEmptyWhenNoTransitionMatchesHistorySuffix() {
        assertTrue(EventPredictor(maxContext = 2).predict(listOf("A", "B", "C", "X", "Y")).isEmpty())
    }

    @Test(expected = IllegalArgumentException::class)
    fun rejectsTooFewEvents() { EventPredictor().predict(listOf("A", "B")) }
}
