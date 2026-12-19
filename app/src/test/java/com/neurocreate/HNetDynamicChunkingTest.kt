package com.neurocreate

import org.junit.Assert.assertArrayEquals
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertTrue
import org.junit.Test

class HNetDynamicChunkingTest {
    @Test
    fun firstPositionIsAlwaysBoundaryAndSimilarStatesStayTogether() {
        val chunker = HNetDynamicChunking(dimension = 2)
        val routing = chunker.route(arrayOf(
            doubleArrayOf(1.0, 0.0),
            doubleArrayOf(0.9, 0.1),
            doubleArrayOf(0.8, 0.2)
        ))

        assertTrue(routing.boundaries[0])
        assertFalse(routing.boundaries[1])
        assertFalse(routing.boundaries[2])
        assertEquals(1, routing.chunkCount)
        assertEquals(1.0 / 3.0, routing.compressionRatio, 1e-9)
    }

    @Test
    fun directionChangeCreatesNewChunk() {
        val chunker = HNetDynamicChunking(dimension = 2)
        val routing = chunker.route(arrayOf(
            doubleArrayOf(1.0, 0.0),
            doubleArrayOf(0.8, 0.2),
            doubleArrayOf(-1.0, 0.0)
        ))

        assertTrue(routing.boundaries[2])
        assertEquals(2, routing.chunkCount)
        assertArrayEquals(intArrayOf(0, 0, 1), routing.chunkIndexByPosition)
    }

    @Test
    fun dechunkRestoresOriginalLengthAndAddsResiduals() {
        val chunker = HNetDynamicChunking(dimension = 2)
        val input = arrayOf(
            doubleArrayOf(1.0, 0.0),
            doubleArrayOf(0.8, 0.2),
            doubleArrayOf(-1.0, 0.0)
        )
        val routing = chunker.route(input)
        val main = arrayOf(
            doubleArrayOf(2.0, 2.0),
            doubleArrayOf(4.0, 4.0)
        )
        val restored = chunker.dechunk(main, routing, input)

        assertEquals(input.size, restored.size)
        assertEquals(3.0, restored[0][0], 1e-9)
        assertEquals(2.8, restored[1][0], 1e-9)
        val p = routing.probabilities[2]
        assertEquals(p * 4.0 + (1.0 - p) * 2.0 - 1.0, restored[2][0], 1e-9)
    }

    @Test
    fun forwardPassUsesMainNetworkOnCompressedSequence() {
        val chunker = HNetDynamicChunking(dimension = 2)
        val input = arrayOf(
            doubleArrayOf(1.0, 0.0),
            doubleArrayOf(0.9, 0.1),
            doubleArrayOf(-1.0, 0.0)
        )
        var mainInputLength = -1
        val output = chunker.forward(input, mainNetwork = { chunks ->
            mainInputLength = chunks.size
            chunks
        })

        assertEquals(2, mainInputLength)
        assertEquals(input.size, output.states.size)
    }

    @Test(expected = IllegalArgumentException::class)
    fun rejectsWrongInputDimension() {
        HNetDynamicChunking(dimension = 3).route(arrayOf(doubleArrayOf(1.0, 2.0)))
    }

    @Test
    fun projectionMatricesAreCopied() {
        val chunker = HNetDynamicChunking(dimension = 2)
        val query = arrayOf(doubleArrayOf(2.0, 0.0), doubleArrayOf(0.0, 2.0))
        val key = arrayOf(doubleArrayOf(1.0, 0.0), doubleArrayOf(0.0, 1.0))
        chunker.setRouterProjections(query, key)
        query[0][0] = 99.0
        val snapshot = chunker.routerProjectionSnapshot()
        assertEquals(2.0, snapshot.first[0][0], 0.0)
    }
}
