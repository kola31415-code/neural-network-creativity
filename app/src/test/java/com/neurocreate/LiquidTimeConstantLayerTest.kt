package com.neurocreate

import org.junit.Assert.assertEquals
import org.junit.Assert.assertTrue
import org.junit.Test

class LiquidTimeConstantLayerTest {
    @Test
    fun stateChangesAcrossSequentialInputsAndStaysFinite() {
        val layer = LiquidTimeConstantLayer(inputSize = 3, units = 5)
        var state = layer.zeroState()
        val first = layer.forward(doubleArrayOf(1.0, 0.0, -1.0), state)
        state = first.state
        val second = layer.forward(doubleArrayOf(0.0, 1.0, 0.5), state)
        assertEquals(5, second.state.size)
        assertTrue(second.state.all(Double::isFinite))
        assertTrue(second.state.indices.any { kotlin.math.abs(second.state[it] - state[it]) > 1e-9 })
    }

    @Test
    fun backpropagationProducesTrainableParameterUpdates() {
        val layer = LiquidTimeConstantLayer(inputSize = 2, units = 4, seed = 7)
        val before = layer.parameterSnapshot().flatMap { it.toList() }
        val result = layer.forward(doubleArrayOf(0.7, -0.2), layer.zeroState())
        layer.backward(result.cache, DoubleArray(4) { 1.0 })
        layer.applyGradients(0.05)
        val after = layer.parameterSnapshot().flatMap { it.asList() }
        assertEquals(before.size, after.size)
        assertTrue(before.indices.any { kotlin.math.abs(before[it] - after[it]) > 1e-12 })
    }

    @Test
    fun invalidShapesAndTimeStepsAreRejected() {
        val layer = LiquidTimeConstantLayer(2, 3)
        org.junit.Assert.assertThrows(IllegalArgumentException::class.java) {
            layer.forward(doubleArrayOf(1.0), layer.zeroState())
        }
        org.junit.Assert.assertThrows(IllegalArgumentException::class.java) {
            layer.forward(doubleArrayOf(1.0, 2.0), layer.zeroState(), 0.0)
        }
    }
}
