package com.neurocreate

import org.junit.Assert.assertEquals
import org.junit.Assert.assertTrue
import org.junit.Test
import java.io.ByteArrayInputStream
import java.io.ByteArrayOutputStream

class ImagePairNetworkTest {
    @Test fun predictReturnsRgbPixelsInRange() {
        val model = ImagePairNetwork.create(hidden = 16, seed = 4)
        val output = model.predict(FloatArray(ImagePairNetwork.INPUTS) { 0.5f })
        assertEquals(ImagePairNetwork.INPUTS, output.size)
        assertTrue(output.all { it in 0f..1f })
    }
    @Test fun trainingChangesThePredictionAndSerializationPreservesIt() {
        val model = ImagePairNetwork.create(hidden = 16, seed = 8)
        val x = FloatArray(ImagePairNetwork.INPUTS) { 0.2f }
        val y = FloatArray(ImagePairNetwork.INPUTS) { 0.8f }
        val before = model.predict(x)
        model.train(listOf(x to y), epochs = 2)
        val after = model.predict(x)
        assertTrue(before.indices.any { kotlin.math.abs(before[it] - after[it]) > 1e-8f })
        val bytes = ByteArrayOutputStream().also(model::writeTo).toByteArray()
        val restored = ImagePairNetwork.create().readFrom(ByteArrayInputStream(bytes))
        assertTrue(after.indices.all { kotlin.math.abs(after[it] - restored.predict(x)[it]) < 1e-6f })
    }
}
