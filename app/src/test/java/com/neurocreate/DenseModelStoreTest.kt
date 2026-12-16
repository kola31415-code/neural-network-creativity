package com.neurocreate

import org.junit.Assert.assertArrayEquals
import org.junit.Assert.assertEquals
import org.junit.Assert.assertThrows
import org.junit.Assert.assertTrue
import org.junit.Test
import java.nio.file.Files

class DenseModelStoreTest {
    @Test
    fun savesAndReloadsTrainedNetworkPredictions() {
        val directory = Files.createTempDirectory("neuro-dense-store").toFile()
        try {
            val store = DenseModelStore(directory)
            val samples = ExampleData.xor()
            val config = TrainingConfig(
                hiddenLayers = listOf(6, 4),
                epochs = 1500,
                learningRate = 0.03,
                optimizer = Optimizer.ADAM,
                activation = Activation.TANH
            )
            val network = DenseNetwork(2, 1, config)
            network.train(samples.map { it.first }, samples.map { it.second }, 1500, { _, _ -> })
            val before = samples.map { network.predict(it.first) }
            val saved = store.save("XOR test", network)

            assertEquals(1, store.list().size)
            val (metadata, loaded) = store.load(saved.fileName)
            assertEquals("XOR test", metadata.name)
            assertEquals(listOf(6, 4), metadata.hiddenLayers)
            before.indices.forEach { index ->
                assertArrayEquals(before[index], loaded.predict(samples[index].first), 1e-12)
            }
        } finally {
            directory.deleteRecursively()
        }
    }

    @Test
    fun rejectsInvalidModelFileName() {
        val directory = Files.createTempDirectory("neuro-dense-store").toFile()
        try {
            val store = DenseModelStore(directory)
            assertThrows(IllegalArgumentException::class.java) { store.load("../outside.ncd") }
        } finally {
            directory.deleteRecursively()
        }
    }

    @Test
    fun rejectsBlankModelName() {
        val directory = Files.createTempDirectory("neuro-dense-store").toFile()
        try {
            val store = DenseModelStore(directory)
            val network = DenseNetwork(2, 1, TrainingConfig(hiddenLayers = listOf(4)))
            assertThrows(IllegalArgumentException::class.java) { store.save("  ", network) }
            assertTrue(directory.listFiles()?.isEmpty() == true)
        } finally {
            directory.deleteRecursively()
        }
    }
    @Test
    fun fineTunedModelCanReplaceExistingFileWithoutCreatingDuplicate() {
        val directory = Files.createTempDirectory("neuro-dense-update").toFile()
        try {
            val store = DenseModelStore(directory)
            val samples = ExampleData.xor()
            val network = DenseNetwork(2, 1, TrainingConfig(hiddenLayers = listOf(5), activation = Activation.TANH))
            network.train(samples.map { it.first }, samples.map { it.second }, 30, { _, _ -> })
            val first = store.save("XOR", network)
            val before = samples.map { network.predict(it.first).single() }

            network.train(samples.map { it.first }, samples.map { it.second }, 30, { _, _ -> })
            val second = store.save("XOR updated", network, first.fileName)
            val after = samples.map { network.predict(it.first).single() }
            val (metadata, loaded) = store.load(first.fileName)

            assertEquals(first.fileName, second.fileName)
            assertEquals(1, store.list().size)
            assertEquals("XOR updated", metadata.name)
            after.indices.forEach { index ->
                assertEquals(after[index], loaded.predict(samples[index].first).single(), 1e-12)
            }
            assertTrue(after.zip(before).any { (a, b) -> kotlin.math.abs(a - b) > 1e-12 })
        } finally {
            directory.deleteRecursively()
        }
    }

}
