package com.neurocreate

import java.nio.file.Files
import java.util.concurrent.atomic.AtomicInteger
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertTrue
import org.junit.Assert.assertThrows
import org.junit.Test

class CharacterModelStoreTest {
    @Test
    fun partiallyTrainedModelIsSavedAndVisibleAfterStop() {
        val directory = Files.createTempDirectory("neuro-model-store").toFile()
        try {
            val checks = AtomicInteger()
            val model = CharacterLanguageModel.train(
                data = listOf("Привет" to "Здравствуйте"),
                hiddenSize = 8,
                learningRate = 0.01,
                optimizer = Optimizer.SGD,
                targetErrorPercent = 0.0,
                onProgress = { _, _, _ -> },
                shouldStop = { checks.incrementAndGet() >= 4 }
            )

            val store = CharacterModelStore(directory)
            val saved = store.save("Тестовая модель", model)
            val listed = store.list()

            assertEquals(1, listed.size)
            assertEquals("Тестовая модель", listed.single().name)
            assertEquals(saved.fileName, listed.single().fileName)
            assertTrue(FileExists(directory, saved.fileName))
            assertEquals(saved.name, store.load(saved.fileName).name)
            assertFalse(listed.single().model.generate("Привет", 8).isEmpty())
        } finally {
            directory.deleteRecursively()
        }
    }

    @Test
    fun rejectsModelFilesWithTrailingData() {
        val directory = Files.createTempDirectory("neuro-model-corrupt").toFile()
        try {
            val model = CharacterLanguageModel.train(
                data = listOf("A" to "B"),
                hiddenSize = 8,
                learningRate = 0.01,
                optimizer = Optimizer.SGD,
                targetErrorPercent = 100.0,
                onProgress = { _, _, _ -> },
                shouldStop = { false }
            )
            val file = java.io.File(directory, "valid.ncr")
            model.save(file)
            file.appendBytes(byteArrayOf(1, 2, 3))
            assertThrows(IllegalArgumentException::class.java) {
                CharacterLanguageModel.load(file)
            }
        } finally {
            directory.deleteRecursively()
        }
    }

    private fun FileExists(directory: java.io.File, name: String): Boolean =
        java.io.File(directory, name).isFile
}
