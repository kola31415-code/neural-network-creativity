package com.neurocreate

import java.nio.file.Files
import java.util.concurrent.atomic.AtomicInteger
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertTrue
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
                shouldStop = { checks.incrementAndGet() >= 2 }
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

    private fun FileExists(directory: java.io.File, name: String): Boolean =
        java.io.File(directory, name).isFile
}
