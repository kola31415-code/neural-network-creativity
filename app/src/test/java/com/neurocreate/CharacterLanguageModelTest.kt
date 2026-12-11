package com.neurocreate

import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertTrue
import org.junit.Assert.assertNull
import org.junit.Test
import java.nio.file.Files

class CharacterLanguageModelTest {
    @Test
    fun recurrentModelCanTrainSaveAndReload() {
        val dir = Files.createTempDirectory("neuro-model-test").toFile()
        try {
            val model = CharacterLanguageModel.train(
                data = listOf("привет" to "здравствуйте"),
                hiddenSize = 8,
                learningRate = 0.01,
                optimizer = Optimizer.ADAM,
                targetErrorPercent = 100.0,
                onProgress = { _, _, _ -> },
                shouldStop = { false }
            )
            val store = CharacterModelStore(dir)
            val saved = store.save("Тестовая сеть", model)
            val listed = store.list()
            assertEquals(1, listed.size)
            assertEquals("Тестовая сеть", listed.first().name)
            assertNull("Model weights must be loaded only on demand", listed.first().model)
            val loaded = store.load(saved.fileName)
            assertFalse(requireNotNull(loaded.model).generate("привет", 12).contains("\u0000"))
            store.delete(saved.fileName)
            assertTrue(store.list().isEmpty())
        } finally {
            dir.deleteRecursively()
        }
    }

    @Test
    fun trainerReportsMetricsForSeparateValidationData() {
        val model = CharacterLanguageModel.train(
            data = listOf("привет" to "здравствуй"),
            hiddenSize = 8,
            learningRate = 0.01,
            optimizer = Optimizer.ADAM,
            targetErrorPercent = 100.0,
            onProgress = { _, _, _ -> },
            shouldStop = { false },
            validationData = listOf("погода" to "солнечно")
        )
        assertTrue(model.history.isNotEmpty())
        assertTrue(model.history.last().loss.isFinite())
        assertTrue(model.history.last().errorPercent in 0.0..100.0)
    }

    @Test
    fun recurrentTrainerSupportsGradientDescentVariants() {
        Optimizer.entries.forEach { method ->
            val model = CharacterLanguageModel.train(
                data = listOf("а" to "б"),
                hiddenSize = 8,
                learningRate = 0.005,
                optimizer = method,
                targetErrorPercent = 100.0,
                onProgress = { _, _, _ -> },
                shouldStop = { false }
            )
            assertTrue(model.history.isNotEmpty())
            assertTrue(model.history.last().loss.isFinite())
            assertTrue(model.history.last().errorPercent in 0.0..100.0)
        }
    }
}
