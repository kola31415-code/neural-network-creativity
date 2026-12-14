package com.neurocreate

import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertTrue
import org.junit.Test
import java.nio.file.Files
import kotlin.random.Random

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
            val loaded = store.load(saved.fileName)
            assertFalse(loaded.model.generate("привет", 12).contains("\u0000"))
            store.delete(saved.fileName)
            assertTrue(store.list().isEmpty())
        } finally {
            dir.deleteRecursively()
        }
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
    @Test
    fun stoppingBetweenSequencesReturnsAndPersistsPartialEpoch() {
        val dir = Files.createTempDirectory("neuro-stop-test").toFile()
        try {
            var stopChecks = 0
            val model = CharacterLanguageModel.train(
                data = listOf("первый" to "ответ", "второй" to "результат"),
                hiddenSize = 8,
                learningRate = 0.01,
                optimizer = Optimizer.SGD,
                targetErrorPercent = 0.0,
                onProgress = { _, _, _ -> },
                shouldStop = { ++stopChecks >= 3 }
            )

            assertEquals(1, model.history.size)
            assertEquals(1, model.history.last().epoch)
            assertTrue(model.history.last().loss.isFinite())

            val store = CharacterModelStore(dir)
            val saved = store.save("Остановленная сеть", model)
            val restored = store.load(saved.fileName)
            assertEquals(1, restored.model.history.last().epoch)
        } finally {
            dir.deleteRecursively()
        }
    }

    @Test
    fun generationIsReproducibleWithSeedAndCanVaryAcrossSeeds() {
        val model = CharacterLanguageModel.train(
            data = listOf("привет" to "здравствуйте", "как дела" to "всё хорошо"),
            hiddenSize = 16,
            learningRate = 0.01,
            optimizer = Optimizer.ADAM,
            targetErrorPercent = 100.0,
            onProgress = { _, _, _ -> },
            shouldStop = { false }
        )
        val first = model.generate("привет", 80, temperature = 1.0, topK = 20, seed = 11L)
        val repeated = model.generate("привет", 80, temperature = 1.0, topK = 20, seed = 11L)
        val alternate = model.generate("привет", 80, temperature = 1.0, topK = 20, seed = 29L)

        assertEquals(first, repeated)
        assertTrue(first.isNotBlank())
        assertTrue(alternate.isNotBlank())

        val uniform = DoubleArray(CharacterTokens.alphabet.size) {
            1.0 / CharacterTokens.alphabet.size
        }
        val sampledTokens = (0L..31L).map { seed ->
            model.sampleToken(
                probabilities = uniform,
                recentTokens = emptyList(),
                temperature = 1.0,
                topK = 20,
                repetitionPenalty = 1.0,
                random = Random(seed)
            )
        }
        assertTrue("Sampler should select more than one token across different seeds", sampledTokens.distinct().size > 1)
    }

    @Test
    fun generationRejectsUnsafeSamplingSettings() {
        val model = CharacterLanguageModel.train(
            data = listOf("а" to "б"),
            hiddenSize = 8,
            learningRate = 0.01,
            optimizer = Optimizer.SGD,
            targetErrorPercent = 100.0,
            onProgress = { _, _, _ -> },
            shouldStop = { false }
        )
        org.junit.Assert.assertThrows(IllegalArgumentException::class.java) {
            model.generate("а", 20, temperature = 0.0)
        }
    }

}
