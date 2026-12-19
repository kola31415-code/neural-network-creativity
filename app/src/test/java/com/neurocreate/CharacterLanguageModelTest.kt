package com.neurocreate

import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertThrows
import org.junit.Assert.assertTrue
import org.junit.Assert.assertNull
import org.junit.Test
import java.nio.file.Files

class CharacterLanguageModelTest {
    @Test
    fun trainingAndInferenceShareTheSameQuestionPromptFormat() {
        assertEquals("вопрос: что такое физика?\nответ:", CharacterTokens.questionPrompt("Что такое физика?"))
        assertEquals(2_000, CharacterTokens.questionPrompt("x".repeat(2_000)).substringAfter("вопрос: ").substringBefore("\nответ:").length)
    }

    @Test
    fun trainingKeepsAnswerAfterLongPrompt() {
        val model = CharacterLanguageModel.train(
            data = listOf("запрос ".repeat(100) to "ответ"),
            hiddenSize = 8,
            learningRate = 0.005,
            optimizer = Optimizer.SGD,
            targetErrorPercent = 100.0,
            onProgress = { _, _, _ -> },
            shouldStop = { false }
        )
        assertTrue("Training should include answer tokens after a long prompt", model.history.isNotEmpty())
        assertTrue(model.history.last().errorPercent in 0.0..100.0)
    }

    @Test
    fun stoppingBeforeFirstEpochDoesNotReturnRandomModel() {
        assertThrows(IllegalArgumentException::class.java) {
            CharacterLanguageModel.train(
                data = listOf("вопрос" to "ответ"),
                hiddenSize = 8,
                learningRate = 0.005,
                optimizer = Optimizer.SGD,
                targetErrorPercent = 0.0,
                onProgress = { _, _, _ -> },
                shouldStop = { true }
            )
        }
    }

    @Test
    fun trainingRejectsAnswersLongerThanTheSupportedLimitInsteadOfTruncatingThem() {
        assertThrows(IllegalArgumentException::class.java) {
            CharacterLanguageModel.train(
                data = listOf("вопрос" to "а".repeat(501)),
                hiddenSize = 8,
                learningRate = 0.005,
                optimizer = Optimizer.SGD,
                targetErrorPercent = 100.0,
                onProgress = { _, _, _ -> },
                shouldStop = { false }
            )
        }
    }

    @Test
    fun trainingRejectsOverlongQuestionsInsteadOfTruncatingThem() {
        assertThrows(IllegalArgumentException::class.java) {
            CharacterLanguageModel.train(
                data = listOf("в".repeat(1_901) to "ответ"),
                hiddenSize = 8,
                learningRate = 0.005,
                optimizer = Optimizer.SGD,
                targetErrorPercent = 100.0,
                onProgress = { _, _, _ -> },
                shouldStop = { false }
            )
        }
    }

    @Test
    fun trainingRejectsBlankQuestions() {
        assertThrows(IllegalArgumentException::class.java) {
            CharacterLanguageModel.train(
                data = listOf("   " to "ответ"),
                hiddenSize = 8,
                learningRate = 0.005,
                optimizer = Optimizer.ADAM,
                targetErrorPercent = 100.0,
                onProgress = { _, _, _ -> },
                shouldStop = { false }
            )
        }
    }

    @Test
    fun trainingRejectsBlankAnswers() {
        assertThrows(IllegalArgumentException::class.java) {
            CharacterLanguageModel.train(
                data = listOf("вопрос" to "   "),
                hiddenSize = 8,
                learningRate = 0.005,
                optimizer = Optimizer.SGD,
                targetErrorPercent = 100.0,
                onProgress = { _, _, _ -> },
                shouldStop = { false }
            )
        }
    }
    @Test
    fun generationNormalizesWhitespaceLikeTrainingData() {
        val model = CharacterLanguageModel.train(
            data = listOf("привет" to "здравствуйте"),
            hiddenSize = 8,
            learningRate = 0.005,
            optimizer = Optimizer.SGD,
            targetErrorPercent = 100.0,
            onProgress = { _, _, _ -> },
            shouldStop = { false }
        )
        assertEquals(
            model.generate("привет", maxChars = 20, seed = 17L),
            model.generate(" привет ", maxChars = 20, seed = 17L)
        )
    }

    @Test
    fun generationRejectsOverlongPromptsInsteadOfSilentlyTruncatingThem() {
        val model = CharacterLanguageModel.train(
            data = listOf("вопрос" to "ответ"),
            hiddenSize = 8,
            learningRate = 0.005,
            optimizer = Optimizer.SGD,
            targetErrorPercent = 100.0,
            onProgress = { _, _, _ -> },
            shouldStop = { false }
        )
        assertThrows(IllegalArgumentException::class.java) {
            model.generate("в".repeat(1_901), maxChars = 10)
        }
    }

    @Test
    fun evaluationRejectsOverlongQuestionsAndAnswers() {
        val model = CharacterLanguageModel.train(
            data = listOf("вопрос" to "ответ"),
            hiddenSize = 8,
            learningRate = 0.005,
            optimizer = Optimizer.SGD,
            targetErrorPercent = 100.0,
            onProgress = { _, _, _ -> },
            shouldStop = { false }
        )
        assertThrows(IllegalArgumentException::class.java) {
            model.evaluate(listOf("в".repeat(1_901) to "ответ"))
        }
        assertThrows(IllegalArgumentException::class.java) {
            model.evaluate(listOf("вопрос" to "а".repeat(501)))
        }
    }

    @Test
    fun streamedGenerationNeverExceedsRequestedCharacterLimit() {
        val model = CharacterLanguageModel.train(
            data = listOf("привет" to "здравствуйте"),
            hiddenSize = 8,
            learningRate = 0.005,
            optimizer = Optimizer.SGD,
            targetErrorPercent = 100.0,
            onProgress = { _, _, _ -> },
            shouldStop = { false }
        )
        var streamedCharacters = 0
        val output = model.generate("привет", maxChars = 1, seed = 7L) {
            streamedCharacters++
        }
        assertTrue(output.length <= 1)
        assertTrue(streamedCharacters <= 1)
    }

    @Test
    fun generationDoesNotCollapseToOneCharacter() {
        val model = CharacterLanguageModel.train(
            data = listOf("привет" to "здравствуйте"),
            hiddenSize = 8,
            learningRate = 0.005,
            optimizer = Optimizer.SGD,
            targetErrorPercent = 50.0,
            onProgress = { _, _, _ -> },
            shouldStop = { false }
        )
        val generated = model.generate("привет", maxChars = 8, seed = 7L)
        assertTrue("Generation should not terminate after one character", generated.length >= 3)
    }

    @Test
    fun generationDoesNotStopAtThreeCharactersWhenAnswerIsLonger() {
        val model = CharacterLanguageModel.train(
            data = listOf("что такое физика" to "Физика изучает природу, материю, энергию и законы их взаимодействия."),
            hiddenSize = 32,
            learningRate = 0.01,
            optimizer = Optimizer.ADAM,
            targetErrorPercent = 100.0,
            onProgress = { _, _, _ -> },
            shouldStop = { false }
        )
        val generated = model.generate("что такое физика", maxChars = 80, seed = 42L)
        assertTrue("A longer trained answer must not be cut off after three characters", generated.length >= 12)
    }

    @Test
    fun trainingRejectsConflictingAnswersForSamePrompt() {
        assertThrows(IllegalArgumentException::class.java) {
            CharacterLanguageModel.train(
                data = listOf("Столица Франции" to "Париж", "столица франции" to "Лион"),
                hiddenSize = 8,
                learningRate = 0.005,
                optimizer = Optimizer.ADAM,
                targetErrorPercent = 100.0,
                onProgress = { _, _, _ -> },
                shouldStop = { false }
            )
        }
    }

    @Test
    fun heldOutEvaluationReturnsBoundedMetricsWithoutChangingTrainingHistory() {
        val model = CharacterLanguageModel.train(
            data = listOf("вопрос один" to "ответ один"),
            hiddenSize = 8,
            learningRate = 0.005,
            optimizer = Optimizer.ADAM,
            targetErrorPercent = 100.0,
            onProgress = { _, _, _ -> },
            shouldStop = { false }
        )
        val originalHistory = model.history.toList()
        val report = model.evaluate(
            listOf("проверочный вопрос" to "проверочный ответ", "ещё вопрос" to "ещё ответ")
        )

        assertEquals(2, report.examples)
        assertTrue(report.tokens > 0)
        assertTrue(report.meanLoss.isFinite() && report.meanLoss >= 0.0)
        assertTrue(report.tokenAccuracyPercent in 0.0..100.0)
        assertTrue(report.exactAnswerAccuracyPercent in 0.0..100.0)
        assertEquals(originalHistory, model.history)
    }

    @Test
    fun heldOutEvaluationRejectsEmptyDatasetAndBlankRows() {
        val model = CharacterLanguageModel.train(
            data = listOf("вопрос" to "ответ"),
            hiddenSize = 8,
            learningRate = 0.005,
            optimizer = Optimizer.SGD,
            targetErrorPercent = 100.0,
            onProgress = { _, _, _ -> },
            shouldStop = { false }
        )
        assertThrows(IllegalArgumentException::class.java) { model.evaluate(emptyList()) }
        assertThrows(IllegalArgumentException::class.java) { model.evaluate(listOf(" " to "ответ")) }
    }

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
            assertNull("Model weights should be loaded only when the user opens a model", listed.first().model)
            val loaded = store.load(saved.fileName)
            val loadedNetwork = requireNotNull(loaded.model)
            assertTrue(loadedNetwork.usesLiquidLayer)
            assertFalse(loadedNetwork.generate("привет", 12).contains("\u0000"))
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
    fun legacyTanhModeCanStillBeTrainedAndSaved() {
        val dir = Files.createTempDirectory("neuro-rnn-test").toFile()
        try {
            val model = CharacterLanguageModel.train(
                data = listOf("а" to "б"),
                hiddenSize = 8,
                learningRate = 0.005,
                optimizer = Optimizer.SGD,
                targetErrorPercent = 100.0,
                useLiquidLayer = false,
                onProgress = { _, _, _ -> },
                shouldStop = { false }
            )
            assertFalse(model.usesLiquidLayer)
            val saved = CharacterModelStore(dir).save("Tanh", model)
            assertFalse(requireNotNull(CharacterModelStore(dir).load(saved.fileName).model).usesLiquidLayer)
        } finally {
            dir.deleteRecursively()
        }
    }

    @Test
    fun thermalThrottleCallbackIsCheckedDuringTraining() {
        var thermalChecks = 0
        CharacterLanguageModel.train(
            data = listOf("а" to "б"),
            hiddenSize = 8,
            learningRate = 0.005,
            optimizer = Optimizer.SGD,
            targetErrorPercent = 100.0,
            onProgress = { _, _, _ -> },
            shouldStop = { false },
            thermalCooldownMillis = {
                thermalChecks++
                0L
            }
        )
        assertTrue(thermalChecks > 0)
    }


    @Test
    fun modelStoreRejectsPathTraversal() {
        val dir = Files.createTempDirectory("neuro-model-path-test").toFile()
        try {
            val store = CharacterModelStore(dir)
            val outside = dir.parentFile.resolve("outside-neuro-model-test.ncr")
            outside.writeText("must remain untouched")
            try {
                store.load("../outside-neuro-model-test.ncr")
                throw AssertionError("Path traversal should be rejected")
            } catch (_: IllegalArgumentException) {
                // Expected: only generated model file names are accepted.
            }
            try {
                store.delete("../outside-neuro-model-test.ncr")
                throw AssertionError("Path traversal delete should be rejected")
            } catch (_: IllegalArgumentException) {
                // Expected: only generated model file names are accepted.
            }
            assertEquals("must remain untouched", outside.readText())
            outside.delete()
        } finally {
            dir.deleteRecursively()
        }
    }

    @Test
    fun modelLoaderRejectsTrailingPayload() {
        val dir = Files.createTempDirectory("neuro-model-trailing-test").toFile()
        try {
            val model = CharacterLanguageModel.train(
                data = listOf("а" to "б"),
                hiddenSize = 8,
                learningRate = 0.005,
                optimizer = Optimizer.SGD,
                targetErrorPercent = 100.0,
                onProgress = { _, _, _ -> },
                shouldStop = { false }
            )
            val file = dir.resolve("model.ncr")
            model.save(file)
            file.appendBytes(byteArrayOf(0x41, 0x42))
            assertThrows(IllegalArgumentException::class.java) {
                CharacterLanguageModel.load(file)
            }
        } finally {
            dir.deleteRecursively()
        }
    }

    @Test
    fun modelStoreIgnoresCorruptedModelFiles() {
        val dir = Files.createTempDirectory("neuro-model-corrupt-test").toFile()
        try {
            val store = CharacterModelStore(dir)
            dir.resolve("model_0123456789abcdef0123456789abcdef.ncr").writeBytes(byteArrayOf(1, 2, 3))
            assertTrue(store.list().isEmpty())
        } finally {
            dir.deleteRecursively()
        }
    }


    @Test
    fun replacingModelFileUsesAtomicCompleteFile() {
        val dir = Files.createTempDirectory("neuro-atomic-save-test").toFile()
        val file = java.io.File(dir, "model.ncr")
        try {
            val model = CharacterLanguageModel.train(
                data = listOf("а" to "б"),
                hiddenSize = 8,
                learningRate = 0.005,
                optimizer = Optimizer.SGD,
                targetErrorPercent = 100.0,
                onProgress = { _, _, _ -> },
                shouldStop = { false }
            )
            model.save(file)
            val original = file.readBytes()
            model.save(file)
            assertTrue(file.isFile && file.length() > 0L)
            assertTrue(CharacterLanguageModel.load(file).usesLiquidLayer)
            assertTrue(original.contentEquals(file.readBytes()))
            assertFalse(dir.listFiles()?.any { it.name.endsWith(".tmp") } ?: false)
        } finally {
            dir.deleteRecursively()
        }
    }


    @Test
    fun stoppingTrainingPreservesCompletedSequenceUpdates() {
        var stopChecks = 0
        val progress = mutableListOf<Triple<Int, Double, Double>>()
        val model = CharacterLanguageModel.train(
            data = listOf("первый запрос" to "первый ответ", "второй запрос" to "второй ответ"),
            hiddenSize = 8,
            learningRate = 0.005,
            optimizer = Optimizer.SGD,
            targetErrorPercent = 0.0,
            onProgress = { epoch, loss, error -> progress += Triple(epoch, loss, error) },
            shouldStop = { ++stopChecks >= 3 }
        )
        assertTrue(model.history.isNotEmpty())
        assertEquals(1, model.history.last().epoch)
        assertEquals(1, progress.size)
        assertTrue(model.history.last().loss.isFinite())
    }

    @Test
    fun trainedModelUsesSubwordVocabularyAndSupportsUnseenUnicodeInput() {
        val model = CharacterLanguageModel.train(
            data = listOf(
                "что такое нейросеть" to "Нейросеть — вычислительная модель.",
                "что такое обучение" to "Обучение изменяет параметры модели.",
                "что такое данные" to "Данные используются для обучения."
            ),
            hiddenSize = 8,
            learningRate = 0.005,
            optimizer = Optimizer.ADAM,
            targetErrorPercent = 100.0,
            onProgress = { _, _, _ -> },
            shouldStop = { false }
        )
        assertTrue(model.tokenCount in BpeTokenizer.BASE_VOCAB_SIZE..BpeTokenizer.DEFAULT_MAX_VOCAB)
        assertTrue(model.generate("объясни 🧠", 24, seed = 9L).length <= 24)
    }

    @Test
    fun savedBpeTokenizerAndVocabularySurviveModelReload() {
        val directory = Files.createTempDirectory("neuro-bpe-roundtrip").toFile()
        try {
            val model = CharacterLanguageModel.train(
                data = listOf(
                    "привет" to "Здравствуйте!",
                    "как дела" to "Всё хорошо.",
                    "что нового" to "Расскажу о новом."
                ),
                hiddenSize = 8,
                learningRate = 0.005,
                optimizer = Optimizer.ADAM,
                targetErrorPercent = 100.0,
                onProgress = { _, _, _ -> },
                shouldStop = { false }
            )
            val store = CharacterModelStore(directory)
            val saved = store.save("BPE test", model)
            val loaded = requireNotNull(store.load(saved.fileName).model)
            assertEquals(model.tokenCount, loaded.tokenCount)
            assertEquals(
                model.generate("привет", 32, seed = 123L),
                loaded.generate("привет", 32, seed = 123L)
            )
        } finally {
            directory.deleteRecursively()
        }
    }

    @Test
    fun automaticOptimizerSearchUsesHeldOutDataAndPersistsConcreteWinner() {
        val changes = mutableListOf<TrainingStrategyStatus>()
        val model = CharacterLanguageModel.train(
            data = listOf(
                "что такое вода" to "Вода — жидкость.",
                "что такое лёд" to "Лёд — твёрдая вода."
            ),
            hiddenSize = 8,
            learningRate = 0.005,
            optimizer = Optimizer.AUTO,
            targetErrorPercent = 100.0,
            onProgress = { _, _, _ -> },
            shouldStop = { false },
            validationData = listOf("что такое пар" to "Пар — газообразная вода."),
            onStrategyChanged = { changes += it }
        )

        assertEquals(5, changes.size)
        assertEquals(listOf(2, 3, 4, 5, 1), changes.map { it.candidate })
        assertTrue(changes.last().generationCompleted)
        assertEquals(2, changes.last().generation)
        assertTrue(model.history.isNotEmpty())
        assertTrue(model.history.all { it.loss.isFinite() })
    }

    @Test
    fun sampledGenerationIsReproducibleAndValidatesControls() {
        val model = CharacterLanguageModel.train(
            data = listOf("привет" to "здравствуйте"),
            hiddenSize = 8,
            learningRate = 0.005,
            optimizer = Optimizer.SGD,
            targetErrorPercent = 100.0,
            onProgress = { _, _, _ -> },
            shouldStop = { false }
        )
        val first = model.generate("привет", 80, seed = 1234L)
        val second = model.generate("привет", 80, seed = 1234L)
        assertEquals(first, second)
        assertTrue(first.length <= 80)
        assertThrows(IllegalArgumentException::class.java) {
            model.generate("привет", 20, temperature = Double.NaN)
        }
    }

}
