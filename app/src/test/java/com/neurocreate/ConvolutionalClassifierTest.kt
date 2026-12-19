package com.neurocreate

import org.junit.Assert.assertArrayEquals
import org.junit.Assert.assertEquals
import java.io.File
import java.nio.file.Files
import org.junit.Assert.assertThrows
import org.junit.Assert.assertTrue
import org.junit.Test

class ConvolutionalClassifierTest {
    private fun config(channels: Int = 1) = CnnConfig(
        imageWidth = 12,
        imageHeight = 12,
        inputChannels = channels,
        filters = 4,
        kernelSize = 3,
        poolSize = 2,
        classes = 3,
        learningRate = 0.02,
        seed = 7
    )

    @Test
    fun probabilitiesAreNormalizedAndPredictionIsAValidClass() {
        val model = ConvolutionalClassifier(config())
        val image = CnnImage(DoubleArray(12 * 12) { if (it % 12 in 4..7) 1.0 else 0.0 }, 1)

        val probabilities = model.probabilities(image)

        assertEquals(3, probabilities.size)
        assertTrue(probabilities.all { it.isFinite() && it in 0.0..1.0 })
        assertEquals(1.0, probabilities.sum(), 1e-9)
        assertTrue(model.predict(image) in 0..2)
    }

    @Test
    fun convolutionSupportsRgbInputAndTrainingProducesFiniteMetrics() {
        val model = ConvolutionalClassifier(config(channels = 3))
        val vertical = DoubleArray(3 * 12 * 12) { index ->
            val pixel = index % (12 * 12)
            if (pixel % 12 in 3..8) 1.0 else 0.0
        }
        val horizontal = DoubleArray(3 * 12 * 12) { index ->
            val pixel = index % (12 * 12)
            if (pixel / 12 in 3..8) 1.0 else 0.0
        }
        val samples = listOf(
            CnnImage(vertical, 0),
            CnnImage(horizontal, 1),
            CnnImage(vertical.copyOf(), 0),
            CnnImage(horizontal.copyOf(), 1)
        )
        var callbacks = 0

        val history = model.train(
            training = samples.take(2),
            validation = samples.drop(2),
            epochs = 3,
            onProgress = { callbacks++ }
        )

        assertEquals(3, history.size)
        assertEquals(3, callbacks)
        assertTrue(history.all {
            it.loss.isFinite() && it.accuracyPercent in 0.0..100.0 &&
                it.validationAccuracyPercent in 0.0..100.0
        })
    }

    @Test
    fun thermalCooldownPolicyIsCheckedAfterEachCompletedEpoch() {
        val model = ConvolutionalClassifier(config())
        val samples = listOf(
            CnnImage(DoubleArray(12 * 12) { 0.25 }, 0),
            CnnImage(DoubleArray(12 * 12) { 0.75 }, 1)
        )
        var cooldownChecks = 0

        val history = model.train(
            training = samples,
            validation = listOf(
                CnnImage(DoubleArray(12 * 12) { 0.1 }, 0),
                CnnImage(DoubleArray(12 * 12) { 0.9 }, 1)
            ),
            epochs = 3,
            cooldownMillis = { cooldownChecks++; 0L }
        )

        assertEquals(3, history.size)
        assertEquals(3, cooldownChecks)
    }

    @Test
    fun shortTrainingUsesAdamWithoutStartingIncompleteEvolutionaryGeneration() {
        val model = ConvolutionalClassifier(config())
        val training = listOf(
            CnnImage(DoubleArray(12 * 12) { if (it % 12 < 6) 1.0 else 0.0 }, 0),
            CnnImage(DoubleArray(12 * 12) { if (it / 12 < 6) 1.0 else 0.0 }, 1)
        )
        val selected = mutableListOf<TrainingStrategyStatus>()

        val history = model.train(
            training = training,
            validation = training,
            epochs = 20,
            cooldownMillis = { 0L },
            onStrategyChanged = { selected += it }
        )

        assertEquals(20, history.size)
        assertTrue(selected.isEmpty())
        assertTrue(history.all { it.optimizerName.startsWith("ADAM") })
        assertTrue(history.all { it.generation == 0 && it.candidate == 1 })
    }

    @Test
    fun evolutionarySearchTestsFiveMethodsAndChangesOnlyAtTwentyEpochBoundaries() {
        val model = ConvolutionalClassifier(config())
        val training = listOf(
            CnnImage(DoubleArray(12 * 12) { if (it % 12 in 3..8) 1.0 else 0.0 }, 0),
            CnnImage(DoubleArray(12 * 12) { if (it / 12 in 3..8) 1.0 else 0.0 }, 1)
        )
        val validation = listOf(
            CnnImage(DoubleArray(12 * 12) { if (it % 12 in 2..9) 1.0 else 0.0 }, 0),
            CnnImage(DoubleArray(12 * 12) { if (it / 12 in 2..9) 1.0 else 0.0 }, 1)
        )
        val selections = mutableListOf<TrainingStrategyStatus>()
        val history = model.train(
            training = training,
            validation = validation,
            epochs = 100,
            cooldownMillis = { 0L },
            onStrategyChanged = { selections += it }
        )

        assertEquals(100, history.size)
        assertEquals(listOf(2, 3, 4, 5, 1), selections.map { it.candidate })
        assertEquals(listOf(false, false, false, false, true), selections.map { it.generationCompleted })
        assertEquals(2, selections.last().generation)
        assertTrue(history.all { it.optimizerName.isNotBlank() })
    }

    @Test
    fun evolutionaryValidationIncludesAllClassesUpToThe128ClassLimit() {
        val classCount = 70
        val validation = (0 until classCount).map { label ->
            CnnImage(DoubleArray(12 * 12) { index ->
                if ((index + label) % classCount < classCount / 2) 1.0 else 0.0
            }, label)
        }

        val selected = selectCnnSearchValidation(validation, classCount)

        assertEquals(classCount, selected.size)
        assertEquals((0 until classCount).toSet(), selected.map { it.label }.toSet())
    }

    @Test
    fun multiViewPredictionMatchesAverageClassProbabilities() {
        val model = ConvolutionalClassifier(config())
        val first = CnnImage(DoubleArray(12 * 12) { if (it % 12 < 6) 1.0 else 0.0 })
        val second = CnnImage(DoubleArray(12 * 12) { if (it / 12 < 6) 1.0 else 0.0 })
        val expected = model.probabilities(first).zip(model.probabilities(second))
            .map { (a, b) -> a + b }
        val expectedClass = expected.indices.maxByOrNull { expected[it] } ?: 0

        assertEquals(expectedClass, model.predictViews(listOf(first, second)))
        assertThrows(IllegalArgumentException::class.java) {
            model.predictViews(emptyList())
        }
    }

    @Test
    fun rejectsWrongTensorShapeAndUnnormalizedPixels() {
        val model = ConvolutionalClassifier(config())
        assertThrows(IllegalArgumentException::class.java) {
            model.probabilities(CnnImage(DoubleArray(12), 0))
        }
        assertThrows(IllegalArgumentException::class.java) {
            model.probabilities(CnnImage(DoubleArray(144) { 1.5 }, 0))
        }
    }

    @Test
    fun stopRequestDoesNotCreateAnEmptyEpoch() {
        val model = ConvolutionalClassifier(config())
        val sample = CnnImage(DoubleArray(144) { 0.5 }, 0)

        val history = model.train(
            training = listOf(sample),
            validation = listOf(CnnImage(DoubleArray(144) { 0.25 }, 0)),
            epochs = 5,
            shouldStop = { true }
        )

        assertTrue(history.isEmpty())
    }

    @Test
    fun savedModelReloadsExactlyAndRejectsTrailingPayload() {
        val directory = Files.createTempDirectory("cnn-model-storage-test").toFile()
        try {
            val model = ConvolutionalClassifier(config())
            val image = CnnImage(DoubleArray(12 * 12) { it / 144.0 }, 1)
            val expected = model.probabilities(image)
            val file = File(directory, "model.nccn")
            model.save(file)
            val loaded = ConvolutionalClassifier.load(file)
            assertArrayEquals(expected, loaded.probabilities(image), 1e-12)

            file.appendBytes(byteArrayOf(0x41, 0x42))
            assertThrows(IllegalArgumentException::class.java) {
                ConvolutionalClassifier.load(file)
            }
        } finally {
            directory.deleteRecursively()
        }
    }

}
