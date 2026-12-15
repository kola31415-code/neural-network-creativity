package com.neurocreate

import org.junit.Assert.assertEquals
import org.junit.Assert.assertTrue
import org.junit.Assert.assertThrows
import org.junit.Test

class NeuralEngineTest {
    @Test
    fun checkersDatasetHasFinite32FeaturePositions() {
        val data = CheckersData.generate(trainingCount = 40, validationCount = 12)
        assertEquals(40, data.training.size)
        assertEquals(12, data.validation.size)
        (data.training + data.validation).forEach { (input, target) ->
            assertEquals(32, input.size)
            assertEquals(1, target.size)
            assertTrue(input.all(Double::isFinite))
            assertTrue(target.all(Double::isFinite))
            assertTrue(target[0] in -1.0..1.0)
        }
    }

    @Test
    fun everyOptimizerCanCompleteTraining() {
        Optimizer.entries.forEach { optimizer ->
            val network = DenseNetwork(
                inputSize = 2,
                outputSize = 1,
                config = TrainingConfig(
                    hiddenLayers = listOf(4),
                    epochs = 5,
                    learningRate = 0.01,
                    optimizer = optimizer,
                    activation = Activation.TANH
                )
            )
            val samples = ExampleData.xor()
            val result = network.train(
                samples.map { it.first },
                samples.map { it.second },
                5,
                { _, _ -> }
            )
            assertEquals(4, result.predictions.size)
            assertTrue(result.predictions.all { row -> row.all(Double::isFinite) })
        }
    } 
    @Test
    fun rejectsTrainingThatExceedsDeviceWorkBudget() {
        val network = DenseNetwork(
            inputSize = 2,
            outputSize = 1,
            config = TrainingConfig(hiddenLayers = listOf(4))
        )
        val inputs = List(20_000) { doubleArrayOf(0.0, 1.0) }
        val targets = List(20_000) { doubleArrayOf(1.0) }
        assertThrows(IllegalArgumentException::class.java) {
            network.train(inputs, targets, 100_000, { _, _ -> })
        }
    }

    @Test
    fun adamLearnsXorInsteadOfOnlyReturningFiniteValues() {
        val samples = ExampleData.xor()
        val network = DenseNetwork(
            inputSize = 2,
            outputSize = 1,
            config = TrainingConfig(
                hiddenLayers = listOf(8, 8),
                epochs = 4_000,
                learningRate = 0.03,
                optimizer = Optimizer.ADAM,
                activation = Activation.TANH
            )
        )
        val result = network.train(
            samples.map { it.first },
            samples.map { it.second },
            4_000,
            { _, _ -> }
        )
        result.predictions.zip(samples).forEach { (prediction, sample) ->
            val expected = sample.second[0]
            if (expected == 1.0) assertTrue("XOR positive case was not learned", prediction[0] > 0.8)
            else assertTrue("XOR negative case was not learned", prediction[0] < 0.2)
        }
    }

    @Test
    fun rejectsInvalidLearningRateAtConstruction() {
        assertThrows(IllegalArgumentException::class.java) {
            DenseNetwork(
                inputSize = 2,
                outputSize = 1,
                config = TrainingConfig(hiddenLayers = listOf(4), learningRate = Double.NaN)
            )
        }
    }

}
