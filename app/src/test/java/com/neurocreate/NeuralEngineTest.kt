package com.neurocreate

import org.junit.Assert.assertEquals
import org.junit.Assert.assertTrue
import org.junit.Assert.assertThrows
import org.junit.Test

class NeuralEngineTest {
    @Test
    fun csvHoldoutSplitIsDeterministicAndHasNoOverlap() {
        val samples = (0 until 20).map { index ->
            doubleArrayOf(index.toDouble()) to doubleArrayOf((index * 2).toDouble())
        }
        val first = splitTrainingValidation(samples)
        val second = splitTrainingValidation(samples)
        assertEquals(16, first.first.size)
        assertEquals(4, first.second.size)
        assertEquals(first.first.map { it.first[0] }, second.first.map { it.first[0] })
        assertEquals(first.second.map { it.first[0] }, second.second.map { it.first[0] })
        val trainingIds = first.first.map { it.first[0] }.toSet()
        val validationIds = first.second.map { it.first[0] }.toSet()
        assertTrue(trainingIds.intersect(validationIds).isEmpty())
        assertEquals(20, trainingIds.size + validationIds.size)
    }

    @Test
    fun csvHoldoutSplitRejectsSingleExample() {
        assertThrows(IllegalArgumentException::class.java) {
            splitTrainingValidation(listOf(doubleArrayOf(1.0) to doubleArrayOf(2.0)))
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
    fun denseTrainingCanBeStoppedAndKeepsPartialBatchUpdates() {
        val network = DenseNetwork(
            inputSize = 2,
            outputSize = 1,
            config = TrainingConfig(hiddenLayers = listOf(4), learningRate = 0.01)
        )
        var checks = 0
        val result = network.train(
            inputs = ExampleData.xor().map { it.first },
            targets = ExampleData.xor().map { it.second },
            epochs = 20,
            onProgress = { _, _ -> },
            shouldStop = { ++checks >= 3 }
        )
        assertTrue(result.history.isNotEmpty())
        assertEquals(1, result.history.last().epoch)
        assertTrue(result.predictions.all { row -> row.all(Double::isFinite) })
    }

    @Test
    fun denseTrainingRejectsStopBeforeAnyWeightUpdate() {
        val network = DenseNetwork(
            inputSize = 2,
            outputSize = 1,
            config = TrainingConfig(hiddenLayers = listOf(4))
        )
        assertThrows(IllegalArgumentException::class.java) {
            network.train(
                ExampleData.xor().map { it.first },
                ExampleData.xor().map { it.second },
                10,
                { _, _ -> },
                shouldStop = { true }
            )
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
    fun denseNetworkRejectsInvalidTrainingConfiguration() {
        assertThrows(IllegalArgumentException::class.java) {
            DenseNetwork(2, 1, TrainingConfig(hiddenLayers = listOf(4), learningRate = Double.NaN))
        }
        assertThrows(IllegalArgumentException::class.java) {
            DenseNetwork(2, 1, TrainingConfig(hiddenLayers = listOf(4), epochs = 0))
        }
    }

    @Test
    fun reluWeightsUseHeUniformVarianceBounds() {
        val network = DenseNetwork(
            inputSize = 64,
            outputSize = 1,
            config = TrainingConfig(hiddenLayers = listOf(64), activation = Activation.RELU),
            seed = 7
        )
        val weights = network.exportParameters().first().take(64 * 64)
        val heLimit = kotlin.math.sqrt(6.0 / 64.0)
        val oldLimit = kotlin.math.sqrt(2.0 / 64.0)
        assertTrue(weights.all { kotlin.math.abs(it) <= heLimit + 1e-12 })
        assertTrue(weights.any { kotlin.math.abs(it) > oldLimit })
    }

}
