package com.neurocreate

import java.io.ByteArrayInputStream
import java.io.ByteArrayOutputStream
import java.util.concurrent.CancellationException
import org.junit.Assert.assertArrayEquals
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
    fun everyOptimizerCanCompleteTrainingAndReturnsValidationMetrics() {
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
                { _, _ -> },
                samples.map { it.first },
                samples.map { it.second }
            )
            assertEquals(4, result.predictions.size)
            assertTrue(result.predictions.all { row -> row.all(Double::isFinite) })
            assertTrue(result.history.all { it.loss.isFinite() && it.validationLoss.isFinite() && it.validationMae.isFinite() })
        }
    }

    @Test
    fun xorTrainingLearnsTheTruthTable() {
        val samples = ExampleData.xor()
        val network = DenseNetwork(
            2, 1,
            TrainingConfig(hiddenLayers = listOf(8, 8), epochs = 4_000, learningRate = 0.03, activation = Activation.TANH, batchSize = 4)
        )
        val result = network.train(samples.map { it.first }, samples.map { it.second }, 4_000, { _, _ -> })
        result.predictions.zip(samples).forEach { (prediction, sample) ->
            assertEquals(sample.second[0], prediction[0], 0.18)
        }
    }

    @Test
    fun modelSerializationPreservesPredictionsAndOptimizerState() {
        val samples = ExampleData.and()
        val network = DenseNetwork(2, 1, TrainingConfig(hiddenLayers = listOf(5), activation = Activation.TANH, batchSize = 2))
        network.train(samples.map { it.first }, samples.map { it.second }, 30, { _, _ -> })
        val before = samples.map { network.predict(it.first) }
        val bytes = ByteArrayOutputStream().also(network::writeTo).toByteArray()
        val restored = DenseNetwork.readFrom(ByteArrayInputStream(bytes))
        val after = samples.map { restored.predict(it.first) }
        before.zip(after).forEach { (a, b) -> assertArrayEquals(a, b, 0.0) }

        restored.train(samples.map { it.first }, samples.map { it.second }, 5, { _, _ -> })
        assertTrue(restored.predict(doubleArrayOf(1.0, 1.0)).all(Double::isFinite))
    }

    @Test
    fun trainingCanBeCancelledBetweenBatches() {
        val samples = ExampleData.xor()
        val network = DenseNetwork(2, 1, TrainingConfig(hiddenLayers = listOf(8), batchSize = 1))
        var checks = 0
        assertThrows(CancellationException::class.java) {
            network.train(samples.map { it.first }, samples.map { it.second }, 100, { _, _ -> }, ensureActive = {
                checks++
                if (checks >= 4) throw CancellationException("test cancellation")
            })
        }
    }


    @Test
    fun englishDraughtsMenMayCaptureBackwards() {
        val board = IntArray(32)
        val from = DraughtsEngine.indexAt(4, 3)!!
        val enemy = DraughtsEngine.indexAt(5, 4)!!
        val landing = DraughtsEngine.indexAt(6, 5)!!
        board[from] = 1
        board[enemy] = -1

        assertTrue(landing in DraughtsEngine.legalDestinations(board, from))
        val moved = DraughtsEngine.playerMoves(board, from, landing)!!
        assertEquals(1, moved[landing])
        assertEquals(0, moved[enemy])
    }

    @Test
    fun crowningEndsTheMoveInEnglishDraughts() {
        val board = IntArray(32)
        val from = DraughtsEngine.indexAt(2, 1)!!
        val firstEnemy = DraughtsEngine.indexAt(1, 2)!!
        val secondEnemy = DraughtsEngine.indexAt(1, 4)!!
        val landing = DraughtsEngine.indexAt(0, 3)!!
        board[from] = 1
        board[firstEnemy] = -1
        board[secondEnemy] = -1

        val moved = DraughtsEngine.playerMoves(board, from, landing)!!
        assertEquals(2, moved[landing])
        assertEquals(0, moved[firstEnemy])
        assertEquals(-1, moved[secondEnemy])
    }

    @Test
    fun rejectsTrainingThatExceedsDeviceWorkBudget() {
        val network = DenseNetwork(2, 1, TrainingConfig(hiddenLayers = listOf(4)))
        val inputs = List(20_000) { doubleArrayOf(0.0, 1.0) }
        val targets = List(20_000) { doubleArrayOf(1.0) }
        assertThrows(IllegalArgumentException::class.java) {
            network.train(inputs, targets, 100_000, { _, _ -> })
        }
    }

    @Test
    fun rejectsCorruptModelHeader() {
        assertThrows(IllegalArgumentException::class.java) {
            DenseNetwork.readFrom(ByteArrayInputStream(byteArrayOf(0, 0, 0, 0, 0, 0, 0, 1)))
        }
    }
}
