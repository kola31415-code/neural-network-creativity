package com.neurocreate

import kotlin.math.exp
import kotlin.random.Random

/**
 * Liquid Time-Constant recurrent layer.
 *
 * One discrete integration step of the LTC state equation:
 * h' = h + dt * (-h / tau + sigmoid(Wx*x + Wh*h + b) * (A - h)).
 *
 * Call backward() in reverse time order (BPTT), then applyGradients().
 * All parameters are trainable; state is explicit and can be carried between
 * sequential inputs. The class has no Android or network dependencies.
 */
class LiquidTimeConstantLayer(
    val inputSize: Int,
    val units: Int,
    seed: Int = 42
) {
    private val random = Random(seed)
    private val inputWeights = Array(units) { DoubleArray(inputSize) { random.nextDouble(-0.08, 0.08) } }
    private val recurrentWeights = Array(units) { DoubleArray(units) { random.nextDouble(-0.04, 0.04) } }
    private val bias = DoubleArray(units)
    private val tau = DoubleArray(units) { 1.0 }
    private val equilibrium = DoubleArray(units) { random.nextDouble(-0.1, 0.1) }
    private val gradInput = Array(units) { DoubleArray(inputSize) }
    private val gradRecurrent = Array(units) { DoubleArray(units) }
    private val gradBias = DoubleArray(units)
    private val gradTau = DoubleArray(units)
    private val gradEquilibrium = DoubleArray(units)
    private var gradientSteps = 0

    init {
        require(inputSize in 1..256 && units in 1..256)
        require(inputSize.toLong() * units + units.toLong() * units <= 200_000L)
    }

    fun zeroState(): DoubleArray = DoubleArray(units)

    private fun sigmoid(value: Double): Double {
        val x = value.coerceIn(-40.0, 40.0)
        return 1.0 / (1.0 + exp(-x))
    }

    data class StepCache internal constructor(
        val input: DoubleArray,
        val previousState: DoubleArray,
        val gates: DoubleArray,
        val dt: Double
    )

    data class StepResult(val state: DoubleArray, val cache: StepCache)

    fun forward(input: DoubleArray, previousState: DoubleArray, dt: Double = 0.1): StepResult {
        require(input.size == inputSize && input.all(Double::isFinite))
        require(previousState.size == units && previousState.all(Double::isFinite))
        require(dt.isFinite() && dt in 1e-5..1.0)
        val gates = DoubleArray(units)
        val next = DoubleArray(units)
        for (i in 0 until units) {
            var z = bias[i]
            for (j in 0 until inputSize) z += inputWeights[i][j] * input[j]
            for (j in 0 until units) z += recurrentWeights[i][j] * previousState[j]
            val gate = sigmoid(z)
            gates[i] = gate
            next[i] = previousState[i] + dt * (
                -previousState[i] / tau[i] + gate * (equilibrium[i] - previousState[i])
            )
        }
        require(next.all(Double::isFinite)) { "Жидкий слой получил нечисловое состояние." }
        return StepResult(next, StepCache(input.copyOf(), previousState.copyOf(), gates, dt))
    }

    /**
     * Backpropagates one time step. Invoke from the last sequence step to the
     * first; returned values are gradients for the previous hidden state.
     */
    fun backward(cache: StepCache, stateGradient: DoubleArray): DoubleArray {
        require(stateGradient.size == units && stateGradient.all(Double::isFinite))
        val previousGradient = DoubleArray(units)
        for (i in 0 until units) {
            val h = cache.previousState[i]
            val gate = cache.gates[i]
            val g = stateGradient[i]
            val gateGradient = g * cache.dt * (equilibrium[i] - h)
            val zGradient = gateGradient * gate * (1.0 - gate)
            gradBias[i] += zGradient
            gradTau[i] += g * cache.dt * h / (tau[i] * tau[i])
            gradEquilibrium[i] += g * cache.dt * gate
            for (j in 0 until inputSize) gradInput[i][j] += zGradient * cache.input[j]
            for (j in 0 until units) {
                gradRecurrent[i][j] += zGradient * cache.previousState[j]
                previousGradient[j] += recurrentWeights[i][j] * zGradient
            }
            previousGradient[i] += g * (1.0 - cache.dt / tau[i] - cache.dt * gate)
        }
        gradientSteps++
        return previousGradient
    }

    fun applyGradients(learningRate: Double, clip: Double = 5.0) {
        require(learningRate.isFinite() && learningRate in 1e-6..1.0)
        require(clip.isFinite() && clip in 0.01..100.0)
        if (gradientSteps == 0) return
        val scale = 1.0 / gradientSteps
        fun bounded(value: Double) = (value * scale).coerceIn(-clip, clip)
        for (i in 0 until units) {
            bias[i] -= learningRate * bounded(gradBias[i])
            tau[i] = (tau[i] - learningRate * bounded(gradTau[i])).coerceIn(0.05, 20.0)
            equilibrium[i] -= learningRate * bounded(gradEquilibrium[i])
            for (j in 0 until inputSize) inputWeights[i][j] -= learningRate * bounded(gradInput[i][j])
            for (j in 0 until units) recurrentWeights[i][j] -= learningRate * bounded(gradRecurrent[i][j])
        }
        clearGradients()
    }

    fun clearGradients() {
        gradInput.forEach { it.fill(0.0) }
        gradRecurrent.forEach { it.fill(0.0) }
        gradBias.fill(0.0)
        gradTau.fill(0.0)
        gradEquilibrium.fill(0.0)
        gradientSteps = 0
    }

    fun parameterSnapshot(): List<DoubleArray> = buildList {
        inputWeights.forEach { add(it.copyOf()) }
        recurrentWeights.forEach { add(it.copyOf()) }
        add(bias.copyOf()); add(tau.copyOf()); add(equilibrium.copyOf())
    }
}
