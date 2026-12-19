package com.neurocreate

import kotlin.math.sqrt

/**
 * One dynamic-chunking stage used by H-Net.
 *
 * The router compares adjacent encoded states with learned query/key projections.
 * Boundary states are gathered for the main network; its output is then expanded
 * and smoothed back to the original sequence length.
 *
 * This class deliberately contains no optimizer: the language model must pass
 * gradients from its decoder through the straight-through boundary confidence
 * into the router during end-to-end training.
 */
data class HNetRouting internal constructor(
    val probabilities: DoubleArray,
    val boundaries: BooleanArray,
    val chunkIndexByPosition: IntArray,
    val chunks: Array<DoubleArray>
) {
    val sequenceLength: Int get() = probabilities.size
    val chunkCount: Int get() = chunks.size
    val compressionRatio: Double
        get() = if (sequenceLength == 0) 0.0 else chunkCount.toDouble() / sequenceLength
}

/** Result of the encoder → chunk → main network → dechunk pipeline. */
data class HNetForwardResult(
    val routing: HNetRouting,
    val states: Array<DoubleArray>
)

class HNetDynamicChunking(
    val dimension: Int,
    private val boundaryThreshold: Double = 0.5
) {
    private var queryProjection: Array<DoubleArray>
    private var keyProjection: Array<DoubleArray>

    init {
        require(dimension in 1..512) { "Размерность H-Net должна быть от 1 до 512." }
        require(boundaryThreshold.isFinite() && boundaryThreshold in 0.0..1.0)
        queryProjection = identity(dimension)
        keyProjection = identity(dimension)
    }

    /**
     * Updates the learned router projections.
     * Matrices are copied to prevent callers from mutating model parameters indirectly.
     */
    fun setRouterProjections(query: Array<DoubleArray>, key: Array<DoubleArray>) {
        validateMatrix(query)
        validateMatrix(key)
        queryProjection = copyMatrix(query)
        keyProjection = copyMatrix(key)
    }

    fun routerProjectionSnapshot(): Pair<Array<DoubleArray>, Array<DoubleArray>> =
        copyMatrix(queryProjection) to copyMatrix(keyProjection)

    /**
     * p[t] = (1 - cosine(Wq*x[t], Wk*x[t-1])) / 2.
     * The first position is always a boundary so no input state is lost.
     */
    fun route(encoded: Array<DoubleArray>): HNetRouting {
        require(encoded.isNotEmpty()) { "Для динамического разбиения нужна непустая последовательность." }
        require(encoded.all { it.size == dimension && it.all(Double::isFinite) }) {
            "Размерность или значения входной последовательности некорректны."
        }

        val probabilities = DoubleArray(encoded.size)
        val boundaries = BooleanArray(encoded.size)
        val chunkIndexByPosition = IntArray(encoded.size)
        val chunkStates = ArrayList<DoubleArray>()

        for (t in encoded.indices) {
            val probability = if (t == 0) {
                1.0
            } else {
                val query = project(queryProjection, encoded[t])
                val key = project(keyProjection, encoded[t - 1])
                ((1.0 - cosine(query, key)) * 0.5).coerceIn(0.0, 1.0)
            }
            probabilities[t] = probability
            val isBoundary = t == 0 || probability >= boundaryThreshold
            boundaries[t] = isBoundary
            if (isBoundary) chunkStates += encoded[t].copyOf()
            chunkIndexByPosition[t] = chunkStates.lastIndex
        }

        return HNetRouting(
            probabilities = probabilities,
            boundaries = boundaries,
            chunkIndexByPosition = chunkIndexByPosition,
            chunks = chunkStates.toTypedArray()
        )
    }

    /**
     * Expands main-network chunk states to the source sequence length.
     * Smoothing follows zBar[t] = p[t]*zHat[t] + (1-p[t])*zBar[t-1].
     * Residual encoder states are added after smoothing, as in H-Net.
     *
     * The straight-through confidence has a forward value of one. Its gradient
     * is supplied by the caller during model training, not by this inference helper.
     */
    fun dechunk(
        mainOutputs: Array<DoubleArray>,
        routing: HNetRouting,
        residuals: Array<DoubleArray>? = null
    ): Array<DoubleArray> {
        require(routing.sequenceLength > 0 && routing.chunkCount > 0)
        require(mainOutputs.size == routing.chunkCount) {
            "Основная сеть должна вернуть ровно одно состояние на каждый фрагмент."
        }
        require(mainOutputs.all { it.size == dimension && it.all(Double::isFinite) }) {
            "Выход основной сети содержит некорректные значения."
        }
        require(residuals == null || (
            residuals.size == routing.sequenceLength &&
                residuals.all { it.size == dimension && it.all(Double::isFinite) }
            )) { "Остаточные состояния имеют неверную форму." }

        val result = Array(routing.sequenceLength) { DoubleArray(dimension) }
        var previous = DoubleArray(dimension)

        for (t in 0 until routing.sequenceLength) {
            val chunkIndex = routing.chunkIndexByPosition[t]
            require(chunkIndex in mainOutputs.indices) { "Индекс фрагмента вне допустимого диапазона." }
            val chunkState = mainOutputs[chunkIndex]
            val p = routing.probabilities[t].coerceIn(0.0, 1.0)
            val residual = residuals?.get(t)
            val smoothedState = DoubleArray(dimension) { d ->
                p * chunkState[d] + (1.0 - p) * previous[d]
            }
            result[t] = DoubleArray(dimension) { d -> smoothedState[d] + (residual?.get(d) ?: 0.0) }
            previous = smoothedState
        }
        return result
    }

    fun forward(
        encoded: Array<DoubleArray>,
        mainNetwork: (Array<DoubleArray>) -> Array<DoubleArray>,
        residuals: Array<DoubleArray>? = null
    ): HNetForwardResult {
        val routing = route(encoded)
        val mainOutput = mainNetwork(routing.chunks)
        val restored = dechunk(mainOutput, routing, residuals ?: encoded)
        return HNetForwardResult(routing, restored)
    }

    private fun validateMatrix(matrix: Array<DoubleArray>) {
        require(matrix.size == dimension && matrix.all { row ->
            row.size == dimension && row.all(Double::isFinite)
        }) { "Матрица маршрутизатора должна быть квадратной и соответствовать размерности модели." }
    }

    private fun project(matrix: Array<DoubleArray>, vector: DoubleArray): DoubleArray =
        DoubleArray(dimension) { row ->
            var sum = 0.0
            for (column in 0 until dimension) sum += matrix[row][column] * vector[column]
            sum
        }

    private fun cosine(left: DoubleArray, right: DoubleArray): Double {
        var dot = 0.0
        var leftNorm = 0.0
        var rightNorm = 0.0
        for (i in 0 until dimension) {
            dot += left[i] * right[i]
            leftNorm += left[i] * left[i]
            rightNorm += right[i] * right[i]
        }
        val denominator = sqrt(leftNorm) * sqrt(rightNorm)
        if (denominator <= 1e-12) return 0.0
        return (dot / denominator).coerceIn(-1.0, 1.0)
    }

    private fun identity(size: Int): Array<DoubleArray> =
        Array(size) { row -> DoubleArray(size) { column -> if (row == column) 1.0 else 0.0 } }

    private fun copyMatrix(matrix: Array<DoubleArray>): Array<DoubleArray> =
        Array(matrix.size) { row -> matrix[row].copyOf() }
}
