package com.neurocreate

import kotlin.random.Random

/**
 * A candidate training recipe. The same recipe is used for one 20-epoch trial.
 * Validation improvement, not training accuracy, determines its fitness.
 */
data class TrainingStrategy(
    val optimizer: Optimizer,
    val learningRateScale: Double,
    val momentum: Double,
    val weightDecay: Double,
    val gradientClipNorm: Double
) {
    init {
        require(optimizer != Optimizer.AUTO) { "AUTO is a selector, not a concrete optimizer." }
        require(learningRateScale.isFinite() && learningRateScale in 0.25..2.0)
        require(momentum.isFinite() && momentum in 0.5..0.99)
        require(weightDecay.isFinite() && weightDecay in 0.0..0.01)
        require(gradientClipNorm.isFinite() && gradientClipNorm in 0.5..20.0)
    }

    val description: String
        get() = "${optimizer.name} · LR ×${"%.2f".format(learningRateScale)}"
}

data class TrainingStrategyStatus(
    val generation: Int,
    val candidate: Int,
    val candidateCount: Int,
    val strategy: TrainingStrategy,
    val bestStrategy: TrainingStrategy,
    val generationCompleted: Boolean
)

/**
 * Small evolutionary hyperparameter search for on-device training.
 *
 * Five candidates are each tested for 20 epochs. Once 100 epochs are complete,
 * the two highest-scoring candidates survive unchanged; the other candidates
 * are mutated from those elites and only then shuffled.
 *
 * Fitness is supplied by the trainer as the improvement on held-out validation
 * metrics over that candidate's trial window.
 */
class EvolutionaryTrainingSelector(
    seed: Int = 42,
    val populationSize: Int = 5,
    val eliteCount: Int = 2,
    val trialEpochs: Int = 20,
    val generationEpochs: Int = 100
) {
    private val random = Random(seed)
    private val optimizers = Optimizer.entries.filter { it != Optimizer.AUTO }
    private var population: List<TrainingStrategy>
    private var scores = DoubleArray(populationSize) { Double.NaN }
    private var candidateIndex = 0
    var generation: Int = 1
        private set
    private var bestScore = Double.NEGATIVE_INFINITY
    private var best = TrainingStrategy(Optimizer.ADAM, 1.0, 0.9, 0.0, 5.0)

    init {
        require(populationSize in 2..20)
        require(eliteCount in 1 until populationSize)
        require(trialEpochs in 1..100)
        require(generationEpochs == populationSize * trialEpochs) {
            "Generation length must equal population size × trial length."
        }
        population = List(populationSize) { randomStrategy() }
        best = population.first()
    }

    val currentStrategy: TrainingStrategy
        get() = population[candidateIndex]

    val currentCandidate: Int
        get() = candidateIndex + 1

    val bestStrategy: TrainingStrategy
        get() = best

    fun populationSnapshot(): List<TrainingStrategy> = population.toList()

    /** Completes one candidate's trial and advances to the next candidate. */
    fun completeTrial(validationImprovement: Double): TrainingStrategyStatus {
        require(validationImprovement.isFinite()) {
            "Validation score must be finite."
        }
        scores[candidateIndex] = validationImprovement
        val scored = population[candidateIndex]
        if (validationImprovement > bestScore) {
            bestScore = validationImprovement
            best = scored
        }

        candidateIndex++
        var generationCompleted = false
        if (candidateIndex == populationSize) {
            evolve()
            candidateIndex = 0
            generation++
            generationCompleted = true
        }

        return TrainingStrategyStatus(
            generation = generation,
            candidate = candidateIndex + 1,
            candidateCount = populationSize,
            strategy = currentStrategy,
            bestStrategy = best,
            generationCompleted = generationCompleted
        )
    }

    private fun evolve() {
        val ranked = population.indices.sortedByDescending { scores[it] }
        // Keep the best strategy ever measured, even when a later generation
        // temporarily scores worse. Fill remaining elite slots from this generation.
        val eliteCandidates = (listOf(best) + ranked.map { population[it] }).distinct()
        val elites = eliteCandidates.take(eliteCount)
        val next = ArrayList<TrainingStrategy>(populationSize)
        next += elites

        while (next.size < populationSize) {
            val parent = elites[random.nextInt(elites.size)]
            next += mutate(parent)
        }

        // Elites keep their exact positions and values. Only offspring are shuffled.
        for (i in next.lastIndex downTo eliteCount + 1) {
            val j = eliteCount + random.nextInt(i - eliteCount + 1)
            val temporary = next[i]
            next[i] = next[j]
            next[j] = temporary
        }
        population = next
        scores = DoubleArray(populationSize) { Double.NaN }
    }

    private fun randomStrategy(): TrainingStrategy = TrainingStrategy(
        optimizer = optimizers[random.nextInt(optimizers.size)],
        learningRateScale = listOf(0.5, 0.75, 1.0, 1.25, 1.5)[random.nextInt(5)],
        momentum = listOf(0.75, 0.85, 0.9, 0.95)[random.nextInt(4)],
        weightDecay = listOf(0.0, 0.00001, 0.0001, 0.001)[random.nextInt(4)],
        gradientClipNorm = listOf(1.0, 2.0, 5.0, 10.0)[random.nextInt(4)]
    )

    private fun mutate(parent: TrainingStrategy): TrainingStrategy {
        val optimizer = if (random.nextDouble() < 0.4) {
            optimizers[random.nextInt(optimizers.size)]
        } else parent.optimizer
        val scale = if (random.nextDouble() < 0.7) {
            (parent.learningRateScale * listOf(0.7, 0.85, 1.15, 1.3)[random.nextInt(4)])
                .coerceIn(0.25, 2.0)
        } else parent.learningRateScale
        val momentum = if (random.nextDouble() < 0.5) {
            listOf(0.75, 0.85, 0.9, 0.95)[random.nextInt(4)]
        } else parent.momentum
        val decay = if (random.nextDouble() < 0.5) {
            listOf(0.0, 0.00001, 0.0001, 0.001)[random.nextInt(4)]
        } else parent.weightDecay
        val clip = if (random.nextDouble() < 0.5) {
            listOf(1.0, 2.0, 5.0, 10.0)[random.nextInt(4)]
        } else parent.gradientClipNorm
        return TrainingStrategy(optimizer, scale, momentum, decay, clip)
    }
}
