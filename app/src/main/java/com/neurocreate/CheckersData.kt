package com.neurocreate

import kotlin.random.Random

/**
 * Генерирует позиции для учебной задачи: оценка материального преимущества.
 * Это не полный движок шашек и не генератор оптимальных ходов.
 */
object CheckersData {
    private data class Piece(val square: Int, val side: Int, val king: Boolean)

    fun generate(trainingCount: Int = 1200, validationCount: Int = 160): CalculatorDataset {
        fun initial(): MutableList<Piece> = buildList {
            for (row in 0..2) for (col in 0..7) {
                if ((row + col) % 2 == 1) add(Piece(row * 8 + col, 1, false))
            }
            for (row in 5..7) for (col in 0..7) {
                if ((row + col) % 2 == 1) add(Piece(row * 8 + col, -1, false))
            }
        }.toMutableList()

        fun moves(pieces: List<Piece>, side: Int): List<Pair<Piece, Int>> {
            val occupied = pieces.associateBy { it.square }
            val captures = mutableListOf<Pair<Piece, Int>>()
            val quiet = mutableListOf<Pair<Piece, Int>>()
            for (piece in pieces.filter { it.side == side }) {
                val row = piece.square / 8
                val col = piece.square % 8
                val stepDirections = if (piece.king) listOf(-1, 1) else listOf(side)
                for (dr in stepDirections) for (dc in listOf(-1, 1)) {
                    val nr = row + dr
                    val nc = col + dc
                    if (nr !in 0..7 || nc !in 0..7 || (nr + nc) % 2 != 1) continue
                    val next = nr * 8 + nc
                    val target = occupied[next]
                    if (target == null) quiet += piece to next
                    else if (target.side != side) {
                        // В русских шашках простая шашка может бить в обе стороны.
                        for (captureDr in listOf(-1, 1)) for (captureDc in listOf(-1, 1)) {
                            val middleRow = row + captureDr
                            val middleCol = col + captureDc
                            val landingRow = row + 2 * captureDr
                            val landingCol = col + 2 * captureDc
                            if (middleRow !in 0..7 || middleCol !in 0..7 ||
                                landingRow !in 0..7 || landingCol !in 0..7 ||
                                (landingRow + landingCol) % 2 != 1) continue
                            val middle = occupied[middleRow * 8 + middleCol]
                            val landing = landingRow * 8 + landingCol
                            if (middle != null && middle.side != side && landing !in occupied) {
                                captures += piece to landing
                            }
                        }
                    }
                }
            }
            return if (captures.isNotEmpty()) captures else quiet
        }

        fun randomPosition(random: Random): List<Piece> {
            val pieces = initial()
            var side = 1
            repeat(random.nextInt(8, 70)) {
                if (pieces.none { it.side == side }) {
                    side = -side
                    return@repeat
                }
                val options = moves(pieces, side)
                if (options.isEmpty()) {
                    side = -side
                    return@repeat
                }
                val move = options.random(random)
                val piece = move.first
                val fromRow = piece.square / 8
                val fromCol = piece.square % 8
                val toRow = move.second / 8
                val toCol = move.second % 8
                if (kotlin.math.abs(fromRow - toRow) == 2) {
                    val captured = ((fromRow + toRow) / 2) * 8 + (fromCol + toCol) / 2
                    pieces.removeAll { it.square == captured }
                }
                pieces.remove(piece)
                val promoted = piece.king || (side == 1 && toRow == 7) || (side == -1 && toRow == 0)
                pieces += Piece(move.second, side, promoted)
                side = -side
            }
            return pieces
        }

        fun encode(pieces: List<Piece>): Pair<DoubleArray, DoubleArray> {
            val board = DoubleArray(32)
            for (piece in pieces) {
                val row = piece.square / 8
                val col = piece.square % 8
                board[row * 4 + col / 2] = piece.side * if (piece.king) 1.5 else 1.0
            }
            val material = pieces.sumOf { it.side * if (it.king) 1.5 else 1.0 }
            return board to doubleArrayOf((material / 24.0).coerceIn(-1.0, 1.0))
        }

        fun make(count: Int, seed: Int): List<Pair<DoubleArray, DoubleArray>> {
            val random = Random(seed)
            return List(count) { encode(randomPosition(random)) }
        }

        return CalculatorDataset(
            training = make(trainingCount, 303),
            validation = make(validationCount, 404),
            outputScale = 1.0
        )
    }
}
