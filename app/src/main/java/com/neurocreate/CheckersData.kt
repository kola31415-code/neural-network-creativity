package com.neurocreate

import kotlin.random.Random

/**
 * Создаёт учебные позиции для оценки материального баланса.
 * Это упрощённый генератор: цепочки взятий и полные правила ничьей не моделируются.
 */
object CheckersData {
    private data class Piece(val square: Int, val side: Int, val king: Boolean)
    private data class Move(val piece: Piece, val destination: Int, val capturedSquare: Int? = null)

    fun generate(trainingCount: Int = 600, validationCount: Int = 120): CalculatorDataset {
        require(trainingCount in 1..20_000 && validationCount in 1..5_000)

        fun initial(): MutableList<Piece> = buildList {
            for (row in 0..2) for (col in 0..7) {
                if ((row + col) % 2 == 1) add(Piece(row * 8 + col, 1, false))
            }
            for (row in 5..7) for (col in 0..7) {
                if ((row + col) % 2 == 1) add(Piece(row * 8 + col, -1, false))
            }
        }.toMutableList()

        fun moves(pieces: List<Piece>, side: Int): List<Move> {
            val occupied = pieces.associateBy { it.square }
            val captures = mutableListOf<Move>()
            val quiet = mutableListOf<Move>()
            val directions = listOf(-1 to -1, -1 to 1, 1 to -1, 1 to 1)

            for (piece in pieces.filter { it.side == side }) {
                val row = piece.square / 8
                val col = piece.square % 8
                if (!piece.king) {
                    for ((dr, dc) in directions) {
                        val nr = row + dr
                        val nc = col + dc
                        if (nr !in 0..7 || nc !in 0..7 || (nr + nc) % 2 != 1) continue
                        val near = nr * 8 + nc
                        val target = occupied[near]
                        if (target == null && dr == side) {
                            quiet += Move(piece, near)
                        } else if (target != null && target.side != side) {
                            val lr = row + 2 * dr
                            val lc = col + 2 * dc
                            if (lr in 0..7 && lc in 0..7 && (lr + lc) % 2 == 1) {
                                val landing = lr * 8 + lc
                                if (landing !in occupied) captures += Move(piece, landing, near)
                            }
                        }
                    }
                } else {
                    for ((dr, dc) in directions) {
                        var r = row + dr
                        var c = col + dc
                        while (r in 0..7 && c in 0..7 && r * 8 + c !in occupied) {
                            quiet += Move(piece, r * 8 + c)
                            r += dr
                            c += dc
                        }
                        var enemySquare: Int? = null
                        while (r in 0..7 && c in 0..7) {
                            val square = r * 8 + c
                            val blocker = occupied[square]
                            if (blocker == null) {
                                r += dr
                                c += dc
                                continue
                            }
                            if (blocker.side == side || enemySquare != null) break
                            enemySquare = square
                            r += dr
                            c += dc
                            while (r in 0..7 && c in 0..7 && r * 8 + c !in occupied) {
                                captures += Move(piece, r * 8 + c, enemySquare)
                                r += dr
                                c += dc
                            }
                            break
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
                val options = moves(pieces, side)
                // A side with no legal move has lost; do not pass the turn and
                // continue generating an impossible position.
                if (options.isEmpty()) return pieces
                val move = options.random(random)
                pieces.remove(move.piece)
                move.capturedSquare?.let { captured -> pieces.removeAll { it.square == captured } }
                val row = move.destination / 8
                var movingPiece = Piece(
                    move.destination,
                    side,
                    move.piece.king || (side == 1 && row == 7) || (side == -1 && row == 0)
                )
                pieces += movingPiece

                // A capture is one turn, not one move: finish the same piece's
                // mandatory capture chain before passing the turn to the opponent.
                while (move.capturedSquare != null) {
                    val continuation = moves(pieces, side)
                        .filter { it.piece == movingPiece && it.capturedSquare != null }
                        .randomOrNull(random) ?: break
                    pieces.remove(movingPiece)
                    continuation.capturedSquare?.let { captured ->
                        pieces.removeAll { it.square == captured }
                    }
                    val nextRow = continuation.destination / 8
                    movingPiece = Piece(
                        continuation.destination,
                        side,
                        movingPiece.king || (side == 1 && nextRow == 7) || (side == -1 && nextRow == 0)
                    )
                    pieces += movingPiece
                }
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
