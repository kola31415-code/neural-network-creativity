package com.neurocreate

import androidx.compose.foundation.background
import androidx.compose.foundation.clickable
import androidx.compose.foundation.layout.*
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.material3.*
import androidx.compose.runtime.*
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.unit.dp
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.launch
import kotlinx.coroutines.withContext
import kotlin.math.abs

private data class DraughtMove(val from: Int, val to: Int, val captured: Int = -1)
internal object DraughtsEngine {
    private fun row(s: Int) = s / 4
    private fun col(s: Int) = (s % 4) * 2 + if (row(s) % 2 == 0) 1 else 0
    private fun square(r: Int, c: Int): Int? {
        if (r !in 0..7 || c !in 0..7 || (r + c) % 2 != 1) return null
        return r * 4 + c / 2
    }
    fun initial() = IntArray(32) { i -> when (row(i)) { in 0..2 -> -1; in 5..7 -> 1; else -> 0 } }
    private fun moves(board: IntArray, side: Int): List<DraughtMove> {
        val captures = mutableListOf<DraughtMove>()
        val quiet = mutableListOf<DraughtMove>()
        val dirs = listOf(-1 to -1, -1 to 1, 1 to -1, 1 to 1)
        for (from in board.indices) {
            val p = board[from]
            if (p * side <= 0) continue
            val r = row(from); val c = col(from)
            for ((dr, dc) in dirs) {
                val one = square(r + dr, c + dc) ?: continue
                if (board[one] == 0) {
                    if (abs(p) == 2 || dr == -side) quiet += DraughtMove(from, one)
                } else if (board[one] * side < 0) {
                    val two = square(r + 2 * dr, c + 2 * dc)
                    if (two != null && board[two] == 0) captures += DraughtMove(from, two, one)
                }
            }
        }
        return if (captures.isNotEmpty()) captures else quiet
    }
    private fun allMoves(board: IntArray, side: Int): List<List<DraughtMove>> {
        val first = moves(board, side)
        val captures = first.filter { it.captured >= 0 }
        if (captures.isEmpty()) return first.map { listOf(it) }
        val result = mutableListOf<List<DraughtMove>>()
        fun extend(state: IntArray, from: Int, path: List<DraughtMove>) {
            val next = moves(state, side).filter { it.from == from && it.captured >= 0 }
            if (next.isEmpty()) { result += path; return }
            for (m in next) {
                val copy = state.copyOf()
                copy[m.to] = copy[m.from]; copy[m.from] = 0; copy[m.captured] = 0
                val rr = row(m.to)
                val promoted = abs(copy[m.to]) == 1 && ((side == 1 && rr == 0) || (side == -1 && rr == 7))
                if (promoted) {
                    copy[m.to] = 2 * side
                    result += path + m // In English draughts, crowning ends the turn.
                } else extend(copy, m.to, path + m)
            }
        }
        captures.forEach { m ->
            val copy = board.copyOf()
            copy[m.to] = copy[m.from]; copy[m.from] = 0; copy[m.captured] = 0
            val rr = row(m.to)
            val promoted = abs(copy[m.to]) == 1 && ((side == 1 && rr == 0) || (side == -1 && rr == 7))
            if (promoted) {
                copy[m.to] = 2 * side
                result += listOf(m)
            } else extend(copy, m.to, listOf(m))
        }
        return result
    }
    private fun apply(board: IntArray, line: List<DraughtMove>, side: Int): IntArray {
        val b = board.copyOf()
        for (m in line) {
            b[m.to] = b[m.from]; b[m.from] = 0
            if (m.captured >= 0) b[m.captured] = 0
            val r = row(m.to)
            if (abs(b[m.to]) == 1 && ((side == 1 && r == 0) || (side == -1 && r == 7))) b[m.to] = 2 * side
        }
        return b
    }
    private fun evaluate(b: IntArray): Int = b.sumOf { p -> when (p) { 1 -> 100; -1 -> -100; 2 -> 175; -2 -> -175; else -> 0 } }
    private fun search(b: IntArray, side: Int, depth: Int, alpha0: Int, beta0: Int): Int {
        val options = allMoves(b, side)
        if (depth == 0 || options.isEmpty()) return evaluate(b) + if (options.isEmpty()) -side * 10_000 else 0
        var alpha = alpha0; var beta = beta0
        if (side == 1) {
            var best = Int.MIN_VALUE
            for (line in options) { best = maxOf(best, search(apply(b, line, side), -side, depth - 1, alpha, beta)); alpha = maxOf(alpha, best); if (beta <= alpha) break }
            return best
        } else {
            var best = Int.MAX_VALUE
            for (line in options) { best = minOf(best, search(apply(b, line, side), -side, depth - 1, alpha, beta)); beta = minOf(beta, best); if (beta <= alpha) break }
            return best
        }
    }
    fun legalDestinations(board: IntArray, from: Int): Set<Int> =
        allMoves(board, 1).filter { it.first().from == from }.map { it.last().to }.toSet()
    fun playerMoves(board: IntArray, from: Int, to: Int): IntArray? {
        val line = allMoves(board, 1).firstOrNull { it.first().from == from && it.last().to == to } ?: return null
        return apply(board, line, 1)
    }
    fun aiMove(board: IntArray): IntArray {
        val options = allMoves(board, -1)
        if (options.isEmpty()) return board
        val best = options.minByOrNull { search(apply(board, it, -1), 1, 4, Int.MIN_VALUE + 1, Int.MAX_VALUE) }!!
        return apply(board, best, -1)
    }
    fun winner(board: IntArray): Int? {
        if (board.none { it > 0 } || allMoves(board, 1).isEmpty()) return -1
        if (board.none { it < 0 } || allMoves(board, -1).isEmpty()) return 1
        return null
    }
    fun pieceAt(board: IntArray, r: Int, c: Int): Int {
        val s = square(r, c) ?: return 0
        return board[s]
    }
    fun indexAt(r: Int, c: Int): Int? = square(r, c)
}

@Composable
fun CheckersScreen(modifier: Modifier = Modifier) {
    var board by remember { mutableStateOf(DraughtsEngine.initial()) }
    var selected by remember { mutableIntStateOf(-1) }
    var targets by remember { mutableStateOf(emptySet<Int>()) }
    var thinking by remember { mutableStateOf(false) }
    var result by remember { mutableStateOf<String?>(null) }
    val scope = rememberCoroutineScope()
    fun reset() { board = DraughtsEngine.initial(); selected = -1; targets = emptySet(); thinking = false; result = null }
    Column(modifier.fillMaxSize().padding(12.dp), verticalArrangement = Arrangement.spacedBy(10.dp)) {
        Text("Шашки против ИИ", style = MaterialTheme.typography.headlineSmall)
        Text("Ты играешь светлыми. Обязательное взятие, дамки ходят на одну клетку (английский вариант правил). ИИ ищет ход алгоритмом minimax с alpha-beta.", style = MaterialTheme.typography.bodySmall)
        Text(when { thinking -> "ИИ думает…"; result != null -> result!!; else -> "Твой ход" })
        Column(Modifier.fillMaxWidth().aspectRatio(1f), verticalArrangement = Arrangement.spacedBy(1.dp)) {
            for (r in 0..7) Row(Modifier.weight(1f), horizontalArrangement = Arrangement.spacedBy(1.dp)) {
                for (c in 0..7) {
                    val idx = DraughtsEngine.indexAt(r, c)
                    val piece = DraughtsEngine.pieceAt(board, r, c)
                    val isDark = idx != null
                    val isSelected = idx == selected
                    val isTarget = idx != null && idx in targets
                    Box(
                        Modifier.weight(1f).fillMaxHeight().background(
                            when { isSelected -> Color(0xFF8D7BDB); isTarget -> Color(0xFF4C9B83); isDark -> Color(0xFF6D5B4B); else -> Color(0xFFE5D8C8) }
                        ).clickable(enabled = !thinking && result == null && isDark) {
                            val square = idx ?: return@clickable
                            if (selected >= 0 && square in targets) {
                                val next = DraughtsEngine.playerMoves(board, selected, square)
                                if (next != null) {
                                    board = next; selected = -1; targets = emptySet()
                                    val win = DraughtsEngine.winner(next)
                                    if (win != null) result = if (win == 1) "Ты победил!" else "ИИ победил."
                                    else {
                                        thinking = true
                                        scope.launch {
                                            val response = withContext(Dispatchers.Default) { DraughtsEngine.aiMove(next) }
                                            board = response
                                            thinking = false
                                            val aiWin = DraughtsEngine.winner(response)
                                            if (aiWin != null) result = if (aiWin == 1) "Ты победил!" else "ИИ победил."
                                        }
                                    }
                                }
                            } else if (piece > 0) {
                                selected = square
                                targets = DraughtsEngine.legalDestinations(board, square)
                            } else { selected = -1; targets = emptySet() }
                        },
                        contentAlignment = Alignment.Center
                    ) {
                        if (piece != 0) {
                            Box(
                                Modifier.fillMaxSize(.72f).background(if (piece > 0) Color(0xFFF5F1E8) else Color(0xFF24242A), RoundedCornerShape(50)),
                                contentAlignment = Alignment.Center
                            ) {
                                if (abs(piece) == 2) Text("♛", color = if (piece > 0) Color.Black else Color.White)
                            }
                        }
                    }
                }
            }
        }
        Button(onClick = { reset() }, modifier = Modifier.fillMaxWidth(), enabled = !thinking) { Text("Новая партия") }
    }
}
