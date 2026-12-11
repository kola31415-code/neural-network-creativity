package com.neurocreate

import android.net.Uri
import android.os.Bundle
import android.provider.OpenableColumns
import java.io.File
import java.io.FileOutputStream
import androidx.activity.ComponentActivity
import androidx.activity.compose.setContent
import androidx.activity.compose.rememberLauncherForActivityResult
import androidx.activity.result.contract.ActivityResultContracts
import androidx.compose.foundation.Canvas
import androidx.compose.foundation.layout.*
import androidx.compose.foundation.rememberScrollState
import androidx.compose.foundation.verticalScroll
import androidx.compose.material3.*
import androidx.compose.runtime.*
import androidx.compose.ui.Modifier
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.unit.dp
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.launch
import kotlinx.coroutines.withContext

class MainActivity : ComponentActivity() {
    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        setContent { NeuroCreateApp(::readCsv, ::importModel) }
    }

    private fun readCsv(uri: Uri): List<Pair<DoubleArray, DoubleArray>> {
        val content = contentResolver.openInputStream(uri)?.bufferedReader()?.use { reader ->
            val output = StringBuilder()
            val buffer = CharArray(8192)
            while (true) {
                val count = reader.read(buffer)
                if (count < 0) break
                require(output.length + count <= 5_000_000) { "Файл слишком большой (максимум 5 МБ)" }
                output.append(buffer, 0, count)
            }
            output.toString()
        } ?: error("Не удалось открыть файл")
        val rows = content.removePrefix("\uFEFF").lineSequence()
            .filter { it.isNotBlank() }
            .take(100_001)
            .map { line ->
                line.trim().split(',', ';', '\t').map { cell ->
                    cell.trim().toDoubleOrNull()
                        ?: error("CSV содержит нечисловое значение: $cell")
                }
            }.toList()
        require(rows.isNotEmpty()) { "Файл пуст" }
        require(rows.size <= 20_000) { "Слишком много строк (максимум 20 000)" }
        val width = rows.first().size
        require(width in 2..257 && rows.all { it.size == width }) {
            "В CSV нужны одинаковые числовые строки: 1–256 входных столбцов и 1 целевая"
        }
        require(rows.all { row -> row.all { it.isFinite() } }) { "В CSV обнаружены бесконечные или недопустимые числа" }
        return rows.map { it.dropLast(1).toDoubleArray() to doubleArrayOf(it.last()) }
    }

    private fun importModel(uri: Uri): String {
        val displayName = contentResolver.query(
            uri,
            arrayOf(OpenableColumns.DISPLAY_NAME),
            null,
            null,
            null
        )?.use { cursor ->
            if (cursor.moveToFirst()) cursor.getString(0) else null
        }.orEmpty()
        require(displayName.endsWith(".gguf", ignoreCase = true)) {
            "Выбери файл языковой модели с расширением .gguf"
        }

        val modelDirectory = File(filesDir, "models")
        check(modelDirectory.isDirectory || modelDirectory.mkdirs()) {
            "Не удалось создать внутреннее хранилище моделей"
        }
        val target = File(modelDirectory, "current.gguf")
        val temporary = File.createTempFile("model-import-", ".tmp", modelDirectory)
        var backup: File? = null

        try {
            val availableAtStart = modelDirectory.usableSpace
            var copiedBytes = 0L
            val input = contentResolver.openInputStream(uri) ?: error("Не удалось открыть файл модели")
            input.use { source ->
                FileOutputStream(temporary).use { output ->
                    val buffer = ByteArray(64 * 1024)
                    while (true) {
                        val count = source.read(buffer)
                        if (count < 0) break
                        copiedBytes += count
                        require(copiedBytes <= MAX_GGUF_MODEL_BYTES) {
                            "Модель слишком большая. Максимальный размер импорта — 2 ГБ."
                        }
                        require(availableAtStart <= 0L || copiedBytes <= availableAtStart) {
                            "Недостаточно свободного места для импорта модели."
                        }
                        output.write(buffer, 0, count)
                    }
                    output.fd.sync()
                }
            }
            require(copiedBytes > 0L && temporary.length() == copiedBytes) {
                "Файл модели пуст или скопирован не полностью."
            }

            // Keep the previous model until the new file has been copied and verified.
            if (target.exists()) {
                backup = File(modelDirectory, "previous-${System.nanoTime()}.gguf")
                check(target.renameTo(backup)) { "Не удалось сохранить предыдущую модель." }
            }
            if (!temporary.renameTo(target)) {
                backup?.let { previous ->
                    check(previous.renameTo(target)) { "Новая модель не сохранена; предыдущая осталась в резервной копии." }
                    backup = null
                }
                error("Не удалось завершить сохранение новой модели.")
            }
            backup?.delete()
            return target.absolutePath
        } catch (error: Exception) {
            temporary.delete()
            if (backup?.exists() == true && !target.exists()) {
                backup.renameTo(target)
            }
            throw error
        }
    }

    private companion object {
        const val MAX_GGUF_MODEL_BYTES = 2L * 1024L * 1024L * 1024L
    }
}

@OptIn(ExperimentalMaterial3Api::class)
@Composable
private fun NeuroCreateApp(
    importCsv: (Uri) -> List<Pair<DoubleArray, DoubleArray>>,
    importModel: (Uri) -> String
) {
    var page by remember { mutableIntStateOf(0) }
    var architecture by remember { mutableStateOf("8,8") }
    var epochsText by remember { mutableStateOf("1000") }
    var rateText by remember { mutableStateOf("0.03") }
    var optimizer by remember { mutableStateOf(Optimizer.ADAM) }
    var activation by remember { mutableStateOf(Activation.RELU) }
    var dataset by remember { mutableStateOf(ExampleData.xor()) }
    var datasetName by remember { mutableStateOf("XOR — пример") }
    var validationDataset by remember { mutableStateOf(emptyList<Pair<DoubleArray, DoubleArray>>()) }
    var calculatorOperation by remember { mutableStateOf(ArithmeticOperation.ADD) }
    var calculatorScale by remember { mutableDoubleStateOf(20.0) }
    var resultScale by remember { mutableDoubleStateOf(1.0) }
    var resultIsCalculator by remember { mutableStateOf(false) }
    var progress by remember { mutableIntStateOf(0) }
    var loss by remember { mutableDoubleStateOf(0.0) }
    var status by remember { mutableStateOf("Готово к обучению") }
    var isTraining by remember { mutableStateOf(false) }
    var history by remember { mutableStateOf(emptyList<TrainingPoint>()) }
    var predictions by remember { mutableStateOf(emptyList<DoubleArray>()) }
    var expectedValues by remember { mutableStateOf(emptyList<DoubleArray>()) }
    var errorMessage by remember { mutableStateOf<String?>(null) }
    val scope = rememberCoroutineScope()
    val picker = rememberLauncherForActivityResult(ActivityResultContracts.OpenDocument()) { uri ->
        if (uri != null) {
            try {
                dataset = importCsv(uri)
                datasetName = "Импортированный CSV"
                validationDataset = emptyList()
                resultIsCalculator = false
                status = "Загружено примеров: ${dataset.size}"
                errorMessage = null
            } catch (e: Exception) {
                errorMessage = e.message ?: "Не удалось прочитать CSV"
            }
        }
    }

    MaterialTheme(colorScheme = darkColorScheme(
        primary = Color(0xFF9B8CFF),
        secondary = Color(0xFF54D6C7),
        background = Color(0xFF0D1020),
        surface = Color(0xFF171B2E)
    )) {
        Scaffold(
            topBar = {
                TopAppBar(
                    title = { Text("Нейро Криэйт") },
                    colors = TopAppBarDefaults.topAppBarColors(containerColor = Color(0xFF101426))
                )
            },
            bottomBar = {
                NavigationBar {
                    listOf("Конструктор", "Обучение", "Результат", "Чат ИИ").forEachIndexed { index, label ->
                        NavigationBarItem(
                            selected = page == index,
                            onClick = { page = index },
                            icon = { Text(listOf("⚙", "▶", "⌁", "✦")[index]) },
                            label = { Text(label) }
                        )
                    }
                }
            },
            containerColor = Color(0xFF0D1020)
        ) { padding ->
            when (page) {
                0 -> Column(
                    Modifier.padding(padding).padding(16.dp).verticalScroll(rememberScrollState()),
                    verticalArrangement = Arrangement.spacedBy(14.dp)
                ) {
                    Text("Создай свою нейросеть", style = MaterialTheme.typography.headlineSmall)
                    Text("Архитектура: многослойный перцептрон (MLP)")
                    OutlinedTextField(
                        value = architecture,
                        onValueChange = { architecture = it.filter { ch -> ch.isDigit() || ch == ',' || ch.isWhitespace() }.take(40) },
                        label = { Text("Слои сети") },
                        supportingText = { Text("Каждое число — отдельный скрытый слой; пример: 16, 8, 4") },
                        modifier = Modifier.fillMaxWidth(),
                        singleLine = true
                    )
                    Row(horizontalArrangement = Arrangement.spacedBy(8.dp)) {
                        OutlinedButton(
                            enabled = architecture.split(',').size < 8,
                            onClick = { architecture = architecture.trim().trimEnd(',') + ", 8" },
                            modifier = Modifier.weight(1f)
                        ) { Text("＋ Добавить слой") }
                        OutlinedButton(
                            enabled = architecture.split(',').size > 1,
                            onClick = { architecture = architecture.split(',').dropLast(1).joinToString(",").trim() },
                            modifier = Modifier.weight(1f)
                        ) { Text("− Удалить слой") }
                    }
                    OutlinedTextField(
                        value = epochsText,
                        onValueChange = { epochsText = it.filter(Char::isDigit).take(6) },
                        label = { Text("Эпохи (по умолчанию 1000)") },
                        modifier = Modifier.fillMaxWidth(),
                        singleLine = true
                    )
                    OutlinedTextField(
                        value = rateText,
                        onValueChange = { rateText = it },
                        label = { Text("Скорость обучения") },
                        modifier = Modifier.fillMaxWidth(),
                        singleLine = true
                    )
                    EnumDropdown("Метод обучения", optimizer, Optimizer.entries) { optimizer = it }
                    EnumDropdown("Функция активации", activation, Activation.entries) { activation = it }
                    HorizontalDivider()
                    Text("Обучающие данные", style = MaterialTheme.typography.titleMedium)
                    Text("Выбранный набор: $datasetName")
                    Row(horizontalArrangement = Arrangement.spacedBy(8.dp)) {
                        FilterChip(
                            selected = datasetName.startsWith("XOR"),
                            onClick = { dataset = ExampleData.xor(); validationDataset = emptyList(); datasetName = "XOR — логическая задача" },
                            label = { Text("XOR") }
                        )
                        FilterChip(
                            selected = datasetName.startsWith("AND"),
                            onClick = { dataset = ExampleData.and(); validationDataset = emptyList(); datasetName = "AND — логическая задача" },
                            label = { Text("AND") }
                        )
                    }
                    FilterChip(
                        selected = datasetName.startsWith("Шашки"),
                        onClick = {
                            val generated = CheckersData.generate()
                            dataset = generated.training
                            validationDataset = generated.validation
                            calculatorScale = generated.outputScale
                            datasetName = "Шашки — оценка позиции"
                            status = "Создано 600 обучающих и 120 проверочных позиций"
                            resultIsCalculator = false
                        },
                        label = { Text("Шашки") }
                    )
                    Text("Режим шашек обучает сеть оценивать материальное преимущество по расположению фигур. Это пока оценщик позиции, а не полноценный игровой соперник.")
                    Text("Калькулятор: выбери арифметическую операцию")
                    EnumDropdown("Операция", calculatorOperation, ArithmeticOperation.entries) { calculatorOperation = it }
                    OutlinedButton(
                        onClick = {
                            val generated = ExampleData.calculator(calculatorOperation)
                            dataset = generated.training
                            validationDataset = generated.validation
                            calculatorScale = generated.outputScale
                            datasetName = "Калькулятор — ${calculatorOperation.name.lowercase()}"
                            status = "Создано 512 обучающих и 64 проверочных примера"
                            resultIsCalculator = true
                        },
                        modifier = Modifier.fillMaxWidth()
                    ) { Text("Создать данные калькулятора") }
                    OutlinedButton(
                        onClick = { picker.launch(arrayOf("text/*", "text/csv", "application/vnd.ms-excel")) },
                        modifier = Modifier.fillMaxWidth()
                    ) { Text("Импортировать CSV") }
                    Text(
                        "Формат CSV: числовые столбцы без заголовка; последний столбец — цель. До 20 000 строк и 256 входных признаков. Кавычки и текстовые поля не поддерживаются.",
                        style = MaterialTheme.typography.bodySmall,
                        color = Color.LightGray
                    )
                    Button(onClick = { page = 1 }, modifier = Modifier.fillMaxWidth()) {
                        Text("Перейти к обучению")
                    }
                    Text(
                        "Офлайн-режим: данные не отправляются в сеть. Приложение не запрашивает доступ к интернету.",
                        color = Color(0xFF54D6C7),
                        style = MaterialTheme.typography.bodySmall
                    )
                }
                1 -> Column(
                    Modifier.padding(padding).padding(16.dp).verticalScroll(rememberScrollState()),
                    verticalArrangement = Arrangement.spacedBy(16.dp)
                ) {
                    Text("Обучение", style = MaterialTheme.typography.headlineSmall)
                    Text(status)
                    val totalEpochs = (epochsText.toIntOrNull() ?: 1000).coerceAtLeast(1)
                    LinearProgressIndicator(
                        progress = { (progress.toFloat() / totalEpochs).coerceIn(0f, 1f) },
                        modifier = Modifier.fillMaxWidth()
                    )
                    Text("Эпоха: $progress / $totalEpochs")
                    Text("Loss: ${"%.6f".format(loss)}")
                    Button(
                        enabled = !isTraining,
                        onClick = {
                            val layerTokens = architecture.split(',')
                            val layerSizes = layerTokens.map { it.trim().toIntOrNull() }
                            val epochCount = epochsText.toIntOrNull()
                            val learningRate = rateText.trim().replace(',', '.').toDoubleOrNull()
                            if (layerTokens.size !in 1..8 || layerSizes.any { it == null } ||
                                layerSizes.any { it == null || it !in 1..256 } ||
                                epochCount == null || epochCount !in 1..100_000 ||
                                learningRate == null || !learningRate.isFinite() || learningRate !in 1e-6..1.0 ||
                                dataset.isEmpty()
                            ) {
                                errorMessage = "Проверь 1–8 скрытых слоёв (до 256 нейронов в каждом), эпохи (1–100 000) и скорость обучения (0.000001–1)."
                                return@Button
                            }
                            val validLayers = layerSizes.filterNotNull()
                            if (dataset.any {
                                    it.first.size != dataset.first().first.size ||
                                        it.second.size != dataset.first().second.size ||
                                        it.first.any { value -> !value.isFinite() } ||
                                        it.second.any { value -> !value.isFinite() }
                                }) {
                                errorMessage = "Размерность или значения примеров в наборе данных некорректны."
                                return@Button
                            }
                            val dataSnapshot = dataset.toList()
                            val validationSnapshot = if (validationDataset.isEmpty()) dataSnapshot else validationDataset.toList()
                            val inputCount = dataSnapshot.first().first.size
                            val outputCount = dataSnapshot.first().second.size
                            val layerShape = listOf(inputCount.toLong()) + layerSizes.filterNotNull().map { it.toLong() } + outputCount.toLong()
                            val parameterCount = layerShape.zipWithNext().sumOf { (a, b) -> a * b + b }
                            val estimatedWork = epochCount.toLong() * dataSnapshot.size * parameterCount
                            if (dataSnapshot.size > 20_000 || validationSnapshot.size > 5_000 ||
                                inputCount !in 1..256 || outputCount !in 1..32 ||
                                parameterCount > 500_000 || estimatedWork > 250_000_000L
                            ) {
                                errorMessage = "Слишком большая задача для безопасного запуска на телефоне. Уменьши число примеров, слоёв или эпох."
                                return@Button
                            }
                            val activeScale = if (datasetName.startsWith("Калькулятор")) calculatorScale else 1.0
                            val calculatorMode = datasetName.startsWith("Калькулятор")
                            val config = TrainingConfig(validLayers, epochCount, learningRate, optimizer, activation)
                            isTraining = true
                            progress = 0
                            loss = 0.0
                            history = emptyList()
                            errorMessage = null
                            status = "Идёт обучение на устройстве…"
                            scope.launch {
                                try {
                                    val result = withContext(Dispatchers.Default) {
                                        val network = DenseNetwork(
                                            dataSnapshot.first().first.size,
                                            dataSnapshot.first().second.size,
                                            config
                                        )
                                        network.train(
                                            dataSnapshot.map { it.first },
                                            dataSnapshot.map { it.second },
                                            epochCount,
                                            { epoch, currentLoss ->
                                                scope.launch {
                                                    progress = epoch
                                                    loss = currentLoss
                                                }
                                            },
                                            validationSnapshot.map { it.first },
                                            validationSnapshot.map { it.second }
                                        )
                                    }
                                    history = result.history
                                    predictions = result.predictions.map { row -> if (calculatorMode) doubleArrayOf(row[0] * activeScale) else row }
                                    expectedValues = result.expected.map { row -> if (calculatorMode) doubleArrayOf(row[0] * activeScale) else row }
                                    resultScale = if (calculatorMode) activeScale else 1.0
                                    status = "Обучение завершено"
                                    page = 2
                                } catch (e: Exception) {
                                    errorMessage = e.message ?: "Ошибка обучения"
                                    status = "Обучение не завершено"
                                } finally {
                                    isTraining = false
                                }
                            }
                        },
                        modifier = Modifier.fillMaxWidth()
                    ) { Text(if (isTraining) "Обучение…" else "Начать обучение") }
                    errorMessage?.let { Text(it, color = MaterialTheme.colorScheme.error) }
                }
                2 -> Column(
                    Modifier.padding(padding).padding(16.dp).verticalScroll(rememberScrollState()),
                    verticalArrangement = Arrangement.spacedBy(12.dp)
                ) {
                    Text("Результаты", style = MaterialTheme.typography.headlineSmall)
                    if (history.isNotEmpty()) {
                        Text("Последний Loss: ${"%.6f".format(history.last().loss)}")
                        LossChart(history)
                        Text("История обучения: ${history.size} точек")
                    }
                    if (predictions.isNotEmpty()) {
                        val meanAbsoluteError = predictions.zip(expectedValues).flatMap { (a, b) ->
                            a.indices.map { kotlin.math.abs(a[it] - b[it]) }
                        }.average()
                        Text("Средняя абсолютная ошибка: ${"%.4f".format(meanAbsoluteError)}")
                        predictions.take(12).forEachIndexed { index, output ->
                            val predicted = output.firstOrNull()?.times(resultScale) ?: 0.0
                            val expected = expectedValues.getOrNull(index)?.firstOrNull()?.times(resultScale)
                            Text(
                                if (expected != null) "${index + 1}. Правильный ответ: ${"%.3f".format(expected)} · сеть: ${"%.3f".format(predicted)}"
                                else "${index + 1}. Выход сети: ${"%.4f".format(predicted)}"
                            )
                        }
                    }
                }
                3 -> LocalChatScreen(
                    importModel = importModel,
                    modifier = Modifier.padding(padding)
                )
            }
        }
    }
}

@OptIn(ExperimentalMaterial3Api::class)
@Composable
private fun <T : Enum<T>> EnumDropdown(
    label: String,
    selected: T,
    options: List<T>,
    onSelect: (T) -> Unit
) {
    var expanded by remember { mutableStateOf(false) }
    ExposedDropdownMenuBox(expanded = expanded, onExpandedChange = { expanded = it }) {
        OutlinedTextField(
            value = selected.name,
            onValueChange = {},
            readOnly = true,
            label = { Text(label) },
            modifier = Modifier.menuAnchor().fillMaxWidth()
        )
        ExposedDropdownMenu(expanded = expanded, onDismissRequest = { expanded = false }) {
            options.forEach { option ->
                DropdownMenuItem(
                    text = { Text(option.name) },
                    onClick = { onSelect(option); expanded = false }
                )
            }
        }
    }
}

@Composable
private fun LossChart(points: List<TrainingPoint>) {
    Canvas(Modifier.fillMaxWidth().height(180.dp)) {
        if (points.size < 2) return@Canvas
        val maxLoss = points.maxOf { it.loss }.coerceAtLeast(1e-9)
        val minLoss = points.minOf { it.loss }
        val range = (maxLoss - minLoss).coerceAtLeast(1e-9)
        val path = androidx.compose.ui.graphics.Path()
        points.forEachIndexed { index, point ->
            val x = size.width * index / (points.size - 1)
            val y = size.height * (1.0 - (point.loss - minLoss) / range)
            if (index == 0) path.moveTo(x, y.toFloat()) else path.lineTo(x, y.toFloat())
        }
        drawPath(path, Color(0xFF9B8CFF), style = androidx.compose.ui.graphics.drawscope.Stroke(width = 3.dp.toPx()))
    }
}
