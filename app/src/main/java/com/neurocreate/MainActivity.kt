package com.neurocreate

import android.net.Uri
import android.os.Bundle
import androidx.activity.ComponentActivity
import androidx.activity.compose.setContent
import androidx.activity.compose.rememberLauncherForActivityResult
import androidx.activity.result.contract.ActivityResultContracts
import androidx.compose.foundation.Canvas
import androidx.compose.foundation.background
import androidx.compose.foundation.horizontalScroll
import androidx.compose.foundation.layout.*
import androidx.compose.foundation.rememberScrollState
import androidx.compose.foundation.verticalScroll
import androidx.compose.material3.*
import androidx.compose.runtime.*
import androidx.compose.ui.Modifier
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.platform.LocalContext
import androidx.compose.ui.unit.dp
import kotlinx.coroutines.CancellationException
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.Job
import kotlinx.coroutines.currentCoroutineContext
import kotlinx.coroutines.ensureActive
import kotlinx.coroutines.launch
import kotlinx.coroutines.withContext

class MainActivity : ComponentActivity() {
    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        setContent { NeuroCreateApp(::readCsv) }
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
            "В CSV нужны одинаковые числовые строки: 1–256 входных столбцов и 1 целевой"
        }
        require(rows.all { row -> row.all { it.isFinite() } }) { "В CSV обнаружены бесконечные или недопустимые числа" }
        return rows.map { it.dropLast(1).toDoubleArray() to doubleArrayOf(it.last()) }
    }


}

@OptIn(ExperimentalMaterial3Api::class)
@Composable
private fun NeuroCreateApp(importCsv: (Uri) -> List<Pair<DoubleArray, DoubleArray>>) {
    var page by remember { mutableIntStateOf(0) }
    var architecture by remember { mutableStateOf("8,8") }
    var epochsText by remember { mutableStateOf("1000") }
    var rateText by remember { mutableStateOf("0.03") }
    var batchText by remember { mutableStateOf("16") }
    var optimizer by remember { mutableStateOf(Optimizer.ADAM) }
    var activation by remember { mutableStateOf(Activation.RELU) }
    var dataset by remember { mutableStateOf(ExampleData.xor()) }
    var datasetName by remember { mutableStateOf("XOR — пример") }
    var validationDataset by remember { mutableStateOf(emptyList<Pair<DoubleArray, DoubleArray>>()) }
    var calculatorOperation by remember { mutableStateOf(ArithmeticOperation.ADD) }
    var calculatorScale by remember { mutableDoubleStateOf(20.0) }
    var resultScale by remember { mutableDoubleStateOf(1.0) }
    var resultIsCalculator by remember { mutableStateOf(false) }
    var hasIndependentValidation by remember { mutableStateOf(false) }
    var progress by remember { mutableIntStateOf(0) }
    var loss by remember { mutableDoubleStateOf(0.0) }
    var status by remember { mutableStateOf("Готово к обучению") }
    var isTraining by remember { mutableStateOf(false) }
    var history by remember { mutableStateOf(emptyList<TrainingPoint>()) }
    var predictions by remember { mutableStateOf(emptyList<DoubleArray>()) }
    var expectedValues by remember { mutableStateOf(emptyList<DoubleArray>()) }
    var errorMessage by remember { mutableStateOf<String?>(null) }
    var trainedNetwork by remember { mutableStateOf<DenseNetwork?>(null) }
    var continueExistingModel by remember { mutableStateOf(false) }
    var trainingJob by remember { mutableStateOf<Job?>(null) }
    var modelName by remember { mutableStateOf("Моя нейросеть") }
    val context = LocalContext.current
    var savedModels by remember { mutableStateOf(SavedNetworkStore.list(context)) }
    val scope = rememberCoroutineScope()
    val modelExporter = rememberLauncherForActivityResult(ActivityResultContracts.CreateDocument("application/octet-stream")) { uri ->
        val model = trainedNetwork
        if (uri != null && model != null) {
            runCatching {
                context.contentResolver.openOutputStream(uri)?.use(model::writeTo) ?: error("Не удалось создать файл")
            }.onFailure { errorMessage = it.message ?: "Не удалось сохранить модель" }
        }
    }
    val modelImporter = rememberLauncherForActivityResult(ActivityResultContracts.OpenDocument()) { uri ->
        if (uri != null) {
            runCatching {
                val bytes = context.contentResolver.openInputStream(uri)?.use { stream ->
                    val output = java.io.ByteArrayOutputStream()
                    val buffer = ByteArray(8192)
                    var total = 0
                    while (true) {
                        val count = stream.read(buffer)
                        if (count < 0) break
                        total += count
                        require(total <= 64 * 1024 * 1024) { "Файл модели слишком большой (максимум 64 МБ)" }
                        output.write(buffer, 0, count)
                    }
                    output.toByteArray()
                } ?: error("Не удалось открыть файл модели")
                DenseNetwork.readFrom(bytes.inputStream())
            }.onSuccess { model ->
                trainedNetwork = model
                continueExistingModel = true
                architecture = model.config.hiddenLayers.joinToString(",")
                epochsText = model.config.epochs.toString()
                rateText = model.config.learningRate.toString()
                batchText = model.config.batchSize.toString()
                optimizer = model.config.optimizer
                activation = model.config.activation
                status = "Модель импортирована. Можно продолжить обучение на совместимом наборе данных."
                page = 2
            }.onFailure { errorMessage = it.message ?: "Не удалось загрузить модель" }
        }
    }
    val picker = rememberLauncherForActivityResult(ActivityResultContracts.OpenDocument()) { uri ->
        if (uri != null) {
            try {
                val imported = importCsv(uri).shuffled(kotlin.random.Random(42))
                val split = if (imported.size >= 5) (imported.size * 0.8).toInt().coerceIn(1, imported.lastIndex) else imported.size
                dataset = imported.take(split)
                validationDataset = imported.drop(split)
                datasetName = "Импортированный CSV (80/20)"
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
                    listOf(0 to "Создание", 2 to "Результат", 3 to "Чат ИИ", 4 to "Шашки", 5 to "Мои сети").forEachIndexed { index, item ->
                        NavigationBarItem(
                            selected = page == item.first || (item.first == 0 && page == 1),
                            onClick = { page = item.first },
                            icon = { Text(listOf("⚙", "⌁", "✦", "♟", "▦")[index]) },
                            label = { Text(item.second) }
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
                        onValueChange = { architecture = it },
                        label = { Text("Скрытые слои: нейроны через запятую") },
                        supportingText = { Text("Например: 16, 8, 4 — три скрытых слоя") },
                        modifier = Modifier.fillMaxWidth(),
                        singleLine = true
                    )
                    val previewLayers = architecture.split(',').mapNotNull { it.trim().toIntOrNull() }.filter { it in 1..256 }.take(8)
                    val inputNeurons = dataset.firstOrNull()?.first?.size ?: 2
                    val outputNeurons = dataset.firstOrNull()?.second?.size ?: 1
                    NeuralArchitecturePreview(inputNeurons, previewLayers, outputNeurons)
                    val layerCounts = listOf(inputNeurons) + previewLayers + outputNeurons
                    val parameterCountPreview = layerCounts.zipWithNext().sumOf { (a, b) -> a.toLong() * b + b }
                    Text("Слои: ${layerCounts.joinToString(" → ")} · параметров: $parameterCountPreview", style = MaterialTheme.typography.bodySmall)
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
                    OutlinedTextField(
                        value = batchText,
                        onValueChange = { batchText = it.filter(Char::isDigit).take(3) },
                        label = { Text("Размер мини-пакета (batch size)") },
                        supportingText = { Text("Сколько примеров сеть обрабатывает за один шаг") },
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
                        FilterChip(
                            selected = datasetName.startsWith("OR"),
                            onClick = { dataset = ExampleData.or(); validationDataset = emptyList(); datasetName = "OR — логическая задача" },
                            label = { Text("OR") }
                        )
                        FilterChip(
                            selected = datasetName.startsWith("NAND"),
                            onClick = { dataset = ExampleData.nand(); validationDataset = emptyList(); datasetName = "NAND — логическая задача" },
                            label = { Text("NAND") }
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
                    Text("Train Loss: ${"%.6f".format(loss)}")
                    history.lastOrNull()?.let { Text("Validation Loss: ${"%.6f".format(it.validationLoss)} · Validation MAE: ${"%.6f".format(it.validationMae)}") }
                    if (trainedNetwork != null) {
                        Row(verticalAlignment = androidx.compose.ui.Alignment.CenterVertically) {
                            Checkbox(checked = continueExistingModel, onCheckedChange = { continueExistingModel = it })
                            Text("Продолжить обучение загруженной модели")
                        }
                    }
                    Button(
                        enabled = !isTraining,
                        onClick = {
                            val layerTokens = architecture.split(',')
                            val layerSizes = layerTokens.map { it.trim().toIntOrNull() }
                            val epochCount = epochsText.toIntOrNull()
                            val learningRate = rateText.trim().replace(',', '.').toDoubleOrNull()
                            val batchSize = batchText.toIntOrNull()
                            if (layerTokens.size !in 1..8 || layerSizes.any { it == null } ||
                                layerSizes.any { it == null || it !in 1..256 } ||
                                epochCount == null || epochCount !in 1..100_000 ||
                                learningRate == null || !learningRate.isFinite() || learningRate !in 1e-6..1.0 ||
                                batchSize == null || batchSize !in 1..512 ||
                                dataset.isEmpty()
                            ) {
                                errorMessage = "Проверь 1–8 скрытых слоёв (до 256 нейронов в каждом), эпохи (1–100 000), скорость обучения (0.000001–1) и batch size (1–512)."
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
                            hasIndependentValidation = validationDataset.isNotEmpty()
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
                            val config = TrainingConfig(validLayers, epochCount, learningRate, optimizer, activation, batchSize)
                            isTraining = true
                            progress = 0
                            loss = 0.0
                            history = emptyList()
                            errorMessage = null
                            status = "Идёт обучение на устройстве…"
                            val reusableNetwork = if (continueExistingModel) trainedNetwork else null
                            trainingJob = scope.launch {
                                try {
                                    val trained = withContext(Dispatchers.Default) {
                                        val workerContext = currentCoroutineContext()
                                        val network = reusableNetwork?.takeIf { it.inputSize == dataSnapshot.first().first.size && it.outputSize == dataSnapshot.first().second.size && it.config.copy(epochs = epochCount) == config }
                                            ?: DenseNetwork(dataSnapshot.first().first.size, dataSnapshot.first().second.size, config)
                                        val result = network.train(
                                            dataSnapshot.map { it.first },
                                            dataSnapshot.map { it.second },
                                            epochCount,
                                            { epoch, currentLoss ->
                                                launch(Dispatchers.Main) {
                                                    progress = epoch
                                                    loss = currentLoss
                                                }
                                            },
                                            validationSnapshot.map { it.first },
                                            validationSnapshot.map { it.second },
                                            ensureActive = { workerContext.ensureActive() }
                                        )
                                        network to result
                                    }
                                    trainedNetwork = trained.first
                                    val result = trained.second
                                    resultScale = activeScale
                                    resultIsCalculator = calculatorMode
                                    history = result.history
                                    predictions = result.predictions
                                    expectedValues = result.expected
                                    status = "Обучение завершено"
                                    page = 2
                                } catch (e: CancellationException) {
                                    status = "Обучение отменено"
                                } catch (e: Exception) {
                                    errorMessage = e.message ?: "Ошибка обучения"
                                    status = "Обучение остановлено"
                                } finally {
                                    isTraining = false
                                    trainingJob = null
                                }
                            }
                        },
                        modifier = Modifier.fillMaxWidth()
                    ) { Text(if (isTraining) "Обучение…" else "Начать обучение") }
                    if (isTraining) OutlinedButton(onClick = { trainingJob?.cancel() }, modifier = Modifier.fillMaxWidth()) { Text("Остановить обучение") }
                    errorMessage?.let { Text(it, color = MaterialTheme.colorScheme.error) }
                    Text(
                        "Важно: длительное обучение расходует заряд и нагревает телефон. Начинай с небольших наборов данных и архитектур.",
                        style = MaterialTheme.typography.bodySmall,
                        color = Color.LightGray
                    )
                }
                2 -> Column(
                    Modifier.padding(padding).padding(16.dp).verticalScroll(rememberScrollState()),
                    verticalArrangement = Arrangement.spacedBy(12.dp)
                ) {
                    Text("Результаты", style = MaterialTheme.typography.headlineSmall)
                        Row(horizontalArrangement = Arrangement.spacedBy(8.dp)) {
                        OutlinedButton(onClick = { modelExporter.launch("neuro-create.ncrm") }, enabled = trainedNetwork != null, modifier = Modifier.weight(1f)) { Text("Экспорт модели") }
                        OutlinedButton(onClick = { modelImporter.launch(arrayOf("application/octet-stream", "application/*", "*/*")) }, modifier = Modifier.weight(1f)) { Text("Импорт модели") }
                    }
                    if (trainedNetwork != null) {
                        OutlinedTextField(value = modelName, onValueChange = { modelName = it.take(60) }, label = { Text("Название нейросети") }, modifier = Modifier.fillMaxWidth(), singleLine = true)
                        Button(onClick = {
                            runCatching { SavedNetworkStore.save(context, modelName, trainedNetwork!!) }
                                .onSuccess {
                                    savedModels = SavedNetworkStore.list(context)
                                    status = "Модель сохранена в «Мои сети»"
                                    errorMessage = null
                                }
                                .onFailure { errorMessage = it.message ?: "Не удалось сохранить модель" }
                        }, modifier = Modifier.fillMaxWidth()) { Text("Сохранить в мои нейросети") }
                    }
                    errorMessage?.let { Text(it, color = MaterialTheme.colorScheme.error) }
                    if (history.isEmpty()) {
                        Text("Пока нет результатов. Запусти обучение.")
                    } else {
                        Text("Train Loss: ${"%.6f".format(history.last().loss)}")
                        Text("${if (hasIndependentValidation) "Validation Loss" else "Контрольный Loss (тот же набор)"}: ${"%.6f".format(history.last().validationLoss)}")
                        Text("Контрольный MAE: ${"%.6f".format(history.last().validationMae * resultScale)}")
                        Text("График ошибки: фиолетовый — обучение, бирюзовый — проверка")
                        LossChart(history)
                        Text(
                            if (resultIsCalculator) "Проверка на новых примерах (не участвовали в обучении)" else "Предсказания",
                            style = MaterialTheme.typography.titleMedium
                        )
                        if (resultIsCalculator && predictions.isNotEmpty()) {
                            val meanAbsoluteError = predictions.indices.map { index ->
                                kotlin.math.abs(predictions[index][0] - expectedValues[index][0]) * resultScale
                            }.average()
                            Text("Средняя абсолютная ошибка на новых примерах: ${"%.4f".format(meanAbsoluteError)}")
                        }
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
                3 -> CharacterAiScreen(modifier = Modifier.padding(padding))
                4 -> CheckersScreen(modifier = Modifier.padding(padding))
                5 -> SavedModelsScreen(
                    modifier = Modifier.padding(padding),
                    entries = savedModels,
                    onOpen = { entry, model ->
                        trainedNetwork = model
                        modelName = entry.name
                        continueExistingModel = true
                        architecture = model.config.hiddenLayers.joinToString(",")
                        epochsText = model.config.epochs.toString()
                        rateText = model.config.learningRate.toString()
                        batchText = model.config.batchSize.toString()
                        optimizer = model.config.optimizer
                        activation = model.config.activation
                        history = emptyList()
                        predictions = emptyList()
                        expectedValues = emptyList()
                        status = "Загружена модель. Можно экспортировать или продолжить обучение."
                        page = 2
                    },
                    onDelete = { entry ->
                        SavedNetworkStore.delete(context, entry)
                        savedModels = SavedNetworkStore.list(context)
                    }
                )
            }
        }
    }
}

@Composable
private fun NeuralArchitecturePreview(inputCount: Int, hidden: List<Int>, outputCount: Int) {
    val layers = listOf("Вход" to inputCount) + hidden.mapIndexed { index, count -> "Слой ${index + 1}" to count } + ("Выход" to outputCount)
    Card(Modifier.fillMaxWidth(), colors = CardDefaults.cardColors(containerColor = Color(0xFF171B2E))) {
        Column(Modifier.padding(12.dp), verticalArrangement = Arrangement.spacedBy(8.dp)) {
            Text("Схема нейросети", style = MaterialTheme.typography.titleMedium)
            Row(
                Modifier.fillMaxWidth().horizontalScroll(rememberScrollState()),
                horizontalArrangement = Arrangement.spacedBy(10.dp)
            ) {
                layers.forEachIndexed { index, layer ->
                    Column(horizontalAlignment = androidx.compose.ui.Alignment.CenterHorizontally, verticalArrangement = Arrangement.spacedBy(4.dp)) {
                        Text(layer.first, style = MaterialTheme.typography.labelSmall)
                        Text("${layer.second} нейр.", style = MaterialTheme.typography.labelSmall, color = Color(0xFF54D6C7))
                        repeat(minOf(layer.second, 8)) {
                            Box(Modifier.size(16.dp).background(
                                if (index == 0) Color(0xFF54D6C7) else if (index == layers.lastIndex) Color(0xFFFFC66D) else Color(0xFF9B8CFF),
                                androidx.compose.foundation.shape.CircleShape
                            ))
                        }
                        if (layer.second > 8) Text("…", color = Color.LightGray)
                    }
                    if (index < layers.lastIndex) {
                        Text("→", modifier = Modifier.padding(top = 34.dp), color = Color.LightGray)
                    }
                }
            }
            Text("Каждый слой соединён со следующим. Число кружков на схеме ограничено для удобства отображения.", style = MaterialTheme.typography.bodySmall, color = Color.LightGray)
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
        val minLoss = minOf(points.minOf { it.loss }, points.minOf { it.validationLoss })
        val maxLoss = maxOf(points.maxOf { it.loss }, points.maxOf { it.validationLoss }).coerceAtLeast(minLoss + 1e-9)
        val range = (maxLoss - minLoss).coerceAtLeast(1e-9)
        fun makePath(value: (TrainingPoint) -> Double): androidx.compose.ui.graphics.Path {
            val path = androidx.compose.ui.graphics.Path()
            points.forEachIndexed { index, point ->
                val x = size.width * index / (points.size - 1)
                val y = size.height * (1.0 - (value(point) - minLoss) / range)
                if (index == 0) path.moveTo(x, y.toFloat()) else path.lineTo(x, y.toFloat())
            }
            return path
        }
        drawPath(makePath { it.loss }, Color(0xFF9B8CFF), style = androidx.compose.ui.graphics.drawscope.Stroke(width = 3.dp.toPx()))
        drawPath(makePath { it.validationLoss }, Color(0xFF54D6C7), style = androidx.compose.ui.graphics.drawscope.Stroke(width = 3.dp.toPx()))
    }
}
