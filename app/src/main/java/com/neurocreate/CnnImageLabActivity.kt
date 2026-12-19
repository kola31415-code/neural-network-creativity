package com.neurocreate

import android.graphics.Bitmap
import android.graphics.BitmapFactory
import android.graphics.Canvas
import android.graphics.Matrix
import android.graphics.Paint
import android.graphics.Rect
import android.graphics.RectF
import android.graphics.BitmapRegionDecoder
import android.media.ExifInterface
import android.net.Uri
import android.os.Bundle
import android.os.Build
import android.os.PowerManager
import androidx.activity.ComponentActivity
import androidx.activity.compose.rememberLauncherForActivityResult
import androidx.activity.compose.setContent
import androidx.activity.result.contract.ActivityResultContracts
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.fillMaxSize
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.lazy.LazyColumn
import androidx.compose.foundation.lazy.items
import androidx.compose.material3.Button
import androidx.compose.material3.Card
import androidx.compose.material3.LinearProgressIndicator
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.OutlinedButton
import androidx.compose.material3.OutlinedTextField
import androidx.compose.material3.Scaffold
import androidx.compose.material3.Text
import androidx.compose.material3.TopAppBar
import androidx.compose.material3.darkColorScheme
import androidx.compose.runtime.Composable
import androidx.compose.runtime.LaunchedEffect
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableIntStateOf
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.remember
import androidx.compose.runtime.rememberCoroutineScope
import androidx.compose.runtime.setValue
import androidx.compose.ui.Modifier
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.platform.LocalContext
import androidx.compose.ui.unit.dp
import kotlinx.coroutines.CancellationException
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.currentCoroutineContext
import kotlinx.coroutines.isActive
import kotlinx.coroutines.launch
import kotlinx.coroutines.withContext
import java.io.File
import java.util.concurrent.atomic.AtomicBoolean
import java.io.InputStream
import kotlin.math.max

class CnnImageLabActivity : ComponentActivity() {
    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        setContent { CnnImageLab(File(filesDir, "neuro_models/cnn")) }
    }
}

private data class LabeledImage(val label: String, val views: List<DoubleArray>)

@OptIn(androidx.compose.material3.ExperimentalMaterial3Api::class)
@Composable
internal fun CnnImageLab(directory: File, onBackToRnn: (() -> Unit)? = null) {
    val context = LocalContext.current
    val powerManager = remember(context) {
        context.getSystemService(android.content.Context.POWER_SERVICE) as? PowerManager
    }
    val scope = rememberCoroutineScope()
    var label by remember { mutableStateOf("Класс 1") }
    var samples by remember { mutableStateOf(emptyList<LabeledImage>()) }
    var savedFiles by remember { mutableStateOf(emptyList<File>()) }
    var activeModel by remember { mutableStateOf<ConvolutionalClassifier?>(null) }
    var activeLabels by remember { mutableStateOf(emptyList<String>()) }
    var training by remember { mutableStateOf(false) }
    val stopSignal = remember { AtomicBoolean(false) }
    var progress by remember { mutableIntStateOf(0) }
    var totalEpochs by remember { mutableIntStateOf(0) }
    var loss by remember { mutableStateOf(0.0) }
    var accuracy by remember { mutableStateOf(0.0) }
    var validationAccuracy by remember { mutableStateOf(0.0) }
    var status by remember { mutableStateOf("Добавь фотографии и укажи для каждой название класса.") }
    var error by remember { mutableStateOf<String?>(null) }

    fun refreshFiles() {
        savedFiles = directory.listFiles()?.filter { it.isFile && it.extension == "nccn" }?.sortedByDescending { it.lastModified() } ?: emptyList()
    }

    LaunchedEffect(Unit) {
        withContext(Dispatchers.IO) {
            if (!directory.exists()) directory.mkdirs()
        }
        refreshFiles()
    }

    val addPhoto = rememberLauncherForActivityResult(ActivityResultContracts.OpenDocument()) { uri ->
        if (uri != null) {
            scope.launch {
                try {
                    require(label.isNotBlank()) { "Сначала укажи название класса." }
                    require(samples.size < 200) { "Пока действует лимит 200 фотографий на набор." }
                    val views = readImageViews(context, uri)
                    samples = samples + LabeledImage(label.trim().take(40), views)
                    status = "Фотография добавлена: ${views.size} представления (общий вид и фрагменты) в класс «${label.trim()}»."
                    error = null
                } catch (e: Exception) {
                    error = e.message ?: "Не удалось добавить фотографию."
                }
            }
        }
    }

    val classifyPhoto = rememberLauncherForActivityResult(ActivityResultContracts.OpenDocument()) { uri ->
        if (uri != null) {
            scope.launch {
                try {
                    val model = activeModel ?: kotlin.error("Сначала загрузи или обучи модель.")
                    val views = readImageViews(context, uri)
                    val predicted = withContext(Dispatchers.Default) {
                        model.predictViews(views.map { CnnImage(it) })
                    }
                    status = "Результат: ${activeLabels.getOrNull(predicted) ?: "Класс $predicted"} (класс ${predicted + 1})."
                    error = null
                } catch (e: Exception) {
                    error = e.message ?: "Не удалось распознать изображение."
                }
            }
        }
    }

    MaterialTheme(colorScheme = darkColorScheme(
        primary = Color(0xFFFFFFFF), secondary = Color(0xFFBDBDBD),
        background = Color(0xFF000000), surface = Color(0xFF171717)
    )) {
        Scaffold(
            topBar = { if (onBackToRnn == null) TopAppBar(title = { Text("Обучение изображений") }) }
        ) { padding ->
            LazyColumn(
                modifier = Modifier.fillMaxSize().padding(padding).padding(16.dp),
                verticalArrangement = Arrangement.spacedBy(12.dp)
            ) {
                item {
                    Text("Локальная свёрточная нейросеть", style = MaterialTheme.typography.headlineSmall)
                    if (onBackToRnn != null) {
                        OutlinedButton(onClick = onBackToRnn, modifier = Modifier.fillMaxWidth()) {
                            Text("Вернуться к текстовой модели")
                        }
                    }
                    Text("Фото до 4096×4096 пикселей. CNN анализирует общий вид и, если доступно декодирование фрагментов, четыре части оригинала. Каждое представление приводится к 32×32 в оттенках серого. Поддерживаемые форматы зависят от Android и декодера устройства. Обработка полностью офлайн.")
                    OutlinedTextField(
                        value = label,
                        onValueChange = { label = it.take(40) },
                        label = { Text("Название класса для следующей фотографии") },
                        modifier = Modifier.fillMaxWidth(),
                        singleLine = true
                    )
                    Button(
                        onClick = { addPhoto.launch(arrayOf("image/*")) },
                        enabled = !training && samples.size < 200,
                        modifier = Modifier.fillMaxWidth()
                    ) { Text("＋ Добавить фотографию из галереи") }
                    Text("Фотографий в наборе: ${samples.size} · классов: ${samples.map { it.label }.distinct().size}")
                    OutlinedButton(
                        onClick = {
                            val classes = samples.map { it.label }.distinct().sorted()
                            if (classes.size < 2 || classes.size > 128) {
                                error = "Нужно от 2 до 128 разных классов."
                                return@OutlinedButton
                            }
                            val snapshot = samples.toList()
                            val perClass = snapshot.groupBy { it.label }.values.map { it.shuffled() }
                            if (perClass.any { it.size < 3 }) {
                                error = "Добавь минимум три фотографии на каждый класс: две для обучения и одну для проверки."
                                return@OutlinedButton
                            }
                            val trainingSamples = perClass.flatMap { it.dropLast(1) }
                            val validationSamples = perClass.map { it.last() }
                            val trainingViewCount = trainingSamples.sumOf { it.views.size.toLong() }
                            val workPerImage = 8L * 30 * 30 * 3 * 3 + 8L * 15 * 15 * classes.size
                            val plannedEpochs = minOf(300, (200_000_000L / (trainingViewCount * workPerImage)).toInt())
                            if (plannedEpochs < 1) {
                                error = "Набор слишком велик для безопасного запуска на телефоне."
                                return@OutlinedButton
                            }
                            stopSignal.set(false)
                            training = true
                            progress = 0
                            totalEpochs = plannedEpochs
                            loss = 0.0
                            accuracy = 0.0
                            validationAccuracy = 0.0
                            error = null
                            status = "Обучение CNN на устройстве…"
                            scope.launch {
                                val trainingContext = currentCoroutineContext()
                                try {
                                    val model = withContext(Dispatchers.Default) {
                                        val indices = classes.withIndex().associate { it.value to it.index }
                                        val config = CnnConfig(
                                            imageWidth = 32, imageHeight = 32, inputChannels = 1,
                                            filters = 8, kernelSize = 3, poolSize = 2,
                                            classes = classes.size, learningRate = 0.01
                                        )
                                        val network = ConvolutionalClassifier(config)
                                        val trainingThreadId = android.os.Process.myTid()
                                        val previousThreadPriority = android.os.Process.getThreadPriority(trainingThreadId)
                                        try {
                                            android.os.Process.setThreadPriority(android.os.Process.THREAD_PRIORITY_BACKGROUND)
                                            val history = network.train(
                                            training = trainingSamples.flatMap { sample -> sample.views.map { CnnImage(it, indices.getValue(sample.label)) } },
                                            validation = validationSamples.flatMap { sample -> sample.views.map { CnnImage(it, indices.getValue(sample.label)) } },
                                            epochs = plannedEpochs,
                                            shouldStop = { stopSignal.get() || !trainingContext.isActive },
                                            onProgress = { point ->
                                                scope.launch {
                                                    progress = point.epoch
                                                    loss = point.loss
                                                    accuracy = point.accuracyPercent
                                                    validationAccuracy = point.validationAccuracyPercent
                                                }
                                            },
                                            cooldownMillis = {
                                                if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.Q) {
                                                    when (powerManager?.currentThermalStatus) {
                                                        PowerManager.THERMAL_STATUS_MODERATE -> 20L
                                                        PowerManager.THERMAL_STATUS_SEVERE -> 60L
                                                        PowerManager.THERMAL_STATUS_CRITICAL -> 120L
                                                        PowerManager.THERMAL_STATUS_EMERGENCY,
                                                        PowerManager.THERMAL_STATUS_SHUTDOWN -> 250L
                                                        else -> 0L
                                                    }
                                                } else 0L
                                            }
                                        )
                                            require(history.isNotEmpty()) { "Обучение остановлено до первой эпохи; модель не сохранена." }
                                        } finally {
                                            android.os.Process.setThreadPriority(previousThreadPriority)
                                        }
                                        network
                                    }
                                    val file = withContext(Dispatchers.IO) {
                                        if (!directory.exists() && !directory.mkdirs()) kotlin.error("Не удалось создать папку моделей.")
                                        val target = File.createTempFile("cnn-model-", ".nccn", directory)
                                        model.save(target)
                                        val labelsTarget = File(target.absolutePath + ".labels")
                                        val labelsTemp = File.createTempFile("cnn-labels-", ".tmp", directory)
                                        try {
                                            labelsTemp.writeText(classes.joinToString("\n"))
                                            try {
                                                java.nio.file.Files.move(labelsTemp.toPath(), labelsTarget.toPath(),
                                                    java.nio.file.StandardCopyOption.ATOMIC_MOVE,
                                                    java.nio.file.StandardCopyOption.REPLACE_EXISTING)
                                            } catch (_: java.nio.file.AtomicMoveNotSupportedException) {
                                                java.nio.file.Files.move(labelsTemp.toPath(), labelsTarget.toPath(),
                                                    java.nio.file.StandardCopyOption.REPLACE_EXISTING)
                                            }
                                        } finally {
                                            if (labelsTemp.exists()) labelsTemp.delete()
                                        }
                                        target
                                    }
                                    activeModel = model
                                    activeLabels = classes
                                    refreshFiles()
                                    status = if (stopSignal.get()) "Обучение остановлено. Частичная модель сохранена: ${file.name}" else "Обучение завершено. Модель сохранена: ${file.name}"
                                } catch (e: CancellationException) {
                                    throw e
                                } catch (e: Exception) {
                                    error = e.message ?: "Ошибка обучения CNN."
                                    status = "Обучение не завершено."
                                } finally {
                                    training = false
                                }
                            }
                        },
                        enabled = !training && samples.isNotEmpty(),
                        modifier = Modifier.fillMaxWidth()
                    ) { Text(if (training) "Обучение…" else "Обучить CNN (до $totalEpochs эпох)") }
                    if (training) {
                        LinearProgressIndicator(modifier = Modifier.fillMaxWidth())
                        Text("Эпоха: $progress / $totalEpochs · Loss: ${"%.5f".format(loss)} · Обучение: ${"%.1f".format(accuracy)}% · Проверка (последний замер): ${"%.1f".format(validationAccuracy)}%")
                        OutlinedButton(onClick = { stopSignal.set(true) }, modifier = Modifier.fillMaxWidth()) { Text("Остановить обучение") }
                    }
                    Text(status)
                    error?.let { Text(it, color = MaterialTheme.colorScheme.error) }
                    OutlinedButton(
                        onClick = { classifyPhoto.launch(arrayOf("image/*")) },
                        enabled = activeModel != null && !training,
                        modifier = Modifier.fillMaxWidth()
                    ) { Text("Проверить новую фотографию") }
                    Text("Модель: ${if (activeModel == null) "не выбрана" else "загружена"}")
                    Text("Сохранённые модели", style = MaterialTheme.typography.titleMedium)
                }
                items(savedFiles, key = { it.name }) { file ->
                    Card {
                        Column(Modifier.fillMaxWidth().padding(12.dp), verticalArrangement = Arrangement.spacedBy(6.dp)) {
                            Text(file.name)
                            Row(horizontalArrangement = Arrangement.spacedBy(8.dp)) {
                                Button(onClick = {
                                    scope.launch {
                                        try {
                                            val loaded = withContext(Dispatchers.IO) { ConvolutionalClassifier.load(file) }
                                            val namesFile = File(file.absolutePath + ".labels")
                                            val names = withContext(Dispatchers.IO) {
                                                if (namesFile.isFile && namesFile.length() <= 8_192L) {
                                                    namesFile.readLines().map { it.trim().take(40) }.filter { it.isNotBlank() }.take(128)
                                                } else emptyList()
                                            }
                                            activeModel = loaded
                                            activeLabels = if (names.size == loaded.config.classes) names
                                                else (0 until loaded.config.classes).map { "Класс ${it + 1}" }
                                            status = "Загружена модель ${file.name}."
                                            error = null
                                        } catch (e: Exception) {
                                            error = e.message ?: "Не удалось загрузить модель."
                                        }
                                    }
                                }) { Text("Загрузить") }
                                OutlinedButton(onClick = {
                                    scope.launch {
                                        try {
                                            withContext(Dispatchers.IO) {
                                                require(file.delete()) { "Не удалось удалить файл модели." }
                                                File(file.absolutePath + ".labels").delete()
                                            }
                                            refreshFiles()
                                            error = null
                                        } catch (e: Exception) {
                                            error = e.message ?: "Не удалось удалить модель."
                                        }
                                    }
                                }) { Text("Удалить") }
                            }
                        }
                    }
                }
                item {
                    Text("В наборе:")
                    samples.forEachIndexed { index, sample ->
                        Row(horizontalArrangement = Arrangement.spacedBy(8.dp)) {
                            Text("${index + 1}. ${sample.label}", modifier = Modifier.weight(1f))
                            OutlinedButton(onClick = { samples = samples.filterIndexed { i, _ -> i != index } }) { Text("Убрать") }
                        }
                    }
                }
            }
        }
    }
}

    internal suspend fun readImageViews(context: android.content.Context, uri: Uri): List<DoubleArray> = withContext(Dispatchers.IO) {
        val resolver = context.contentResolver
        val bounds = BitmapFactory.Options().apply { inJustDecodeBounds = true }
        resolver.openInputStream(uri)?.use { BitmapFactory.decodeStream(it, null, bounds) }
            ?: kotlin.error("Не удалось открыть фотографию.")
        require(bounds.outWidth in 1..4096 && bounds.outHeight in 1..4096 &&
            bounds.outWidth.toLong() * bounds.outHeight <= 16_777_216L) {
            "Поддерживаются изображения размером до 4096×4096 пикселей."
        }
        val orientation = runCatching {
            resolver.openInputStream(uri)?.use { stream ->
                ExifInterface(stream).getAttributeInt(
                    ExifInterface.TAG_ORIENTATION, ExifInterface.ORIENTATION_NORMAL
                )
            } ?: ExifInterface.ORIENTATION_NORMAL
        }.getOrDefault(ExifInterface.ORIENTATION_NORMAL)

        fun toTensor(source: Bitmap): DoubleArray {
            val matrix = Matrix().apply {
                when (orientation) {
                    ExifInterface.ORIENTATION_FLIP_HORIZONTAL -> postScale(-1f, 1f)
                    ExifInterface.ORIENTATION_ROTATE_180 -> postRotate(180f)
                    ExifInterface.ORIENTATION_FLIP_VERTICAL -> postScale(1f, -1f)
                    ExifInterface.ORIENTATION_TRANSPOSE -> { postRotate(90f); postScale(-1f, 1f) }
                    ExifInterface.ORIENTATION_ROTATE_90 -> postRotate(90f)
                    ExifInterface.ORIENTATION_TRANSVERSE -> { postRotate(-90f); postScale(-1f, 1f) }
                    ExifInterface.ORIENTATION_ROTATE_270 -> postRotate(-90f)
                }
            }
            val oriented = if (orientation in ExifInterface.ORIENTATION_FLIP_HORIZONTAL..ExifInterface.ORIENTATION_ROTATE_270 &&
                orientation != ExifInterface.ORIENTATION_NORMAL) {
                Bitmap.createBitmap(source, 0, 0, source.width, source.height, matrix, true)
            } else source
            if (oriented !== source) source.recycle()

            val fitted = Bitmap.createBitmap(32, 32, Bitmap.Config.ARGB_8888)
            try {
                val canvas = Canvas(fitted)
                canvas.drawColor(android.graphics.Color.BLACK)
                val scale = minOf(32f / oriented.width, 32f / oriented.height)
                val width = oriented.width * scale
                val height = oriented.height * scale
                val destination = RectF((32f - width) / 2f, (32f - height) / 2f,
                    (32f + width) / 2f, (32f + height) / 2f)
                canvas.drawBitmap(oriented, null, destination, Paint(Paint.FILTER_BITMAP_FLAG or Paint.DITHER_FLAG))
            } finally {
                oriented.recycle()
            }
            return try {
                DoubleArray(32 * 32) { index ->
                    val pixel = fitted.getPixel(index % 32, index / 32)
                    val red = (pixel shr 16 and 0xff) / 255.0
                    val green = (pixel shr 8 and 0xff) / 255.0
                    val blue = (pixel and 0xff) / 255.0
                    (0.299 * red + 0.587 * green + 0.114 * blue).coerceIn(0.0, 1.0)
                }
            } finally {
                fitted.recycle()
            }
        }

        val views = mutableListOf<DoubleArray>()
        var decoder: BitmapRegionDecoder? = null
        try {
            decoder = resolver.openInputStream(uri)?.use { BitmapRegionDecoder.newInstance(it, false) }
            if (decoder != null) {
                val regions = if (max(bounds.outWidth, bounds.outHeight) > 512) {
                    val midX = bounds.outWidth / 2
                    val midY = bounds.outHeight / 2
                    listOf(
                        Rect(0, 0, midX, midY),
                        Rect(midX, 0, bounds.outWidth, midY),
                        Rect(0, midY, midX, bounds.outHeight),
                        Rect(midX, midY, bounds.outWidth, bounds.outHeight)
                    )
                } else emptyList()
                // Global overview plus four independently decoded quadrants.
                val allRegions = listOf(Rect(0, 0, bounds.outWidth, bounds.outHeight)) + regions
                for (region in allRegions) {
                    var sampleSize = 1
                    while (max(region.width(), region.height()) / sampleSize > 256) sampleSize *= 2
                    val options = BitmapFactory.Options().apply {
                        inSampleSize = sampleSize
                        inPreferredConfig = Bitmap.Config.ARGB_8888
                    }
                    val bitmap = decoder.decodeRegion(region, options)
                        ?: kotlin.error("Не удалось прочитать фрагмент изображения.")
                    views += toTensor(bitmap)
                }
            }
        } catch (_: Exception) {
            views.clear()
        } finally {
            decoder?.recycle()
        }

        // Some image providers/formats do not support region decoding. Keep those
        // images usable through a bounded-memory overview fallback.
        if (views.isEmpty()) {
            var sampleSize = 1
            while (max(bounds.outWidth / sampleSize, bounds.outHeight / sampleSize) > 256) sampleSize *= 2
            val options = BitmapFactory.Options().apply {
                inSampleSize = sampleSize
                inPreferredConfig = Bitmap.Config.ARGB_8888
            }
            val bitmap = resolver.openInputStream(uri)?.use { BitmapFactory.decodeStream(it, null, options) }
                ?: kotlin.error("Формат изображения не поддерживается этим устройством.")
            views += toTensor(bitmap)
        }
        views
    }

