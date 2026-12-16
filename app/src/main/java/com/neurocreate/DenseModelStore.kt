package com.neurocreate

import java.io.DataInputStream
import java.io.DataOutputStream
import java.io.File
import java.util.UUID
import java.nio.file.AtomicMoveNotSupportedException
import java.nio.file.Files
import java.nio.file.StandardCopyOption

data class StoredDenseModel(
    val id: String,
    val name: String,
    val inputSize: Int,
    val outputSize: Int,
    val hiddenLayers: List<Int>,
    val fileName: String
)

/**
 * Local-only storage for trained dense networks.
 * Files are written to a temporary sibling and renamed only after the stream closes.
 */
class DenseModelStore(private val directory: File) {
    init {
        if (!directory.exists() && !directory.mkdirs()) {
            error("Не удалось создать папку моделей.")
        }
        require(directory.isDirectory) { "Путь хранилища моделей недоступен." }
    }

    fun save(name: String, network: DenseNetwork, replaceFileName: String? = null): StoredDenseModel {
        val safeName = name.trim().take(48)
        require(safeName.isNotBlank()) { "Укажи название модели." }
        val config = network.configForStorage()
        val fileName = replaceFileName ?: "dense_${UUID.randomUUID().toString().replace("-", "")}.ncd"
        require(fileName.matches(FILE_PATTERN)) { "Недопустимое имя файла модели." }
        val id = fileName.removePrefix("dense_").removeSuffix(".ncd")
        val target = File(directory, fileName)
        require(!target.exists() || replaceFileName != null) { "Файл модели уже существует." }
        require(!target.exists() || target.canonicalFile.parentFile == directory.canonicalFile)
        val temp = File(directory, "$fileName.${UUID.randomUUID()}.tmp")
        try {
            DataOutputStream(temp.outputStream().buffered()).use { out ->
                out.writeInt(MAGIC)
                out.writeInt(VERSION)
                out.writeUTF(safeName)
                out.writeInt(network.inputSizeForStorage())
                out.writeInt(network.outputSizeForStorage())
                out.writeInt(config.hiddenLayers.size)
                config.hiddenLayers.forEach(out::writeInt)
                out.writeInt(config.epochs)
                out.writeDouble(config.learningRate)
                out.writeInt(config.optimizer.ordinal)
                out.writeInt(config.activation.ordinal)
                val parameters = network.exportParameters()
                out.writeInt(parameters.size)
                parameters.forEach { layer ->
                    out.writeInt(layer.size)
                    layer.forEach(out::writeDouble)
                }
            }
            require(temp.length() in 32..MAX_FILE_SIZE) { "Файл модели имеет недопустимый размер." }
            try {
                Files.move(
                    temp.toPath(), target.toPath(),
                    StandardCopyOption.REPLACE_EXISTING,
                    StandardCopyOption.ATOMIC_MOVE
                )
            } catch (_: AtomicMoveNotSupportedException) {
                Files.move(temp.toPath(), target.toPath(), StandardCopyOption.REPLACE_EXISTING)
            }
        } catch (e: Exception) {
            temp.delete()
            throw e
        }
        return StoredDenseModel(
            id, safeName, network.inputSizeForStorage(), network.outputSizeForStorage(),
            config.hiddenLayers.toList(), fileName
        )
    }

    fun list(): List<StoredDenseModel> =
        directory.listFiles { file -> file.name.matches(FILE_PATTERN) }
            ?.mapNotNull { file -> runCatching { readMetadata(file) }.getOrNull() }
            ?.sortedBy { it.name.lowercase() }
            ?: emptyList()

    fun load(fileName: String): Pair<StoredDenseModel, DenseNetwork> {
        require(fileName.matches(FILE_PATTERN)) { "Недопустимое имя файла модели." }
        val file = File(directory, fileName)
        require(file.isFile && file.canonicalFile.parentFile == directory.canonicalFile) {
            "Модель не найдена."
        }
        require(file.length() in 32..MAX_FILE_SIZE) { "Файл модели повреждён или слишком велик." }
        DataInputStream(file.inputStream().buffered()).use { input ->
            require(input.readInt() == MAGIC) { "Неизвестный формат модели." }
            require(input.readInt() == VERSION) { "Версия модели не поддерживается." }
            val name = input.readUTF().also { require(it.isNotBlank() && it.length <= 48) }
            val inputSize = input.readInt().also { require(it in 1..256) }
            val outputSize = input.readInt().also { require(it in 1..128) }
            val layerCount = input.readInt().also { require(it in 1..8) }
            val layers = List(layerCount) { input.readInt().also { size -> require(size in 1..256) } }
            val epochs = input.readInt().also { require(it in 1..100_000) }
            val learningRate = input.readDouble().also { require(it.isFinite() && it in 1e-6..1.0) }
            val optimizer = Optimizer.entries[input.readInt().also { require(it in Optimizer.entries.indices) }]
            val activation = Activation.entries[input.readInt().also { require(it in Activation.entries.indices) }]
            val config = TrainingConfig(layers, epochs, learningRate, optimizer, activation)
            val network = DenseNetwork(inputSize, outputSize, config)
            val parameterCount = input.readInt().also { require(it == layers.size + 1) }
            val parameters = List(parameterCount) {
                val count = input.readInt().also { require(it in 1..MAX_PARAMETERS) }
                DoubleArray(count) { input.readDouble().also { value -> require(value.isFinite()) } }
            }
            network.importParameters(parameters)
            require(input.read() == -1) { "В файле модели есть лишние данные." }
            val id = file.name.removePrefix("dense_").removeSuffix(".ncd")
            return StoredDenseModel(id, name, inputSize, outputSize, layers, file.name) to network
        }
    }

    fun delete(fileName: String) {
        require(fileName.matches(FILE_PATTERN)) { "Недопустимое имя файла модели." }
        val file = File(directory, fileName)
        require(!file.exists() || file.canonicalFile.parentFile == directory.canonicalFile)
        if (file.exists() && !file.delete()) error("Не удалось удалить модель.")
    }

    private fun readMetadata(file: File): StoredDenseModel {
        val (metadata, _) = load(file.name)
        return metadata
    }

    companion object {
        private const val MAGIC = 0x4E43444E
        private const val VERSION = 1
        private const val MAX_FILE_SIZE = 16L * 1024 * 1024
        private const val MAX_PARAMETERS = 500_000
        private val FILE_PATTERN = Regex("dense_[a-f0-9]{32}\\.ncd")
    }
}
