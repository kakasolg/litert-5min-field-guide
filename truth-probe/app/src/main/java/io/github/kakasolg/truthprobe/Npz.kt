package io.github.kakasolg.truthprobe

import java.io.ByteArrayOutputStream
import java.io.DataInputStream
import java.io.File
import java.io.InputStream
import java.io.OutputStream
import java.nio.ByteBuffer
import java.nio.ByteOrder
import java.util.zip.ZipEntry
import java.util.zip.ZipFile
import java.util.zip.ZipOutputStream

/**
 * One array from an `.npz` file. Integer dtypes are held in [longs], float dtypes in [doubles].
 * Only C-order, little-endian (or single-byte) numeric arrays are supported, which is what
 * `numpy.savez` writes by default on every common platform.
 */
class NpyArray(
    val name: String,
    val dtype: String,
    val shape: IntArray,
    val longs: LongArray? = null,
    val doubles: DoubleArray? = null,
) {
    val size: Int get() = longs?.size ?: doubles!!.size
    val isFloat: Boolean get() = doubles != null
    val shapeText: String get() = shape.joinToString(prefix = "[", postfix = "]")

    fun toIntArray(from: Int, count: Int): IntArray = IntArray(count) { longs!![from + it].toInt() }
    fun toLongArray(from: Int, count: Int): LongArray = LongArray(count) { longs!![from + it] }
    fun toByteArray(from: Int, count: Int): ByteArray = ByteArray(count) { longs!![from + it].toByte() }
    fun toBooleanArray(from: Int, count: Int): BooleanArray = BooleanArray(count) { longs!![from + it] != 0L }
    fun toFloatArray(from: Int, count: Int): FloatArray =
        if (doubles != null) FloatArray(count) { doubles[from + it].toFloat() }
        else FloatArray(count) { longs!![from + it].toFloat() }
}

class NpzFormatException(message: String) : Exception(message)

object Npz {
    private val MAGIC = byteArrayOf(0x93.toByte(), 'N'.code.toByte(), 'U'.code.toByte(), 'M'.code.toByte(), 'P'.code.toByte(), 'Y'.code.toByte())

    /** Reads every `*.npy` entry of an `.npz` (stored or deflated). Keys keep the file's order. */
    fun read(file: File): LinkedHashMap<String, NpyArray> {
        val out = LinkedHashMap<String, NpyArray>()
        ZipFile(file).use { zip ->
            for (entry in zip.entries()) {
                if (entry.isDirectory || !entry.name.endsWith(".npy")) continue
                val key = entry.name.removeSuffix(".npy")
                out[key] = zip.getInputStream(entry).use { readNpy(key, it) }
            }
        }
        if (out.isEmpty()) throw NpzFormatException("${file.name}: no .npy arrays inside")
        return out
    }

    private fun readNpy(key: String, stream: InputStream): NpyArray {
        val input = DataInputStream(stream.buffered())
        val magic = ByteArray(6).also { input.readFully(it) }
        if (!magic.contentEquals(MAGIC)) throw NpzFormatException("$key: not an .npy array")
        val major = input.readUnsignedByte()
        input.readUnsignedByte()
        val headerLen = if (major == 1) {
            input.readUnsignedByte() or (input.readUnsignedByte() shl 8)
        } else {
            ByteBuffer.wrap(ByteArray(4).also { input.readFully(it) }).order(ByteOrder.LITTLE_ENDIAN).int
        }
        val header = String(ByteArray(headerLen).also { input.readFully(it) }, Charsets.ISO_8859_1)

        val descr = Regex("""'descr'\s*:\s*'([^']+)'""").find(header)?.groupValues?.get(1)
            ?: throw NpzFormatException("$key: header has no descr")
        if (Regex("""'fortran_order'\s*:\s*True""").containsMatchIn(header)) {
            throw NpzFormatException("$key: Fortran-order arrays are not supported (use numpy.ascontiguousarray)")
        }
        val shapeText = Regex("""'shape'\s*:\s*\(([^)]*)\)""").find(header)?.groupValues?.get(1)
            ?: throw NpzFormatException("$key: header has no shape")
        val shape = shapeText.split(',').map { it.trim() }.filter { it.isNotEmpty() }.map { it.toInt() }.toIntArray()
        val count = shape.fold(1) { acc, d -> acc * d }

        val (kind, width) = parseDescr(key, descr)
        val raw = ByteArray(count * width).also { input.readFully(it) }
        val buf = ByteBuffer.wrap(raw).order(ByteOrder.LITTLE_ENDIAN)
        return when (kind) {
            'f' -> NpyArray(key, descr, shape, doubles = DoubleArray(count) {
                when (width) {
                    4 -> buf.getFloat(it * 4).toDouble()
                    8 -> buf.getDouble(it * 8)
                    else -> halfToFloat(buf.getShort(it * 2)).toDouble()
                }
            })
            'i' -> NpyArray(key, descr, shape, longs = LongArray(count) {
                when (width) {
                    1 -> raw[it].toLong()
                    2 -> buf.getShort(it * 2).toLong()
                    4 -> buf.getInt(it * 4).toLong()
                    else -> buf.getLong(it * 8)
                }
            })
            'u', 'b' -> NpyArray(key, descr, shape, longs = LongArray(count) {
                when (width) {
                    1 -> (raw[it].toInt() and 0xff).toLong()
                    2 -> (buf.getShort(it * 2).toInt() and 0xffff).toLong()
                    4 -> buf.getInt(it * 4).toLong() and 0xffffffffL
                    else -> buf.getLong(it * 8)
                }
            })
            else -> throw NpzFormatException("$key: dtype $descr is not supported")
        }
    }

    private fun parseDescr(key: String, descr: String): Pair<Char, Int> {
        val order = descr[0]
        if (order == '>') throw NpzFormatException("$key: big-endian dtype $descr is not supported")
        val kind = descr[1]
        val width = descr.substring(2).toIntOrNull() ?: throw NpzFormatException("$key: dtype $descr is not supported")
        val ok = when (kind) {
            'f' -> width in setOf(2, 4, 8)
            'i', 'u' -> width in setOf(1, 2, 4, 8)
            'b' -> width == 1
            else -> false
        }
        if (!ok) throw NpzFormatException("$key: dtype $descr is not supported")
        return kind to width
    }

    private fun halfToFloat(h: Short): Float {
        val bits = h.toInt() and 0xffff
        val sign = (bits ushr 15) and 1
        val exp = (bits ushr 10) and 0x1f
        val mant = bits and 0x3ff
        val f = when {
            exp == 0 -> mant / 1024f * 2f.pow(-14)
            exp == 31 -> if (mant == 0) Float.POSITIVE_INFINITY else Float.NaN
            else -> (1f + mant / 1024f) * 2f.pow(exp - 15)
        }
        return if (sign == 1) -f else f
    }

    private fun Float.pow(e: Int): Float = Math.pow(this.toDouble(), e.toDouble()).toFloat()

    /** Writes float32 arrays as an `.npz` that `numpy.load` (and `litert-precision-guard --outputs`) can read. */
    fun writeFloat32(out: OutputStream, arrays: Map<String, Pair<IntArray, FloatArray>>) {
        ZipOutputStream(out).use { zip ->
            for ((name, value) in arrays) {
                val (shape, data) = value
                zip.putNextEntry(ZipEntry("$name.npy"))
                zip.write(npyBytes(shape, data))
                zip.closeEntry()
            }
        }
    }

    private fun npyBytes(shape: IntArray, data: FloatArray): ByteArray {
        val shapeText = when (shape.size) {
            0 -> "()"
            1 -> "(${shape[0]},)"
            else -> shape.joinToString(prefix = "(", postfix = ")")
        }
        var header = "{'descr': '<f4', 'fortran_order': False, 'shape': $shapeText, }"
        // Magic(6) + version(2) + length(2) + header must be a multiple of 64, ending in '\n'.
        val total = 10 + header.length + 1
        header += " ".repeat((64 - total % 64) % 64) + "\n"
        val bytes = ByteArrayOutputStream()
        bytes.write(MAGIC)
        bytes.write(byteArrayOf(1, 0))
        bytes.write(byteArrayOf((header.length and 0xff).toByte(), (header.length shr 8).toByte()))
        bytes.write(header.toByteArray(Charsets.ISO_8859_1))
        val body = ByteBuffer.allocate(data.size * 4).order(ByteOrder.LITTLE_ENDIAN)
        data.forEach { body.putFloat(it) }
        bytes.write(body.array())
        return bytes.toByteArray()
    }
}
