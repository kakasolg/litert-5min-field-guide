package io.github.kakasolg.truthprobe

import org.junit.Assert.assertArrayEquals
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertNull
import org.junit.Assert.assertThrows
import org.junit.Assert.assertTrue
import org.junit.Test
import java.io.File

/** Fixtures in src/test/resources/npz were written by numpy (make_fixtures.py). */
class NpzTest {

    private fun fixture(name: String): File =
        File(requireNotNull(javaClass.classLoader!!.getResource("npz/$name")) { "missing fixture $name" }.toURI())

    private fun longs(a: NpyArray) = a.toLongArray(0, a.size).toList()
    private fun floats(a: NpyArray) = a.toFloatArray(0, a.size).toList()

    @Test
    fun readsEveryIntegerDtype() {
        val d = Npz.read(fixture("dtypes.npz"))
        assertEquals(listOf(-128L, 0L, 127L), longs(d.getValue("i8")))
        assertEquals(listOf(0L, 200L, 255L), longs(d.getValue("u8")))
        assertEquals(listOf(-32768L, 32767L), longs(d.getValue("i16")))
        assertEquals(listOf(-(1L shl 40), 1L shl 40), longs(d.getValue("i64")))
        assertEquals(listOf(4294967295L), longs(d.getValue("u32")))
        assertEquals(listOf(1L, 0L, 1L), longs(d.getValue("b")))
    }

    @Test
    fun keepsShapeAndCOrder() {
        val i32 = Npz.read(fixture("dtypes.npz")).getValue("i32")
        assertArrayEquals(intArrayOf(2, 3), i32.shape)
        assertEquals("[2, 3]", i32.shapeText)
        assertEquals(listOf(-3L, -2L, -1L, 0L, 1L, 2L), longs(i32))
        assertFalse(i32.isFloat)
    }

    @Test
    fun readsFloatDtypesIncludingHalf() {
        val d = Npz.read(fixture("dtypes.npz"))
        assertEquals(listOf(0.25f, -1.0f, 3.5f, 1e-8f), floats(d.getValue("f32")))
        assertEquals(1.0 / 3.0, d.getValue("f64").doubles!![0], 0.0)
        val f16 = floats(d.getValue("f16"))
        assertEquals(1.5f, f16[0])
        assertEquals(-2.0f, f16[1])
        assertTrue(f16[2].isInfinite())
        assertEquals(0.0f, f16[3])
        assertTrue(d.getValue("f32").isFloat)
    }

    @Test
    fun readsScalarAsOneElement() {
        val s = Npz.read(fixture("dtypes.npz")).getValue("scalar")
        assertEquals(0, s.shape.size)
        assertEquals(listOf(7.0f), floats(s))
    }

    @Test
    fun keepsTheArchiveKeyOrder() {
        val keys = Npz.read(fixture("dtypes.npz")).keys.toList()
        assertEquals(listOf("i8", "u8", "i16", "i32", "i64", "u32", "f16", "f32", "f64", "b", "scalar"), keys)
    }

    @Test
    fun readsCompressedArchive() {
        val x = Npz.read(fixture("compressed.npz")).getValue("x")
        assertEquals(50, x.size)
        assertEquals(0.0f, floats(x).first())
        assertEquals(1.0f, floats(x).last())
    }

    @Test
    fun readsNpyFormatVersion2() {
        assertEquals(listOf(1L, 2L, 3L), longs(Npz.read(fixture("version2.npz")).getValue("v2")))
    }

    @Test
    fun convertsBetweenIntegerTypesAndSlices() {
        val i32 = Npz.read(fixture("dtypes.npz")).getValue("i32")
        assertArrayEquals(intArrayOf(0, 1, 2), i32.toIntArray(3, 3))
        assertArrayEquals(byteArrayOf(-3, -2, -1), i32.toByteArray(0, 3))
        assertArrayEquals(booleanArrayOf(true, false), i32.toBooleanArray(2, 2))
        assertArrayEquals(floatArrayOf(-3f, -2f), i32.toFloatArray(0, 2), 0f)
    }

    @Test
    fun refusesFortranOrder() {
        val e = assertThrows(NpzFormatException::class.java) { Npz.read(fixture("fortran.npz")) }
        assertTrue(e.message!!.contains("Fortran"))
    }

    @Test
    fun refusesBigEndian() {
        val e = assertThrows(NpzFormatException::class.java) { Npz.read(fixture("bigendian.npz")) }
        assertTrue(e.message!!.contains("big-endian"))
    }

    @Test
    fun refusesUnsupportedDtype() {
        val e = assertThrows(NpzFormatException::class.java) { Npz.read(fixture("unicode.npz")) }
        assertTrue(e.message!!.contains("not supported"))
    }

    @Test
    fun refusesArchiveWithoutArrays() {
        val e = assertThrows(NpzFormatException::class.java) { Npz.read(fixture("empty.npz")) }
        assertTrue(e.message!!.contains("no .npy arrays"))
    }

    @Test
    fun writerRoundTripsThroughReader() {
        val file = File.createTempFile("roundtrip", ".npz").apply { deleteOnExit() }
        val values = floatArrayOf(0f, -1.5f, Float.NaN, 3e-7f, Float.POSITIVE_INFINITY, 42f)
        file.outputStream().use {
            Npz.writeFloat32(it, mapOf("encodings" to (intArrayOf(2, 1, 3) to values), "one" to (intArrayOf(1) to floatArrayOf(5f))))
        }
        val d = Npz.read(file)
        assertEquals(listOf("encodings", "one"), d.keys.toList())
        val enc = d.getValue("encodings")
        assertArrayEquals(intArrayOf(2, 1, 3), enc.shape)
        assertEquals("<f4", enc.dtype)
        val back = enc.toFloatArray(0, enc.size)
        for (i in values.indices) {
            if (values[i].isNaN()) assertTrue(back[i].isNaN()) else assertEquals(values[i], back[i])
        }
        assertArrayEquals(intArrayOf(1), d.getValue("one").shape)
    }

    @Test
    fun readsTheBundledSample() {
        // samples/ next to the app module: 8 tokenized texts and their reference embeddings.
        val dir = File("../samples/embeddinggemma-seq256")
        val inputs = Npz.read(File(dir, "inputs.npz")).getValue("text_batch")
        assertArrayEquals(intArrayOf(8, 256), inputs.shape)
        assertEquals(2L, inputs.longs!![0]) // <bos>
        val ref = Npz.read(File(dir, "reference.npz")).getValue("encodings")
        assertArrayEquals(intArrayOf(8, 768), ref.shape)
        assertEquals(1.0, Verdict.l2Norm(ref.toFloatArray(0, 768)), 1e-4)
        assertNull(inputs.doubles)
    }
}
