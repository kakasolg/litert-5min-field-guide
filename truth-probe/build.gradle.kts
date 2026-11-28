buildscript {
    dependencies {
        // LiteRT-LM 0.18.0 ships Kotlin 2.4 metadata; align AGP 9 built-in Kotlin compiler.
        classpath("org.jetbrains.kotlin:kotlin-gradle-plugin:2.4.0")
    }
}

plugins {
    id("com.android.application") version "9.2.0" apply false
    id("org.jetbrains.kotlin.plugin.compose") version "2.4.0" apply false
}
