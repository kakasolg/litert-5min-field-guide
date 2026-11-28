plugins {
    id("com.android.application")
    id("org.jetbrains.kotlin.android")
}

android {
    namespace = "io.github.kakasolg.truthprobe"
    compileSdk = 36

    defaultConfig {
        applicationId = "io.github.kakasolg.truthprobe"
        // LiteRT NPU runtime requires API 31+
        minSdk = 31
        targetSdk = 36
        versionCode = 1
        versionName = "0.1.0"

        ndk {
            abiFilters += "arm64-v8a"
        }
    }

    compileOptions {
        sourceCompatibility = JavaVersion.VERSION_17
        targetCompatibility = JavaVersion.VERSION_17
    }

    kotlinOptions {
        jvmTarget = "17"
    }

    // Required so native dispatch libraries are extracted to applicationInfo.nativeLibraryDir
    packaging {
        jniLibs {
            useLegacyPackaging = true
        }
    }
}

dependencies {
    implementation("org.jetbrains.kotlinx:kotlinx-coroutines-android:1.10.2")

    // LiteRT 2.x CompiledModel (CPU / GPU / NPU)
    implementation("com.google.ai.edge.litert:litert:2.3.2")
    implementation("com.google.ai.edge.litert:litert-gpu:2.3.2")
    implementation("com.google.ai.edge.litert:litert-npu-runtime-google-tensor:2.3.0")

    // LiteRT-LM EmbeddingEngine (for .litertlm bundles)
    implementation("com.google.ai.edge.litertlm:litertlm-android:0.18.0")
}
