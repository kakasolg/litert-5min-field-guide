plugins {
    id("com.android.application")
    id("org.jetbrains.kotlin.plugin.compose")
}

val litertVersion = "2.3.2"
val litertLmVersion = "0.18.0"

android {
    namespace = "io.github.kakasolg.truthprobe"
    compileSdk = 36

    defaultConfig {
        applicationId = "io.github.kakasolg.truthprobe"
        // LiteRT NPU runtime requires API 31+
        minSdk = 31
        targetSdk = 36
        versionCode = 2
        versionName = "0.2.0"

        buildConfigField("String", "LITERT_VERSION", "\"$litertVersion\"")
        buildConfigField("String", "LITERTLM_VERSION", "\"$litertLmVersion\"")

        ndk {
            abiFilters += "arm64-v8a"
        }
    }

    buildFeatures {
        compose = true
        buildConfig = true
    }

    compileOptions {
        sourceCompatibility = JavaVersion.VERSION_17
        targetCompatibility = JavaVersion.VERSION_17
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

    // UI
    implementation(platform("androidx.compose:compose-bom:2025.12.00"))
    implementation("androidx.compose.material3:material3")
    implementation("androidx.compose.ui:ui")
    implementation("androidx.activity:activity-compose:1.12.2")

    // LiteRT 2.x CompiledModel (CPU / GPU / NPU)
    implementation("com.google.ai.edge.litert:litert:$litertVersion")
    implementation("com.google.ai.edge.litert:litert-gpu:$litertVersion")
    implementation("com.google.ai.edge.litert:litert-npu-runtime-google-tensor:2.3.0")

    // LiteRT-LM EmbeddingEngine (for .litertlm bundles)
    implementation("com.google.ai.edge.litertlm:litertlm-android:$litertLmVersion")

    // JVM unit tests: .npz reader, verdict rules, report format
    testImplementation("junit:junit:4.13.2")
    // Real org.json (android.jar only has stubs) to check the JSON report parses.
    testImplementation("org.json:json:20240303")
}
