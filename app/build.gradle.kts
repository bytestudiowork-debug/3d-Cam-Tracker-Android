plugins {
    id("com.android.application")
    id("org.jetbrains.kotlin.android")
}

val emulatorTestAbi = providers.gradleProperty("emulatorTestAbi").orNull
val configuredAbiFilters = providers.gradleProperty("PROJECT_ABI_FILTERS")
    .orNull
    ?.split(',')
    ?.map { it.trim() }
    ?.filter { it.isNotEmpty() }
    ?.takeIf { it.isNotEmpty() }
    ?: listOf("arm64-v8a", "armeabi-v7a")

android {
    namespace = "com.trackstudio.app"
    compileSdk = 34
    ndkVersion = "27.0.12077973"

    defaultConfig {
        applicationId = "com.trackstudio.app"
        minSdk = 26
        targetSdk = 34
        versionCode = 3
        versionName = "0.3.0-playback-tracking-fix"

        testInstrumentationRunner = "androidx.test.runner.AndroidJUnitRunner"
        val includeVideoTest = providers.gradleProperty("includeVideoTest").orNull == "true"
        testInstrumentationRunnerArguments["includeVideoTest"] = includeVideoTest.toString()
        if (!includeVideoTest) {
            testInstrumentationRunnerArguments["notAnnotation"] =
                "com.trackstudio.app.tracking.ManualVideoValidation"
        }

        ndk {
            // Normal builds target phones; instrumentation selects the emulator ABI only for its test invocation.
            abiFilters += emulatorTestAbi?.let(::listOf) ?: configuredAbiFilters
        }

        externalNativeBuild {
            cmake {
                cppFlags += listOf("-std=c++17", "-fexceptions", "-frtti")
                // -O3 always: this is a compute-bound module (image decode/resize),
                // there is no debug-vs-release native perf tradeoff worth making.
                arguments += listOf("-DANDROID_STL=c++_shared")
            }
        }
    }

    buildTypes {
        release {
            // Optimized/minified release APK, signed with the CI debug key for device testing.
            // Replace this with a private release keystore before Play Store publication.
            signingConfig = signingConfigs.getByName("debug")
            // Keep release bytecode/resources intact while diagnosing device-only startup
            // crashes. R8/resource shrinking can remove JNI/reflection/Compose-linked code
            // that is exercised only on real devices and not by the emulator test suite.
            isMinifyEnabled = false
            isShrinkResources = false
            proguardFiles(getDefaultProguardFile("proguard-android-optimize.txt"), "proguard-rules.pro")
        }
        debug {
            isMinifyEnabled = false
            isJniDebuggable = false
        }
    }

    compileOptions {
        sourceCompatibility = JavaVersion.VERSION_17
        targetCompatibility = JavaVersion.VERSION_17
    }

    kotlinOptions {
        jvmTarget = "17"
    }

    buildFeatures {
        compose = true
        buildConfig = true
    }

    composeOptions {
        kotlinCompilerExtensionVersion = "1.5.4"
    }

    externalNativeBuild {
        cmake {
            path = file("src/main/cpp/CMakeLists.txt")
            version = "3.22.1"
        }
    }

    packaging {
        resources {
            excludes += "/META-INF/{AL2.0,LGPL2.1}"
        }
    }

    // This module is landscape-only by design (matchmove/editing work needs
    // horizontal screen real estate); enforced again per-Activity in the manifest.
    lint {
        disable += "SourceLockedOrientationActivity"
    }
}

dependencies {
    implementation("androidx.core:core-ktx:1.12.0")
    implementation("androidx.lifecycle:lifecycle-runtime-ktx:2.7.0")
    implementation("androidx.lifecycle:lifecycle-viewmodel-ktx:2.7.0")
    implementation("androidx.lifecycle:lifecycle-viewmodel-compose:2.7.0")
    implementation("androidx.activity:activity-compose:1.8.2")
    implementation("androidx.media3:media3-exoplayer:1.3.1")
    implementation("androidx.media3:media3-transformer:1.3.1")
    implementation("androidx.media3:media3-effect:1.3.1")
    implementation("androidx.media3:media3-ui:1.3.1")

    implementation(platform("androidx.compose:compose-bom:2024.02.00"))
    implementation("androidx.compose.ui:ui")
    implementation("androidx.compose.ui:ui-graphics")
    implementation("androidx.compose.ui:ui-tooling-preview")
    implementation("androidx.compose.material3:material3")
    implementation("androidx.compose.material:material-icons-extended")

    // OpenCV supplies the mobile computer-vision primitives used by the camera tracker.
    implementation("org.opencv:opencv:4.10.0")

    // Coroutines drive all file/proxy work off the main thread.
    implementation("org.jetbrains.kotlinx:kotlinx-coroutines-android:1.7.3")

    debugImplementation("androidx.compose.ui:ui-tooling")
    debugImplementation("androidx.compose.ui:ui-test-manifest")

    testImplementation("junit:junit:4.13.2")
    androidTestImplementation("androidx.test:runner:1.5.2")
    // Use a published compatible annotation artifact for the AndroidX test runtime.
    androidTestImplementation("com.google.code.findbugs:jsr305:3.0.2")
    androidTestImplementation("androidx.test.ext:junit:1.1.5")
}
