plugins {
    id("com.android.application")
}

android {
    namespace = "kz.finbench"
    compileSdk = 35

    defaultConfig {
        applicationId = "kz.finbench"
        minSdk = 26
        targetSdk = 35
        versionCode = 1
        versionName = "1.0"
    }

    buildTypes {
        release {
            isMinifyEnabled = false
            isDebuggable = false
            signingConfig = signingConfigs.getByName("debug")
        }
    }

    compileOptions {
        sourceCompatibility = JavaVersion.VERSION_17
        targetCompatibility = JavaVersion.VERSION_17
    }

    sourceSets {
        getByName("main") {
            assets.srcDirs("../../ios/FinBench/Resources")
        }
    }
}
