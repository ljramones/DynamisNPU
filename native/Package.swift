// swift-tools-version: 6.2
import PackageDescription

let package = Package(
    name: "DynamisNPUNative",
    platforms: [.macOS("27.0")],
    products: [
        .library(name: "dynamis_npu", type: .dynamic, targets: ["DynamisNPUBridge"]),
        .executable(name: "npu-native-check", targets: ["NativeCheck"]),
    ],
    targets: [
        .target(
            name: "DynamisNPUBridge",
            path: "Sources/DynamisNPUBridge",
            linkerSettings: [
                .unsafeFlags(["-Xlinker", "-install_name", "-Xlinker", "@rpath/libdynamis_npu.dylib"]),
            ]
        ),
        // Independent comparator: calls Core AI directly and shares no code with the bridge.
        .executableTarget(name: "NativeCheck", path: "Sources/NativeCheck"),
    ]
)
