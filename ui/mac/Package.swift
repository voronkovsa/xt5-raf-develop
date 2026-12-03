// swift-tools-version:5.9
// The macOS window. Links the Rust core (../../target/release/libxt5.a): build with ./build.sh.
import PackageDescription

let package = Package(
    name: "XT5Develop",
    platforms: [.macOS(.v14)],
    targets: [
        .target(name: "CXt5"),
        .executableTarget(
            name: "XT5Develop",
            dependencies: ["CXt5"],
            linkerSettings: [
                .unsafeFlags(["-L", "../../target/release"]),
                .linkedLibrary("xt5"),
                .linkedLibrary("c++"),
                .linkedFramework("CoreML"),
            ]
        ),
    ]
)
