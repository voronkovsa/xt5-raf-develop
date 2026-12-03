// The macOS window of xt5-raf-develop: open a RAF, pick a film from the thumbnails, set white balance and
// exposure, look at a 1:1 area and the histogram, export. All picture work is in the Rust core (CXt5); this file
// is only the window.
import CXt5
import SwiftUI
import UniformTypeIdentifiers

struct Look: Equatable {
    var film: UInt32
    var temp: Float = 0
    var tint: Float = 0
    var ev: Float = 0
}

let films: [String] = (0..<xt5_film_count()).map { String(cString: xt5_film_name($0)) }
let cropSide = Int(xt5_crop_size())

struct Failure: LocalizedError {
    let message: String
    var errorDescription: String? { message }
}

func cgImage(_ data: Data, width: Int, height: Int) -> CGImage? {
    guard let provider = CGDataProvider(data: data as CFData) else { return nil }
    return CGImage(
        width: width, height: height, bitsPerComponent: 8, bitsPerPixel: 32, bytesPerRow: width * 4,
        space: CGColorSpace(name: CGColorSpace.sRGB)!, bitmapInfo: CGBitmapInfo(rawValue: CGImageAlphaInfo.noneSkipLast.rawValue),
        provider: provider, decode: nil, shouldInterpolate: true, intent: .defaultIntent)
}

/// A decoded RAF in the core. Never changed after opening, so it may be used from any thread.
final class Frame: @unchecked Sendable {
    private let ptr: OpaquePointer

    init(path: String) throws {
        var err = [CChar](repeating: 0, count: 512)
        guard let p = xt5_open(path, &err, err.count) else { throw Failure(message: String(cString: err)) }
        ptr = p
    }

    deinit { xt5_close(ptr) }

    /// What the camera recorded about the shot, as label and value.
    var info: [(String, String)] {
        var text = [CChar](repeating: 0, count: 2048)
        xt5_info(ptr, &text, text.count)
        return String(cString: text).split(separator: "\n").compactMap { line in
            let kv = line.split(separator: "\t", maxSplits: 1)
            return kv.count == 2 ? (String(kv[0]), String(kv[1])) : nil
        }
    }

    /// The fast preview and, if asked, its histogram (256 counts for red, green, blue).
    func preview(_ look: Look, step: UInt32, histogram: Bool = false) -> (CGImage?, [UInt32]) {
        var (w, h): (UInt32, UInt32) = (0, 0)
        xt5_preview_size(ptr, step, &w, &h)
        var data = Data(count: Int(w * h * 4))
        var bins = [UInt32](repeating: 0, count: histogram ? 768 : 0)
        data.withUnsafeMutableBytes {
            let px = $0.bindMemory(to: UInt8.self).baseAddress
            xt5_preview(ptr, look.film, look.temp, look.tint, look.ev, step, px)
            if histogram { xt5_histogram(px, Int(w * h), &bins) }
        }
        return (cgImage(data, width: Int(w), height: Int(h)), bins)
    }

    /// Size of the full-size picture, in pixels.
    var size: CGSize {
        var (w, h): (UInt32, UInt32) = (0, 0)
        xt5_size(ptr, &w, &h)
        return CGSize(width: Int(w), height: Int(h))
    }

    /// The square of the full-size picture whose top-left corner is the pixel (x, y).
    func crop(_ look: Look, x: Int, y: Int) throws -> CGImage? {
        var err = [CChar](repeating: 0, count: 512)
        var data = Data(count: cropSide * cropSide * 4)
        let failed = data.withUnsafeMutableBytes {
            xt5_crop(ptr, look.film, look.temp, look.tint, look.ev, UInt32(x), UInt32(y), $0.bindMemory(to: UInt8.self).baseAddress, &err, err.count) != 0
        }
        if failed { throw Failure(message: String(cString: err)) }
        return cgImage(data, width: cropSide, height: cropSide)
    }

    func export(_ look: Look, to path: String) throws {
        var err = [CChar](repeating: 0, count: 512)
        if xt5_export(ptr, look.film, look.temp, look.tint, look.ev, path, &err, err.count) != 0 {
            throw Failure(message: String(cString: err))
        }
    }
}

/// A square of the full-size picture in the grid of `cropSide`; the last row and column are moved inside the frame.
struct Tile: Hashable {
    let i: Int, j: Int

    func origin(in size: CGSize) -> CGPoint {
        CGPoint(x: min(i * cropSide, Int(size.width) - cropSide), y: min(j * cropSide, Int(size.height) - cropSide))
    }
}

@MainActor
final class Model: ObservableObject {
    /// Zero temperature and tint are the white balance the camera recorded with the shot.
    @Published var look = Look(film: UInt32(films.firstIndex(of: "provia") ?? 0)) {
        didSet { if look != oldValue { render(); tiles.removeAll(); fillTiles() } }
    }
    /// The main view: nil fits the whole picture (fast preview), a number is screen pixels per picture pixel, 1...8
    /// (full-size tiles through the full pipeline).
    @Published var zoom: CGFloat? { didSet { fillTiles() } }
    /// The picture pixel in the middle of the zoomed main view.
    @Published var center = CGPoint.zero { didSet { fillTiles() } }
    /// The main view in screen pixels, and screen pixels per point.
    var viewPx = CGSize.zero { didSet { fillTiles() } }
    var displayScale: CGFloat = 2
    var overMain = false
    /// Size of the full-size picture.
    @Published var size = CGSize.zero
    @Published var image: CGImage?
    @Published var tiles: [Tile: CGImage] = [:]
    @Published var histogram: [UInt32] = []
    @Published var info: [(String, String)] = []
    @Published var thumbs: [CGImage?] = Array(repeating: nil, count: films.count)
    @Published var status = "Open a RAF or drop it here"
    @Published var exporting = false
    @Published var jpeg = true
    private(set) var url: URL?
    private var frame: Frame?
    private var rendering = false, stale = false
    private var tileBusy = false

    func open(_ url: URL) {
        status = "Opening \(url.lastPathComponent)…"
        Task.detached {
            let result = Result { try Frame(path: url.path) }
            await MainActor.run {
                switch result {
                case .success(let f):
                    (self.frame, self.url, self.status, self.info, self.size) = (f, url, url.lastPathComponent, f.info, f.size)
                    self.tiles.removeAll()
                    self.center = CGPoint(x: self.size.width / 2, y: self.size.height / 2)
                    let look = Look(film: self.look.film)       // a new file starts at its own as-shot white balance
                    if look == self.look { self.render(); self.fillTiles() } else { self.look = look }
                case .failure(let e):
                    self.status = "\(url.lastPathComponent): \(e.localizedDescription)"
                }
            }
        }
    }

    /// The part of the picture the zoomed main view shows, in picture pixels. Where the view is larger than the
    /// picture, the picture is centred and the rectangle reaches outside it.
    var visible: CGRect? {
        guard let zoom, size.width > 0, viewPx.width > 0 else { return nil }
        let (w, h) = (viewPx.width / zoom, viewPx.height / zoom)
        let start = { (c: CGFloat, v: CGFloat, len: CGFloat) in v >= len ? (len - v) / 2 : min(max(c - v / 2, 0), len - v) }
        return CGRect(x: start(center.x, w, size.width), y: start(center.y, h, size.height), width: w, height: h)
    }

    /// Moves the zoomed view by (dx, dy) points, as if the picture were dragged.
    func pan(dx: CGFloat, dy: CGFloat) {
        guard let zoom, let v = visible else { return }
        // from the middle of what is shown, not from `center`, which may lie nearer to an edge than the view can go
        let move = { (mid: CGFloat, d: CGFloat, len: CGFloat) in min(max(mid - d * self.displayScale / zoom, 0), len) }
        center = CGPoint(x: move(v.midX, dx, size.width), y: move(v.midY, dy, size.height))
    }

    /// SwiftUI has no scroll-wheel gesture: scroll events over the zoomed main view are taken from the application's queue.
    func watchScroll() {
        NSEvent.addLocalMonitorForEvents(matching: .scrollWheel) { [weak self] e in
            guard let self, self.overMain, self.zoom != nil else { return e }
            self.pan(dx: e.scrollingDeltaX, dy: e.scrollingDeltaY)
            return nil
        }
    }

    /// The tiles the zoomed view shows, nearest to its middle first.
    private var wanted: [Tile] {
        guard let v = visible?.intersection(CGRect(origin: .zero, size: size)), !v.isEmpty else { return [] }
        let side = CGFloat(cropSide)
        let cells = (Int(v.minY / side)...Int((v.maxY - 1) / side)).flatMap { j in (Int(v.minX / side)...Int((v.maxX - 1) / side)).map { Tile(i: $0, j: j) } }
        let far = { (t: Tile) in abs((CGFloat(t.i) + 0.5) * side - v.midX) + abs((CGFloat(t.j) + 0.5) * side - v.midY) }
        return cells.sorted { far($0) < far($1) }
    }

    /// Develops the missing tiles of the zoomed view one at a time; each pass looks again at what is wanted, so
    /// a view that has moved on is not waited for. Until a tile arrives the enlarged preview shows in its place.
    private func fillTiles() {
        guard let frame, !tileBusy else { return }
        let wanted = wanted
        guard let tile = wanted.first(where: { tiles[$0] == nil }) else { return }
        tileBusy = true
        let (look, at) = (look, tile.origin(in: size))
        Task.detached {
            let result = Result { try frame.crop(look, x: Int(at.x), y: Int(at.y)) }
            await MainActor.run {
                self.tileBusy = false
                switch result {
                case .success(let image):
                    if look == self.look && frame === self.frame {
                        if self.tiles.count >= 48 { self.tiles = self.tiles.filter { wanted.contains($0.key) } }   // 2.4 MB each
                        self.tiles[tile] = image
                    }
                    self.fillTiles()
                case .failure(let e): self.status = "Full-size view: \(e.localizedDescription)"   // and stop: it would fail again
                }
            }
        }
    }

    /// One render at a time; a change that arrives meanwhile is rendered right after, intermediate ones are skipped.
    private func render() {
        guard let frame else { return }
        if rendering { stale = true; return }
        rendering = true
        let look = look
        Task.detached {
            let (image, histogram) = frame.preview(look, step: 1, histogram: true)
            let thumbs = (0..<UInt32(films.count)).map { frame.preview(Look(film: $0, temp: look.temp, tint: look.tint, ev: look.ev), step: 4).0 }
            await MainActor.run {
                (self.image, self.histogram, self.thumbs, self.rendering) = (image, histogram, thumbs, false)
                if self.stale { self.stale = false; self.render() }
            }
        }
    }

    func export() {
        guard let frame, let url else { return }
        let panel = NSSavePanel()
        panel.allowedContentTypes = [jpeg ? .jpeg : .png]
        panel.directoryURL = url.deletingLastPathComponent()
        panel.nameFieldStringValue = "\(url.deletingPathExtension().lastPathComponent)_\(films[Int(look.film)]).\(jpeg ? "jpg" : "png")"
        guard panel.runModal() == .OK, let out = panel.url else { return }
        (exporting, status) = (true, "Developing at full size…")
        let look = look
        Task.detached {
            let start = Date()
            let result = Result { try frame.export(look, to: out.path) }
            await MainActor.run {
                self.exporting = false
                switch result {
                case .success: self.status = String(format: "Saved %@ in %.1f s", out.lastPathComponent, Date().timeIntervalSince(start))
                case .failure(let e): self.status = "Not saved: \(e.localizedDescription)"
                }
            }
        }
    }
}

struct Adjust: View {
    let title: String
    @Binding var value: Float
    let range: ClosedRange<Float>
    let format: String

    var body: some View {
        VStack(alignment: .leading, spacing: 2) {
            HStack {
                Text(title)
                Spacer()
                Text(String(format: format, value)).monospacedDigit().foregroundStyle(.secondary)
            }
            Slider(value: $value, in: range).accessibilityLabel(title)
        }
        .onTapGesture(count: 2) { value = 0 }
        .help("Double-click to reset")
    }
}

/// Red, green and blue counts of the preview, overlaid. The tallest bar inside the range sets the scale, so a
/// spike of clipped pixels at either end does not flatten the rest.
struct Histogram: View {
    let bins: [UInt32]

    var body: some View {
        Canvas { ctx, size in
            guard bins.count == 768 else { return }
            var top: UInt32 = 0
            for i in 0..<768 where i % 256 != 0 && i % 256 != 255 { top = max(top, bins[i]) }
            guard top > 0 else { return }
            for (c, colour) in [Color.red, .green, .blue].enumerated() {
                var path = Path()
                path.move(to: CGPoint(x: 0, y: size.height))
                for i in 0..<256 {
                    let v = min(CGFloat(bins[c * 256 + i]) / CGFloat(top), 1)
                    path.addLine(to: CGPoint(x: CGFloat(i) / 255 * size.width, y: size.height * (1 - v)))
                }
                path.addLine(to: CGPoint(x: size.width, y: size.height))
                ctx.blendMode = .plusLighter
                ctx.fill(path, with: .color(colour.opacity(0.75)))
            }
        }
        .background(Color(white: 0.08))
        .accessibilityLabel("Histogram of red, green and blue")
    }
}

/// The whole picture, small, with the frame of what the zoomed main view shows; click or drag to go there.
struct Navigator: View {
    @ObservedObject var model: Model
    let image: CGImage

    var body: some View {
        Image(decorative: image, scale: 1).resizable().interpolation(.high).aspectRatio(contentMode: .fit)
            .overlay(GeometryReader { geo in
                if let v = model.visible?.intersection(CGRect(origin: .zero, size: model.size)), !v.isEmpty {
                    let k = geo.size.width / model.size.width
                    Rectangle().stroke(Color.white, lineWidth: 1).shadow(color: .black, radius: 1)
                        .frame(width: v.width * k, height: v.height * k).position(x: v.midX * k, y: v.midY * k)
                }
                Color.clear.contentShape(Rectangle()).gesture(DragGesture(minimumDistance: 0).onChanged { g in
                    let x = min(max(g.location.x / geo.size.width, 0), 1) * model.size.width
                    let y = min(max(g.location.y / geo.size.height, 0), 1) * model.size.height
                    model.center = CGPoint(x: x, y: y)
                })
            })
            .accessibilityLabel("Navigator")
            .help("Click to choose what the zoomed view shows")
    }
}

/// The picture at `zoom` screen pixels per picture pixel: the enlarged preview, covered by full-size tiles as they arrive.
struct Zoomed: View {
    @ObservedObject var model: Model
    let image: CGImage
    let zoom: CGFloat
    @State private var dragged = CGSize.zero

    var body: some View {
        Canvas { ctx, _ in
            guard let v = model.visible else { return }
            let k = zoom / model.displayScale       // points per picture pixel
            let whole = CGRect(x: -v.minX * k, y: -v.minY * k, width: CGFloat(image.width * 6) * k, height: CGFloat(image.height * 6) * k)
            ctx.draw(Image(decorative: image, scale: 1).interpolation(.high), in: whole)
            let side = CGFloat(cropSide)
            for (tile, picture) in model.tiles {
                let at = tile.origin(in: model.size)
                let rect = CGRect(x: (at.x - v.minX) * k, y: (at.y - v.minY) * k, width: side * k, height: side * k)
                ctx.draw(Image(decorative: picture, scale: 1).interpolation(.none), in: rect)
            }
        }
        .contentShape(Rectangle())
        .gesture(DragGesture().onChanged { g in
            model.pan(dx: g.translation.width - dragged.width, dy: g.translation.height - dragged.height)
            dragged = g.translation
        }.onEnded { _ in dragged = .zero })
        .accessibilityLabel("Picture at full size")
        .help("Drag or scroll with two fingers to move, pinch to zoom")
    }
}

struct ContentView: View {
    @StateObject private var model = Model()
    @Environment(\.displayScale) private var displayScale
    @State private var pinchStart: CGFloat?
    @State private var watching = false

    var body: some View {
        HStack(spacing: 0) {
            picture
            Divider()
            controls
            Divider()
            gallery
        }
        .onDrop(of: [.fileURL], isTargeted: nil) { providers in
            _ = providers.first?.loadObject(ofClass: URL.self) { url, _ in
                if let url { Task { @MainActor in model.open(url) } }
            }
            return true
        }
        .onAppear {
            model.displayScale = displayScale
            if !watching { watching = true; model.watchScroll() }
            // XT5_OPEN=<path> opens that file at launch (to check the window from a script; a path given as an
            // argument makes AppKit treat the launch as "open document" and show no window)
            if let path = ProcessInfo.processInfo.environment["XT5_OPEN"] { model.open(URL(fileURLWithPath: path)) }
        }
        .onChange(of: displayScale) { model.displayScale = displayScale }
    }

    // split out of `body`: one expression of this size is too much for the type checker
    private var picture: some View {
        ZStack {
            Color(white: 0.12)
            if let image = model.image {
                if let zoom = model.zoom {
                    Zoomed(model: model, image: image, zoom: zoom)
                } else {
                    Image(decorative: image, scale: 1).resizable().interpolation(.high).aspectRatio(contentMode: .fit).padding(12)
                }
            } else {
                Text(model.status).foregroundStyle(.secondary)
            }
        }
        .background(GeometryReader { geo in
            Color.clear
                .onAppear { model.viewPx = CGSize(width: geo.size.width * displayScale, height: geo.size.height * displayScale) }
                .onChange(of: geo.size) { model.viewPx = CGSize(width: geo.size.width * displayScale, height: geo.size.height * displayScale) }
        })
        .clipped()
        .onHover { model.overMain = $0 }
        // pinching out of Fit enters 1:1, pinching in below 1:1 returns to Fit
        .gesture(MagnifyGesture().onChanged { g in
            if pinchStart == nil { pinchStart = model.zoom ?? 0.8 }
            let z = (pinchStart ?? 1) * g.magnification
            model.zoom = z < 0.9 ? nil : min(max(z, 1), 8)
        }.onEnded { _ in pinchStart = nil })
        .frame(minWidth: 520, minHeight: 640)
    }

    /// 0 is Fit, otherwise the zoom; -1 while a pinch has left it between the steps.
    private var zoomStep: Binding<Int> {
        Binding(
            get: { model.zoom.map { z in [1, 2, 4, 8].first { CGFloat($0) == z } ?? -1 } ?? 0 },
            set: { model.zoom = $0 == 0 ? nil : CGFloat($0) })
    }

    private var controls: some View {
        VStack(alignment: .leading, spacing: 10) {
            Spacer(minLength: 0)      // with the one at the end: the column is centred vertically
            ZStack {
                Color(white: 0.08)
                if let image = model.image { Navigator(model: model, image: image) }
            }
            .frame(width: 384, height: 256)
            Picker("Zoom", selection: zoomStep) {
                Text("Fit").tag(0)
                Text("1:1").tag(1)
                Text("2:1").tag(2)
                Text("4:1").tag(4)
                Text("8:1").tag(8)
            }
            .pickerStyle(.segmented).labelsHidden()
            Histogram(bins: model.histogram).frame(height: 64)
            Adjust(title: "Exposure", value: $model.look.ev, range: -3...3, format: "%+.2f EV")
            HStack {
                Text("White balance").bold()
                Text(model.look.temp == 0 && model.look.tint == 0 ? "as shot" : "adjusted").foregroundStyle(.secondary)
                Spacer()
                Button("As shot") { (model.look.temp, model.look.tint) = (0, 0) }
                    .disabled(model.look.temp == 0 && model.look.tint == 0)
                    .help("Back to the white balance the camera recorded")
            }
            Adjust(title: "Temperature", value: $model.look.temp, range: -1...1, format: "%+.2f")
            Adjust(title: "Tint", value: $model.look.tint, range: -1...1, format: "%+.2f")
            Grid(alignment: .leading, horizontalSpacing: 12, verticalSpacing: 3) {
                ForEach(model.info, id: \.0) { row in
                    GridRow {
                        Text(row.0).foregroundStyle(.secondary)
                        Text(row.1).lineLimit(1).truncationMode(.middle).textSelection(.enabled)
                    }
                }
            }
            .font(.caption)
            .accessibilityLabel("Shot details")
            Text(model.status).font(.caption).foregroundStyle(.secondary).lineLimit(2)
            if model.exporting { ProgressView().progressViewStyle(.linear) }
            HStack {
                Button("Open…") { pick() }.keyboardShortcut("o")
                Spacer()
                Picker("Format", selection: $model.jpeg) {
                    Text("JPEG").tag(true)
                    Text("PNG").tag(false)
                }
                .labelsHidden().fixedSize()
                Button("Export…") { model.export() }.keyboardShortcut("e").disabled(model.image == nil || model.exporting)
            }
            Spacer(minLength: 0)
        }
        .padding(12)
        .frame(width: 408)
    }

    private var gallery: some View {
        ScrollView {
            LazyVStack(spacing: 8) {
                ForEach(films.indices, id: \.self) { i in
                    Button { model.look.film = UInt32(i) } label: {
                        VStack(spacing: 3) {
                            Group {
                                if let t = model.thumbs[i] {
                                    Image(decorative: t, scale: 1).resizable().aspectRatio(contentMode: .fit)
                                } else {
                                    Color(white: 0.2).aspectRatio(1.5, contentMode: .fit)
                                }
                            }
                            .overlay(Rectangle().strokeBorder(Color.accentColor, lineWidth: model.look.film == UInt32(i) ? 3 : 0))
                            Text(films[i]).font(.caption).lineLimit(1)
                        }
                    }
                    .buttonStyle(.plain)
                    .accessibilityLabel(films[i])
                    .accessibilityAddTraits(model.look.film == UInt32(i) ? .isSelected : [])
                }
            }
            .padding(8)
        }
        .frame(width: 176)
    }

    private func pick() {
        let panel = NSOpenPanel()
        panel.allowedContentTypes = [UTType(filenameExtension: "raf") ?? .data]
        if panel.runModal() == .OK, let url = panel.url { model.open(url) }
    }
}

@main
struct XT5DevelopApp: App {
    var body: some Scene {
        WindowGroup("XT5 Develop") { ContentView() }
    }
}
