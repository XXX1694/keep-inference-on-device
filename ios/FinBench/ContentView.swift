import SwiftUI
import UIKit

struct ContentView: View {
    @State private var lines: [String] = []
    @State private var running = false
    @State private var fileURL: URL?
    @State private var summary = ""

    var body: some View {
        NavigationStack {
            VStack(alignment: .leading, spacing: 12) {
                Text("Keep the phone unplugged, on the table, screen on, other apps closed. A run takes about one to three minutes.")
                    .font(.footnote)
                    .foregroundStyle(.secondary)
                Button(running ? "Running…" : "Run benchmark") { start() }
                    .buttonStyle(.borderedProminent)
                    .disabled(running)
                if let url = fileURL {
                    ShareLink(item: url) { Label("Share results JSON", systemImage: "square.and.arrow.up") }
                }
                ScrollView {
                    Text((lines + [summary]).joined(separator: "\n"))
                        .font(.system(.footnote, design: .monospaced))
                        .frame(maxWidth: .infinity, alignment: .leading)
                }
            }
            .padding()
            .navigationTitle("FinBench")
        }
    }

    private func start() {
        running = true
        lines = []
        summary = ""
        fileURL = nil
        UIApplication.shared.isIdleTimerDisabled = true
        DispatchQueue.global(qos: .userInitiated).async {
            let bench = Bench()
            bench.log = { msg in DispatchQueue.main.async { lines.append(msg) } }
            do {
                let report = try bench.run()
                let enc = JSONEncoder()
                enc.outputFormatting = [.prettyPrinted, .sortedKeys]
                let data = try enc.encode(report)
                let name = "finbench_\(report.device.machine)_\(Int(Date().timeIntervalSince1970)).json"
                let url = FileManager.default.urls(for: .documentDirectory, in: .userDomainMask)[0].appendingPathComponent(name)
                try data.write(to: url)
                let text = String(format: "end-to-end int8 median %.1f µs\nsparse int8 median %.2f µs\ndense fp32 median %.1f µs\nanomaly AUC %.3f\npeak footprint %.1f MB",
                                  report.end_to_end_sparse_int8.median_us, report.sparse_int8.median_us,
                                  report.dense_fp32.median_us, report.anomaly_auc_device,
                                  Double(report.footprint_peak_bytes) / 1_048_576)
                DispatchQueue.main.async {
                    summary = text
                    fileURL = url
                    running = false
                    UIApplication.shared.isIdleTimerDisabled = false
                }
            } catch {
                DispatchQueue.main.async {
                    summary = "Error: \(error.localizedDescription)"
                    running = false
                    UIApplication.shared.isIdleTimerDisabled = false
                }
            }
        }
    }
}
