import Accelerate
import Foundation
import UIKit

struct CatItem: Codable {
    let s: String
    let y: Int
    let split: String
    let py_fp32: Int
    let py_int8: Int
}

struct CatTest: Codable {
    let d_hash: Int
    let n_classes: Int
    let classes: [String]
    let items: [CatItem]
}

struct Tx: Codable {
    let c: Int
    let h: Int
    let a: Double
    let y: Int
}

struct Profile: Codable {
    let user: Int
    let cat_counts: [Double]
    let hour_counts: [Double]
    let log_mu: [Double]
    let log_sd: [Double]
    let n: [Int]
    let monthly: [[Double]]
    let tx: [Tx]
}

struct AnomalyTest: Codable {
    let pop_c: [Double]
    let pop_h: [Double]
    let pc_mu: [Double]
    let pc_sd: [Double]
    let prior_strength: Double
    let min_n: Int
    let clip_b: Double
    let amount_edges: [Double]
    let profiles: [Profile]
}

struct LatencyStats: Codable {
    let n: Int
    let mean_us: Double
    let median_us: Double
    let p90_us: Double
    let p99_us: Double
    let min_us: Double
}

struct SplitAccuracy: Codable {
    let split: String
    let n: Int
    let acc_fp32: Double
    let acc_int8: Double
    let agree_fp32_int8: Double
    let match_python_fp32: Double
    let match_python_int8: Double
}

struct DeviceInfo: Codable {
    let machine: String
    let model: String
    let system: String
    let low_power_mode: Bool
    let thermal_state_start: String
    let thermal_state_end: String
    let battery_level_start: Float
    let battery_state_start: String
    let cpu_count: Int
    let physical_memory_bytes: UInt64
}

struct Report: Codable {
    let app_version: String
    let started_at: String
    let duration_s: Double
    let rounds: Int
    let device: DeviceInfo
    let model_bytes_fp32: Int
    let model_bytes_int8: Int
    let footprint_before_load_bytes: UInt64
    let footprint_after_load_bytes: UInt64
    let footprint_peak_bytes: UInt64
    let accuracy: [SplitAccuracy]
    let featurize: LatencyStats
    let dense_fp32: LatencyStats
    let dense_int8: LatencyStats
    let sparse_fp32: LatencyStats
    let sparse_int8: LatencyStats
    let end_to_end_sparse_int8: LatencyStats
    let anomaly_n_tx: Int
    let anomaly_n_injected: Int
    let anomaly_auc_device: Double
    let anomaly_auc_python_reference: Double?
    let anomaly_profile_build: LatencyStats
    let anomaly_score: LatencyStats
    let ldp_release: LatencyStats
    let ldp_payload_bytes: Int
}

enum Mem {
    static func footprint() -> UInt64 {
        var info = task_vm_info_data_t()
        var count = mach_msg_type_number_t(MemoryLayout<task_vm_info_data_t>.size / MemoryLayout<natural_t>.size)
        let kr = withUnsafeMutablePointer(to: &info) {
            $0.withMemoryRebound(to: integer_t.self, capacity: Int(count)) {
                task_info(mach_task_self_, task_flavor_t(TASK_VM_INFO), $0, &count)
            }
        }
        return kr == KERN_SUCCESS ? info.phys_footprint : 0
    }
}

enum Clock {
    static func now() -> UInt64 { DispatchTime.now().uptimeNanoseconds }
}

enum CRC32 {
    static let table: [UInt32] = (0..<256).map { i -> UInt32 in
        var c = UInt32(i)
        for _ in 0..<8 { c = (c & 1) != 0 ? (0xEDB88320 ^ (c >> 1)) : (c >> 1) }
        return c
    }

    static func hash(_ bytes: ArraySlice<UInt8>) -> UInt32 {
        var c: UInt32 = 0xFFFFFFFF
        for b in bytes { c = table[Int((c ^ UInt32(b)) & 0xFF)] ^ (c >> 8) }
        return c ^ 0xFFFFFFFF
    }
}

struct SparseVec {
    var idx: [Int32]
    var val: [Float]
}

final class Categorizer {
    let d: Int
    let k: Int
    let w: [Float]
    let q: [Int8]
    let b: [Float]
    let scale: [Float]

    init(d: Int, k: Int) throws {
        self.d = d
        self.k = k
        w = try Categorizer.load("cat_W_fp32_rowmajor_out_in", as: Float.self)
        q = try Categorizer.load("cat_W_int8_rowmajor_out_in", as: Int8.self)
        b = try Categorizer.load("cat_b", as: Float.self)
        scale = try Categorizer.load("cat_scale", as: Float.self)
        guard w.count == d * k, q.count == d * k, b.count == k, scale.count == k else {
            throw NSError(domain: "FinBench", code: 1, userInfo: [NSLocalizedDescriptionKey: "weight shape mismatch"])
        }
    }

    static func load<T>(_ name: String, as: T.Type) throws -> [T] {
        guard let url = Bundle.main.url(forResource: name, withExtension: "bin") else {
            throw NSError(domain: "FinBench", code: 2, userInfo: [NSLocalizedDescriptionKey: "missing \(name).bin"])
        }
        let data = try Data(contentsOf: url)
        return data.withUnsafeBytes { Array($0.bindMemory(to: T.self)) }
    }

    func featurize(_ s: String) -> SparseVec {
        var bytes: [UInt8] = [UInt8(ascii: "^")]
        bytes.append(contentsOf: Array(s.lowercased().utf8))
        bytes.append(UInt8(ascii: "$"))
        var counts: [Int32: Float] = [:]
        if bytes.count >= 3 {
            for i in 0...(bytes.count - 3) {
                let h = Int32(CRC32.hash(bytes[i..<(i + 3)]) % UInt32(d))
                counts[h, default: 0] += 1
            }
        }
        let idx = counts.keys.sorted()
        var val = idx.map { counts[$0]! }
        let norm = sqrt(val.reduce(0) { $0 + $1 * $1 }) + 1e-9
        for i in val.indices { val[i] /= norm }
        return SparseVec(idx: idx, val: val)
    }

    func dense(_ v: SparseVec) -> [Float] {
        var x = [Float](repeating: 0, count: d)
        for (i, j) in v.idx.enumerated() { x[Int(j)] = v.val[i] }
        return x
    }

    func denseFP32(_ x: [Float]) -> Int {
        var y = [Float](repeating: 0, count: k)
        vDSP_mmul(w, 1, x, 1, &y, 1, vDSP_Length(k), 1, vDSP_Length(d))
        vDSP_vadd(y, 1, b, 1, &y, 1, vDSP_Length(k))
        return argmax(y)
    }

    func denseINT8(_ x: [Float]) -> Int {
        var y = [Float](repeating: 0, count: k)
        q.withUnsafeBufferPointer { qp in
            x.withUnsafeBufferPointer { xp in
                for j in 0..<k {
                    var acc: Float = 0
                    let base = j * d
                    for i in 0..<d { acc += Float(qp[base + i]) * xp[i] }
                    y[j] = acc * scale[j] + b[j]
                }
            }
        }
        return argmax(y)
    }

    func sparseFP32(_ v: SparseVec) -> Int {
        var y = b
        w.withUnsafeBufferPointer { wp in
            for j in 0..<k {
                var acc: Float = 0
                let base = j * d
                for t in 0..<v.idx.count { acc += v.val[t] * wp[base + Int(v.idx[t])] }
                y[j] += acc
            }
        }
        return argmax(y)
    }

    func sparseINT8(_ v: SparseVec) -> Int {
        var y = [Float](repeating: 0, count: k)
        q.withUnsafeBufferPointer { qp in
            for j in 0..<k {
                var acc: Float = 0
                let base = j * d
                for t in 0..<v.idx.count { acc += v.val[t] * Float(qp[base + Int(v.idx[t])]) }
                y[j] = acc * scale[j] + b[j]
            }
        }
        return argmax(y)
    }

    func argmax(_ y: [Float]) -> Int {
        var best = 0
        for j in 1..<y.count where y[j] > y[best] { best = j }
        return best
    }
}

enum Stats {
    static func latency(_ ns: [UInt64]) -> LatencyStats {
        let us = ns.map { Double($0) / 1000.0 }.sorted()
        func pct(_ p: Double) -> Double {
            guard !us.isEmpty else { return 0 }
            return us[min(us.count - 1, Int((p * Double(us.count - 1)).rounded()))]
        }
        let mean = us.isEmpty ? 0 : us.reduce(0, +) / Double(us.count)
        return LatencyStats(n: us.count, mean_us: mean, median_us: pct(0.5), p90_us: pct(0.9), p99_us: pct(0.99), min_us: us.first ?? 0)
    }

    static func auc(_ scores: [Double], _ labels: [Int]) -> Double {
        let order = scores.indices.sorted { scores[$0] < scores[$1] }
        var ranks = [Double](repeating: 0, count: scores.count)
        var i = 0
        while i < order.count {
            var j = i
            while j + 1 < order.count && scores[order[j + 1]] == scores[order[i]] { j += 1 }
            let r = Double(i + j) / 2.0 + 1.0
            for t in i...j { ranks[order[t]] = r }
            i = j + 1
        }
        let n1 = Double(labels.filter { $0 == 1 }.count)
        let n0 = Double(labels.count) - n1
        guard n1 > 0, n0 > 0 else { return .nan }
        var s = 0.0
        for (t, l) in labels.enumerated() where l == 1 { s += ranks[t] }
        return (s - n1 * (n1 + 1) / 2) / (n1 * n0)
    }
}

struct UserModel {
    var pc: [Double]
    var ph: [Double]
    var mu: [Double]
    var sd: [Double]

    init(_ p: Profile, _ a: AnomalyTest) {
        let k = a.prior_strength
        let nc = p.cat_counts.reduce(0, +)
        let nh = p.hour_counts.reduce(0, +)
        pc = zip(p.cat_counts, a.pop_c).map { ($0 + k * $1) / (nc + k) }
        ph = zip(p.hour_counts, a.pop_h).map { ($0 + k * $1) / (nh + k) }
        mu = []
        sd = []
        for c in 0..<p.n.count {
            if p.n[c] >= a.min_n {
                mu.append(p.log_mu[c])
                sd.append(p.log_sd[c] + 0.1)
            } else {
                mu.append(a.pc_mu[c])
                sd.append(a.pc_sd[c])
            }
        }
    }

    func score(_ t: Tx) -> Double {
        -log(pc[t.c]) - log(ph[t.h]) + abs(log(t.a + 1) - mu[t.c]) / sd[t.c]
    }
}

enum LDP {
    static func laplace(_ scale: Double, _ g: inout SystemRandomNumberGenerator) -> Double {
        let u = Double.random(in: -0.5..<0.5, using: &g)
        let s: Double = u < 0 ? -1 : 1
        return -scale * s * log(max(1e-300, 1 - 2 * abs(u)))
    }

    static func release(_ v: [Double], eps: Double, clip: Double, _ g: inout SystemRandomNumberGenerator) -> [Float] {
        let tot = v.reduce(0, +)
        let f = min(1.0, clip / max(tot, 1e-9))
        let scale = 2 * clip / eps
        return v.map { Float($0 * f + laplace(scale, &g)) }
    }
}

final class Bench {
    var log: (String) -> Void = { _ in }

    func decode<T: Decodable>(_ name: String, _ t: T.Type) throws -> T {
        guard let url = Bundle.main.url(forResource: name, withExtension: "json") else {
            throw NSError(domain: "FinBench", code: 3, userInfo: [NSLocalizedDescriptionKey: "missing \(name).json"])
        }
        return try JSONDecoder().decode(T.self, from: Data(contentsOf: url))
    }

    func deviceInfo(thermalEnd: String) -> DeviceInfo {
        var u = utsname()
        uname(&u)
        let machine = withUnsafePointer(to: &u.machine) {
            $0.withMemoryRebound(to: CChar.self, capacity: 1) { String(cString: $0) }
        }
        let dev = UIDevice.current
        dev.isBatteryMonitoringEnabled = true
        return DeviceInfo(machine: machine, model: dev.model, system: "\(dev.systemName) \(dev.systemVersion)",
                          low_power_mode: ProcessInfo.processInfo.isLowPowerModeEnabled,
                          thermal_state_start: thermalStart, thermal_state_end: thermalEnd,
                          battery_level_start: batteryStart, battery_state_start: batteryStateStart,
                          cpu_count: ProcessInfo.processInfo.activeProcessorCount,
                          physical_memory_bytes: ProcessInfo.processInfo.physicalMemory)
    }

    var thermalStart = ""
    var batteryStart: Float = -1
    var batteryStateStart = ""

    static func thermal() -> String {
        switch ProcessInfo.processInfo.thermalState {
        case .nominal: return "nominal"
        case .fair: return "fair"
        case .serious: return "serious"
        case .critical: return "critical"
        @unknown default: return "unknown"
        }
    }

    func run(rounds: Int = 5) throws -> Report {
        let t0 = Date()
        let dev = UIDevice.current
        dev.isBatteryMonitoringEnabled = true
        thermalStart = Bench.thermal()
        batteryStart = dev.batteryLevel
        batteryStateStart = ["unknown", "unplugged", "charging", "full"][min(3, dev.batteryState.rawValue)]
        var peak = Mem.footprint()
        let before = peak
        let test = try decode("cat_test", CatTest.self)
        let model = try Categorizer(d: test.d_hash, k: test.n_classes)
        let after = Mem.footprint()
        peak = max(peak, after)
        log("model loaded")

        let feats = test.items.map { model.featurize($0.s) }
        var acc: [SplitAccuracy] = []
        for split in ["seen", "unseen"] {
            let ids = test.items.indices.filter { test.items[$0].split == split }
            var a32 = 0, a8 = 0, ag = 0, m32 = 0, m8 = 0
            for i in ids {
                let p32 = model.sparseFP32(feats[i])
                let p8 = model.sparseINT8(feats[i])
                let it = test.items[i]
                if p32 == it.y { a32 += 1 }
                if p8 == it.y { a8 += 1 }
                if p32 == p8 { ag += 1 }
                if p32 == it.py_fp32 { m32 += 1 }
                if p8 == it.py_int8 { m8 += 1 }
            }
            let n = Double(ids.count)
            acc.append(SplitAccuracy(split: split, n: ids.count, acc_fp32: Double(a32) / n, acc_int8: Double(a8) / n,
                                     agree_fp32_int8: Double(ag) / n, match_python_fp32: Double(m32) / n,
                                     match_python_int8: Double(m8) / n))
        }
        log("accuracy done")

        let denseX = feats.map { model.dense($0) }
        peak = max(peak, Mem.footprint())
        var sink = 0
        for i in 0..<min(200, feats.count) {
            sink &+= model.denseFP32(denseX[i]) &+ model.denseINT8(denseX[i]) &+ model.sparseFP32(feats[i]) &+ model.sparseINT8(feats[i])
        }
        var tf: [UInt64] = [], t32: [UInt64] = [], t8: [UInt64] = [], ts32: [UInt64] = [], ts8: [UInt64] = [], te2e: [UInt64] = []
        for r in 0..<rounds {
            for i in feats.indices {
                var s = Clock.now()
                let f = model.featurize(test.items[i].s)
                tf.append(Clock.now() - s)
                s = Clock.now()
                sink &+= model.denseFP32(denseX[i])
                t32.append(Clock.now() - s)
                s = Clock.now()
                sink &+= model.denseINT8(denseX[i])
                t8.append(Clock.now() - s)
                s = Clock.now()
                sink &+= model.sparseFP32(feats[i])
                ts32.append(Clock.now() - s)
                s = Clock.now()
                sink &+= model.sparseINT8(feats[i])
                ts8.append(Clock.now() - s)
                s = Clock.now()
                sink &+= model.sparseINT8(model.featurize(test.items[i].s)) &+ f.idx.count
                te2e.append(Clock.now() - s)
            }
            log("latency round \(r + 1)/\(rounds)")
        }
        peak = max(peak, Mem.footprint())

        let an = try decode("anomaly_test", AnomalyTest.self)
        var tb: [UInt64] = [], tsc: [UInt64] = [], tl: [UInt64] = []
        var scores: [Double] = [], labels: [Int] = []
        var g = SystemRandomNumberGenerator()
        var payload = 0
        for p in an.profiles {
            var s = Clock.now()
            let um = UserModel(p, an)
            tb.append(Clock.now() - s)
            for t in p.tx {
                s = Clock.now()
                let sc = um.score(t)
                tsc.append(Clock.now() - s)
                scores.append(sc)
                labels.append(t.y)
            }
            for m in p.monthly {
                s = Clock.now()
                let rel = LDP.release(m, eps: 1.0, clip: an.clip_b, &g)
                tl.append(Clock.now() - s)
                payload = rel.count * MemoryLayout<Float>.size
            }
        }
        peak = max(peak, Mem.footprint())
        let ref = try? decode("anomaly_reference", [String: Double].self)
        log("anomaly done")

        let fmt = ISO8601DateFormatter()
        return Report(app_version: "1.0", started_at: fmt.string(from: t0), duration_s: Date().timeIntervalSince(t0),
                      rounds: rounds, device: deviceInfo(thermalEnd: Bench.thermal()),
                      model_bytes_fp32: (model.w.count + model.b.count) * 4,
                      model_bytes_int8: model.q.count + (model.scale.count + model.b.count) * 4,
                      footprint_before_load_bytes: before, footprint_after_load_bytes: after,
                      footprint_peak_bytes: peak, accuracy: acc,
                      featurize: Stats.latency(tf), dense_fp32: Stats.latency(t32), dense_int8: Stats.latency(t8),
                      sparse_fp32: Stats.latency(ts32), sparse_int8: Stats.latency(ts8),
                      end_to_end_sparse_int8: Stats.latency(te2e),
                      anomaly_n_tx: labels.count, anomaly_n_injected: labels.filter { $0 == 1 }.count,
                      anomaly_auc_device: Stats.auc(scores, labels),
                      anomaly_auc_python_reference: ref?["auc_personal"],
                      anomaly_profile_build: Stats.latency(tb), anomaly_score: Stats.latency(tsc),
                      ldp_release: Stats.latency(tl), ldp_payload_bytes: payload + (sink == Int.min ? 1 : 0))
    }
}
