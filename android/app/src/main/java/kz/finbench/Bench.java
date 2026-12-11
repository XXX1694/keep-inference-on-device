package kz.finbench;

import java.io.IOException;
import java.nio.charset.StandardCharsets;
import java.text.SimpleDateFormat;
import java.util.ArrayList;
import java.util.Date;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Locale;
import java.util.Map;
import java.util.SplittableRandom;
import java.util.TimeZone;

public final class Bench {
    public static final String VERSION = "1.0";

    private final Platform pf;
    private long peak;

    public Bench(Platform pf) {
        this.pf = pf;
    }

    private long mem() {
        long m = pf.memoryBytes();
        if (m > peak) peak = m;
        return m;
    }

    private Map<String, Object> json(String name) throws IOException {
        return Json.obj(Json.parse(new String(pf.asset(name), StandardCharsets.UTF_8)));
    }

    public Map<String, Object> run(int rounds) throws IOException {
        long t0 = System.currentTimeMillis();
        Map<String, Object> devStart = pf.deviceStart();
        peak = 0;
        long before = mem();
        Map<String, Object> test = json("cat_test.json");
        int d = ((Number) test.get("d_hash")).intValue();
        int k = ((Number) test.get("n_classes")).intValue();
        Categorizer model = new Categorizer(d, k, pf.asset("cat_W_fp32_rowmajor_out_in.bin"),
                pf.asset("cat_W_int8_rowmajor_out_in.bin"), pf.asset("cat_b.bin"), pf.asset("cat_scale.bin"));
        List<Object> itemsRaw = Json.arr(test.get("items"));
        int n = itemsRaw.size();
        String[] s = new String[n];
        String[] split = new String[n];
        int[] y = new int[n];
        int[] py32 = new int[n];
        int[] py8 = new int[n];
        for (int i = 0; i < n; i++) {
            Map<String, Object> it = Json.obj(itemsRaw.get(i));
            s[i] = (String) it.get("s");
            split[i] = (String) it.get("split");
            y[i] = ((Number) it.get("y")).intValue();
            py32[i] = ((Number) it.get("py_fp32")).intValue();
            py8[i] = ((Number) it.get("py_int8")).intValue();
        }
        long after = mem();
        pf.log("model loaded");

        Categorizer.SparseVec[] feats = new Categorizer.SparseVec[n];
        for (int i = 0; i < n; i++) feats[i] = model.featurize(s[i]);
        List<Object> acc = new ArrayList<>();
        for (String sp : new String[]{"seen", "unseen"}) {
            int cnt = 0, a32 = 0, a8 = 0, ag = 0, m32 = 0, m8 = 0;
            for (int i = 0; i < n; i++) {
                if (!sp.equals(split[i])) continue;
                cnt++;
                int p32 = model.sparseFP32(feats[i]);
                int p8 = model.sparseINT8(feats[i]);
                if (p32 == y[i]) a32++;
                if (p8 == y[i]) a8++;
                if (p32 == p8) ag++;
                if (p32 == py32[i]) m32++;
                if (p8 == py8[i]) m8++;
            }
            Map<String, Object> m = new LinkedHashMap<>();
            double c = cnt;
            m.put("split", sp);
            m.put("n", cnt);
            m.put("acc_fp32", a32 / c);
            m.put("acc_int8", a8 / c);
            m.put("agree_fp32_int8", ag / c);
            m.put("match_python_fp32", m32 / c);
            m.put("match_python_int8", m8 / c);
            acc.add(m);
        }
        pf.log("accuracy done");

        float[][] denseX = new float[n][];
        for (int i = 0; i < n; i++) denseX[i] = model.dense(feats[i]);
        mem();
        long sink = 0;
        for (int w = 0; w < 3; w++) {
            for (int i = 0; i < n; i++) {
                Categorizer.SparseVec f = model.featurize(s[i]);
                sink += model.denseFP32(denseX[i]) + model.denseINT8(denseX[i]) + model.sparseFP32(f)
                        + model.sparseINT8(feats[i]);
            }
        }
        pf.log("warm-up done");

        int cap = rounds * n;
        Stats.Timer tf = new Stats.Timer(cap), t32 = new Stats.Timer(cap), t8 = new Stats.Timer(cap);
        Stats.Timer ts32 = new Stats.Timer(cap), ts8 = new Stats.Timer(cap), te2e = new Stats.Timer(cap);
        for (int r = 0; r < rounds; r++) {
            for (int i = 0; i < n; i++) {
                long st = System.nanoTime();
                Categorizer.SparseVec f = model.featurize(s[i]);
                tf.add(System.nanoTime() - st);
                st = System.nanoTime();
                sink += model.denseFP32(denseX[i]);
                t32.add(System.nanoTime() - st);
                st = System.nanoTime();
                sink += model.denseINT8(denseX[i]);
                t8.add(System.nanoTime() - st);
                st = System.nanoTime();
                sink += model.sparseFP32(feats[i]);
                ts32.add(System.nanoTime() - st);
                st = System.nanoTime();
                sink += model.sparseINT8(feats[i]);
                ts8.add(System.nanoTime() - st);
                st = System.nanoTime();
                sink += model.sparseINT8(model.featurize(s[i])) + f.idx.length;
                te2e.add(System.nanoTime() - st);
            }
            pf.log("latency round " + (r + 1) + "/" + rounds);
        }
        mem();

        Anomaly an = new Anomaly(json("anomaly_test.json"));
        int ntx = 0, nm = 0;
        for (Anomaly.Profile p : an.profiles) {
            ntx += p.txC.length;
            nm += p.monthly.length;
        }
        Stats.Timer tb = new Stats.Timer(an.profiles.length), tsc = new Stats.Timer(ntx), tl = new Stats.Timer(nm);
        double[] scores = new double[ntx];
        int[] labels = new int[ntx];
        SplittableRandom g = new SplittableRandom();
        int payload = 0;
        int q = 0;
        for (Anomaly.Profile p : an.profiles) {
            long st = System.nanoTime();
            Anomaly.UserModel um = an.build(p);
            tb.add(System.nanoTime() - st);
            for (int t = 0; t < p.txC.length; t++) {
                st = System.nanoTime();
                double sc = um.score(p.txC[t], p.txH[t], p.txA[t]);
                tsc.add(System.nanoTime() - st);
                scores[q] = sc;
                labels[q] = p.txY[t];
                q++;
            }
            for (double[] mo : p.monthly) {
                st = System.nanoTime();
                float[] rel = Anomaly.release(mo, 1.0, an.clipB, g);
                tl.add(System.nanoTime() - st);
                payload = rel.length * 4;
                sink += rel.length;
            }
        }
        mem();
        Double ref = null;
        try {
            ref = ((Number) json("anomaly_reference.json").get("auc_personal")).doubleValue();
        } catch (IOException e) {
            ref = null;
        }
        int inj = 0;
        for (int l : labels) inj += l;
        pf.log("anomaly done");

        Map<String, Object> devEnd = pf.deviceEnd();
        Map<String, Object> device = new LinkedHashMap<>(devStart);
        for (Map.Entry<String, Object> e : devEnd.entrySet()) device.put(e.getKey(), e.getValue());

        SimpleDateFormat fmt = new SimpleDateFormat("yyyy-MM-dd'T'HH:mm:ss'Z'", Locale.ROOT);
        fmt.setTimeZone(TimeZone.getTimeZone("UTC"));
        Map<String, Object> rep = new LinkedHashMap<>();
        rep.put("app_version", VERSION);
        rep.put("runtime", "java");
        rep.put("started_at", fmt.format(new Date(t0)));
        rep.put("duration_s", (System.currentTimeMillis() - t0) / 1000.0);
        rep.put("rounds", rounds);
        rep.put("device", device);
        rep.put("model_bytes_fp32", model.bytesFP32());
        rep.put("model_bytes_int8", model.bytesINT8());
        rep.put("memory_metric", pf.memoryMetric());
        rep.put("footprint_before_load_bytes", before);
        rep.put("footprint_after_load_bytes", after);
        rep.put("footprint_peak_bytes", peak);
        rep.put("accuracy", acc);
        rep.put("featurize", tf.stats());
        rep.put("dense_fp32", t32.stats());
        rep.put("dense_int8", t8.stats());
        rep.put("sparse_fp32", ts32.stats());
        rep.put("sparse_int8", ts8.stats());
        rep.put("end_to_end_sparse_int8", te2e.stats());
        rep.put("anomaly_n_tx", ntx);
        rep.put("anomaly_n_injected", inj);
        rep.put("anomaly_auc_device", Stats.auc(scores, labels));
        rep.put("anomaly_auc_python_reference", ref);
        rep.put("anomaly_profile_build", tb.stats());
        rep.put("anomaly_score", tsc.stats());
        rep.put("ldp_release", tl.stats());
        rep.put("ldp_payload_bytes", payload + (sink == Long.MIN_VALUE ? 1 : 0));
        return rep;
    }
}
