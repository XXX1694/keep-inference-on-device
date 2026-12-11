package kz.finbench;

import java.util.Arrays;
import java.util.LinkedHashMap;
import java.util.Map;

public final class Stats {
    private Stats() {
    }

    public static Map<String, Object> latency(long[] ns, int n) {
        double[] us = new double[n];
        double sum = 0;
        for (int i = 0; i < n; i++) {
            us[i] = ns[i] / 1000.0;
            sum += us[i];
        }
        Arrays.sort(us);
        Map<String, Object> m = new LinkedHashMap<>();
        m.put("n", n);
        m.put("mean_us", n == 0 ? 0.0 : sum / n);
        m.put("median_us", pct(us, 0.5));
        m.put("p90_us", pct(us, 0.9));
        m.put("p99_us", pct(us, 0.99));
        m.put("min_us", n == 0 ? 0.0 : us[0]);
        return m;
    }

    private static double pct(double[] us, double p) {
        if (us.length == 0) return 0;
        int i = (int) Math.round(p * (us.length - 1));
        return us[Math.min(us.length - 1, i)];
    }

    public static double auc(double[] scores, int[] labels) {
        int n = scores.length;
        Integer[] order = new Integer[n];
        for (int i = 0; i < n; i++) order[i] = i;
        Arrays.sort(order, (a, c) -> Double.compare(scores[a], scores[c]));
        double[] ranks = new double[n];
        int i = 0;
        while (i < n) {
            int j = i;
            while (j + 1 < n && scores[order[j + 1]] == scores[order[i]]) j++;
            double r = (i + j) / 2.0 + 1.0;
            for (int t = i; t <= j; t++) ranks[order[t]] = r;
            i = j + 1;
        }
        double n1 = 0;
        for (int l : labels) if (l == 1) n1++;
        double n0 = n - n1;
        if (n1 == 0 || n0 == 0) return Double.NaN;
        double s = 0;
        for (int t = 0; t < n; t++) if (labels[t] == 1) s += ranks[t];
        return (s - n1 * (n1 + 1) / 2) / (n1 * n0);
    }

    public static final class Timer {
        final long[] ns;
        int n;

        public Timer(int capacity) {
            ns = new long[capacity];
        }

        public void add(long v) {
            ns[n++] = v;
        }

        public Map<String, Object> stats() {
            return latency(ns, n);
        }
    }
}
