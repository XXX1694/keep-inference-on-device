package kz.finbench;

import java.util.List;
import java.util.Map;
import java.util.SplittableRandom;

public final class Anomaly {
    public static final class Profile {
        double[] catCounts;
        double[] hourCounts;
        double[] logMu;
        double[] logSd;
        int[] n;
        double[][] monthly;
        int[] txC;
        int[] txH;
        double[] txA;
        int[] txY;
    }

    final double[] popC;
    final double[] popH;
    final double[] pcMu;
    final double[] pcSd;
    final double prior;
    final int minN;
    final double clipB;
    final Profile[] profiles;

    public Anomaly(Map<String, Object> m) {
        popC = Json.doubles(m.get("pop_c"));
        popH = Json.doubles(m.get("pop_h"));
        pcMu = Json.doubles(m.get("pc_mu"));
        pcSd = Json.doubles(m.get("pc_sd"));
        prior = ((Number) m.get("prior_strength")).doubleValue();
        minN = ((Number) m.get("min_n")).intValue();
        clipB = ((Number) m.get("clip_b")).doubleValue();
        List<Object> ps = Json.arr(m.get("profiles"));
        profiles = new Profile[ps.size()];
        for (int u = 0; u < profiles.length; u++) {
            Map<String, Object> p = Json.obj(ps.get(u));
            Profile r = new Profile();
            r.catCounts = Json.doubles(p.get("cat_counts"));
            r.hourCounts = Json.doubles(p.get("hour_counts"));
            r.logMu = Json.doubles(p.get("log_mu"));
            r.logSd = Json.doubles(p.get("log_sd"));
            r.n = Json.ints(p.get("n"));
            List<Object> mo = Json.arr(p.get("monthly"));
            r.monthly = new double[mo.size()][];
            for (int t = 0; t < r.monthly.length; t++) r.monthly[t] = Json.doubles(mo.get(t));
            List<Object> tx = Json.arr(p.get("tx"));
            int nt = tx.size();
            r.txC = new int[nt];
            r.txH = new int[nt];
            r.txA = new double[nt];
            r.txY = new int[nt];
            for (int t = 0; t < nt; t++) {
                Map<String, Object> x = Json.obj(tx.get(t));
                r.txC[t] = ((Number) x.get("c")).intValue();
                r.txH[t] = ((Number) x.get("h")).intValue();
                r.txA[t] = ((Number) x.get("a")).doubleValue();
                r.txY[t] = ((Number) x.get("y")).intValue();
            }
            profiles[u] = r;
        }
    }

    public static final class UserModel {
        final double[] pc;
        final double[] ph;
        final double[] mu;
        final double[] sd;

        UserModel(Profile p, Anomaly a) {
            double k = a.prior;
            double nc = 0, nh = 0;
            for (double v : p.catCounts) nc += v;
            for (double v : p.hourCounts) nh += v;
            pc = new double[p.catCounts.length];
            for (int c = 0; c < pc.length; c++) pc[c] = (p.catCounts[c] + k * a.popC[c]) / (nc + k);
            ph = new double[p.hourCounts.length];
            for (int h = 0; h < ph.length; h++) ph[h] = (p.hourCounts[h] + k * a.popH[h]) / (nh + k);
            mu = new double[p.n.length];
            sd = new double[p.n.length];
            for (int c = 0; c < mu.length; c++) {
                if (p.n[c] >= a.minN) {
                    mu[c] = p.logMu[c];
                    sd[c] = p.logSd[c] + 0.1;
                } else {
                    mu[c] = a.pcMu[c];
                    sd[c] = a.pcSd[c];
                }
            }
        }

        double score(int c, int h, double amount) {
            return -Math.log(pc[c]) - Math.log(ph[h]) + Math.abs(Math.log(amount + 1) - mu[c]) / sd[c];
        }
    }

    public UserModel build(Profile p) {
        return new UserModel(p, this);
    }

    static double laplace(double scale, SplittableRandom g) {
        double u = g.nextDouble() - 0.5;
        double s = u < 0 ? -1 : 1;
        return -scale * s * Math.log(Math.max(1e-300, 1 - 2 * Math.abs(u)));
    }

    public static float[] release(double[] v, double eps, double clip, SplittableRandom g) {
        double tot = 0;
        for (double x : v) tot += x;
        double f = Math.min(1.0, clip / Math.max(tot, 1e-9));
        double scale = 2 * clip / eps;
        float[] r = new float[v.length];
        for (int i = 0; i < v.length; i++) r[i] = (float) (v[i] * f + laplace(scale, g));
        return r;
    }
}
