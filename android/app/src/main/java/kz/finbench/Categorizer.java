package kz.finbench;

import java.nio.ByteBuffer;
import java.nio.ByteOrder;
import java.nio.charset.StandardCharsets;
import java.util.Arrays;
import java.util.Locale;
import java.util.zip.CRC32;

public final class Categorizer {
    public static final class SparseVec {
        public final int[] idx;
        public final float[] val;

        SparseVec(int[] idx, float[] val) {
            this.idx = idx;
            this.val = val;
        }
    }

    final int d;
    final int k;
    final float[] w;
    final byte[] q;
    final float[] b;
    final float[] scale;

    public Categorizer(int d, int k, byte[] wBytes, byte[] qBytes, byte[] bBytes, byte[] scaleBytes) {
        this.d = d;
        this.k = k;
        w = floats(wBytes);
        q = qBytes.clone();
        b = floats(bBytes);
        scale = floats(scaleBytes);
        if (w.length != d * k || q.length != d * k || b.length != k || scale.length != k) {
            throw new IllegalStateException("weight shape mismatch");
        }
    }

    static float[] floats(byte[] bytes) {
        ByteBuffer bb = ByteBuffer.wrap(bytes).order(ByteOrder.LITTLE_ENDIAN);
        float[] r = new float[bytes.length / 4];
        bb.asFloatBuffer().get(r);
        return r;
    }

    public SparseVec featurize(String raw) {
        String s = "^" + raw.toLowerCase(Locale.ROOT) + "$";
        int n = s.length() - 2;
        if (n <= 0) return new SparseVec(new int[0], new float[0]);
        int[] h = new int[n];
        CRC32 crc = new CRC32();
        for (int i = 0; i < n; i++) {
            crc.reset();
            crc.update(s.substring(i, i + 3).getBytes(StandardCharsets.UTF_8));
            h[i] = (int) (crc.getValue() % d);
        }
        Arrays.sort(h);
        int u = 0;
        int[] idx = new int[n];
        float[] val = new float[n];
        for (int i = 0; i < n; i++) {
            if (u > 0 && idx[u - 1] == h[i]) {
                val[u - 1] += 1f;
            } else {
                idx[u] = h[i];
                val[u] = 1f;
                u++;
            }
        }
        idx = Arrays.copyOf(idx, u);
        val = Arrays.copyOf(val, u);
        double ss = 0;
        for (float v : val) ss += (double) v * v;
        float norm = (float) (Math.sqrt(ss) + 1e-9);
        for (int i = 0; i < u; i++) val[i] /= norm;
        return new SparseVec(idx, val);
    }

    public float[] dense(SparseVec v) {
        float[] x = new float[d];
        for (int t = 0; t < v.idx.length; t++) x[v.idx[t]] = v.val[t];
        return x;
    }

    public int denseFP32(float[] x) {
        float best = Float.NEGATIVE_INFINITY;
        int arg = 0;
        for (int j = 0; j < k; j++) {
            float acc = 0f;
            int base = j * d;
            for (int i = 0; i < d; i++) acc += w[base + i] * x[i];
            float y = acc + b[j];
            if (y > best) { best = y; arg = j; }
        }
        return arg;
    }

    public int denseINT8(float[] x) {
        float best = Float.NEGATIVE_INFINITY;
        int arg = 0;
        for (int j = 0; j < k; j++) {
            float acc = 0f;
            int base = j * d;
            for (int i = 0; i < d; i++) acc += q[base + i] * x[i];
            float y = acc * scale[j] + b[j];
            if (y > best) { best = y; arg = j; }
        }
        return arg;
    }

    public int sparseFP32(SparseVec v) {
        float best = Float.NEGATIVE_INFINITY;
        int arg = 0;
        int[] idx = v.idx;
        float[] val = v.val;
        for (int j = 0; j < k; j++) {
            float acc = 0f;
            int base = j * d;
            for (int t = 0; t < idx.length; t++) acc += val[t] * w[base + idx[t]];
            float y = b[j] + acc;
            if (y > best) { best = y; arg = j; }
        }
        return arg;
    }

    public int sparseINT8(SparseVec v) {
        float best = Float.NEGATIVE_INFINITY;
        int arg = 0;
        int[] idx = v.idx;
        float[] val = v.val;
        for (int j = 0; j < k; j++) {
            float acc = 0f;
            int base = j * d;
            for (int t = 0; t < idx.length; t++) acc += val[t] * q[base + idx[t]];
            float y = acc * scale[j] + b[j];
            if (y > best) { best = y; arg = j; }
        }
        return arg;
    }

    public int bytesFP32() {
        return (w.length + b.length) * 4;
    }

    public int bytesINT8() {
        return q.length + (scale.length + b.length) * 4;
    }
}
