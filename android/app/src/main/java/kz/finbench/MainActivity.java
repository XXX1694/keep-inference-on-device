package kz.finbench;

import android.app.Activity;
import android.content.Intent;
import android.graphics.Typeface;
import android.os.Build;
import android.os.Bundle;
import android.os.Handler;
import android.os.Looper;
import android.util.Log;
import android.view.WindowManager;
import android.widget.Button;
import android.widget.LinearLayout;
import android.widget.ScrollView;
import android.widget.TextView;

import java.io.File;
import java.io.FileOutputStream;
import java.io.IOException;
import java.nio.charset.StandardCharsets;
import java.text.SimpleDateFormat;
import java.util.Date;
import java.util.List;
import java.util.Locale;
import java.util.Map;

public final class MainActivity extends Activity {
    static final String TAG = "FinBench";

    private final Handler ui = new Handler(Looper.getMainLooper());
    private TextView logView;
    private ScrollView scroll;
    private Button runButton;
    private Button shareButton;
    private volatile boolean running;
    private String lastJson;

    @Override
    protected void onCreate(Bundle state) {
        super.onCreate(state);
        getWindow().addFlags(WindowManager.LayoutParams.FLAG_KEEP_SCREEN_ON);
        int pad = (int) (16 * getResources().getDisplayMetrics().density);
        LinearLayout root = new LinearLayout(this);
        root.setOrientation(LinearLayout.VERTICAL);
        root.setPadding(pad, pad * 2, pad, pad);
        runButton = new Button(this);
        runButton.setText("Run benchmark");
        runButton.setOnClickListener(v -> start(5));
        shareButton = new Button(this);
        shareButton.setText("Share results JSON");
        shareButton.setEnabled(false);
        shareButton.setOnClickListener(v -> share());
        logView = new TextView(this);
        logView.setTypeface(Typeface.MONOSPACE);
        logView.setTextIsSelectable(true);
        scroll = new ScrollView(this);
        scroll.addView(logView);
        root.addView(runButton);
        root.addView(shareButton);
        root.addView(scroll, new LinearLayout.LayoutParams(LinearLayout.LayoutParams.MATCH_PARENT, 0, 1f));
        setContentView(root);
        post("FinBench " + Bench.VERSION + " on " + Build.MANUFACTURER + " " + Build.MODEL);
        Intent in = getIntent();
        if (state == null && in != null && in.getBooleanExtra("autorun", false)) {
            start(in.getIntExtra("rounds", 5));
        }
    }

    private void post(String line) {
        Log.i(TAG, line);
        ui.post(() -> {
            logView.append(line + "\n");
            scroll.post(() -> scroll.fullScroll(ScrollView.FOCUS_DOWN));
        });
    }

    private void start(int rounds) {
        if (running) return;
        running = true;
        runButton.setEnabled(false);
        shareButton.setEnabled(false);
        post("running, keep the screen on");
        new Thread(() -> {
            try {
                Map<String, Object> rep = new Bench(new AndroidPlatform(this, this::post)).run(rounds);
                String json = Json.write(rep);
                File dir = getExternalFilesDir(null);
                if (dir == null) dir = getFilesDir();
                String stamp = new SimpleDateFormat("yyyyMMdd'T'HHmmss", Locale.ROOT).format(new Date());
                String name = "finbench_" + Build.MODEL.replaceAll("[^A-Za-z0-9]+", "_") + "_" + stamp + ".json";
                write(new File(dir, name), json);
                write(new File(dir, "latest.txt"), name);
                lastJson = json;
                post("saved " + new File(dir, name).getAbsolutePath());
                post(summary(rep));
                Log.i(TAG, "DONE " + name);
            } catch (Throwable e) {
                Log.e(TAG, "benchmark failed", e);
                post("error: " + e);
            } finally {
                ui.post(() -> {
                    running = false;
                    runButton.setEnabled(true);
                    shareButton.setEnabled(lastJson != null);
                });
            }
        }, "finbench").start();
    }

    private static void write(File f, String s) throws IOException {
        try (FileOutputStream out = new FileOutputStream(f)) {
            out.write(s.getBytes(StandardCharsets.UTF_8));
        }
    }

    @SuppressWarnings("unchecked")
    private static String summary(Map<String, Object> r) {
        StringBuilder b = new StringBuilder();
        for (Object o : (List<Object>) r.get("accuracy")) {
            Map<String, Object> a = (Map<String, Object>) o;
            b.append(String.format(Locale.ROOT, "%s: acc fp32 %.3f int8 %.3f, match python %.3f/%.3f%n", a.get("split"),
                    a.get("acc_fp32"), a.get("acc_int8"), a.get("match_python_fp32"), a.get("match_python_int8")));
        }
        for (String k : new String[]{"featurize", "dense_fp32", "dense_int8", "sparse_fp32", "sparse_int8",
                "end_to_end_sparse_int8", "anomaly_score", "ldp_release"}) {
            Map<String, Object> m = (Map<String, Object>) r.get(k);
            b.append(String.format(Locale.ROOT, "%s: median %.2f us, p90 %.2f us%n", k, m.get("median_us"), m.get("p90_us")));
        }
        b.append(String.format(Locale.ROOT, "anomaly AUC %.4f (python %s)%n", r.get("anomaly_auc_device"),
                r.get("anomaly_auc_python_reference")));
        b.append(String.format(Locale.ROOT, "peak PSS %.1f MB", ((Number) r.get("footprint_peak_bytes")).doubleValue() / 1048576.0));
        return b.toString();
    }

    private void share() {
        if (lastJson == null) return;
        Intent send = new Intent(Intent.ACTION_SEND);
        send.setType("application/json");
        send.putExtra(Intent.EXTRA_TEXT, lastJson);
        startActivity(Intent.createChooser(send, "Share results JSON"));
    }
}
