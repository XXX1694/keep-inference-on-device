package kz.finbench;

import android.app.ActivityManager;
import android.content.Context;
import android.content.Intent;
import android.content.IntentFilter;
import android.content.pm.ApplicationInfo;
import android.os.BatteryManager;
import android.os.Build;
import android.os.Debug;
import android.os.PowerManager;

import java.io.ByteArrayOutputStream;
import java.io.File;
import java.io.IOException;
import java.io.InputStream;
import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.util.ArrayList;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;

final class AndroidPlatform implements Platform {
    interface Sink {
        void line(String s);
    }

    private final Context ctx;
    private final Sink sink;

    AndroidPlatform(Context ctx, Sink sink) {
        this.ctx = ctx.getApplicationContext();
        this.sink = sink;
    }

    @Override
    public byte[] asset(String name) throws IOException {
        try (InputStream in = ctx.getAssets().open(name)) {
            ByteArrayOutputStream out = new ByteArrayOutputStream();
            byte[] buf = new byte[65536];
            int r;
            while ((r = in.read(buf)) > 0) out.write(buf, 0, r);
            return out.toByteArray();
        }
    }

    @Override
    public long memoryBytes() {
        return Debug.getPss() * 1024L;
    }

    @Override
    public String memoryMetric() {
        return "android_pss";
    }

    private String thermal() {
        if (Build.VERSION.SDK_INT < 29) return "unknown";
        PowerManager pm = (PowerManager) ctx.getSystemService(Context.POWER_SERVICE);
        switch (pm.getCurrentThermalStatus()) {
            case PowerManager.THERMAL_STATUS_NONE: return "none";
            case PowerManager.THERMAL_STATUS_LIGHT: return "light";
            case PowerManager.THERMAL_STATUS_MODERATE: return "moderate";
            case PowerManager.THERMAL_STATUS_SEVERE: return "severe";
            case PowerManager.THERMAL_STATUS_CRITICAL: return "critical";
            case PowerManager.THERMAL_STATUS_EMERGENCY: return "emergency";
            case PowerManager.THERMAL_STATUS_SHUTDOWN: return "shutdown";
            default: return "unknown";
        }
    }

    private Intent battery() {
        return ctx.registerReceiver(null, new IntentFilter(Intent.ACTION_BATTERY_CHANGED));
    }

    private static String plugged(int p) {
        if (p == BatteryManager.BATTERY_PLUGGED_USB) return "usb";
        if (p == BatteryManager.BATTERY_PLUGGED_AC) return "ac";
        if (p == BatteryManager.BATTERY_PLUGGED_WIRELESS) return "wireless";
        if (p == 0) return "unplugged";
        return "other";
    }

    private static List<Object> cpuMaxFreqKhz() {
        List<Object> r = new ArrayList<>();
        int n = Runtime.getRuntime().availableProcessors();
        for (int c = 0; c < n; c++) {
            File f = new File("/sys/devices/system/cpu/cpu" + c + "/cpufreq/cpuinfo_max_freq");
            try {
                r.add(Long.parseLong(new String(Files.readAllBytes(f.toPath()), StandardCharsets.US_ASCII).trim()));
            } catch (Exception e) {
                r.add(null);
            }
        }
        return r;
    }

    @Override
    public Map<String, Object> deviceStart() {
        Map<String, Object> m = new LinkedHashMap<>();
        m.put("machine", Build.MODEL);
        m.put("manufacturer", Build.MANUFACTURER);
        m.put("model", Build.DEVICE);
        m.put("system", "Android " + Build.VERSION.RELEASE + " (API " + Build.VERSION.SDK_INT + ")");
        m.put("build_id", Build.ID);
        m.put("soc", Build.VERSION.SDK_INT >= 31 ? Build.SOC_MANUFACTURER + " " + Build.SOC_MODEL : Build.HARDWARE);
        m.put("cpu_count", Runtime.getRuntime().availableProcessors());
        m.put("cpu_max_freq_khz", cpuMaxFreqKhz());
        ActivityManager am = (ActivityManager) ctx.getSystemService(Context.ACTIVITY_SERVICE);
        ActivityManager.MemoryInfo mi = new ActivityManager.MemoryInfo();
        am.getMemoryInfo(mi);
        m.put("physical_memory_bytes", mi.totalMem);
        PowerManager pm = (PowerManager) ctx.getSystemService(Context.POWER_SERVICE);
        m.put("low_power_mode", pm.isPowerSaveMode());
        m.put("app_debuggable", (ctx.getApplicationInfo().flags & ApplicationInfo.FLAG_DEBUGGABLE) != 0);
        m.put("thermal_state_start", thermal());
        BatteryManager bm = (BatteryManager) ctx.getSystemService(Context.BATTERY_SERVICE);
        m.put("battery_level_start", bm.getIntProperty(BatteryManager.BATTERY_PROPERTY_CAPACITY));
        Intent b = battery();
        if (b != null) {
            m.put("battery_state_start", plugged(b.getIntExtra(BatteryManager.EXTRA_PLUGGED, -1)));
            m.put("battery_temp_start_c", b.getIntExtra(BatteryManager.EXTRA_TEMPERATURE, 0) / 10.0);
        }
        return m;
    }

    @Override
    public Map<String, Object> deviceEnd() {
        Map<String, Object> m = new LinkedHashMap<>();
        m.put("thermal_state_end", thermal());
        Intent b = battery();
        if (b != null) m.put("battery_temp_end_c", b.getIntExtra(BatteryManager.EXTRA_TEMPERATURE, 0) / 10.0);
        return m;
    }

    @Override
    public void log(String line) {
        sink.line(line);
    }
}
