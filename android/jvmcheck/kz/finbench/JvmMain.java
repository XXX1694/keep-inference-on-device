package kz.finbench;

import java.io.IOException;
import java.nio.file.Files;
import java.nio.file.Path;
import java.nio.file.Paths;
import java.util.LinkedHashMap;
import java.util.Map;

public final class JvmMain {
    public static void main(String[] a) throws IOException {
        Path dir = Paths.get(a[0]);
        Platform pf = new Platform() {
            public byte[] asset(String name) throws IOException { return Files.readAllBytes(dir.resolve(name)); }
            public long memoryBytes() { Runtime r = Runtime.getRuntime(); return r.totalMemory() - r.freeMemory(); }
            public String memoryMetric() { return "jvm_heap_used"; }
            public Map<String, Object> deviceStart() { Map<String, Object> m = new LinkedHashMap<>(); m.put("machine", "jvm"); m.put("cpu_count", Runtime.getRuntime().availableProcessors()); return m; }
            public Map<String, Object> deviceEnd() { return new LinkedHashMap<>(); }
            public void log(String l) { System.err.println(l); }
        };
        String out = Json.write(new Bench(pf).run(Integer.parseInt(a[1])));
        Files.write(Paths.get(a[2]), out.getBytes());
    }
}
