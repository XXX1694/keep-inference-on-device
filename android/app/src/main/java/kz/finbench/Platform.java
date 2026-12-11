package kz.finbench;

import java.io.IOException;
import java.util.Map;

public interface Platform {
    byte[] asset(String name) throws IOException;

    long memoryBytes();

    String memoryMetric();

    Map<String, Object> deviceStart();

    Map<String, Object> deviceEnd();

    void log(String line);
}
