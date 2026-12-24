package org.dynamisengine.npu.internal;

import static org.assertj.core.api.Assertions.assertThat;
import static org.assertj.core.api.Assertions.assertThatThrownBy;

import java.util.List;
import java.util.Map;
import org.junit.jupiter.api.Test;

class JsonTest {

    @Test
    void parsesNestedValues() {
        Map<String, Object> value = Json.parseObject(
                "{\"a\":[1,2.5,-3e2],\"b\":{\"c\":true,\"d\":null},\"e\":\"x\\\"y\\u00e9\"}");
        assertThat(value.get("a")).isEqualTo(List.of(1L, 2.5, -300.0));
        @SuppressWarnings("unchecked")
        Map<String, Object> b = (Map<String, Object>) value.get("b");
        assertThat(b).containsEntry("c", true).containsEntry("d", null);
        assertThat(value.get("e")).isEqualTo("x\"y\u00e9");
    }

    @Test
    void rejectsMalformedInput() {
        assertThatThrownBy(() -> Json.parse("{\"a\":1,}")).isInstanceOf(IllegalArgumentException.class);
        assertThatThrownBy(() -> Json.parse("[1 2]")).isInstanceOf(IllegalArgumentException.class);
        assertThatThrownBy(() -> Json.parse("{} x")).isInstanceOf(IllegalArgumentException.class);
    }

    @Test
    void quoteRoundTrips() {
        String raw = "tab\tquote\"slash\\ctl\u0001";
        assertThat(Json.parse(Json.quote(raw))).isEqualTo(raw);
    }
}
