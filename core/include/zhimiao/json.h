// zhimiao/core/include/zhimiao/json.h
// Minimal dependency-free JSON parser (sufficient for model weight files).
#pragma once

#include <string>
#include <utility>
#include <vector>

namespace zhimiao {

class JsonValue {
public:
    enum class Type { Null, Bool, Number, String, Array, Object };

    Type type = Type::Null;
    bool boolean = false;
    double number = 0.0;
    std::string str;
    std::vector<JsonValue> arr;
    std::vector<std::pair<std::string, JsonValue>> obj;  // preserves order

    const JsonValue* find(const char* key) const {
        if (type != Type::Object) return nullptr;
        for (const auto& kv : obj)
            if (kv.first == key) return &kv.second;
        return nullptr;
    }
    bool is_number() const { return type == Type::Number; }
    double as_double(double fallback = 0.0) const {
        return type == Type::Number ? number : fallback;
    }
    int as_int(int fallback = 0) const { return static_cast<int>(as_double(fallback)); }
};

// Returns false on parse error; err receives a short description.
bool parse_json(const std::string& text, JsonValue& out, std::string& err);

}  // namespace zhimiao
