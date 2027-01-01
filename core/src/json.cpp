// zhimiao/core/src/json.cpp
//
// 极简 JSON 解析器（递归下降），只依赖标准库。
// 用途：解析模型权重文件 cat_ai_model.json（约 350 KB），不需要完整
// JSON 库的全部特性，但字符串转义、数值、嵌套对象/数组都要正确处理。
#include "zhimiao/json.h"

#include <cstdlib>
#include <cstring>

namespace zhimiao {
namespace {

struct Parser {
    const char* cursor;   // 当前解析位置
    const char* end;      // 输入结尾
    std::string err;      // 首个错误信息
    int depth = 0;        // 嵌套深度（防栈溢出）

    // 记录错误信息（只保留第一条），并让当前解析失败
    bool fail(const char* message) {
        if (err.empty()) err = message;
        return false;
    }
    // 跳过空白字符（空格/制表/换行）
    void skip_whitespace() {
        while (cursor < end && (*cursor == ' ' || *cursor == '\t' || *cursor == '\n' ||
                                *cursor == '\r')) {
            ++cursor;
        }
    }
    // 按首字符分派到对应的解析子过程
    bool parse_value(JsonValue& out) {
        if (++depth > 64) return fail("nesting too deep");
        skip_whitespace();
        if (cursor >= end) return fail("unexpected end of input");
        bool ok = false;
        switch (*cursor) {
            case '{': ok = parse_object(out); break;
            case '[': ok = parse_array(out); break;
            case '"': ok = parse_string_value(out); break;
            case 't':
            case 'f': ok = parse_bool(out); break;
            case 'n': ok = parse_null(out); break;
            default:  ok = parse_number(out); break;
        }
        --depth;
        return ok;
    }
    bool parse_object(JsonValue& out) {
        out.type = JsonValue::Type::Object;
        ++cursor;  // 消耗 '{'
        skip_whitespace();
        if (cursor < end && *cursor == '}') { ++cursor; return true; }  // 空对象
        while (cursor < end) {
            skip_whitespace();
            if (cursor >= end || *cursor != '"') return fail("expected object key");
            JsonValue key;
            // parse_string_raw 会消费开头与结尾的引号，光标停在冒号上，
            // 此处不再额外前进
            if (!parse_string_raw(key.str)) return false;
            skip_whitespace();
            if (cursor >= end || *cursor != ':') return fail("expected ':'");
            ++cursor;
            JsonValue value;
            if (!parse_value(value)) return false;
            out.obj.emplace_back(std::move(key.str), std::move(value));
            skip_whitespace();
            if (cursor < end && *cursor == ',') { ++cursor; continue; }
            if (cursor < end && *cursor == '}') { ++cursor; return true; }
            return fail("expected ',' or '}'");
        }
        return fail("unterminated object");
    }
    bool parse_array(JsonValue& out) {
        out.type = JsonValue::Type::Array;
        ++cursor;  // 消耗 '['
        skip_whitespace();
        if (cursor < end && *cursor == ']') { ++cursor; return true; }  // 空数组
        while (cursor < end) {
            JsonValue element;
            if (!parse_value(element)) return false;
            out.arr.push_back(std::move(element));
            skip_whitespace();
            if (cursor < end && *cursor == ',') { ++cursor; continue; }
            if (cursor < end && *cursor == ']') { ++cursor; return true; }
            return fail("expected ',' or ']'");
        }
        return fail("unterminated array");
    }
    // 把 Unicode 码点编码为 UTF-8 字节序列
    static void append_utf8(std::string& out, unsigned int code_point) {
        if (code_point < 0x80) {
            out.push_back(static_cast<char>(code_point));
        } else if (code_point < 0x800) {
            out.push_back(static_cast<char>(0xC0 | (code_point >> 6)));
            out.push_back(static_cast<char>(0x80 | (code_point & 0x3F)));
        } else {
            out.push_back(static_cast<char>(0xE0 | (code_point >> 12)));
            out.push_back(static_cast<char>(0x80 | ((code_point >> 6) & 0x3F)));
            out.push_back(static_cast<char>(0x80 | (code_point & 0x3F)));
        }
    }
    // 解析字符串字面量到 out（含转义处理），不设置 type
    bool parse_string_raw(std::string& out) {
        ++cursor;  // 跳过开头的双引号
        out.clear();
        while (cursor < end) {
            const char ch = *cursor;
            if (ch == '"') { ++cursor; return true; }  // 闭合引号
            if (ch == '\\') {
                ++cursor;
                if (cursor >= end) return fail("bad escape");
                switch (*cursor) {
                    case '"': out.push_back('"'); break;
                    case '\\': out.push_back('\\'); break;
                    case '/': out.push_back('/'); break;
                    case 'b': out.push_back('\b'); break;
                    case 'f': out.push_back('\f'); break;
                    case 'n': out.push_back('\n'); break;
                    case 'r': out.push_back('\r'); break;
                    case 't': out.push_back('\t'); break;
                    case 'u': {
                        if (cursor + 4 >= end) return fail("bad \\u escape");
                        unsigned int code_point = 0;
                        for (int i = 1; i <= 4; ++i) {
                            const char hex_char = cursor[i];
                            code_point <<= 4;
                            if (hex_char >= '0' && hex_char <= '9') {
                                code_point |= static_cast<unsigned>(hex_char - '0');
                            } else if (hex_char >= 'a' && hex_char <= 'f') {
                                code_point |= static_cast<unsigned>(hex_char - 'a' + 10);
                            } else if (hex_char >= 'A' && hex_char <= 'F') {
                                code_point |= static_cast<unsigned>(hex_char - 'A' + 10);
                            } else {
                                return fail("bad \\u escape");
                            }
                        }
                        cursor += 4;
                        append_utf8(out, code_point);
                        break;
                    }
                    default: return fail("bad escape");
                }
                ++cursor;
                continue;
            }
            out.push_back(ch);
            ++cursor;
        }
        return fail("unterminated string");
    }
    bool parse_string_value(JsonValue& out) {
        out.type = JsonValue::Type::String;
        return parse_string_raw(out.str);
    }
    bool parse_bool(JsonValue& out) {
        if (end - cursor >= 4 && std::strncmp(cursor, "true", 4) == 0) {
            out.type = JsonValue::Type::Bool;
            out.boolean = true;
            cursor += 4;
            return true;
        }
        if (end - cursor >= 5 && std::strncmp(cursor, "false", 5) == 0) {
            out.type = JsonValue::Type::Bool;
            out.boolean = false;
            cursor += 5;
            return true;
        }
        return fail("bad literal");
    }
    bool parse_null(JsonValue& out) {
        if (end - cursor >= 4 && std::strncmp(cursor, "null", 4) == 0) {
            out.type = JsonValue::Type::Null;
            cursor += 4;
            return true;
        }
        return fail("bad literal");
    }
    bool parse_number(JsonValue& out) {
        char* number_end = nullptr;
        const double parsed = std::strtod(cursor, &number_end);
        if (number_end == cursor) return fail("bad number");
        out.type = JsonValue::Type::Number;
        out.number = parsed;
        cursor = number_end;
        return true;
    }
};

}  // namespace

bool parse_json(const std::string& text, JsonValue& out, std::string& err) {
    Parser parser{text.data(), text.data() + text.size(), {}, 0};
    if (!parser.parse_value(out)) {
        err = parser.err.empty() ? "parse error" : parser.err;
        return false;
    }
    // 值结束后只允许残留空白，出现其他字符说明输入有杂质
    parser.skip_whitespace();
    if (parser.cursor != parser.end) {
        err = "trailing characters after JSON value";
        return false;
    }
    return true;
}

}  // namespace zhimiao
