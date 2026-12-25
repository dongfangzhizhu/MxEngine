using System.Globalization;
using System.Text;

namespace MxEngine.Models.AceMusic;

/// <summary>
/// Minimal YAML subset parser for ACE-Music plans (docs/model-spec/ace-music.md §3.6).
/// Supports block mappings/sequences, flow collections, quoted/plain scalars and block scalars,
/// with PyYAML-compatible YAML 1.1 scalar typing. Deliberately has no third-party dependency (C-04).
/// </summary>
internal static class AceYaml
{
    /// <summary>
    /// Parses <paramref name="text"/> as a YAML mapping. Throws <see cref="FormatException"/>
    /// when the document is not a mapping or uses unsupported syntax (equivalent to Python's
    /// <c>yaml.YAMLError</c> / <c>ValueError</c> in <c>_plan</c>).
    /// </summary>
    public static Dictionary<string, object?> ParseMapping(string text)
    {
        ArgumentNullException.ThrowIfNull(text);
        var parser = new Parser(text);
        object? root = parser.ParseDocument();
        if (root is not Dictionary<string, object?> map)
        {
            throw new FormatException("Expected a YAML mapping in the ACE Music Flash plan.");
        }
        return map;
    }

    /// <summary>Python-compatible <c>str(value)</c> for parsed YAML values.</summary>
    public static string PyStr(object? value) => value switch
    {
        null => "None",
        string s => s,
        bool b => b ? "True" : "False",
        long l => l.ToString(CultureInfo.InvariantCulture),
        int i => i.ToString(CultureInfo.InvariantCulture),
        double d => FormatPyFloat(d),
        List<object?> list => "[" + string.Join(", ", list.Select(PyRepr)) + "]",
        Dictionary<string, object?> map => "{" + string.Join(", ", map.Select(static kv => $"{PyRepr(kv.Key)}: {PyRepr(kv.Value)}")) + "}",
        _ => Convert.ToString(value, CultureInfo.InvariantCulture) ?? "",
    };

    private static string PyRepr(object? value) => value switch
    {
        null => "None",
        string s => "'" + s.Replace("\\", "\\\\", StringComparison.Ordinal).Replace("'", "\\'", StringComparison.Ordinal) + "'",
        _ => PyStr(value),
    };

    private static string FormatPyFloat(double d)
    {
        if (double.IsNaN(d)) return "nan";
        if (double.IsPositiveInfinity(d)) return "inf";
        if (double.IsNegativeInfinity(d)) return "-inf";
        string s = d.ToString("R", CultureInfo.InvariantCulture);
        if (s.IndexOfAny(['.', 'e', 'E']) < 0)
        {
            s += ".0";
        }
        return s;
    }

    private sealed class Parser
    {
        private readonly List<Line> _lines = [];
        private int _pos;

        private readonly record struct Line(int Indent, string Text, int Number);

        public Parser(string text)
        {
            string normalized = text.Replace("\r\n", "\n", StringComparison.Ordinal).Replace('\r', '\n');
            string[] raw = normalized.Split('\n');
            for (int i = 0; i < raw.Length; i++)
            {
                string line = raw[i];
                int indent = 0;
                while (indent < line.Length && line[indent] == ' ') indent++;
                if (indent < line.Length && line[indent] == '\t')
                {
                    throw new FormatException($"Tabs are not allowed for YAML indentation (line {i + 1}).");
                }
                string content = line[indent..].TrimEnd();
                _lines.Add(new Line(indent, content, i + 1));
            }
        }

        public object? ParseDocument()
        {
            SkipIgnorable();
            if (_pos < _lines.Count && _lines[_pos].Indent == 0 && _lines[_pos].Text == "---")
            {
                _pos++;
                SkipIgnorable();
            }
            if (_pos >= _lines.Count) return null;
            int indent = _lines[_pos].Indent;
            if (indent != 0) throw new FormatException($"Unexpected indentation at line {_lines[_pos].Number}.");
            object? result = ParseBlockNode(0);
            SkipIgnorable();
            if (_pos < _lines.Count)
            {
                string t = _lines[_pos].Text;
                if (t == "..." || t == "---") return result;
                throw new FormatException($"Unexpected content at line {_lines[_pos].Number}: '{t}'.");
            }
            return result;
        }

        private void SkipIgnorable()
        {
            while (_pos < _lines.Count)
            {
                string t = _lines[_pos].Text;
                if (t.Length == 0 || t[0] == '#') _pos++;
                else break;
            }
        }

        private object? ParseBlockNode(int minIndent)
        {
            SkipIgnorable();
            if (_pos >= _lines.Count) return null;
            Line line = _lines[_pos];
            if (line.Indent < minIndent) return null;
            if (IsSequenceItem(line.Text)) return ParseSequence(line.Indent);
            if (TrySplitMapping(line.Text, out _, out _)) return ParseMapping(line.Indent);
            _pos++;
            return ParseInlineValue(line.Text);
        }

        private Dictionary<string, object?> ParseMapping(int indent)
        {
            var map = new Dictionary<string, object?>(StringComparer.Ordinal);
            while (true)
            {
                SkipIgnorable();
                if (_pos >= _lines.Count) break;
                Line line = _lines[_pos];
                if (line.Indent < indent) break;
                if (line.Indent > indent)
                {
                    throw new FormatException($"Unexpected indentation at line {line.Number}.");
                }
                if (line.Indent == 0 && (line.Text == "..." || line.Text == "---")) break;
                if (IsSequenceItem(line.Text)) break;
                if (!TrySplitMapping(line.Text, out string key, out string valueText))
                {
                    throw new FormatException($"Expected 'key: value' at line {line.Number}.");
                }
                _pos++;
                object? value;
                string trimmed = valueText.Trim();
                if (trimmed.Length == 0 || trimmed[0] == '#')
                {
                    SkipIgnorable();
                    if (_pos < _lines.Count && _lines[_pos].Indent > indent)
                    {
                        value = ParseBlockNode(_lines[_pos].Indent);
                    }
                    else
                    {
                        value = null;
                    }
                }
                else if (trimmed[0] == '|' || trimmed[0] == '>')
                {
                    value = ParseBlockScalar(trimmed, indent);
                }
                else if (IsPlainScalarStart(trimmed))
                {
                    value = ParsePlainScalarWithContinuations(trimmed, indent);
                }
                else
                {
                    value = ParseInlineValue(trimmed);
                }
                map[key] = value;
            }
            return map;
        }

        private List<object?> ParseSequence(int indent)
        {
            var list = new List<object?>();
            while (true)
            {
                SkipIgnorable();
                if (_pos >= _lines.Count) break;
                Line line = _lines[_pos];
                if (line.Indent == 0 && (line.Text == "..." || line.Text == "---")) break;
                if (line.Indent != indent || !IsSequenceItem(line.Text)) break;
                string rest = line.Text.Length > 1 ? line.Text[1..].TrimStart() : "";
                _pos++;
                if (rest.Length == 0 || rest[0] == '#')
                {
                    SkipIgnorable();
                    if (_pos < _lines.Count && _lines[_pos].Indent > indent)
                    {
                        list.Add(ParseBlockNode(_lines[_pos].Indent));
                    }
                    else
                    {
                        list.Add(null);
                    }
                }
                else if (rest[0] == '|' || rest[0] == '>')
                {
                    list.Add(ParseBlockScalar(rest, indent));
                }
                else
                {
                    list.Add(ParseInlineValue(rest));
                }
            }
            return list;
        }

        /// <summary>
        /// YAML plain scalars may continue on following, more-indented lines ("folding").
        /// Generated ACE plans routinely wrap long <c>caption</c> values this way; PyYAML
        /// folds single line breaks into spaces and turns blank lines into newlines.
        /// </summary>
        private static bool IsPlainScalarStart(string valueText)
        {
            if (valueText.Length == 0) return false;
            return valueText[0] is not ('\'' or '"' or '[' or '{' or '&' or '*' or '!' or '|' or '>');
        }

        private object? ParsePlainScalarWithContinuations(string initial, int parentIndent)
        {
            var sb = new StringBuilder(initial.TrimEnd());
            int continuationIndent = -1;
            bool previousBlank = false;
            while (_pos < _lines.Count)
            {
                Line line = _lines[_pos];
                if (line.Text.Length == 0)
                {
                    int look = _pos + 1;
                    while (look < _lines.Count && _lines[look].Text.Length == 0) look++;
                    if (look >= _lines.Count || _lines[look].Indent <= parentIndent) break;
                    sb.Append('\n');
                    previousBlank = true;
                    _pos = look;
                    continue;
                }
                if (line.Indent <= parentIndent || IsSequenceItem(line.Text) ||
                    TrySplitMapping(line.Text, out _, out _))
                {
                    break;
                }
                if (continuationIndent < 0) continuationIndent = line.Indent;
                if (line.Indent > continuationIndent)
                {
                    sb.Append('\n').Append(line.Text);
                }
                else if (previousBlank)
                {
                    sb.Append(line.Text);
                }
                else
                {
                    sb.Append(' ').Append(line.Text);
                }
                previousBlank = false;
                _pos++;
            }
            return ResolvePlainScalar(sb.ToString());
        }

        private string ParseBlockScalar(string header, int parentIndent)
        {
            bool literal = header[0] == '|';
            bool strip = header.Contains('-');
            bool keep = header.Contains('+');
            var lines = new List<string>();
            int blockIndent = -1;
            while (_pos < _lines.Count)
            {
                Line line = _lines[_pos];
                if (line.Text.Length == 0)
                {
                    lines.Add("");
                    _pos++;
                    continue;
                }
                if (line.Indent <= parentIndent) break;
                if (blockIndent < 0) blockIndent = line.Indent;
                if (line.Indent < blockIndent) break;
                string content = line.Indent > blockIndent
                    ? new string(' ', line.Indent - blockIndent) + line.Text
                    : line.Text;
                lines.Add(content);
                _pos++;
            }
            while (lines.Count > 0 && lines[^1].Length == 0 && !keep)
            {
                lines.RemoveAt(lines.Count - 1);
            }
            string joined;
            if (literal)
            {
                joined = string.Join("\n", lines);
                if (lines.Count > 0 && !strip) joined += "\n";
            }
            else
            {
                var sb = new StringBuilder();
                for (int i = 0; i < lines.Count; i++)
                {
                    if (i > 0)
                    {
                        bool prevBlank = lines[i - 1].Length == 0;
                        bool curBlank = lines[i].Length == 0;
                        if (!prevBlank && !curBlank) sb.Append(' ');
                        else sb.Append('\n');
                    }
                    sb.Append(lines[i]);
                }
                joined = sb.ToString();
                if (lines.Count > 0 && !strip) joined += "\n";
            }
            return joined;
        }

        private static bool IsSequenceItem(string text) =>
            text == "-" || text.StartsWith("- ", StringComparison.Ordinal);

        private static bool TrySplitMapping(string text, out string key, out string value)
        {
            key = "";
            value = "";
            int i = 0;
            if (i < text.Length && (text[i] == '\'' || text[i] == '"'))
            {
                if (!TryReadQuoted(text, ref i, out string quoted)) return false;
                while (i < text.Length && text[i] == ' ') i++;
                if (i >= text.Length || text[i] != ':') return false;
                if (i + 1 < text.Length && text[i + 1] != ' ' && text[i + 1] != '\t') return false;
                key = quoted;
                value = text[(i + 1)..];
                return true;
            }
            for (; i < text.Length; i++)
            {
                if (text[i] == ':')
                {
                    if (i + 1 >= text.Length || text[i + 1] == ' ' || text[i + 1] == '\t')
                    {
                        key = text[..i].Trim();
                        if (key.Length == 0) return false;
                        value = text[(i + 1)..];
                        return true;
                    }
                }
                else if (text[i] == '#' && i > 0 && text[i - 1] == ' ')
                {
                    return false;
                }
            }
            return false;
        }

        private static object? ParseInlineValue(string text)
        {
            string s = StripInlineComment(text).Trim();
            if (s.Length == 0) return null;
            if (s[0] == '[' || s[0] == '{')
            {
                int i = 0;
                object? flow = ParseFlowValue(s, ref i);
                SkipFlowSpaces(s, ref i);
                if (i != s.Length)
                {
                    throw new FormatException($"Unexpected trailing characters in flow collection: '{s}'.");
                }
                return flow;
            }
            if (s[0] == '\'' || s[0] == '"')
            {
                int i = 0;
                if (!TryReadQuoted(s, ref i, out string quoted))
                {
                    throw new FormatException($"Unterminated quoted scalar: '{s}'.");
                }
                if (i != s.Length) throw new FormatException($"Unexpected trailing characters after quoted scalar: '{s}'.");
                return quoted;
            }
            if (s[0] == '&' || s[0] == '*' || s[0] == '!')
            {
                throw new FormatException($"Unsupported YAML feature in plan value: '{s}'.");
            }
            return ResolvePlainScalar(s);
        }

        private static object? ParseFlowValue(string s, ref int i)
        {
            SkipFlowSpaces(s, ref i);
            if (i >= s.Length) throw new FormatException("Unexpected end of flow collection.");
            char c = s[i];
            if (c == '[')
            {
                i++;
                var list = new List<object?>();
                SkipFlowSpaces(s, ref i);
                if (i < s.Length && s[i] == ']')
                {
                    i++;
                    return list;
                }
                while (true)
                {
                    list.Add(ParseFlowValue(s, ref i));
                    SkipFlowSpaces(s, ref i);
                    if (i >= s.Length) throw new FormatException("Unterminated flow sequence.");
                    if (s[i] == ',')
                    {
                        i++;
                        SkipFlowSpaces(s, ref i);
                        if (i < s.Length && s[i] == ']')
                        {
                            i++;
                            return list;
                        }
                        continue;
                    }
                    if (s[i] == ']')
                    {
                        i++;
                        return list;
                    }
                    throw new FormatException($"Expected ',' or ']' in flow sequence at '{s}'.");
                }
            }
            if (c == '{')
            {
                i++;
                var map = new Dictionary<string, object?>(StringComparer.Ordinal);
                SkipFlowSpaces(s, ref i);
                if (i < s.Length && s[i] == '}')
                {
                    i++;
                    return map;
                }
                while (true)
                {
                    SkipFlowSpaces(s, ref i);
                    object? keyObj = ParseFlowValue(s, ref i);
                    string key = PyStr(keyObj);
                    SkipFlowSpaces(s, ref i);
                    if (i >= s.Length || s[i] != ':') throw new FormatException($"Expected ':' in flow mapping at '{s}'.");
                    i++;
                    object? value = ParseFlowValue(s, ref i);
                    map[key] = value;
                    SkipFlowSpaces(s, ref i);
                    if (i >= s.Length) throw new FormatException("Unterminated flow mapping.");
                    if (s[i] == ',')
                    {
                        i++;
                        SkipFlowSpaces(s, ref i);
                        if (i < s.Length && s[i] == '}')
                        {
                            i++;
                            return map;
                        }
                        continue;
                    }
                    if (s[i] == '}')
                    {
                        i++;
                        return map;
                    }
                    throw new FormatException($"Expected ',' or '}}' in flow mapping at '{s}'.");
                }
            }
            if (c == '\'' || c == '"')
            {
                if (!TryReadQuoted(s, ref i, out string quoted)) throw new FormatException($"Unterminated quoted scalar in flow: '{s}'.");
                return quoted;
            }
            int start = i;
            while (i < s.Length && s[i] != ',' && s[i] != ']' && s[i] != '}' && s[i] != ':')
            {
                i++;
            }
            string plain = s[start..i].Trim();
            if (plain.Length == 0) throw new FormatException($"Empty flow scalar in '{s}'.");
            return ResolvePlainScalar(plain);
        }

        private static void SkipFlowSpaces(string s, ref int i)
        {
            while (i < s.Length && (s[i] == ' ' || s[i] == '\t' || s[i] == '\n')) i++;
        }

        private static string StripInlineComment(string s)
        {
            bool inSingle = false;
            bool inDouble = false;
            for (int i = 0; i < s.Length; i++)
            {
                char c = s[i];
                if (inSingle)
                {
                    if (c == '\'')
                    {
                        if (i + 1 < s.Length && s[i + 1] == '\'') i++;
                        else inSingle = false;
                    }
                }
                else if (inDouble)
                {
                    if (c == '\\') i++;
                    else if (c == '"') inDouble = false;
                }
                else if (c == '\'') inSingle = true;
                else if (c == '"') inDouble = true;
                else if (c == '#' && (i == 0 || s[i - 1] == ' ' || s[i - 1] == '\t'))
                {
                    return s[..i];
                }
            }
            return s;
        }

        private static bool TryReadQuoted(string text, ref int i, out string value)
        {
            value = "";
            char quote = text[i];
            i++;
            var sb = new StringBuilder();
            while (i < text.Length)
            {
                char c = text[i];
                if (quote == '\'')
                {
                    if (c == '\'')
                    {
                        if (i + 1 < text.Length && text[i + 1] == '\'')
                        {
                            sb.Append('\'');
                            i += 2;
                            continue;
                        }
                        i++;
                        value = sb.ToString();
                        return true;
                    }
                    sb.Append(c);
                    i++;
                }
                else
                {
                    if (c == '\\')
                    {
                        if (i + 1 >= text.Length) return false;
                        char e = text[i + 1];
                        switch (e)
                        {
                            case 'n': sb.Append('\n'); break;
                            case 'r': sb.Append('\r'); break;
                            case 't': sb.Append('\t'); break;
                            case '0': sb.Append('\0'); break;
                            case '"': sb.Append('"'); break;
                            case '\\': sb.Append('\\'); break;
                            case '/': sb.Append('/'); break;
                            case ' ': sb.Append(' '); break;
                            case 'x':
                                if (!TryReadHex(text, i + 2, 2, out int cp)) return false;
                                sb.Append((char)cp);
                                i += 2;
                                break;
                            case 'u':
                                if (!TryReadHex(text, i + 2, 4, out int cp16)) return false;
                                sb.Append((char)cp16);
                                i += 4;
                                break;
                            case 'U':
                                if (!TryReadHex(text, i + 2, 8, out int cp32) || !Rune.IsValid(cp32)) return false;
                                sb.Append(new Rune(cp32).ToString());
                                i += 6;
                                break;
                            default: return false;
                        }
                        i += 2;
                    }
                    else if (c == '"')
                    {
                        i++;
                        value = sb.ToString();
                        return true;
                    }
                    else
                    {
                        sb.Append(c);
                        i++;
                    }
                }
            }
            return false;
        }

        private static bool TryReadHex(string text, int start, int count, out int value)
        {
            value = 0;
            if (start + count > text.Length) return false;
            return int.TryParse(text.AsSpan(start, count), NumberStyles.HexNumber, CultureInfo.InvariantCulture, out value);
        }

        private static object? ResolvePlainScalar(string s)
        {
            if (s.Length == 0) return null;
            if (s == "~" || s == "null" || s == "Null" || s == "NULL") return null;
            switch (s)
            {
                case "true": case "True": case "TRUE":
                case "yes": case "Yes": case "YES":
                case "on": case "On": case "ON":
                    return true;
                case "false": case "False": case "FALSE":
                case "no": case "No": case "NO":
                case "off": case "Off": case "OFF":
                    return false;
                case ".inf": case ".Inf": case ".INF": case "+.inf": case "+.Inf": case "+.INF":
                    return double.PositiveInfinity;
                case "-.inf": case "-.Inf": case "-.INF":
                    return double.NegativeInfinity;
                case ".nan": case ".NaN": case ".NAN":
                    return double.NaN;
            }

            string compact = s.Replace("_", "", StringComparison.Ordinal);
            if (TryParseYamlInt(compact, out long intValue)) return intValue;
            if (TryParseYamlFloat(compact, out double floatValue)) return floatValue;
            return s;
        }

        private static bool TryParseYamlInt(string s, out long value)
        {
            value = 0;
            if (s.Length == 0) return false;
            int i = 0;
            bool negative = false;
            if (s[i] == '+' || s[i] == '-')
            {
                negative = s[i] == '-';
                i++;
            }
            if (i >= s.Length) return false;
            ReadOnlySpan<char> digits = s.AsSpan(i);
            bool ok;
            if (digits.Length > 2 && digits[0] == '0' && (digits[1] == 'x' || digits[1] == 'X'))
            {
                ok = long.TryParse(digits[2..], NumberStyles.AllowHexSpecifier, CultureInfo.InvariantCulture, out value);
            }
            else if (digits.Length > 2 && digits[0] == '0' && (digits[1] == 'b' || digits[1] == 'B'))
            {
                ok = TryParseRadix(digits[2..], 2, out value);
            }
            else if (digits.Length > 1 && digits[0] == '0' && IsAllOctal(digits[1..]))
            {
                ok = TryParseRadix(digits[1..], 8, out value);
            }
            else if (digits[0] != '0' || digits.Length == 1)
            {
                ok = long.TryParse(digits, NumberStyles.None, CultureInfo.InvariantCulture, out value);
            }
            else
            {
                return false;
            }
            if (!ok) return false;
            if (negative) value = -value;
            return true;
        }

        private static bool IsAllOctal(ReadOnlySpan<char> digits)
        {
            foreach (char c in digits)
            {
                if (c < '0' || c > '7') return false;
            }
            return digits.Length > 0;
        }

        private static bool TryParseRadix(ReadOnlySpan<char> digits, int radix, out long value)
        {
            value = 0;
            if (digits.Length == 0) return false;
            try
            {
                checked
                {
                    foreach (char c in digits)
                    {
                        int d = c - '0';
                        if (d < 0 || d >= radix) return false;
                        value = value * radix + d;
                    }
                }
            }
            catch (OverflowException)
            {
                return false;
            }
            return true;
        }

        private static bool TryParseYamlFloat(string s, out double value)
        {
            value = 0;
            if (s.Length == 0) return false;
            bool hasDot = s.Contains('.', StringComparison.Ordinal);
            int eIdx = s.IndexOfAny(['e', 'E']);
            bool hasExp = eIdx >= 0;
            if (!hasDot && !hasExp) return false;
            if (!double.TryParse(s, NumberStyles.AllowLeadingSign | NumberStyles.AllowDecimalPoint | NumberStyles.AllowExponent, CultureInfo.InvariantCulture, out value))
            {
                return false;
            }
            return double.IsFinite(value);
        }
    }
}
