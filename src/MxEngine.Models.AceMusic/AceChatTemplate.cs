using System.Globalization;
using System.Text;

namespace MxEngine.Models.AceMusic;

/// <summary>
/// ACE-Music LM chat template (<c>tokenize_with_weights</c>, docs/model-spec/ace-music.md §2.1).
/// </summary>
public static class AceChatTemplate
{
    /// <summary>Builds the LM chat prompt string for the given caption, lyrics and <c>use_abc</c> flag.</summary>
    public static string BuildChat(string caption, string lyrics, bool useAbc)
    {
        ArgumentNullException.ThrowIfNull(caption);
        ArgumentNullException.ThrowIfNull(lyrics);

        var normalizedBuilder = new StringBuilder();
        bool first = true;
        foreach (string rawLine in SplitLines(lyrics))
        {
            if (!first) normalizedBuilder.Append('\n');
            first = false;
            normalizedBuilder.Append(rawLine.Trim());
        }
        string normalized = normalizedBuilder.ToString();
        if (StripBracketed(normalized).Trim().Length == 0)
        {
            normalized = "[Instrumental]";
        }

        string user = $"# Caption\n{caption.Trim()}\n\n# Lyric\n{normalized}\n";
        user = TakeCodePoints(user, 4096);

        return "<|im_start|>system\n# Instruction\n" + AceMusicConstants.Instruction + "<|im_end|>\n"
            + "<|im_start|>user\n" + user + "\n\n# Reference\nnone\nuse_abc: "
            + (useAbc ? "true" : "false") + "<|im_end|>\n"
            + "<|im_start|>assistant\n";
    }

    /// <summary>Formats a duration with Python's <c>:.15g</c> semantics (used by the plan duration line).</summary>
    public static string FormatDurationLine(double duration) =>
        "duration: " + duration.ToString("G15", CultureInfo.InvariantCulture);

    /// <summary>Removes every <c>[...]</c> section (equivalent to <c>re.sub(r"\[[^\]]*\]", "", s)</c>).</summary>
    public static string StripBracketed(string s)
    {
        var sb = new StringBuilder(s.Length);
        int i = 0;
        while (i < s.Length)
        {
            if (s[i] == '[')
            {
                int close = s.IndexOf(']', i + 1);
                if (close >= 0)
                {
                    i = close + 1;
                    continue;
                }
            }
            sb.Append(s[i]);
            i++;
        }
        return sb.ToString();
    }

    /// <summary>Replaces every <c>[...]</c> section with a single space (equivalent to <c>re.sub(r"\[[^\]]*\]", " ", s)</c>).</summary>
    public static string ReplaceBracketedWithSpace(string s)
    {
        var sb = new StringBuilder(s.Length);
        int i = 0;
        while (i < s.Length)
        {
            if (s[i] == '[')
            {
                int close = s.IndexOf(']', i + 1);
                if (close >= 0)
                {
                    sb.Append(' ');
                    i = close + 1;
                    continue;
                }
            }
            sb.Append(s[i]);
            i++;
        }
        return sb.ToString();
    }

    /// <summary>Returns the first <paramref name="maxCodePoints"/> Unicode scalar values of <paramref name="s"/>.</summary>
    public static string TakeCodePoints(string s, int maxCodePoints)
    {
        int count = 0;
        int i = 0;
        while (i < s.Length && count < maxCodePoints)
        {
            i += char.IsHighSurrogate(s[i]) && i + 1 < s.Length && char.IsLowSurrogate(s[i + 1]) ? 2 : 1;
            count++;
        }
        return i >= s.Length ? s : s[..i];
    }

    /// <summary>Python-compatible <c>str.splitlines()</c> over the common line-break characters.</summary>
    private static IEnumerable<string> SplitLines(string s)
    {
        int start = 0;
        for (int i = 0; i < s.Length; i++)
        {
            char c = s[i];
            if (c == '\r')
            {
                yield return s[start..i];
                if (i + 1 < s.Length && s[i + 1] == '\n') i++;
                start = i + 1;
            }
            else if (c == '\n' || c == '\v' || c == '\f' || c == '\u001c' || c == '\u001d' || c == '\u001e'
                     || c == '\u0085' || c == '\u2028' || c == '\u2029')
            {
                yield return s[start..i];
                start = i + 1;
            }
        }
        if (start < s.Length) yield return s[start..];
    }
}
