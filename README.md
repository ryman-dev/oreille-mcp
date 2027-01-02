<div align="center">

# 👂 oreille

### Your AI can read. It can see. Now it can **hear**, even on a 6-year-old laptop.

[![License: MIT](https://img.shields.io/badge/license-MIT-blue.svg)](LICENSE)
[![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-blue.svg)](pyproject.toml)
[![MCP server](https://img.shields.io/badge/MCP-server-8A2BE2.svg)](https://modelcontextprotocol.io)
[![No GPU](https://img.shields.io/badge/GPU-not%20needed-success.svg)](#built-for-low-end-pcs)
[![tests](https://github.com/ryman-dev/oreille-mcp/actions/workflows/tests.yml/badge.svg)](https://github.com/ryman-dev/oreille-mcp/actions/workflows/tests.yml)
[![ryman-dev/oreille-mcp MCP server](https://glama.ai/mcp/servers/ryman-dev/oreille-mcp/badges/score.svg)](https://glama.ai/mcp/servers/ryman-dev/oreille-mcp)

</div>

Paste a YouTube link into Claude and ask what the narrator sounds like. Without help, it can only read the title.

**oreille** (French for *ear*) is a local [MCP](https://modelcontextprotocol.io) server that gives any AI assistant ears. It turns sound into things a language model can read:

- 📝 **a timed transcript**: who said what, and when
- 🎙️ **voice measures**: pitch, monotony, pause rhythm, breaths, sentence melody
- 🔊 **background sounds**: 527 AudioSet tags, such as music, laughter, breathing, applause and sirens
- 🖼️ **a spectrogram image** with the pitch curve, so multimodal models can *look* at the sound

![Spectrogram showing the audio loudness curve, frequency energy over time, and the detected voice pitch curve](docs/spectrogram.png)

It runs **100% locally, on CPU, with no API key**, and it was built and tested on a 2019 laptop with 6 GB of RAM.

## Try it in 60 seconds

You need Python 3.10+ and [ffmpeg](https://ffmpeg.org/download.html).

```bash
pip install git+https://github.com/ryman-dev/oreille-mcp
claude mcp add --scope user oreille -- oreille-mcp
```

Then ask Claude:

> *"Listen to 1:00–2:00 of https://youtube.com/watch?v=… and tell me how the narrator sounds."*
>
> *"Compare the voices in these three videos: is it the same narrator?"*
>
> *"Transcribe this podcast episode and tell me where the music starts."*

## What can you do with it?

- 🕵️ **Look for clues of AI narration** in faceless content channels: unnaturally regular pauses, no breaths, the same melody sentence after sentence.
- 🎧 **Chat with podcasts, interviews and lectures**: timed transcripts your assistant can quote and jump through.
- 🗣️ **Coach your own speaking**: pace, monotony and filler pauses, measured.
- 🔁 **Check that a dubbed track keeps the original voice** with `track="fr"` vs `track="original"`.
- 🤖 **Give your agents a sense of hearing**: any MCP client can call it.

## Built for low-end PCs

Most audio AI tools assume a GPU, PyTorch, or a paid cloud API. oreille assumes none of them.

| | oreille | Typical audio AI tooling |
|---|---|---|
| GPU | ❌ not needed | often required |
| PyTorch | ❌ not used | usually required (about 1–2 GB) |
| API key / cloud | ❌ none, audio never leaves your PC | often OpenAI, Gemini… |
| Cost | free | per minute of audio |
| Windows Smart App Control | ✅ works | `torch` and PyAV DLLs get blocked |
| Models to download | about 235 MB, once | several GB |

How it stays this light:

- The sound classifier ([AST](https://github.com/YuanGongND/ast)) runs through **onnxruntime**, and its input features are computed in **pure numpy**. A test checks that they match the reference implementation.
- Transcription uses **faster-whisper** with int8 on CPU.
- If PyAV can't load, oreille decodes audio with **ffmpeg** instead.

Measured on a Ryzen 5 3500U with 6 GB of RAM: **a 60-second excerpt takes about one minute to analyse.**

## Tools

| Tool | What it does |
|---|---|
| `listen` | Transcript, voice measures, sound tags and spectrogram for one excerpt |
| `transcribe` | Timed transcript only (whole files work, they just take longer) |
| `compare_voices` | The same voice measures on several sources, side by side |
| `spectrogram` | The spectrogram image only |

`source` can be a URL (YouTube or any of the [1,000+ sites yt-dlp supports](https://github.com/yt-dlp/yt-dlp/blob/master/supportedsites.md)) or a local audio or video file.

Options:

- `start` / `duration`: the excerpt to analyse, in seconds.
- `track`: `"original"`, or a language code for dubbed tracks.
- `language`: forces the spoken language if detection is wrong.
- `whisper_model`: `tiny`, `base` or `small`.

## Reading a spectrogram

You can request the image on its own with the MCP `spectrogram` tool. For example, ask your MCP client to call:

```json
{
  "jsonrpc": "2.0",
  "id": 1,
  "method": "tools/call",
  "params": {
    "name": "spectrogram",
    "arguments": {
      "source": "interview.mp3",
      "start": 30,
      "duration": 20
    }
  }
}
```

The same tool accepts a YouTube URL instead of a local filename. The example above analyses a 20-second excerpt beginning 30 seconds into the file. The `listen` tool also includes a spectrogram alongside its transcript, voice measures and sound tags.

In the image:

- **Time** runs from left to right, showing when each sound occurs in the excerpt.
- **Frequency** runs from low to high on the spectrogram's vertical axis. The coloured/bright areas show where more sound energy is present; darker areas show less.
- **The pitch curve** follows the estimated fundamental frequency of the voice. Its movement can help reveal rising and falling intonation; gaps generally indicate places where no confident voiced pitch was detected.
- **The loudness curve** at the top gives a quick view of quieter and louder moments.

You can use the plot to spot pauses, compare pitch movement across phrases, and see how much energy is present at different frequencies. It is a visual aid, not a definitive interpretation of the audio. **Background music lowers the accuracy of pitch tracking**, so treat the pitch curve cautiously when music or other sounds overlap speech.

## Example output

`oreille-mcp listen "https://www.youtube.com/watch?v=iG9CE55wbtY" 60 60 --language en`

```
## Transcript
language en (100%) | 152 words | 3.81 words/s
[01:00.8] The second is that it's put us in a place where we have no idea what's going to happen in terms of the future.
[01:06.9] No idea how this may play out.
...
## Voice
- pauses_from: word timings
- pitch_median_hz: 131.5
- pitch_std_semitones: 4.94
- pauses_per_minute: 19.0
- pause_mean_s: 1.0
- pause_regularity_cv: 0.99
- likely_breaths: 2
- digital_silence_pauses: 0
...
## Sounds (mean over the excerpt)
- Speech: 0.81
- Male speech, man speaking: 0.14
- Narration, monologue: 0.12
- Chuckle, chortle: 0.12
...
```

## Other MCP clients

Claude Desktop, Cursor, or anything that speaks MCP:

```json
{
  "mcpServers": {
    "oreille": { "command": "oreille-mcp" }
  }
}
```

If your OS blocks the `oreille-mcp.exe` launcher (Windows Smart App Control can), use `"command": "python", "args": ["-m", "oreille_mcp"]` instead.

## Command line

```bash
oreille-mcp listen "https://www.youtube.com/watch?v=..." 60 60
oreille-mcp listen interview.mp3 0 90 --language en
oreille-mcp compare a.mp3 b.mp3 c.mp3 --start 30 --duration 60
```

Downloads and images go to `~/.cache/oreille`. You can override that with `OREILLE_HOME`, and point to a specific ffmpeg with `OREILLE_FFMPEG`.

## Honest limits

- **This is not an AI-voice detector.** The voice measures are clues, not verdicts. Research benchmarks show that even dedicated deepfake detectors generalise poorly to new voice generators, so treat any single number with care. Comparing sources side by side (`compare_voices`) is where it shines.
- Background music lowers the accuracy of pitch tracking. Pauses are measured from word timings, so they stay robust.
- The model doesn't literally *hear*. It reads text, numbers and an image, and in practice that is enough to reason about how something sounds.

## Legal

Downloading from YouTube or other platforms may break their terms of service. Only analyse content you are allowed to process, and respect copyright.

## Contributing

Issues and pull requests are welcome, especially:

- benchmarks on other low-end machines (Raspberry Pi, old laptops, ARM)
- new voice measures with a clear explanation of what they capture
- support for more MCP clients in the docs

## Credits

Standing on the shoulders of:

- [faster-whisper](https://github.com/SYSTRAN/faster-whisper) (MIT) and OpenAI [Whisper](https://github.com/openai/whisper) (MIT)
- [librosa](https://librosa.org) (ISC)
- [AST](https://github.com/YuanGongND/ast) (BSD-3-Clause), via its [ONNX export](https://huggingface.co/onnx-community/ast-finetuned-audioset-10-10-0.4593-ONNX)
- [onnxruntime](https://onnxruntime.ai) (MIT)
- [yt-dlp](https://github.com/yt-dlp/yt-dlp) (Unlicense)
- the [MCP Python SDK](https://github.com/modelcontextprotocol/python-sdk) (MIT)

## License

MIT. If oreille gave your assistant ears, a ⭐ helps others find it.
