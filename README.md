# yt-transcriber

Turn any YouTube video or entire playlist into clean, readable text on your computer—100% free, private, and with no paid subscriptions or API keys required.

Whether you want to study a long lecture, summarize a podcast with ChatGPT/Claude, search for a specific quote inside an interview, or generate subtitles (`.srt`), **yt-transcriber** does the heavy lifting for you automatically.

---

## ✨ What Can It Do?

- **Two Ways to Transcribe:**
  1. **AI Mode (Default):** Downloads the audio and transcribes it right on your computer using OpenAI's Whisper AI (`faster-whisper`). Works even on videos that have no subtitles at all, with proper punctuation and capitalization.
  2. **Instant Hybrid Mode (`--hybrid`):** Grabs YouTube's existing subtitles in **~3 seconds per video**, and automatically switches to AI Mode if a video doesn't have subtitles.
- **Playlists & Bulk Lists:** Paste a single video link, a full YouTube playlist, or a text file with dozens of links.
- **Smart Vocabulary:** Automatically reads the video's title, tags, and description before listening, so it spells names, brands, and technical terms accurately.
- **Multiple File Formats:** Save your transcripts as structured **Markdown (`.md`)** with clickable timestamps, plain text (**`.txt`**), subtitle files (**`.srt`**), or raw data (**`.json`**).
- **Runs on Regular Computers:** Designed to work smoothly on standard laptops and desktops (no expensive graphics card required).

---

## 🚀 Step-by-Step Installation Guide (For Beginners)

You do **not** need to be a programmer or manually install Python or audio codecs (`ffmpeg`)—everything is set up automatically by two free tools: **Git** (to download this project) and **uv** (to manage the app and its AI engine).

### Step 1: Open your Terminal
- **Windows:** Press the `Windows` key, type **PowerShell**, and press `Enter`.
- **Mac:** Press `Cmd + Space`, type **Terminal**, and press `Enter`.
- **Linux:** Open your system's Terminal app.

### Step 2: Install `uv` (The App Manager)
Copy and paste the command for your system into your terminal and press `Enter`:

- **Windows (PowerShell):**
  ```powershell
  powershell -ExecutionPolicy ByPass -c "irm https://astral.sh/uv/install.ps1 | iex"
  ```
- **Mac / Linux:**
  ```bash
  curl -LsSf https://astral.sh/uv/install.sh | sh
  ```

> **Important:** After installing `uv`, **close your terminal window and open a new one** so your computer recognizes the new command.

### Step 3: Download `yt-transcriber`
In your terminal, choose a folder where you want to keep the project and download it.

*(If you don't have `git` installed yet, download it from [git-scm.com](https://git-scm.com/) first).*

```bash
git clone https://github.com/souzaangelo/yt-transcriber.git
cd yt-transcriber
```

### Step 4: Install the Project (One Command)
Inside the `yt-transcriber` folder, run:

```bash
uv sync
```

That's it! `uv` will automatically download the right Python version and all required AI libraries inside an isolated folder without cluttering your computer.

> **Alternative (Global CLI Install without cloning):** If you already have `uv` and `git` installed, you can also install `yt-transcriber` directly as a standalone command from anywhere:
> ```bash
> uv tool install git+https://github.com/souzaangelo/yt-transcriber
> ```
> *(Note: Always install using the full `git+https://github.com/souzaangelo/yt-transcriber` URL above—this project is distributed directly via GitHub and is not published on PyPI).*


---

## 📖 How to Use (Everyday Examples)

All commands must be run inside the `yt-transcriber` folder. By default, all your transcribed files will appear inside the **`output/`** folder.

> **Tip:** Always put the YouTube link inside double quotes `"..."` so special characters like `&` or `?` don't confuse your terminal.

### 1. The Fastest Way (3 Seconds per Video)
Use `--hybrid` when you want results immediately. It downloads YouTube's existing captions in the video's original language and only runs the local AI if the video has no captions:

```bash
uv run yt-transcriber "https://www.youtube.com/watch?v=VIDEO_ID" --hybrid
```

### 2. High-Quality Local AI Transcription (Default)
If YouTube's automatic captions are messy or missing punctuation, run the command without `--hybrid`. Your computer will listen to the audio and write a fresh transcript using AI:

```bash
uv run yt-transcriber "https://www.youtube.com/watch?v=VIDEO_ID"
```

### 3. Faster AI on Older Computers
If the default AI feels slow on your laptop, switch to the lighter `base` model (about **2x faster**):

```bash
uv run yt-transcriber "https://www.youtube.com/watch?v=VIDEO_ID" --model base
```

### 4. Transcribe an Entire YouTube Playlist
Just paste the playlist link! Combine it with `--hybrid` to transcribe an entire course or series in under a minute:

```bash
uv run yt-transcriber "https://www.youtube.com/playlist?list=PLAYLIST_ID" --hybrid
```

### 5. Transcribe a List of Videos from a Text File
Create a simple text file (for example, `my_videos.txt`) and paste one link per line:

```text
# My study list (lines starting with # are ignored)
https://www.youtube.com/watch?v=VIDEO_1
https://www.youtube.com/watch?v=VIDEO_2
https://www.youtube.com/playlist?list=PLAYLIST_ID
```

Then run:

```bash
uv run yt-transcriber --batch-file my_videos.txt --hybrid
```

### 6. Export Subtitles (`.srt`) or Plain Text (`.txt`)
Want to add subtitles to a video editor or get a clean `.txt` file without timestamps? Use `--format` (`-f`):

```bash
# Generate both Markdown (.md) and Subtitle (.srt) files
uv run yt-transcriber "https://www.youtube.com/watch?v=VIDEO_ID" -f md,srt

# Or generate all supported formats at once (.md, .txt, .json, .srt)
uv run yt-transcriber "https://www.youtube.com/watch?v=VIDEO_ID" -f all
```

### 7. Teach the AI Specific Names or Jargon
If a video mentions uncommon names, brands, or slang that the AI might misspell, give it a hint with `--hotwords`:

```bash
uv run yt-transcriber "https://www.youtube.com/watch?v=VIDEO_ID" --hotwords "Antigravity, Canal Dark, FastAPI"
```

---

## 🧠 Choosing an AI Model (`--model`)

When using local AI transcription, you can balance **speed** vs. **accuracy** by choosing a model size:

| Model | Speed (on a standard CPU) | Accuracy | Best For |
| :--- | :--- | :--- | :--- |
| **`tiny`** | ⚡ Ultra fast (~4x faster than video) | Basic | Quick drafts when audio is crystal clear. |
| **`base`** | 🚀 Fast (~2x faster than video) | Good | **Best for older laptops** or long videos when you want good punctuation quickly. |
| **`small`** *(Default)* | ⚖️ Balanced (~1x video duration) | High | **Recommended for most users.** Great with accents, mixed languages, and technical terms. |
| **`turbo`** | 🐢 Slow on CPU | Very High | Computers with a modern processor or lots of RAM that want near-studio quality. |
| **`large-v3`** | 🐌 Very slow on CPU | Maximum | Maximum precision when processing time doesn't matter. |

*(Note: The very first time you use a model, the tool will automatically download it from Hugging Face—from ~75 MB for `tiny` up to ~480 MB for `small`. After the first run, it stays saved on your computer and works offline after the audio is downloaded).*

---

## ⚙️ Complete Options Reference

| Option | Short | Default | Description |
| :--- | :--- | :--- | :--- |
| `--hybrid` | | `Off` | Grab existing YouTube captions in ~3 seconds; falls back to local AI only if unavailable. |
| `--model` | `-m` | `small` | AI model size: `tiny`, `base`, `small`, `medium`, `large-v3`, `turbo`, `large-v3-turbo`. |
| `--format` | `-f` | `md` | Output file format(s), comma-separated: `md`, `txt`, `json`, `srt`, or `all`. |
| `--output-dir` | `-o` | `./output` | Folder where your transcribed files will be saved. |
| `--batch-file` | `-b` | | Path to a `.txt` file containing one video or playlist URL per line. |
| `--no-playlist` | | `Off` | If a link points to a video inside a playlist, transcribe **only** that single video. |
| `--lang` | `-l` | `Auto` | Force a specific language code (e.g., `pt`, `en`, `es`) instead of auto-detecting. |
| `--hotwords` | | | Comma-separated list of specific names or terms to boost during AI transcription. |
| `--prompt` | | | Extra sentence or topic context to guide the AI's style and spelling. |
| `--no-auto-prompt` | | `Off` | Turn off automatic reading of the video's title, tags, and description. |
| `--keep-audio` | | `Off` | Keep the downloaded `.m4a` / `.webm` audio file in the output folder after finishing. |
| `--no-progress` | | `Off` | Hide animated progress bars while keeping step-by-step status messages. |
| `--quiet` | `-q` | `Off` | Silence all progress messages and print only the final saved file paths. |

---

## ❓ Frequently Asked Questions (FAQ)

### 1. Is this really free? Do I need an OpenAI account or API key?
**Yes, it is 100% free.** Although the Whisper AI model was created by OpenAI, they released the model weights as open-source. This tool runs the AI directly on your own computer's processor—nothing is sent to paid cloud servers, and you never need an account or credit card.

### 2. Do I need a powerful gaming PC or graphics card (GPU)?
**No.** `yt-transcriber` uses an optimized engine (`faster-whisper` with `int8` quantization and voice activity detection) specifically tuned to run on normal laptop and desktop CPUs. If your computer is older, you can use `--hybrid` (which takes ~3 seconds and uses almost zero CPU) or `--model base`.

### 3. Do I need to install Python or FFmpeg manually?
**No.**
- When you run `uv sync`, `uv` automatically downloads and manages the exact Python version required (3.12+) without messing with your system settings.
- Audio decoding is handled internally by the bundled `PyAV` library, so you don't need to install or configure `ffmpeg`.

### 4. What is the difference between Normal Mode and `--hybrid` mode?
- **Normal Mode (Local AI):** Downloads the audio and listens to every word using the Whisper AI model. It produces clean text with proper capital letters, commas, and periods, and works even when the creator disabled captions.
- **`--hybrid` Mode:** Checks if YouTube already has captions (manual or auto-generated) in the video's original spoken language. If it finds them, it downloads them in **~3 seconds**. If the video has no captions at all, it automatically switches to Normal Mode so you still get your transcript.

### 5. Why did the first run take longer to start?
The very first time you run local AI transcription, the app downloads the AI model file (around 480 MB for the default `small` model) and caches it on your computer. Every run after that starts immediately using the cached model.

### 6. Does it translate videos, or does it keep the original language?
It **always transcribes in the original language spoken in the video**. Both the local AI and `--hybrid` mode detect the video's native audio track (for example, Portuguese for a Brazilian video, or English for a US video) and transcribe it faithfully without translating.

### 7. What happens if I paste a link to a video that is inside a playlist?
By default, if a link contains a playlist ID (`watch?v=...&list=...`), `yt-transcriber` will expand and transcribe the playlist. If you only want that single video and want to ignore the rest of the playlist, just add `--no-playlist` to your command.

### 8. Where are my transcribed files saved, and how can I open them?
By default, all files are saved inside the **`output/`** folder right inside the `yt-transcriber` directory.
- **`.md` (Markdown) and `.txt` files** can be opened with **Notepad**, **TextEdit**, **Obsidian**, **Notion**, **VS Code**, or pasted directly into ChatGPT/Claude.
- **`.srt` files** can be loaded into video players (like VLC) or video editors (like Premiere, CapCut, or DaVinci Resolve).

### 9. What if one video in a 50-video playlist is private or deleted?
The tool will not crash! During batch or playlist runs, if a single video fails (for example, if it was made private or deleted), `yt-transcriber` logs a warning for that video, continues transcribing the remaining videos, and shows a complete summary at the end.

---

## 🛠️ For Developers: Testing & Code Quality

If you are contributing to the project, use `uv` to run the linter, formatter, and test suite:

```bash
# Check code style and formatting
uv run ruff check .
uv run ruff format --check .

# Run automated tests
uv run pytest
```

---

## ⚖️ Disclaimer & Legal Notice

`yt-transcriber` is an independent open-source tool created strictly for **personal study, research, accessibility, and educational purposes**.

- Users are solely responsible for complying with [YouTube's Terms of Service](https://www.youtube.com/t/terms) and applicable local copyright laws when downloading audio or captions.
- Do not use this tool to redistribute copyrighted content without the permission of the respective rights holders.
- This project is not affiliated with, endorsed by, or sponsored by YouTube, Google, or OpenAI.

---

## 📄 License

Distributed under the **MIT License**. See [`LICENSE`](LICENSE) for full details.

