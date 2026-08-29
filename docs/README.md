# FlexLLM documentation

- **[NeMo_Speech_Extension.md](NeMo_Speech_Extension.md)** — design document for the
  speech extension: the HLS primitive catalog (ASR/TTS building blocks added to
  `Modules/`), layer-accurate mappings of NVIDIA **Parakeet** (FastConformer ASR) and
  **Magpie-TTS** onto FlexLLM primitives, quantization staging, execution patterns,
  the composability workflow for new voice-AI architectures, roadmap, and risks.
  Companion code: `Modules/` (new headers), `Parakeet_ASR/`, `Magpie_TTS/`,
  `tools/sim_stubs/`.

Doc conventions: one design doc per subsystem, kept in sync with the headers it
describes; `file.h:line` references point at the commit the doc landed with.
