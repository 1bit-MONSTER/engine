#pragma once

// engine#3848 item 1, serve half: answer the OpenAI surface from llama.cpp *in this process*.
// The load half is `llama-probe` (app/llama_probe.cpp); this is the loop that used to be a
// `llama-server` child exec'd from app/serve.cpp:863.
//
// Scope held deliberately small so the slice is reviewable: one context, one request at a time
// (mutex), non-streaming chat completions. Concurrency (#3848 item 3) and SSE come later.
int onebit_llama_serve_main(int argc, char ** argv);
