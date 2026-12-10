// engine#3848 item 1: the linked-in llama.cpp fork (app/llama_probe.cpp).
#pragma once
#if defined(ONEBIT_LLAMA_INPROC)
int onebit_llama_probe_main(int argc, char ** argv);
#endif
