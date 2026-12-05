# llama.cpp patch: optional output bias and final logit softcap for the granite graphs

`granite_head.patch` applies with `patch -p1` to a llama.cpp b11669 checkout (commit `620d2225c`). It lets the Granite and Granite MoE graphs read an optional `output.bias` tensor and an optional `<arch>.final_logit_softcapping` key (both off when absent), so a GGUF can carry G5's exact head `cap * tanh((W h + b) / cap)`. Everything about it (what it changes, how the GGUF is made, the check against G5's exact computation, what it does not solve) is in `jobs/evidence/2026-12-04-granite-head-patch/README.md`.

It is a patch for a pinned llama.cpp, not stock: stock llama.cpp and Ollama cannot load a GGUF that has the extra tensor.

Licence: the patch is to llama.cpp (ggml-org/llama.cpp, MIT licence, copyright the ggml authors) and is offered under the same MIT licence.
