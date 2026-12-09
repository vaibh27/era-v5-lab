# Rendered audit samples (one per source kind)

## hindi_answer
```
<|im_start|>system
Reasoning effort: 4k<|im_end|>
<|im_start|>user
नमस्ते, 2+2 क्या है?<|im_end|>
<|im_start|>assistant
उत्तर 4 है।<|im_end|>
<|endoftext|>
```

## english_reasoning
```
<|im_start|>system
Reasoning effort: 4k<|im_end|>
<|im_start|>user
17*3?<|im_end|>
<|im_start|>assistant
<|think|>
17*3=50+1
<|/think|>
51<|im_end|>
<|endoftext|>
```

## tool_call
```
<|im_start|>system
Reasoning effort: 4k<|im_end|>
<|im_start|>user
q<|im_end|>
<|im_start|>assistant
<|tool_call|>
{"arguments":{"x":1},"id":"c1","name":"a"}
<|/tool_call|>
<|im_end|>
<|endoftext|>
```

## tool_result
```
<|im_start|>system
Reasoning effort: 4k<|im_end|>
<|im_start|>user
q<|im_end|>
<|im_start|>assistant
<|tool_call|>
{"arguments":{},"id":"c1","name":"a"}
<|/tool_call|>
<|im_end|>
<|im_start|>tool
<|tool_result|>
r
<|/tool_result|><|im_end|>
<|im_start|>assistant
ok<|im_end|>
<|endoftext|>
```
